# models/diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------- Variance Schedule ----------------

class VarianceSchedule(nn.Module):
    """
    Linear beta schedule with a padded 0th entry so timesteps index 1..T.
    Exposes alphas, alpha_bars, and flexible/inflexible sigmas for ancestral sampling.
    """
    def __init__(self, num_steps: int, beta_1: float, beta_T: float, mode: str = 'linear'):
        super().__init__()
        assert mode in ('linear',)
        self.num_steps = int(num_steps)

        betas = torch.linspace(beta_1, beta_T, steps=self.num_steps, dtype=torch.float32)
        betas = torch.cat([torch.zeros(1, dtype=torch.float32), betas], dim=0)  # [0..T]
        alphas = 1.0 - betas
        # cumulative product of alphas; alpha_bars[0] = 1
        alpha_bars = torch.ones_like(alphas)
        alpha_bars[1:] = torch.cumprod(alphas[1:], dim=0)

        # flexible sigma: sqrt(beta_t)
        sigmas_flex = torch.sqrt(torch.clamp(betas, min=1e-12))
        # "inflexible" (DDPM) sigma choice
        sigmas_inflex = torch.zeros_like(sigmas_flex)
        # sigma_t^2 = ((1 - alpha_bar_{t-1})/(1 - alpha_bar_t)) * beta_t
        sig_sq = torch.zeros_like(sigmas_flex)
        sig_sq[1:] = ((1.0 - alpha_bars[:-1]) / torch.clamp(1.0 - alpha_bars[1:], min=1e-12)) * betas[1:]
        sigmas_inflex = torch.sqrt(torch.clamp(sig_sq, min=0.0))

        self.register_buffer('betas', betas)               # (T+1,)
        self.register_buffer('alphas', alphas)             # (T+1,)
        self.register_buffer('alpha_bars', alpha_bars)     # (T+1,)
        self.register_buffer('sigmas_flex', sigmas_flex)   # (T+1,)
        self.register_buffer('sigmas_inflex', sigmas_inflex)  # (T+1,)

    def uniform_sample_t(self, batch_size: int):
        # Sample integers in [1, T]
        ts = np.random.randint(1, self.num_steps + 1, size=(batch_size,))
        return torch.from_numpy(ts).long()

    def get_sigmas(self, t: torch.Tensor, flexibility: float):
        """
        t: (B,) long indices in [1..T]
        returns: (B,)
        """
        s_flex  = torch.index_select(self.sigmas_flex,  0, t)
        s_inflex= torch.index_select(self.sigmas_inflex,0, t)
        return flexibility * s_flex + (1.0 - flexibility) * s_inflex



# ---------------- FiLM Pointwise Denoiser ----------------

class FiLMLayer(nn.Module):
    """
    Simple FiLM layer: y = (W x) * (1 + gamma(cond)) + beta(cond)
    cond is (B,1,Cc) and is broadcast over points.
    """
    def __init__(self, in_dim: int, out_dim: int, cond_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.to_gamma = nn.Linear(cond_dim, out_dim)
        self.to_beta = nn.Linear(cond_dim, out_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """
        x:    (B,N,Cin)
        cond: (B,1,Cc)
        """
        h = self.fc(x)                               # (B,N,Cout)
        gamma = self.to_gamma(cond)                  # (B,1,Cout)
        beta = self.to_beta(cond)                    # (B,1,Cout)
        return h * (1.0 + gamma) + beta


class PointwiseNet(nn.Module):
    """
    Point-wise MLP with FiLM conditioning on [time_emb + context].
    Accepts optional per-point 'extra_feats' (e.g., instance-id embeddings).
    """
    def __init__(self, point_dim: int, context_dim: int, residual: bool,
                 extra_dim: int = 0, return_features: bool = False):
        super().__init__()
        self.residual = residual
        self.return_features = return_features
        in_dim = point_dim + int(extra_dim)

        cond_dim = context_dim + 3  # [t, sin(t), cos(t)]
        self.l1 = FiLMLayer(in_dim, 128, cond_dim)
        self.l2 = FiLMLayer(128, 256, cond_dim)
        self.l3 = FiLMLayer(256, 512, cond_dim)
        self.l4 = FiLMLayer(512, 256, cond_dim)
        self.l5 = FiLMLayer(256, 128, cond_dim)
        self.l6 = FiLMLayer(128, 3,   cond_dim)

        self.act = nn.LeakyReLU(0.2, inplace=True)

    def _time_embed(self, beta_scalar: torch.Tensor):
        """
        beta_scalar: (B,) float or long
        returns: (B,1,3)
        """
        if beta_scalar.dtype != torch.float32 and beta_scalar.dtype != torch.float64:
            beta_scalar = beta_scalar.float()
        beta_scalar = beta_scalar.view(-1, 1, 1)
        return torch.cat([beta_scalar, torch.sin(beta_scalar), torch.cos(beta_scalar)], dim=-1)

    def forward(self, x: torch.Tensor, beta: torch.Tensor, context: torch.Tensor,
                extra_feats: torch.Tensor = None, return_features: bool = False):
        """
        x:         (B,N,point_dim) noisy points
        beta:      (B,) time index (can pass betas[t])
        context:   (B,F) latent context
        extra_feats: (B,N,Dextra) per-point extras to concatenate
        """
        if extra_feats is not None:
            x = torch.cat([x, extra_feats], dim=-1)

        B = x.size(0)
        ctx = context.view(B, 1, -1)                 # (B,1,F)
        t_emb = self._time_embed(beta)               # (B,1,3)
        cond = torch.cat([t_emb, ctx], dim=-1)       # (B,1,F+3)

        h = self.act(self.l1(x, cond))
        h = self.act(self.l2(h, cond))
        h = self.act(self.l3(h, cond))
        h = self.act(self.l4(h, cond))
        h_mid = self.l5(h, cond)                     # (B,N,128) pre-activation mid
        h = self.act(h_mid)
        out = self.l6(h, cond)                       # (B,N,3)

        if self.residual:
            out = x[..., :3] + out

        if self.return_features or return_features:
            return out, h_mid
        return out


# ---------------- Diffusion Wrapper ----------------

class DiffusionPoint(nn.Module):
    """
    Epsilon-parameterized DDPM over point clouds (joint set).
    Supports per-point 'extra_feats' (e.g., instance-id embeddings).
    """
    def __init__(self, net: PointwiseNet, var_sched: VarianceSchedule):
        super().__init__()
        self.net = net
        self.var_sched = var_sched

    @torch.no_grad()
    def _compute_x0_hat(self, x_t, e_theta, alpha_bar):
        # x0_hat = (x_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar)
        c0 = (1.0 / torch.sqrt(alpha_bar)).view(-1, 1, 1)
        c1 = torch.sqrt(1.0 - alpha_bar).view(-1, 1, 1)
        return c0 * (x_t - c1 * e_theta)

    def get_loss(self, x_0: torch.Tensor, context: torch.Tensor, t=None,
                 extra_feats: torch.Tensor = None, return_dict: bool = False,
                 return_x0: bool = False, return_features: bool = False):
        """
        x_0:         (B,N,3) clean points
        context:     (B,F)
        t:           (B,) long or None -> sampled uniformly
        extra_feats: (B,N,Dextra) per-point features (e.g., instance-id embeddings)
        """
        device = x_0.device
        B, N, C = x_0.shape
        if t is None:
            t = self.var_sched.uniform_sample_t(B).to(device)     # (B,)

        alpha_bar = self.var_sched.alpha_bars[t]                  # (B,)
        beta = self.var_sched.betas[t]                            # (B,)
        sqrt_ab = torch.sqrt(alpha_bar).view(B, 1, 1)
        sqrt_one_minus_ab = torch.sqrt(1.0 - alpha_bar).view(B, 1, 1)

        eps = torch.randn_like(x_0)
        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * eps

        out = self.net(x_t, beta=beta, context=context, extra_feats=extra_feats,
                       return_features=return_features)
        if return_features:
            eps_pred, h_mid = out
        else:
            eps_pred, h_mid = out, None

        loss = F.mse_loss(eps_pred.view(-1, 3), eps.view(-1, 3), reduction='mean')

        if return_dict or return_x0 or return_features:
            x0_hat = self._compute_x0_hat(x_t, eps_pred, alpha_bar) if (return_dict or return_x0) else None
            return {
                'loss': loss,
                'x0_hat': x0_hat,
                'features': h_mid,
                'e_theta': eps_pred,
                't': t,
                'alpha_bar': alpha_bar,
                'beta': beta,
            }
        return loss

    # put this helper inside DiffusionPoint (or as a free function)
    def _gather_sched(self, buf: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """
        buf: (T+1,) registered buffer on same device as the module
        t_idx: (B,) long indices in [1..T]
        returns: (B,) float tensor gathered from buf
        """
        # ensure buf is on same device as indices
        if buf.device != t_idx.device:
            buf = buf.to(t_idx.device)
        return torch.index_select(buf, 0, t_idx).to(dtype=torch.float32)

    @torch.no_grad()
    def sample(self, num_points: int, context: torch.Tensor, point_dim: int = 3,
            extra_feats: torch.Tensor = None, flexibility: float = 0.0, ret_traj: bool = False):
        """
        Batch-safe ancestral sampler. All schedule terms are gathered via (B,) tensors;
        no scalar/py-indexing paths remain.
        """
        device = context.device
        B = int(context.size(0))
        x_t = torch.randn(B, num_points, point_dim, device=device)
        traj = {self.var_sched.num_steps: x_t}

        for t in range(self.var_sched.num_steps, 0, -1):
            # (B,) long timesteps
            t_idx = torch.full((B,), t, device=device, dtype=torch.long)

            # DDPM noise for this step
            z = torch.randn_like(x_t) if t > 1 else torch.zeros_like(x_t)

            # gather schedule terms as (B,) float tensors
            alpha     = self._gather_sched(self.var_sched.alphas,     t_idx)  # (B,)
            alpha_bar = self._gather_sched(self.var_sched.alpha_bars, t_idx)  # (B,)
            beta      = self._gather_sched(self.var_sched.betas,      t_idx)  # (B,)
            sigma     = self.var_sched.get_sigmas(t_idx, flexibility).to(device=device, dtype=torch.float32)  # (B,)

            # predict eps with per-batch beta
            out = self.net(x_t, beta=beta, context=context, extra_feats=extra_feats)
            # Handle case where net returns (output, features) tuple
            if isinstance(out, tuple):
                eps_pred = out[0]
            else:
                eps_pred = out

            # reshape scalars to (B,1,1) for broadcasting
            c0  = (1.0 / torch.sqrt(alpha)).view(B, 1, 1)
            c1n = (1.0 - alpha)
            c1d = torch.sqrt(torch.clamp(1.0 - alpha_bar, min=1e-12))
            c1  = (c1n / c1d).view(B, 1, 1)
            sig = sigma.view(B, 1, 1)

            # ancestral update
            x_prev = c0 * (x_t - c1 * eps_pred) + sig * z

            traj[t - 1] = x_prev
            if not ret_traj:
                del traj[t]
            x_t = x_prev

        return traj if ret_traj else x_t
