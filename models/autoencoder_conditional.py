# models/autoencoder_conditional.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import PointNetEncoder, PointCNNEncoder
from .diffusion import DiffusionPoint, VarianceSchedule, PointwiseNet




# -------- Conditional AutoEncoder (Option B) --------

class ConditionalAutoEncoder(nn.Module):
    """
    Joint-set diffusion with per-point instance-ID embeddings injected into the denoiser.
    Backwards-compatible with your training script:
      - get_loss(target_xyz, encoder_input) -> scalar
      - encode(encoder_input) -> (B,F)
      - decode(code, num_points, flexibility=0.0) -> (B,N,3)
        (decode will reuse the instance-IDs parsed at the last encode() call)
    """
    def __init__(self, args):
        super().__init__()
        # ----- Hyperparams from args (with safe defaults) -----
        self.args = args
        self.encoder_name = getattr(args, 'encoder', 'pointnet')
        self.point_dim = getattr(args, 'point_dim', 3)
        self.latent_dim = getattr(args, 'latent_dim', 256)
        self.residual = getattr(args, 'residual', True)

        self.num_steps = getattr(args, 'num_steps', 200)
        self.beta_1 = getattr(args, 'beta_1', 1e-4)
        self.beta_T = getattr(args, 'beta_T', 0.05)
        self.sched_mode = getattr(args, 'sched_mode', 'linear')

        # instance config
        self.num_instances = getattr(args, 'num_instances', 3)    # gripper/object/cabinet
        self.id_dim_enc = getattr(args, 'id_dim_enc', 8)          # for encoder
        self.id_dim_diff = getattr(args, 'id_dim_diff', 16)       # for denoiser
        self.use_seg_head = getattr(args, 'use_seg_head', True)
        self.lambda_seg = getattr(args, 'lambda_seg', 0.2)

        # encoder (PointNet by default)
        self.id_embed_enc = nn.Embedding(self.num_instances, self.id_dim_enc)
        if self.encoder_name == 'pointnet':
            self.encoder = PointnetEncoder(zdim=self.latent_dim, input_dim=self.point_dim + self.id_dim_enc)
        elif self.encoder_name == 'pointcnn':
            self.encoder = PointCNNEncoder(zdim=self.latent_dim, input_dim=self.point_dim)
        else:
            raise ValueError(f'Invalid encoder name: {self.encoder_name}')
        # diffusion
        self.id_embed_diff = nn.Embedding(self.num_instances, self.id_dim_diff)
        self.var_sched = VarianceSchedule(
            num_steps=self.num_steps, beta_1=self.beta_1, beta_T=self.beta_T, mode=self.sched_mode
        )
        self.denoiser = PointwiseNet(
            point_dim=self.point_dim, context_dim=self.latent_dim, residual=self.residual,
            extra_dim=self.id_dim_diff, return_features=True,
        )
        self.diffusion = DiffusionPoint(self.denoiser, self.var_sched)

        if self.use_seg_head:
            # penultimate features from PointwiseNet are 128-d
            self.seg_head = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(inplace=True),
                nn.Linear(64, self.num_instances)
            )

        # cache last-instance ids (used by decode if none passed)
        self._last_inst_id = None

    # ---------- utilities ----------

    def _parse_encoder_input(self, encoder_input):
        """
        Accepts either:
          - tensor (B,N,4): [:, :, :3]=xyz, [:,:,3]=id (float or int)
          - dict {'pos': (B,N,3), 'x': (B,N,1)}  (for PointCNN path)
        Returns:
          xyz: (B,N,3) float32
          inst_id: (B,N) long in [0..num_instances-1]
        """
        if isinstance(encoder_input, dict):
            xyz = encoder_input['pos']
            inst = encoder_input['x'].squeeze(-1)
        else:
            xyz = encoder_input[..., :3]
            inst = encoder_input[..., 3]
        # to long ids in valid range
        inst_id = torch.clamp(inst.round().long(), 0, self.num_instances - 1)
        return xyz.float(), inst_id

    def _build_encoder_tensor(self, xyz: torch.Tensor, inst_id: torch.Tensor):
        e = self.id_embed_enc(inst_id)         # (B,N,id_dim_enc)
        return torch.cat([xyz, e], dim=-1)     # (B,N,3+id_dim_enc)

    # ---------- public API ----------

    def encode(self, encoder_input):
        """
        Returns latent context (B,F) and caches inst_id for subsequent decode.
        """
        xyz, inst_id = self._parse_encoder_input(encoder_input)
        enc_in = self._build_encoder_tensor(xyz, inst_id)
        z = self.encoder(enc_in)
        self._last_inst_id = inst_id.detach()
        self._last_encoder_xyz = xyz.detach()
        return z

    def get_loss(self, target_xyz, encoder_input):
        """
        Training loss (scalar). Adds optional segmentation loss to discourage leakage.
        """
        # context
        z = self.encode(encoder_input)                  # caches last inst_id
        inst_id = self._last_inst_id
        # per-point id embedding for diffusion
        e_diff = self.id_embed_diff(inst_id)

        out = self.diffusion.get_loss(
            x_0=target_xyz.float(),
            context=z,
            extra_feats=e_diff,
            return_dict=True,
            return_x0=True,
            return_features=self.use_seg_head,
        )
        loss = out['loss']

        if self.use_seg_head:
            h_mid = out['features']                     # (B,N,128)
            logits = self.seg_head(h_mid)               # (B,N,K)
            B, N, K = logits.shape
            seg_loss = F.cross_entropy(logits.view(B * N, K), inst_id.view(B * N))
            loss = loss + self.lambda_seg * seg_loss

        return loss

    @torch.no_grad()
    def decode(self, code, num_points: int, flexibility: float = 0.0, inst_id: torch.Tensor = None):
        """
        Sampling API kept compatible with your validate_inspect():
          - if inst_id is None, reuse cached ids from the last encode()
        """
        if inst_id is None:
            assert self._last_inst_id is not None, \
                "decode() called before encode(), or inst_id not provided."
            inst_id = self._last_inst_id
        e_diff = self.id_embed_diff(inst_id)
        # 'code' is context latent (B,F) returned by encode()
        return self.diffusion.sample(
            num_points=num_points, context=code, extra_feats=e_diff,
            point_dim=self.point_dim, flexibility=flexibility, ret_traj=False
        )
