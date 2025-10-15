import torch
import torch.nn as nn
from torch.nn import Module

from .encoders import PointNetEncoder, PointCNNEncoder
from .diffusion import DiffusionPoint, VarianceSchedule, PointwiseNet


class ConditionalAutoEncoder(Module):
    """
    Conditional model: encode condition (xyz+id) to latent, diffuse target xyz.
    - Encoder input: (B, N, 4)
    - Diffusion target: (B, N, 3)
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.encoder_name = getattr(args, 'encoder', 'pointnet')
        self.loss_type = getattr(args, 'loss_type', 'diffusion')  # 'diffusion' | 'chamfer'
        in_dim = getattr(args, 'input_dim', 4)

        # Encoder
        if self.encoder_name == 'pointnet':
            assert in_dim == 4, 'Expected 4D encoder input (xyz+id) for PointNet'
            self.encoder = PointNetEncoder(zdim=args.latent_dim, input_dim=in_dim)
        elif self.encoder_name == 'pointcnn':
            # PointCNN uses 3D positions; per-point id feature goes as x (F=1)
            self.encoder = PointCNNEncoder(zdim=args.latent_dim, input_dim=3)
        else:
            raise ValueError(f"Unknown encoder: {self.encoder_name}")

        # Decoder
        self.diffusion = DiffusionPoint(
            net=PointwiseNet(point_dim=3, context_dim=args.latent_dim, residual=args.residual),
            var_sched=VarianceSchedule(
                num_steps=args.num_steps,
                beta_1=args.beta_1,
                beta_T=args.beta_T,
                mode=args.sched_mode,
            ),
        )

        # Point-wise regressor for MSE/Chamfer reconstruction (predicts delta over condition xyz)
        if self.loss_type == 'chamfer':
            # Per-point feature is (xyz,id) -> 4 dims
            reg_in = args.latent_dim + 4
            self.point_regressor = nn.Sequential(
                nn.Linear(reg_in, 256), nn.ReLU(inplace=True),
                nn.Linear(256, 256), nn.ReLU(inplace=True),
                nn.Linear(256, 3),
            )

    def encode(self, encoder_input):
        if self.encoder_name == 'pointnet':
            # encoder_input: Tensor (B, N, 4)
            code, _ = self.encoder(encoder_input)
            return code
        else:
            # encoder_input: dict with keys 'pos' (B,N,3) and 'x' (B,N,1)
            pos = encoder_input['pos']
            x = encoder_input['x']
            code, _ = self.encoder(pos, x)
            return code

    def decode(self, code, num_points, flexibility=0.0, ret_traj=False):
        return self.diffusion.sample(num_points, code, flexibility=flexibility, ret_traj=ret_traj)

    def predict(self, encoder_input, num_points=None, flexibility=0.0):
        """
        Produce point clouds for visualization:
        - If loss_type == 'chamfer': reconstruct deterministically from code and condition features
        - If loss_type == 'diffusion': sample via diffusion using num_points
        """
        code = self.encode(encoder_input)
        if self.loss_type == 'chamfer':
            if self.encoder_name == 'pointnet':
                cond_feats = encoder_input  # (B,N,4)
                cond_xyz = cond_feats[:, :, :3]
            else:
                cond_feats = torch.cat([encoder_input['pos'], encoder_input['x']], dim=-1)
                cond_xyz = encoder_input['pos']
            B, N, _ = cond_feats.shape
            code_exp = code.view(B, 1, -1).expand(B, N, -1)
            reg_in = torch.cat([code_exp, cond_feats], dim=-1)  # (B,N,latent+4)
            pred_delta = self.point_regressor(reg_in.view(B * N, -1)).view(B, N, 3)
            pred_xyz = cond_xyz + pred_delta
            return pred_xyz
        elif self.loss_type == 'diffusion':
            assert num_points is not None, 'num_points required for diffusion sampling'
            return self.decode(code, num_points, flexibility=flexibility, ret_traj=False)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def get_loss(self, target_xyz, encoder_input):
        code = self.encode(encoder_input)
        if self.loss_type == 'diffusion':
            loss = self.diffusion.get_loss(target_xyz, code)
            return loss
        # Chamfer reconstruction: predict target from (code, condition per-point features)
        if self.encoder_name == 'pointnet':
            # encoder_input: (B, N, 4) with (xyz,id)
            cond_feats = encoder_input  # (B,N,4)
            cond_xyz = cond_feats[:, :, :3]
        else:
            # encoder_input: dict with 'pos' (B,N,3) and 'x' (B,N,1)
            cond_feats = torch.cat([encoder_input['pos'], encoder_input['x']], dim=-1)
            cond_xyz = encoder_input['pos']

        B, N, _ = cond_feats.shape
        code_exp = code.view(B, 1, -1).expand(B, N, -1)
        reg_in = torch.cat([code_exp, cond_feats], dim=-1)  # (B,N,latent+4)
        pred_delta = self.point_regressor(reg_in.view(B * N, -1)).view(B, N, 3)
        pred_xyz = cond_xyz + pred_delta
        
        # Symmetric squared Chamfer distance
        with torch.no_grad():
            # no special policy; use full cdist on small N
            pass
        dmat = torch.cdist(pred_xyz, target_xyz, p=2)  # (B,N,N)
        d2 = dmat * dmat
        loss_forward = d2.min(dim=2)[0].mean()
        loss_backward = d2.min(dim=1)[0].mean()
        return (loss_forward + loss_backward) * 0.5


