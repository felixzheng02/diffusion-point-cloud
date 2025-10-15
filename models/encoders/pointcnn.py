from math import ceil
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn import ELU
from torch.nn import BatchNorm1d as BN
from torch.nn import Conv1d
from torch.nn import Linear as L
from torch.nn import Sequential as S


class Reshape(torch.nn.Module):
    """Tiny helper module to insert view/reshape ops into ``nn.Sequential`` graphs."""
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x: Tensor) -> Tensor:
        """"""  # noqa: D419
        x = x.view(*self.shape)
        return x

    def __repr__(self) -> str:
        shape = ', '.join([str(dim) for dim in self.shape])
        return f'{self.__class__.__name__}({shape})'


class XConv(torch.nn.Module):
    """PointCNN X-Conv block (simplified, self-contained).

    This layer builds a dynamic k-NN graph on the fly, learns an X-transformation
    (a permutation/weighting over local neighbors), and then applies a depthwise
    separable convolution over the transformed local neighborhood features.

    - in_channels: per-point input feature dimension F_in (0 means only geometry)
    - out_channels: output feature dimension
    - dim: spatial dimension of positions (D = 3 for XYZ)
    - kernel_size: number of neighbors (K) to aggregate per point
    - dilation: sampling stride over the sorted neighbors (enlarges receptive field)
    """

    def __init__(self, in_channels: int, out_channels: int, dim: int = 3,
                 kernel_size: int = 32, hidden_channels: Optional[int] = None,
                 dilation: int = 1, bias: bool = True, num_workers: int = 1):
        super().__init__()

        self.in_channels = in_channels
        if hidden_channels is None:
            hidden_channels = in_channels // 4
        assert hidden_channels > 0
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dim = dim
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.num_workers = num_workers

        C_in, C_delta, C_out = in_channels, hidden_channels, out_channels
        D, K = dim, kernel_size

        self.mlp1 = S(
            L(dim, C_delta),
            ELU(),
            BN(C_delta),
            L(C_delta, C_delta),
            ELU(),
            BN(C_delta),
            Reshape(-1, K, C_delta),
        )

        self.mlp2 = S(
            L(D * K, K**2),
            ELU(),
            BN(K**2),
            Reshape(-1, K, K),
            Conv1d(K, K**2, K, groups=K),
            ELU(),
            BN(K**2),
            Reshape(-1, K, K),
            Conv1d(K, K**2, K, groups=K),
            BN(K**2),
            Reshape(-1, K, K),
        )

        C_in = C_in + C_delta
        depth_multiplier = int(ceil(C_out / C_in))
        self.conv = S(
            Conv1d(C_in, C_in * depth_multiplier, K, groups=C_in),
            Reshape(-1, C_in * depth_multiplier),
            L(C_in * depth_multiplier, C_out, bias=bias),
        )

    def forward(self, x: Optional[Tensor], pos: Tensor):
        """Forward pass.

        Args:
            x: (B, N, F_in) per-point features (can be None for geometry-only).
            pos: (B, N, D) point coordinates.

        Returns:
            (B, N, F_out) transformed per-point features.

        Steps:
            1) Build k-NN graph with top-k on pairwise distances.
            2) Compute relative offsets d = pos_i - pos_j and map them via an MLP
               to produce a local descriptor x_star.
            3) If features exist, gather neighbor features and concatenate with
               x_star (geometry descriptor).
            4) Learn an X-transformation (KxK) from offsets and apply it to the
               local tensor (permute / reweight neighbors).
            5) Apply depthwise separable 1D convolution to aggregate to F_out.
        """
        B, N, D = pos.size()

        # (1) Compute the k-NN graph using topk.
        pw_dist = torch.cdist(pos, pos)  # (B, N, N)
        knn_idx = torch.topk(pw_dist, self.kernel_size * self.dilation, largest=False)[1]  # (B, N, K * dilation)

        if self.dilation > 1:
            knn_idx = knn_idx[:, :, ::self.dilation]  # (B, N, K)

        pos_i = pos[:, :, None, :]
        pos_j = pos[:, None, :, :].repeat(1, N, 1, 1)  # (B, N, N, D)
        pos_j = torch.gather(pos_j, 2, knn_idx[:, :, :, None].expand(-1, -1, -1, D))
        d = pos_i - pos_j  # (B, N, K, D)

        # Map relative offsets to a learned local descriptor (geometry encoding)
        x_star = self.mlp1(d.reshape(B * N * self.kernel_size, -1)).reshape(B, N, self.kernel_size, -1)  # (B, N, K, C_delta)
        if x is not None:
            x = x[:, None, :, :].repeat(1, N, 1, 1)  # (B, N, 1, F_in)
            x = torch.gather(x, 2, knn_idx[:, :, :, None].expand(-1, -1, -1, self.in_channels))
            # Concatenate geometry descriptor and gathered neighbor features
            x_star = torch.cat([x_star, x], dim=-1)  # (B, N, K, C_delta + F_in)

        x_star = x_star.reshape(B * N, self.kernel_size, -1)
        x_star = x_star.transpose(1, 2).contiguous()  # (B * N, C_delta + C_in, K)

        # Learn an X-transformation (KxK) from relative offsets
        transform_matrix = self.mlp2(d.reshape(B * N, self.kernel_size * D))  # (B * N, K, K)

        # Apply the X-transformation to reorder / reweight neighbors
        x_transformed = torch.matmul(x_star, transform_matrix)  # (B * N, C_delta + C_in, K)

        out = self.conv(x_transformed)  # (B * N, C_out)
        out = out.view(B, N, -1).contiguous()  # (B, N, C_out)
        return out


class PointCNNEncoder(torch.nn.Module):
    """Hierarchical PointCNN encoder producing Gaussian latent (mean, logvar).

    Architecture:
      - 4 stacked XConv blocks with increasing channels (48, 96, 192, 384),
        progressively expanding receptive fields (via K and dilation).
      - Random point subsampling between blocks for hierarchical aggregation.
      - Global feature by average pooling over points, then 2-layer MLP and a
        linear head that outputs concatenated [mean, logvar] of size ``zdim``.

    Notes:
      - The first XConv expects a 1D per-point feature (e.g., an id scalar).
      - Positions ``pos`` are always (B, N, 3) and drive the neighborhood graph.
    """
    def __init__(self, zdim, input_dim=3):
        super().__init__()
        assert input_dim == 3, "Only 3D point clouds are supported."
        # Accept per-point feature x (e.g., 1D id feature) at the first layer
        self.conv1 = XConv(1, 48, dim=3, kernel_size=8, hidden_channels=32)
        self.conv2 = XConv(48, 96, dim=3, kernel_size=12, hidden_channels=64,
                           dilation=2)
        self.conv3 = XConv(96, 192, dim=3, kernel_size=16, hidden_channels=128,
                           dilation=2)
        self.conv4 = XConv(192, 384, dim=3, kernel_size=16,
                           hidden_channels=256, dilation=2)

        self.lin1 = L(384, 256)
        self.lin2 = L(256, 128)
        self.lin3 = L(128, zdim * 2)

    def forward(self, pos, x: Optional[Tensor] = None):
        """Encode a point set into a Gaussian latent.

        Args:
            pos: (B, N, 3) positions.
            x:   (B, N, 1) scalar per-point features (e.g., semantic id in [0,1]).

        Returns:
            m, v: (B, zdim) mean and log-variance.
        """
        if x is None:
            raise ValueError('PointCNNEncoder expects per-point feature x (e.g., id feature) of shape (B,N,1).')
        # First XConv mixes geometry with the provided scalar feature
        x = F.relu(self.conv1(x, pos))

        # Random subsampling to reduce points (simple hierarchical pooling)
        randidx = torch.randperm(x.size(1))[:x.size(1) // 2]
        x = x[:, randidx, :]
        pos = pos[:, randidx, :]

        x = F.relu(self.conv2(x, pos))

        # Further subsampling before deeper blocks
        randidx = torch.randperm(x.size(1))[:x.size(1) // 2]
        x = x[:, randidx, :]
        pos = pos[:, randidx, :]

        x = F.relu(self.conv3(x, pos))
        x = F.relu(self.conv4(x, pos))

        # Global average pooling over points → shape descriptor (B, C)
        x = x.mean(dim=1)  # (B, C)

        x = F.relu(self.lin1(x))
        x = F.relu(self.lin2(x))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin3(x)
        m, v = x.chunk(2, dim=-1)
        return m, v


if __name__ == '__main__':
    pc = torch.randn(2, 1024, 3)
    net = PointCNNEncoder(128)
    out = net(pc)
    print(out)
