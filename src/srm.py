"""
SRM (Spatial Rich Model) high-pass filter bank — the standard fixed filter set
from image forensics for exposing noise-residual patterns that differ between
camera-sensor noise (real photos) and generator-upsampling artifacts (AI
images). This is the same family of technique as PRNU/noiseprint analysis.

The filters are fixed (not learned), so this branch survives some corruption
differently than the CLIP branch does -- that complementarity is the point of
the ensemble.
"""
import numpy as np
import torch
import torch.nn as nn

# Three of the standard SRM kernels (3x3, 5x5 variants padded to 5x5).
_SRM_KERNELS = [
    # first-order horizontal/vertical residual
    np.array([[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 1, -1, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32),
    # second-order
    np.array([[0, 0, 0, 0, 0],
              [0, 0, -1, 0, 0],
              [0, -1, 4, -1, 0],
              [0, 0, -1, 0, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0,
    # third-order (SPAM-style)
    np.array([[-1, 2, -2, 2, -1],
              [2, -6, 8, -6, 2],
              [-2, 8, -12, 8, -2],
              [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0,
]


def srm_filter_bank() -> torch.Tensor:
    """Returns a (3, 1, 5, 5) fixed conv weight tensor, one filter per output
    channel, applied depthwise to each of R/G/B (so use groups=3 with 3 input
    channels replicated, or apply per-channel and concat -- see SRMBranch)."""
    stacked = np.stack(_SRM_KERNELS, axis=0)[:, None, :, :]  # (3,1,5,5)
    return torch.from_numpy(stacked)


class SRMBranch(nn.Module):
    """Fixed SRM filters -> small trainable CNN -> pooled feature vector.
    Input: (B, 3, H, W) in [0,1]. Output: (B, feat_dim)."""

    def __init__(self, feat_dim: int = 128):
        super().__init__()
        kernels = srm_filter_bank()  # (3,1,5,5)
        # apply the same 3-filter bank to each of R,G,B independently -> 9 channels
        weight = kernels.repeat(3, 1, 1, 1)  # (9,1,5,5)
        self.register_buffer("srm_weight", weight)
        self.n_srm_channels = weight.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(self.n_srm_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        assert c == 3, "expected RGB input"
        # depthwise-ish: apply 3 SRM kernels to each channel separately
        residual = torch.cat([
            nn.functional.conv2d(x[:, i:i + 1], self.srm_weight[i * 3:(i + 1) * 3], padding=2)
            for i in range(3)
        ], dim=1)  # (B, 9, H, W)
        feat = self.cnn(residual).flatten(1)  # (B, 64)
        return self.proj(feat)  # (B, feat_dim)
