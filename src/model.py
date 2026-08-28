"""
The fusion model. Two feature branches (frozen CLIP embedding + trainable SRM
CNN) feed a fusion layer that produces:
  1. real/AIGC logit
  2. an auxiliary prediction of which transform (if any) was applied and how
     severe it was -- trained with free labels, since we control the
     augmentation during training. This is the signal calibrate.py uses to
     set severity-aware decision thresholds.

Both heads share the fused representation, so the distortion head costs
almost nothing extra to train.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from srm import SRMBranch
from augment import TRANSFORM_GRID

TRANSFORM_NAMES = ["clean"] + list(TRANSFORM_GRID.keys())  # classification target for aux head


@dataclass
class PersistOutput:
    logit: torch.Tensor            # (B,) real=0 / aigc=1 logit
    transform_logits: torch.Tensor  # (B, len(TRANSFORM_NAMES)) which-transform prediction
    severity: torch.Tensor         # (B,) predicted severity in [0,1]
    fused_feat: torch.Tensor       # (B, fusion_dim) for debugging / consistency check


class PersistModel(nn.Module):
    def __init__(self, clip_dim: int = 1024, srm_feat_dim: int = 128, fusion_dim: int = 256):
        super().__init__()
        self.srm = SRMBranch(feat_dim=srm_feat_dim)

        self.clip_proj = nn.Sequential(
            nn.Linear(clip_dim, fusion_dim), nn.ReLU(inplace=True), nn.Dropout(0.2)
        )
        self.srm_proj = nn.Sequential(
            nn.Linear(srm_feat_dim, fusion_dim), nn.ReLU(inplace=True), nn.Dropout(0.2)
        )

        fused_dim = fusion_dim * 2
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, fusion_dim), nn.ReLU(inplace=True), nn.Dropout(0.2)
        )
        self.cls_head = nn.Linear(fusion_dim, 1)
        self.transform_head = nn.Linear(fusion_dim, len(TRANSFORM_NAMES))
        self.severity_head = nn.Sequential(nn.Linear(fusion_dim, 1), nn.Sigmoid())

    def forward(self, clip_embedding: torch.Tensor, raw_image: torch.Tensor) -> PersistOutput:
        """clip_embedding: (B, clip_dim) precomputed frozen CLIP features.
        raw_image: (B, 3, H, W) in [0,1], for the SRM branch."""
        clip_feat = self.clip_proj(clip_embedding)
        srm_feat = self.srm_proj(self.srm(raw_image))
        fused = self.fusion(torch.cat([clip_feat, srm_feat], dim=1))

        return PersistOutput(
            logit=self.cls_head(fused).squeeze(-1),
            transform_logits=self.transform_head(fused),
            severity=self.severity_head(fused).squeeze(-1),
            fused_feat=fused,
        )
