"""Lesion-level FFR model: straightened patch CNN + tabular MLP, two heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FFR_ISCHEMIA, FFR_RANGE


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
        nn.MaxPool3d(2),
    )


class FFRNet(nn.Module):
    def __init__(self, n_tabular: int, dropout: float = 0.3):
        super().__init__()
        self.cnn = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 64),
                                 nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.tab = nn.Sequential(nn.Linear(n_tabular, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, 64), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))
        self.ffr_head = nn.Linear(64, 1)
        self.ischemia_head = nn.Linear(64, 1)

    def forward(self, patch: torch.Tensor, tabular: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """patch (B, 1, D, H, W), tabular (B, F) -> (ffr in FFR_RANGE, logit of FFR <= 0.80)."""
        h = self.fuse(torch.cat([self.cnn(patch), self.tab(tabular)], dim=1))
        lo, hi = FFR_RANGE
        ffr = lo + (hi - lo) * torch.sigmoid(self.ffr_head(h)).squeeze(1)
        return ffr, self.ischemia_head(h).squeeze(1)


class FFRLoss(nn.Module):
    """Huber on FFR + BCE on FFR <= 0.80; lesions near the cut-off weigh more."""

    def __init__(self, gray_zone=(0.75, 0.85), gray_weight: float = 2.0, cls_weight: float = 0.5):
        super().__init__()
        self.gray_zone, self.gray_weight, self.cls_weight = gray_zone, gray_weight, cls_weight

    def forward(self, ffr_pred, logit, ffr_true):
        lo, hi = self.gray_zone
        w = torch.where((ffr_true >= lo) & (ffr_true <= hi),
                        torch.full_like(ffr_true, self.gray_weight), torch.ones_like(ffr_true))
        reg = (F.huber_loss(ffr_pred, ffr_true, delta=0.05, reduction="none") * w).mean()
        target = (ffr_true <= FFR_ISCHEMIA).float()
        cls = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * w).mean()
        return reg + self.cls_weight * cls
