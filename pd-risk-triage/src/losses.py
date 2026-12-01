"""Ordinal loss that penalises under-triage more than over-triage."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import NUM_LEVELS


def cumulative_targets(labels: torch.Tensor, num_levels: int = NUM_LEVELS) -> torch.Tensor:
    """label 3 -> [1, 1, 1, 0]: the true level is above thresholds 0, 1 and 2."""
    k = torch.arange(num_levels - 1, device=labels.device)
    return (labels.unsqueeze(1) > k).float()


class UndertriageWeightedOrdinalLoss(nn.Module):
    """Binary cross-entropy on each cumulative threshold.

    A positive target at threshold k means "the patient is above level k"; missing it
    is an under-triage, so positives get `under_weight[k]`. Higher thresholds (closer to
    HIGHEST) get larger weights. The default weights are a starting point for the
    clinical team to tune.
    """

    def __init__(self, under_weight=(1.0, 1.5, 2.5, 5.0)):
        super().__init__()
        self.register_buffer("under_weight", torch.tensor(under_weight, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        target = cumulative_targets(labels, logits.shape[1] + 1)
        weight = torch.where(target > 0, self.under_weight.expand_as(target),
                             torch.ones_like(target))
        return F.binary_cross_entropy_with_logits(logits, target, weight=weight)
