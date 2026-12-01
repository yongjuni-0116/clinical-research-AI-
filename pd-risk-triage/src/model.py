"""Text + CBC + exit-site photo encoders, late fusion, ordinal (cumulative) head."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel

from .dataset import NUM_CBC_FEATURES
from .labels import NUM_LEVELS


class OrdinalHead(nn.Module):
    """CORAL-style head: one shared score, K-1 ordered thresholds.

    logits[:, k] is the logit of P(level > k), for k = 0..K-2.
    """

    def __init__(self, in_dim: int, num_levels: int = NUM_LEVELS):
        super().__init__()
        self.score = nn.Linear(in_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, num_levels - 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.score(h) + self.bias


class TriageModel(nn.Module):
    def __init__(self, text_model: str = "klue/roberta-base", dim: int = 256,
                 dropout: float = 0.2, pretrained_image: bool = True,
                 image_weights: str | None = None):
        """text_model: a hub name or a folder saved by src.pretrain_text.
        image_weights: a backbone saved by src.pretrain_image (overrides ImageNet weights)."""
        super().__init__()
        self.text = AutoModel.from_pretrained(text_model)
        self.text_proj = nn.Linear(self.text.config.hidden_size, dim)

        self.cbc = nn.Sequential(
            nn.Linear(NUM_CBC_FEATURES, 64), nn.ReLU(), nn.Linear(64, dim)
        )

        use_imagenet = pretrained_image and image_weights is None
        cnn = resnet18(weights=ResNet18_Weights.DEFAULT if use_imagenet else None)
        if image_weights:
            missing, _ = cnn.load_state_dict(torch.load(image_weights, map_location="cpu"), strict=False)
            assert set(missing) <= {"fc.weight", "fc.bias"}, f"backbone weights incomplete: {missing}"
        cnn.fc = nn.Identity()
        self.image = cnn
        self.image_proj = nn.Linear(512, dim)

        self.fusion = nn.Sequential(
            nn.Linear(3 * dim + 2, dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = OrdinalHead(dim)

    def forward(self, input_ids, attention_mask, cbc, image, masks) -> torch.Tensor:
        t = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        t = self.text_proj(t)
        c = self.cbc(cbc) * masks[:, :1]          # zeroed when CBC is missing
        i = self.image_proj(self.image(image)) * masks[:, 1:]  # zeroed when photo is missing
        h = self.fusion(torch.cat([t, c, i, masks], dim=-1))
        return self.head(h)


def levels_from_logits(logits: torch.Tensor, cutoffs: torch.Tensor | None = None,
                       temperature: float = 1.0) -> torch.Tensor:
    """Level = number of thresholds passed. cutoffs[k] is the probability needed to pass k."""
    probs = torch.sigmoid(logits / temperature)
    if cutoffs is None:
        cutoffs = torch.full((probs.shape[1],), 0.5, device=probs.device)
    passed = probs >= cutoffs
    # Keep the levels consistent: you cannot pass threshold k without passing k-1.
    return torch.cumprod(passed.int(), dim=1).sum(dim=1)
