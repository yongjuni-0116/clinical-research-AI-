"""Final triage for one message: max(rule level, model level), with escalation when unsure.

Usage:
    python -m src.predict --results results/ --message "투석액이 뿌옇게 나와요"
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoTokenizer

from . import red_flags
from .dataset import CBCNormalizer, TriageDataset
from .labels import ACTIONS, NUM_LEVELS, RiskLevel
from .model import TriageModel, levels_from_logits

UNCERTAINTY_MARGIN = 0.1  # within this of the next cutoff -> escalate one level
MIN_MESSAGE_CHARS = 4     # too short to judge -> escalate one level


class Triage:
    def __init__(self, results_dir: str, image_root: str = ".", device: str | None = None):
        with open(os.path.join(results_dir, "inference_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature, self.cutoffs = cfg["temperature"], torch.tensor(cfg["cutoffs"])
        self.tok = AutoTokenizer.from_pretrained(cfg["text_model"])
        self.cbc_norm = CBCNormalizer(cfg["cbc_mean"], cfg["cbc_std"])
        self.image_root = image_root
        self.model = TriageModel(cfg["text_model"], pretrained_image=False)
        self.model.load_state_dict(torch.load(os.path.join(results_dir, "model.pt"),
                                              map_location=self.device))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, message: str, cbc: dict | None = None,
                 cbc_days_ago: int | None = None, image_path: str | None = None) -> dict:
        record = {"message": message, "label": 0, "cbc": cbc,
                  "cbc_days_ago": cbc_days_ago, "image_path": image_path}
        b = TriageDataset([record], self.tok, self.cbc_norm, self.image_root, train=False)[0]
        logits = self.model(*(b[k].unsqueeze(0).to(self.device) for k in
                              ("input_ids", "attention_mask", "cbc", "image", "masks"))).cpu()
        probs = torch.sigmoid(logits / self.temperature)[0]
        model_level = int(levels_from_logits(logits, self.cutoffs, self.temperature)[0])

        level, reasons = model_level, []
        if model_level < NUM_LEVELS - 1:
            gap = float(self.cutoffs[model_level] - probs[model_level])
            if gap < UNCERTAINTY_MARGIN:
                level, reasons = level + 1, reasons + ["경계 확률 상향"]
        if len(message.strip()) < MIN_MESSAGE_CHARS and level < NUM_LEVELS - 1:
            level, reasons = level + 1, reasons + ["짧은 메시지 상향"]

        rules = red_flags.check(message)
        final = RiskLevel(max(level, int(rules.min_level)))
        return {
            "level": final.name,
            "action": ACTIONS[final],
            "model_level": RiskLevel(model_level).name,
            "rule_level": rules.min_level.name,
            "rules_triggered": rules.triggered,
            "escalations": reasons,
            "p_above_level": [round(float(p), 3) for p in probs],
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--message", required=True)
    p.add_argument("--image", default=None)
    args = p.parse_args()
    print(json.dumps(Triage(args.results)(args.message, image_path=args.image),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
