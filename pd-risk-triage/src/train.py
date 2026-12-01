"""Train, calibrate and evaluate the PD triage model.

Usage:
    python -m src.train --data data/messages.jsonl --image-root data/ --out results/
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from . import red_flags
from .dataset import CBCNormalizer, TriageDataset, load_records, split_by_patient
from .labels import NUM_LEVELS, RiskLevel
from .losses import UndertriageWeightedOrdinalLoss, cumulative_targets
from .model import TriageModel, levels_from_logits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="JSON lines, one record per message")
    p.add_argument("--image-root", default=".")
    p.add_argument("--out", default="results")
    p.add_argument("--text-model", default="klue/roberta-base",
                   help="hub name, or the folder written by src.pretrain_text")
    p.add_argument("--image-weights", default=None,
                   help="backbone written by src.pretrain_image (default: ImageNet weights)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--modality-dropout", type=float, default=0.3)
    p.add_argument("--highest-sensitivity", type=float, default=0.98,
                   help="target recall for HIGHEST on validation (to be set by the clinical team)")
    p.add_argument("--no-pretrained-image", action="store_true")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[torch.Tensor, np.ndarray]:
    model.eval()
    out, labels = [], []
    for b in loader:
        out.append(model(b["input_ids"].to(device), b["attention_mask"].to(device),
                         b["cbc"].to(device), b["image"].to(device), b["masks"].to(device)).cpu())
        labels.append(b["label"].numpy())
    return torch.cat(out), np.concatenate(labels)


def fit_temperature(logits: torch.Tensor, labels: np.ndarray) -> float:
    target = cumulative_targets(torch.from_numpy(labels))
    grid = np.linspace(0.5, 3.0, 26)
    losses = [F.binary_cross_entropy_with_logits(logits / t, target).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


def rule_levels(records: list[dict]) -> np.ndarray:
    return np.array([int(red_flags.check(r["message"]).min_level) for r in records])


def tune_highest_cutoff(logits, labels, rules, temperature, target) -> list[float]:
    """Lower the HIGHEST cutoff until the final (rules + model) recall for HIGHEST meets target."""
    cutoffs = [0.5] * (NUM_LEVELS - 1)
    if not (labels == RiskLevel.HIGHEST).any():
        return cutoffs
    for c in np.linspace(0.5, 0.05, 46):
        cutoffs[-1] = float(c)
        pred = np.maximum(levels_from_logits(logits, torch.tensor(cutoffs), temperature).numpy(), rules)
        if (pred[labels == RiskLevel.HIGHEST] == RiskLevel.HIGHEST).mean() >= target:
            break
    return cutoffs


def triage_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    highest = y == RiskLevel.HIGHEST
    return {
        "n": int(len(y)),
        "highest_sensitivity": float((pred[highest] == RiskLevel.HIGHEST).mean()) if highest.any() else None,
        "undertriage_rate": float((pred < y).mean()),
        "undertriage_rate_by_level": {
            RiskLevel(k).name: float((pred[y == k] < k).mean()) for k in range(NUM_LEVELS) if (y == k).any()
        },
        "severe_undertriage_count": int(((y - pred) >= 2).sum()),  # target: 0
        "overtriage_rate": float((pred > y).mean()),
        "weighted_kappa": float(cohen_kappa_score(y, pred, weights="linear")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_records(args.data)
    train_r, val_r, test_r = split_by_patient(records, 0.15, 0.15, args.seed)
    print(f"messages: train {len(train_r)}, val {len(val_r)}, test {len(test_r)}")

    tok = AutoTokenizer.from_pretrained(args.text_model)
    cbc_norm = CBCNormalizer().fit(train_r)
    make = lambda rs, train: TriageDataset(rs, tok, cbc_norm, args.image_root, train,
                                           modality_dropout=args.modality_dropout)
    loaders = {
        "train": DataLoader(make(train_r, True), batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(make(val_r, False), batch_size=args.batch_size),
        "test": DataLoader(make(test_r, False), batch_size=args.batch_size),
    }

    model = TriageModel(args.text_model, pretrained_image=not args.no_pretrained_image,
                        image_weights=args.image_weights).to(device)
    loss_fn = UndertriageWeightedOrdinalLoss().to(device)
    encoder_params = list(model.text.parameters()) + list(model.image.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    optim = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.lr_encoder},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=0.01)

    val_rules = rule_levels(val_r)
    best, ckpt = None, os.path.join(args.out, "model.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for b in loaders["train"]:
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                           b["cbc"].to(device), b["image"].to(device), b["masks"].to(device))
            loss = loss_fn(logits, b["label"].to(device))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item() * len(b["label"])

        logits, y = collect_logits(model, loaders["val"], device)
        pred = np.maximum(levels_from_logits(logits).numpy(), val_rules)
        m = triage_metrics(y, pred)
        # Model selection on the safety metric first, agreement second.
        key = (-m["severe_undertriage_count"], -m["undertriage_rate"], m["weighted_kappa"])
        print(f"epoch {epoch:02d}  loss {total / len(train_r):.4f}  "
              f"val under {m['undertriage_rate']:.3f}  severe {m['severe_undertriage_count']}  "
              f"kappa {m['weighted_kappa']:.3f}")
        if best is None or key > best:
            best = key
            torch.save(model.state_dict(), ckpt)

    # Calibrate and set cutoffs on validation, then report once on test.
    model.load_state_dict(torch.load(ckpt, map_location=device))
    val_logits, y_val = collect_logits(model, loaders["val"], device)
    temperature = fit_temperature(val_logits, y_val)
    cutoffs = tune_highest_cutoff(val_logits, y_val, val_rules, temperature, args.highest_sensitivity)

    test_logits, y_test = collect_logits(model, loaders["test"], device)
    model_only = levels_from_logits(test_logits, torch.tensor(cutoffs), temperature).numpy()
    final = np.maximum(model_only, rule_levels(test_r))
    results = {
        "test_final_rules_plus_model": triage_metrics(y_test, final),
        "test_model_only": triage_metrics(y_test, model_only),
        "temperature": temperature,
        "cutoffs": cutoffs,
        "config": vars(args),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "inference_config.json"), "w", encoding="utf-8") as f:
        json.dump({"text_model": args.text_model, "temperature": temperature, "cutoffs": cutoffs,
                   "cbc_mean": cbc_norm.mean, "cbc_std": cbc_norm.std}, f, indent=2)
    print(json.dumps(results["test_final_rules_plus_model"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
