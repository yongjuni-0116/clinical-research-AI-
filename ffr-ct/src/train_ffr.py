"""Train and evaluate the lesion-level FFR model on records from src.extract.

Usage:
    python -m src.train_ffr --records data/records/records.jsonl --out results/

With CFD labels: pretrain on CFD records, then fine-tune and report on invasive records.
    python -m src.train_ffr --records data/records_cfd/records.jsonl --out results_cfd/
    python -m src.train_ffr --records data/records/records.jsonl --out results/ \
        --init results_cfd/ffr_model.pt
Metrics computed on CFD labels measure agreement with the simulation, not clinical accuracy.
When --init is given, the feature scaler saved next to that checkpoint is reused.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from .config import CLINICAL_FIELDS
from .features import TABULAR_FIELDS
from .ffr_model import FFRLoss, FFRNet
from .metrics import ffr_metrics

FIELDS = list(TABULAR_FIELDS) + list(CLINICAL_FIELDS)


def load_records(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def raw_tabular(r: dict) -> list[float]:
    merged = {**r["tabular"], **r["clinical"]}
    return [float(merged.get(k, np.nan)) for k in FIELDS]


class Scaler:
    """Mean imputation + z-score, fitted on training lesions only."""

    def fit(self, rows: np.ndarray) -> "Scaler":
        self.mean = np.nan_to_num(np.nanmean(rows, axis=0))
        std = np.nanstd(rows, axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, rows: np.ndarray) -> np.ndarray:
        rows = np.where(np.isnan(rows), self.mean, rows)
        return ((rows - self.mean) / self.std).astype(np.float32)


class LesionDataset(Dataset):
    def __init__(self, records, scaler: Scaler, augment: bool):
        self.records, self.augment = records, augment
        self.tab = scaler.transform(np.array([raw_tabular(r) for r in records], dtype=float))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        patch = np.load(self.records[i]["patch"])
        if self.augment:  # cross-section orientation is arbitrary: rotate / flip it
            patch = np.rot90(patch, k=np.random.randint(4), axes=(1, 2))
            if np.random.rand() < 0.5:
                patch = patch[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(patch))[None],
                torch.from_numpy(self.tab[i]),
                torch.tensor(self.records[i]["ffr"], dtype=torch.float32))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ffr, prob, true = [], [], []
    for patch, tab, y in loader:
        f, logit = model(patch.to(device), tab.to(device))
        ffr.append(f.cpu().numpy()); prob.append(torch.sigmoid(logit).cpu().numpy()); true.append(y.numpy())
    return np.concatenate(true), np.concatenate(ffr), np.concatenate(prob)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--records", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init", default=None,
                   help="checkpoint to start from, e.g. a model pretrained on CFD labels")
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_records(args.records)
    groups = [r["case_id"] for r in records]  # one patient's lesions stay in one split
    idx = np.arange(len(records))
    tr_val, test = next(GroupShuffleSplit(1, test_size=0.15, random_state=args.seed).split(idx, groups=groups))
    sub_groups = [groups[i] for i in tr_val]
    tr, val = next(GroupShuffleSplit(1, test_size=0.15 / 0.85, random_state=args.seed).split(tr_val, groups=sub_groups))
    train_r = [records[tr_val[i]] for i in tr]
    val_r = [records[tr_val[i]] for i in val]
    test_r = [records[i] for i in test]
    print(f"lesions: train {len(train_r)}, val {len(val_r)}, test {len(test_r)}")

    init_scaler = os.path.join(os.path.dirname(args.init), "scaler.json") if args.init else None
    if init_scaler and os.path.exists(init_scaler):
        # Keep the pretrained model's feature scaling so its weights still apply.
        with open(init_scaler) as f:
            sc = json.load(f)
        scaler = Scaler(); scaler.mean, scaler.std = np.array(sc["mean"]), np.array(sc["std"])
    else:
        scaler = Scaler().fit(np.array([raw_tabular(r) for r in train_r], dtype=float))
    loaders = {
        "train": DataLoader(LesionDataset(train_r, scaler, True), batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(LesionDataset(val_r, scaler, False), batch_size=args.batch_size),
        "test": DataLoader(LesionDataset(test_r, scaler, False), batch_size=args.batch_size),
    }
    model = FFRNet(len(FIELDS)).to(device)
    if args.init:  # CFD-pretrained -> fine-tune on invasive FFR
        model.load_state_dict(torch.load(args.init, map_location=device))
    loss_fn = FFRLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best, bad, ckpt = None, 0, os.path.join(args.out, "ffr_model.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for patch, tab, y in loaders["train"]:
            f, logit = model(patch.to(device), tab.to(device))
            loss = loss_fn(f, logit, y.to(device))
            optim.zero_grad(); loss.backward(); optim.step()
        m = ffr_metrics(*predict(model, loaders["val"], device))
        # Select on missed significant lesions first, then on error.
        key = (-m["false_negatives"], -m["mae"])
        print(f"epoch {epoch:02d}  val MAE {m['mae']:.3f}  AUC {m['auc']:.3f}  FN {m['false_negatives']}")
        if best is None or key > best:
            best, bad = key, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    results = {"test": ffr_metrics(*predict(model, loaders["test"], device)),
               "val": ffr_metrics(*predict(model, loaders["val"], device)), "config": vars(args)}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "scaler.json"), "w") as f:
        json.dump({"fields": FIELDS, "mean": scaler.mean.tolist(), "std": scaler.std.tolist()}, f)
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
