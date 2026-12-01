"""Train and evaluate the GCN sepsis early-warning model.

Usage:
    python -m src.train --data-dir data/physionet2019 --out results/
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from .data import Imputer, Normalizer, build_sequences, load_patients, split_patients
from .graph import correlation_adjacency
from .model import SepsisGCN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--knn", type=int, default=10)
    p.add_argument("--top-k-edges", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=5)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collate(batch: list[dict]) -> dict:
    lengths = torch.tensor([len(s["y"]) for s in batch])
    t_max = int(lengths.max())
    n, f = batch[0]["x"].shape[1:]
    x = torch.zeros(len(batch), t_max, n, f)
    y = torch.zeros(len(batch), t_max)
    valid = torch.zeros(len(batch), t_max, dtype=torch.bool)
    for i, s in enumerate(batch):
        t = len(s["y"])
        x[i, :t] = torch.from_numpy(s["x"])
        y[i, :t] = torch.from_numpy(s["y"])
        valid[i, :t] = True
    return {"x": x, "y": y, "valid": valid, "lengths": lengths}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Hour-level probabilities and labels for every real (non-padded) hour."""
    model.eval()
    probs, labels = [], []
    for b in loader:
        logits = model(b["x"].to(device), b["lengths"])
        p = torch.sigmoid(logits).cpu()
        probs.append(p[b["valid"]].numpy())
        labels.append(b["y"][b["valid"]].numpy())
    return np.concatenate(probs), np.concatenate(labels)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "threshold": threshold,
        "positive_rate": float(y.mean()),
        "n_hours": int(len(y)),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Data, split by patient so no patient appears in two splits.
    patients = load_patients(args.data_dir)
    train_ids, val_ids, test_ids = split_patients(
        patients, args.val_size, args.test_size, args.seed
    )
    print(f"patients: train {len(train_ids)}, val {len(val_ids)}, test {len(test_ids)}")

    # 2. Imputation and normalisation are fitted on training patients only.
    imputer = Imputer(k=args.knn, seed=args.seed).fit({i: patients[i] for i in train_ids})
    train = build_sequences(patients, train_ids, imputer)
    normalizer = Normalizer().fit([s["x"][..., 0] for s in train])
    val = build_sequences(patients, val_ids, imputer)
    test = build_sequences(patients, test_ids, imputer)
    for split in (train, val, test):
        for s in split:
            s["x"][..., 0] = normalizer.transform(s["x"][..., 0])

    # 3. Variable graph from training correlations.
    adj = correlation_adjacency([s["x"][..., 0] for s in train], top_k=args.top_k_edges)
    np.save(os.path.join(args.out, "adjacency.npy"), adj)

    loaders = {
        name: DataLoader(data, batch_size=args.batch_size, shuffle=(name == "train"),
                         collate_fn=collate)
        for name, data in (("train", train), ("val", val), ("test", test))
    }

    # 4. Model and class-imbalance-aware loss.
    model = SepsisGCN(torch.from_numpy(adj)).to(device)
    train_labels = np.concatenate([s["y"] for s in train])
    pos_weight = torch.tensor((1 - train_labels.mean()) / train_labels.mean(), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_auprc, bad_epochs = -1.0, 0
    ckpt = os.path.join(args.out, "model.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for b in loaders["train"]:
            logits = model(b["x"].to(device), b["lengths"])
            valid = b["valid"].to(device)
            loss = loss_fn(logits, b["y"].to(device))[valid].mean()
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item() * int(valid.sum())
            count += int(valid.sum())

        p_val, y_val = predict(model, loaders["val"], device)
        auprc = average_precision_score(y_val, p_val)
        print(f"epoch {epoch:02d}  train loss {total / count:.4f}  "
              f"val AUROC {roc_auc_score(y_val, p_val):.4f}  val AUPRC {auprc:.4f}")

        if auprc > best_auprc:  # AUPRC is the more informative metric at ~2% prevalence
            best_auprc, bad_epochs = auprc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    # 5. Threshold chosen on validation, metrics reported once on test.
    model.load_state_dict(torch.load(ckpt, map_location=device))
    p_val, y_val = predict(model, loaders["val"], device)
    threshold = youden_threshold(y_val, p_val)
    p_test, y_test = predict(model, loaders["test"], device)
    results = {
        "val": metrics_at(y_val, p_val, threshold),
        "test": metrics_at(y_test, p_test, threshold),
        "config": vars(args),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
