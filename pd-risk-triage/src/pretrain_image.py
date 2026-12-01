"""Stage 1b: pretrain the image encoder on a public skin-infection dataset.

Built for DFUC2021 (diabetic foot ulcers labelled control / infection /
ischaemia / both), arranged as one folder per class:

    data/dfuc2021/train/control/*.jpg
    data/dfuc2021/train/infection/*.jpg
    ...

Foot ulcers look different from a PD catheter exit site, so this only teaches
the CNN general signs of infection (redness, discharge). The saved backbone is
loaded with --image-weights in src.train and then fine-tuned on exit-site photos.

Usage:
    python -m src.pretrain_image --data data/dfuc2021/train --out pretrained/image_backbone.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.models import ResNet18_Weights, resnet18

from .dataset import image_transform


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="folder with one sub-folder per class")
    p.add_argument("--out", default="pretrained/image_backbone.pt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_full = datasets.ImageFolder(args.data, transform=image_transform(train=True))
    val_full = datasets.ImageFolder(args.data, transform=image_transform(train=False))
    idx = np.random.permutation(len(train_full))
    cut = int(0.85 * len(idx))
    train_dl = DataLoader(Subset(train_full, idx[:cut]), batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(Subset(val_full, idx[cut:]), batch_size=args.batch_size)

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(512, len(train_full.classes))
    model.to(device)
    counts = np.bincount([train_full.targets[i] for i in idx[:cut]], minlength=len(train_full.classes))
    class_w = torch.tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_w / class_w.mean())  # classes are imbalanced
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best = -1.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            loss = loss_fn(model(x.to(device)), y.to(device))
            optim.zero_grad(); loss.backward(); optim.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for x, y in val_dl:
                preds.append(model(x.to(device)).argmax(1).cpu().numpy()); labels.append(y.numpy())
        f1 = f1_score(np.concatenate(labels), np.concatenate(preds), average="macro")
        print(f"epoch {epoch:02d}  val macro-F1 {f1:.3f}")
        if f1 > best:
            best = f1
            backbone = {k: v for k, v in model.state_dict().items() if not k.startswith("fc.")}
            torch.save(backbone, args.out)  # the classifier head is dropped

    with open(os.path.splitext(args.out)[0] + "_info.json", "w", encoding="utf-8") as f:
        json.dump({"source": args.data, "classes": train_full.classes,
                   "best_val_macro_f1": best}, f, indent=2)
    print(f"saved backbone to {args.out} (use it as --image-weights in src.train)")


if __name__ == "__main__":
    main()
