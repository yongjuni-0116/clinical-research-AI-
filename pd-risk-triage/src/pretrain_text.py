"""Stage 1a: pretrain the text encoder on a public message-urgency dataset.

Built for PMR-Bench style data (patient messages with an ordinal urgency level),
but works with any JSON-lines / CSV file that has a text column and an integer
urgency column. The saved encoder is then used as --text-model in src.train.

PMR-Bench is English. Either translate it to Korean first, or pretrain and
fine-tune with a multilingual encoder (e.g. xlm-roberta-base) so both stages
share one tokenizer.

Usage:
    python -m src.pretrain_text --data data/pmr_reddit.jsonl --text-col message \
        --label-col urgency --num-levels 6 --most-urgent-is-low \
        --text-model xlm-roberta-base --out pretrained/text_encoder
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .losses import UndertriageWeightedOrdinalLoss
from .model import OrdinalHead, levels_from_logits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help=".jsonl or .csv")
    p.add_argument("--text-col", default="message")
    p.add_argument("--label-col", default="urgency")
    p.add_argument("--num-levels", type=int, default=6)
    p.add_argument("--most-urgent-is-low", action="store_true",
                   help="set when level 1 = most urgent (PMR-Bench); labels are flipped so higher = more urgent")
    p.add_argument("--text-model", default="klue/roberta-base")
    p.add_argument("--out", default="pretrained/text_encoder")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_table(path: str, text_col: str, label_col: str, num_levels: int, flip: bool):
    df = pd.read_json(path, lines=True) if path.endswith(".jsonl") else pd.read_csv(path)
    df = df[[text_col, label_col]].dropna()
    y = df[label_col].astype(int).to_numpy()
    y = y - y.min()  # 0-based
    if flip:
        y = (num_levels - 1) - y  # higher = more urgent, as in RiskLevel
    return df[text_col].astype(str).tolist(), y


class TextUrgency(Dataset):
    def __init__(self, texts, labels, tok, max_len=128):
        self.texts, self.labels, self.tok, self.max_len = texts, labels, tok, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "label": torch.tensor(int(self.labels[i]))}


class TextOrdinal(nn.Module):
    def __init__(self, text_model: str, num_levels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(text_model)
        self.head = OrdinalHead(self.encoder.config.hidden_size, num_levels)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(h)


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    texts, y = load_table(args.data, args.text_col, args.label_col, args.num_levels,
                          args.most_urgent_is_low)
    tr_x, va_x, tr_y, va_y = train_test_split(texts, y, test_size=0.15, random_state=args.seed,
                                              stratify=y if np.bincount(y).min() >= 2 else None)
    tok = AutoTokenizer.from_pretrained(args.text_model)
    train_dl = DataLoader(TextUrgency(tr_x, tr_y, tok), batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(TextUrgency(va_x, va_y, tok), batch_size=args.batch_size)

    model = TextOrdinal(args.text_model, args.num_levels).to(device)
    weights = tuple(np.linspace(1.0, 4.0, args.num_levels - 1))  # heavier near the urgent end
    loss_fn = UndertriageWeightedOrdinalLoss(weights).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b in train_dl:
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = loss_fn(logits, b["label"].to(device))
            optim.zero_grad(); loss.backward(); optim.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for b in val_dl:
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device)).cpu()
                preds.append(levels_from_logits(logits).numpy()); labels.append(b["label"].numpy())
        p, t = np.concatenate(preds), np.concatenate(labels)
        kappa = cohen_kappa_score(t, p, weights="linear")
        print(f"epoch {epoch}  val weighted kappa {kappa:.3f}  undertriage {(p < t).mean():.3f}")
        if kappa > best:
            best = kappa
            os.makedirs(args.out, exist_ok=True)
            model.encoder.save_pretrained(args.out)  # only the encoder is transferred
            tok.save_pretrained(args.out)

    with open(os.path.join(args.out, "pretrain_info.json"), "w", encoding="utf-8") as f:
        json.dump({"source": args.data, "base_model": args.text_model,
                   "num_levels": args.num_levels, "best_val_weighted_kappa": best}, f, indent=2)
    print(f"saved encoder to {args.out} (use it as --text-model in src.train)")


if __name__ == "__main__":
    main()
