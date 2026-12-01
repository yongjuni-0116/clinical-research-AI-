"""Records, patient-level split and the multimodal torch Dataset.

One record per patient message, stored as JSON lines:
{
  "patient_id": "P0001",
  "message": "출구부가 빨갛고 진물이 나요",
  "label": 3,                                  # RiskLevel, 0-4
  "cbc": {"WBC": 9.8, "NEUT_PCT": 78, ...},    # latest outpatient CBC, or null
  "cbc_days_ago": 21,                          # days between that CBC and the message, or null
  "image_path": "images/P0001_20261201.jpg"    # exit-site photo, or null
}
CBC and photo may be missing; the model gets a mask for each.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

CBC_FIELDS = ["WBC", "NEUT_PCT", "LYMPH_PCT", "HB", "HCT", "PLT"]
NUM_CBC_FEATURES = len(CBC_FIELDS) + 1  # + log(days since the CBC)
IMAGE_SIZE = 224


def load_records(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_by_patient(
    records: list[dict], val_size: float, test_size: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """No patient appears in two splits. Stratified by each patient's highest level."""
    worst: dict[str, int] = {}
    for r in records:
        worst[r["patient_id"]] = max(worst.get(r["patient_id"], 0), int(r["label"]))
    ids = np.array(sorted(worst))
    strata = np.array([worst[i] for i in ids])
    strat = strata if np.bincount(strata).min() >= 3 else None  # too few to stratify
    train_ids, rest_ids, _, rest_s = train_test_split(
        ids, strata, test_size=val_size + test_size, stratify=strat, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        rest_ids, test_size=test_size / (val_size + test_size),
        stratify=rest_s if strat is not None else None, random_state=seed,
    )
    def pick(keep) -> list[dict]:
        keep = set(keep)
        return [r for r in records if r["patient_id"] in keep]

    return pick(train_ids), pick(val_ids), pick(test_ids)


@dataclass
class CBCNormalizer:
    """z-score per CBC field, fitted on training records only."""

    mean: list[float] | None = None
    std: list[float] | None = None

    def fit(self, records: list[dict]) -> "CBCNormalizer":
        rows = [self._raw(r) for r in records if r.get("cbc")]
        arr = np.array(rows, dtype=np.float32) if rows else np.zeros((1, NUM_CBC_FEATURES))
        mean, std = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
        std[~(std > 0)] = 1.0
        self.mean, self.std = np.nan_to_num(mean).tolist(), std.tolist()
        return self

    def transform(self, record: dict) -> tuple[np.ndarray, float]:
        if not record.get("cbc"):
            return np.zeros(NUM_CBC_FEATURES, dtype=np.float32), 0.0
        x = (np.array(self._raw(record), dtype=np.float32) - self.mean) / self.std
        return np.nan_to_num(x).astype(np.float32), 1.0  # a missing field -> training mean

    @staticmethod
    def _raw(record: dict) -> list[float]:
        cbc = record["cbc"]
        days = record.get("cbc_days_ago")
        vals = [float(cbc[k]) if cbc.get(k) is not None else np.nan for k in CBC_FIELDS]
        return vals + [np.log1p(days) if days is not None else np.nan]


def image_transform(train: bool) -> transforms.Compose:
    aug = [transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
           transforms.ColorJitter(0.2, 0.2, 0.1)] if train else \
          [transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE)]
    return transforms.Compose(aug + [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class TriageDataset(Dataset):
    def __init__(self, records, tokenizer, cbc_norm: CBCNormalizer, image_root: str,
                 train: bool, max_len: int = 128, modality_dropout: float = 0.0):
        self.records, self.tok, self.cbc_norm = records, tokenizer, cbc_norm
        self.image_root, self.max_len = image_root, max_len
        self.tf = image_transform(train)
        # Randomly hide CBC/photo during training so the model copes when they are missing.
        self.modality_dropout = modality_dropout if train else 0.0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        enc = self.tok(r["message"], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        cbc, cbc_mask = self.cbc_norm.transform(r)
        image, image_mask = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE), 0.0
        if r.get("image_path"):
            path = os.path.join(self.image_root, r["image_path"])
            if os.path.exists(path):
                image, image_mask = self.tf(Image.open(path).convert("RGB")), 1.0
        if self.modality_dropout:
            if np.random.rand() < self.modality_dropout:
                cbc, cbc_mask = np.zeros_like(cbc), 0.0
            if np.random.rand() < self.modality_dropout:
                image, image_mask = torch.zeros_like(image), 0.0
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "cbc": torch.from_numpy(cbc),
            "image": image,
            "masks": torch.tensor([cbc_mask, image_mask], dtype=torch.float32),
            "label": torch.tensor(int(r["label"])),
        }
