"""Lesion-level FFR evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import FFR_ISCHEMIA, GRAY_ZONE


def ffr_metrics(ffr_true: np.ndarray, ffr_pred: np.ndarray, prob_ischemia: np.ndarray | None = None) -> dict:
    y = ffr_true <= FFR_ISCHEMIA
    yhat = ffr_pred <= FFR_ISCHEMIA
    tp, tn = int((y & yhat).sum()), int((~y & ~yhat).sum())
    fp, fn = int((~y & yhat).sum()), int((y & ~yhat).sum())
    score = prob_ischemia if prob_ischemia is not None else -ffr_pred
    in_gray = (ffr_pred >= GRAY_ZONE[0]) & (ffr_pred <= GRAY_ZONE[1])
    out_gray = ~in_gray
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(ffr_pred - ffr_true))),
        "pearson_r": float(np.corrcoef(ffr_true, ffr_pred)[0, 1]) if len(y) > 2 else float("nan"),
        "bland_altman_bias": float(np.mean(ffr_pred - ffr_true)),
        "bland_altman_loa": float(1.96 * np.std(ffr_pred - ffr_true)),
        "auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan"),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
        "false_negatives": fn,  # significant lesions called "fine": the costly error
        "gray_zone_fraction": float(in_gray.mean()),
        # Accuracy on lesions the model would decide without referring to invasive FFR.
        "accuracy_outside_gray_zone": float((y[out_gray] == yhat[out_gray]).mean()) if out_gray.any() else float("nan"),
    }
