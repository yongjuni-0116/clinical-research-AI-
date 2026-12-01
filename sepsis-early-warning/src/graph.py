"""Variable graph: each of the 40 clinical variables is a node.

Edges connect variables that are strongly correlated in the training data,
so the GCN can pass information between related measurements
(e.g. SBP-MAP-DBP, Hct-Hgb, BUN-Creatinine).
"""
from __future__ import annotations

import numpy as np


def correlation_adjacency(train_values: list[np.ndarray], top_k: int = 5) -> np.ndarray:
    """Build a symmetric-normalised adjacency  D^-1/2 (A + I) D^-1/2.

    A keeps, for every node, its top_k strongest absolute Pearson correlations
    computed on the (imputed, normalised) training rows only.
    """
    stacked = np.concatenate(train_values, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns -> NaN -> 0
        corr = np.corrcoef(stacked, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0)
    np.fill_diagonal(corr, 0.0)

    n = corr.shape[0]
    adj = np.zeros_like(corr)
    for i in range(n):
        neighbours = np.argsort(corr[i])[::-1][:top_k]
        adj[i, neighbours] = corr[i, neighbours]
    adj = np.maximum(adj, adj.T)  # make it undirected
    adj += np.eye(n)  # self loops

    deg = adj.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    return (d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]).astype(np.float32)
