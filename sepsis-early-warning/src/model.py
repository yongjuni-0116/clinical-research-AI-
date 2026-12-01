"""GCN over clinical variables at each hour, followed by a causal GRU over time."""
from __future__ import annotations

import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """Kipf & Welling GCN layer: H' = A_hat · H · W."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (..., N, in_dim), adj: (N, N)
        return torch.matmul(adj, self.linear(h))


class SepsisGCN(nn.Module):
    def __init__(
        self,
        adj: torch.Tensor,
        node_in: int = 2,
        node_hidden: int = 16,
        node_out: int = 8,
        rnn_hidden: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.register_buffer("adj", adj)
        n_nodes = adj.shape[0]
        self.gcn1 = GraphConv(node_in, node_hidden)
        self.gcn2 = GraphConv(node_hidden, node_out)
        self.dropout = nn.Dropout(dropout)
        # Flatten keeps each variable's identity instead of pooling it away.
        self.gru = nn.GRU(n_nodes * node_out, rnn_hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(rnn_hidden, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (B, T, N, F) padded node features. Returns logits (B, T)."""
        b, t, n, _ = x.shape
        h = torch.relu(self.gcn1(x, self.adj))
        h = self.dropout(h)
        h = torch.relu(self.gcn2(h, self.adj))
        h = h.reshape(b, t, -1)

        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)  # unidirectional: hour t only sees hours <= t
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=t)
        return self.head(out).squeeze(-1)
