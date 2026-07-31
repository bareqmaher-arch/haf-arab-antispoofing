"""Utterance-level back-ends that map a fused frame sequence [B, T, D] -> embedding [B, E].

- ``GraphAttentionBackend`` : a compact AASIST-style graph-attention readout (temporal nodes attend
  to one another, then a learnable master node aggregates). Captures the core AASIST idea (graph
  attention + master-node readout) in a self-contained form. For final camera-ready numbers the
  official AASIST implementation can be vendored and dropped in behind the same interface.
- ``AttentiveStatsPooling`` : a strong, simple alternative (mean+std attentive pooling).

Both expose ``.out_dim``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """Self-attention over temporal nodes with a learned residual (one GAT-style layer)."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU())

    def forward(self, nodes: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(nodes)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        return nodes + self.proj(a)


class GraphAttentionBackend(nn.Module):
    """Stacked graph-attention layers + learnable master-node readout -> utterance embedding."""

    def __init__(self, dim: int, embedding_dim: int = 160, layers: int = 2,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([GraphAttentionLayer(dim, heads, dropout) for _ in range(layers)])
        self.master = nn.Parameter(torch.randn(1, 1, dim) * 0.02)   # master node query
        self.readout = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, embedding_dim), nn.GELU(), nn.LayerNorm(embedding_dim))
        self.out_dim = embedding_dim

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        B = x.size(0)
        q = self.master.expand(B, -1, -1)                 # [B,1,D]
        agg, _ = self.readout(q, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        return self.head(self.norm(agg.squeeze(1)))       # [B, embedding_dim]


class AttentiveStatsPooling(nn.Module):
    """Attentive mean+std pooling over frames -> embedding."""

    def __init__(self, dim: int, embedding_dim: int = 160, **_):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        self.head = nn.Sequential(nn.Linear(dim * 2, embedding_dim), nn.GELU(), nn.LayerNorm(embedding_dim))
        self.out_dim = embedding_dim

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        w = self.attn(x).squeeze(-1)                      # [B,T]
        if key_padding_mask is not None:
            w = w.masked_fill(key_padding_mask, float("-inf"))
        w = F.softmax(w, dim=1).unsqueeze(-1)             # [B,T,1]
        mean = (x * w).sum(1)
        std = torch.sqrt(((x ** 2) * w).sum(1) - mean ** 2 + 1e-6)
        return self.head(torch.cat([mean, std], dim=-1))


def build_backend(name: str, dim: int, embedding_dim: int, **kw) -> nn.Module:
    name = (name or "aasist").lower()
    if name in ("aasist", "graph", "gat"):
        return GraphAttentionBackend(dim, embedding_dim, **kw)
    if name in ("mean_pool", "asp", "attentive"):
        return AttentiveStatsPooling(dim, embedding_dim)
    raise ValueError(f"unknown backend: {name}")
