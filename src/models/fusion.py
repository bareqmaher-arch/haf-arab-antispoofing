"""Cross-attention fusion of two complementary front-end feature streams.

Whisper (semantic/robust) and XLSR (acoustic/phonetic) each produce a frame sequence. We project
both to a common width, then let each stream attend to the other (bidirectional co-attention),
and combine. This is the core novelty: fusing heterogeneous foundation models rather than a single
SSL front-end.

Also provides ``ConcatFusion`` (ablation baseline: no cross-attention) and a single-stream
pass-through so one module family covers every ablation row.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _CrossAttentionBlock(nn.Module):
    """One block: query stream attends to key/value stream, + FFN, pre-norm residual."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        a, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
                         key_padding_mask=key_padding_mask, need_weights=False)
        q = q + a
        q = q + self.ff(self.norm_ff(q))
        return q


class CrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention between Whisper and XLSR streams -> fused [B, T, dim]."""

    def __init__(self, whisper_dim: int, xlsr_dim: int, dim: int = 256,
                 heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj_w = nn.Linear(whisper_dim, dim)
        self.proj_x = nn.Linear(xlsr_dim, dim)
        self.w2x = nn.ModuleList([_CrossAttentionBlock(dim, heads, dropout) for _ in range(layers)])
        self.x2w = nn.ModuleList([_CrossAttentionBlock(dim, heads, dropout) for _ in range(layers)])
        self.combine = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.LayerNorm(dim))
        self.out_dim = dim

    def forward(self, whisper: torch.Tensor, xlsr: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        w = self.proj_w(whisper)   # [B,T,dim]
        x = self.proj_x(xlsr)
        for blk_w, blk_x in zip(self.w2x, self.x2w):
            w_new = blk_w(w, x, key_padding_mask)   # whisper queries xlsr
            x_new = blk_x(x, w, key_padding_mask)   # xlsr queries whisper
            w, x = w_new, x_new
        return self.combine(torch.cat([w, x], dim=-1))


class ConcatFusion(nn.Module):
    """Ablation: concatenate + project, no cross-attention."""

    def __init__(self, whisper_dim: int, xlsr_dim: int, dim: int = 256, **_):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(whisper_dim + xlsr_dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.out_dim = dim

    def forward(self, whisper: torch.Tensor, xlsr: torch.Tensor, **_) -> torch.Tensor:
        return self.proj(torch.cat([whisper, xlsr], dim=-1))


class SingleStream(nn.Module):
    """Ablation: one front-end only (Whisper-only or XLSR-only). Projects to common width."""

    def __init__(self, in_dim: int, dim: int = 256, **_):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.out_dim = dim

    def forward(self, x: torch.Tensor, **_) -> torch.Tensor:
        return self.proj(x)
