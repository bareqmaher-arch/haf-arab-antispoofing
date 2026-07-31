"""HAF-Arab model: fuse Whisper + XLSR cached features -> backend -> spoof head + GRL heads.

Input is a dict of cached frame features (front-ends are frozen and precomputed):
    feats = {"whisper": [B, T, 1280], "xlsr": [B, T, 1024]}   # either may be absent for ablations

Output dict:
    spoof_logits      [B, 1]           binary spoof/bona-fide logit (BCEWithLogits)
    embedding         [B, E]
    generator_logits  [B, G]  (if GRL generator head enabled)
    dialect_logits    [B, D]  (if GRL dialect head enabled)

One class covers every ablation: single-stream (use only one front-end), concat fusion, or the full
cross-attention fusion — selected by config.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .backend import build_backend
from .fusion import ConcatFusion, CrossAttentionFusion, SingleStream
from .grl import DomainHead


class HAFArab(nn.Module):
    def __init__(
        self,
        use_whisper: bool = True,
        use_xlsr: bool = True,
        whisper_dim: int = 1280,
        xlsr_dim: int = 1024,
        fusion: str = "cross_attention",
        fusion_dim: int = 256,
        fusion_heads: int = 4,
        fusion_layers: int = 2,
        backend: str = "aasist",
        embedding_dim: int = 160,
        grl_generator: bool = True,
        grl_dialect: bool = True,
        num_generator_classes: int = 5,   # spoof generators + bona-fide
        num_dialect_classes: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert use_whisper or use_xlsr, "at least one front-end must be enabled"
        self.use_whisper = use_whisper
        self.use_xlsr = use_xlsr
        self.fusion_type = fusion

        both = use_whisper and use_xlsr
        if both and fusion == "cross_attention":
            self.fuser = CrossAttentionFusion(whisper_dim, xlsr_dim, fusion_dim,
                                              fusion_heads, fusion_layers, dropout)
        elif both and fusion == "concat":
            self.fuser = ConcatFusion(whisper_dim, xlsr_dim, fusion_dim)
        else:
            in_dim = whisper_dim if use_whisper else xlsr_dim
            self.fuser = SingleStream(in_dim, fusion_dim)

        self.backend = build_backend(backend, self.fuser.out_dim, embedding_dim,
                                     heads=fusion_heads, dropout=dropout)
        e = self.backend.out_dim
        self.spoof_head = nn.Linear(e, 1)
        self.generator_head = DomainHead(e, num_generator_classes) if grl_generator else None
        self.dialect_head = DomainHead(e, num_dialect_classes) if grl_dialect else None

    # ---- construction from config ------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict) -> "HAFArab":
        m = cfg["model"]
        fe = cfg["frontends"]
        return cls(
            use_whisper=m.get("use_whisper", True),
            use_xlsr=m.get("use_xlsr", True),
            whisper_dim=fe["whisper"]["dim"],
            xlsr_dim=fe["xlsr"]["dim"],
            fusion=m.get("fusion", "cross_attention"),
            fusion_dim=m.get("fusion_dim", 256),
            fusion_heads=m.get("fusion_heads", 4),
            fusion_layers=m.get("fusion_layers", 2),
            backend=m.get("backend", "aasist"),
            embedding_dim=m.get("embedding_dim", 160),
            grl_generator=m.get("grl_generator", True),
            grl_dialect=m.get("grl_dialect", True),
            num_generator_classes=m.get("num_generator_classes", 5),
            num_dialect_classes=m.get("num_dialect_classes", 8),
        )

    # ---- forward -----------------------------------------------------------------
    def forward(self, feats: dict, grl_lambda: float = 0.0,
                key_padding_mask: torch.Tensor | None = None) -> dict:
        if self.use_whisper and self.use_xlsr:
            fused = self.fuser(feats["whisper"], feats["xlsr"], key_padding_mask=key_padding_mask)
        elif self.use_whisper:
            fused = self.fuser(feats["whisper"])
        else:
            fused = self.fuser(feats["xlsr"])

        emb = self.backend(fused, key_padding_mask=key_padding_mask)
        out = {"embedding": emb, "spoof_logits": self.spoof_head(emb)}
        if self.generator_head is not None:
            out["generator_logits"] = self.generator_head(emb, grl_lambda)
        if self.dialect_head is not None:
            out["dialect_logits"] = self.dialect_head(emb, grl_lambda)
        return out
