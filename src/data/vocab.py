"""Label vocabularies for spoof/generator/dialect, built from the ArFake manifest.

Consistent integer indices across all splits/protocols. Saved as JSON in the run dir for
reproducibility. Index 0 is reserved for 'bonafide' (generator) so GRL targets are stable.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import paths


def build_vocab(manifest: Path | None = None) -> dict:
    manifest = Path(manifest) if manifest else paths.MANIFESTS_DIR / "arfake.csv"
    df = pd.read_csv(manifest)

    generators = ["bonafide"] + sorted(
        g for g in df["generator"].astype(str).unique() if g != "bonafide"
    )
    dialects = sorted(str(d) for d in df["dialect"].astype(str).unique())

    return {
        "label": {"bona": 0, "spoof": 1},
        "generator": {g: i for i, g in enumerate(generators)},
        "dialect": {d: i for i, d in enumerate(dialects)},
    }


def save_vocab(vocab: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
