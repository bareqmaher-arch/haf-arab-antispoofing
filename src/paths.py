"""Central path resolution.

Datasets and cached features live outside the repo, pointed to by the
``HAF_DATA_ROOT`` environment variable. Code, configs, and run logs live in the repo.
"""
from __future__ import annotations

import os
from pathlib import Path

# Repo root = parent of this file's parent (src/ -> repo)
REPO_ROOT = Path(__file__).resolve().parents[1]

# Data root: set HAF_DATA_ROOT to your local dataset location; the default below is only a fallback.
DEFAULT_DATA_ROOT = Path.home() / "haf_arab_data"
DATA_ROOT = Path(os.environ.get("HAF_DATA_ROOT", str(DEFAULT_DATA_ROOT)))

# Sub-locations under the data root.
RAW_DIR = DATA_ROOT / "raw"            # downloaded datasets (ArFake, MLAAD, ...)
FEATURES_DIR = DATA_ROOT / "features"  # cached fp16 feature sequences
MANIFESTS_DIR = DATA_ROOT / "manifests"  # per-dataset utterance manifests (csv)

# In-repo locations.
CONFIGS_DIR = REPO_ROOT / "configs"
SPLITS_DIR = REPO_ROOT / "data" / "splits"   # protocol split files (small, versioned)
RUNS_DIR = REPO_ROOT / "runs"                # training/eval logs + metrics (versioned summaries)
FIGURES_OUT = REPO_ROOT / "paper" / "figures"


def ensure_dirs() -> None:
    """Create the data-side directories if missing (safe to call repeatedly)."""
    for d in (RAW_DIR, FEATURES_DIR, MANIFESTS_DIR, SPLITS_DIR, RUNS_DIR, FIGURES_OUT):
        d.mkdir(parents=True, exist_ok=True)


def describe() -> str:
    return (
        f"REPO_ROOT   = {REPO_ROOT}\n"
        f"DATA_ROOT   = {DATA_ROOT}  (exists={DATA_ROOT.exists()})\n"
        f"RAW_DIR     = {RAW_DIR}\n"
        f"FEATURES_DIR= {FEATURES_DIR}\n"
        f"MANIFESTS_DIR={MANIFESTS_DIR}\n"
    )


if __name__ == "__main__":
    print(describe())
