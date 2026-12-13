"""Shared loaders for revision figures: results across seeds, run dirs, score files."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import paths


def results_by_seed(experiment: str) -> list[dict]:
    """All results dicts for an experiment: base seed first, then results/seeds/<exp>_s*.json."""
    root = paths.REPO_ROOT / "results"
    out = []
    base = root / f"{experiment}.json"
    if base.exists():
        out.append(json.loads(base.read_text(encoding="utf-8")))
    for f in sorted((root / "seeds").glob(f"{experiment}_s*.json")):
        if f.stem[len(experiment):].lstrip("_s").isdigit():
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def scores_for(experiment: str, split: str) -> pd.DataFrame | None:
    """Score CSV of the base-seed run of experiment/split, with generator/dialect names."""
    res = results_by_seed(experiment)
    run_dir = None
    if res and split in res[0] and res[0][split].get("run_dir"):
        run_dir = Path(res[0][split]["run_dir"])
    if run_dir is None or not run_dir.exists():
        run_dir = paths.RUNS_DIR / f"{experiment}_{split}"
    f = run_dir / f"scores_{split}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if "generator_name" not in df and (run_dir / "vocab.json").exists():
        vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
        inv_g = {v: k for k, v in vocab["generator"].items()}
        inv_d = {v: k for k, v in vocab["dialect"].items()}
        df["generator_name"] = df["generator"].map(inv_g)
        df["dialect_name"] = df["dialect"].map(inv_d)
    return df


def generator_order(names: list[str]) -> list[str]:
    """Sort generator names by release year from configs/generator_info.yaml (unknown last)."""
    import yaml
    from src.data.generator_table import lookup
    info = yaml.safe_load((paths.CONFIGS_DIR / "generator_info.yaml").read_text(encoding="utf-8"))
    return sorted(names, key=lambda g: (lookup(g, info).get("year", 9999), g))


def parse_pairs(entries: list[str]) -> list[tuple[str, str]]:
    """'experiment=Label' entries -> [(experiment, label)]."""
    out = []
    for e in entries:
        exp, _, lab = e.partition("=")
        out.append((exp, lab or exp))
    return out
