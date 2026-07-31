"""Per-dialect LODO EER bars, comparing a single-model baseline against the full HAF-Arab.

Reads results/<experiment>.json (from run_all) and pulls each lodo_<dialect> EER.

    python -m src.figures.fig_lodo_dialect --experiments xlsr_only=XLSR haf_arab=HAF-Arab
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from src import paths
from src.figures.style import PALETTE, apply_style, save


def lodo_eers(experiment: str) -> dict:
    f = paths.REPO_ROOT / "results" / f"{experiment}.json"
    if not f.exists():
        return {}
    res = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for split, m in res.items():
        if split.startswith("lodo_") and isinstance(m.get("eer"), (int, float)):
            out[split[len("lodo_"):]] = m["eer"]
    return out


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True, help="experiment=Label entries")
    args = ap.parse_args()

    series = {}
    for entry in args.experiments:
        exp, _, label = entry.partition("=")
        series[label or exp] = lodo_eers(exp)
    dialects = sorted({d for s in series.values() for d in s})
    if not dialects:
        print("No lodo_* results found. Run run_all on the configs first.")
        return 1

    apply_style()
    fig, ax = plt.subplots(figsize=(max(7, len(dialects)), 4.2))
    x = np.arange(len(dialects))
    w = 0.8 / max(len(series), 1)
    for i, (label, d) in enumerate(series.items()):
        vals = [d.get(dia, np.nan) * 100 for dia in dialects]
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label, color=PALETTE[i])
    ax.set_xticks(x, dialects, rotation=25, ha="right")
    ax.set_ylabel("EER (%)")
    ax.set_title("Leave-one-dialect-out EER per held-out dialect")
    ax.legend()
    save(fig, "fig_lodo_dialect")
    return 0


if __name__ == "__main__":
    sys.exit(main())
