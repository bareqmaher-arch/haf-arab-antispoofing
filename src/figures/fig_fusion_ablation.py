"""Fusion / invariance ablation chart (Reviewer 2): EER per system on the in-domain, mean-LOGO,
mean-LODO and cross-corpus protocols, with error bars = 95% CI over seeds when available.
Reads paper/tables/seeds_ci.csv (src.experiments.aggregate).

    python -m src.figures.fig_fusion_ablation --experiments xlsr_only=XLSR whisper_only=Whisper \
        concat_fusion=Concat crossattn_nogrl=CrossAttn crossattn_grl_gen=+GRL-gen \
        crossattn_grl_dia=+GRL-dia haf_arab=+GRL-both
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src import paths
from src.figures.results_io import parse_pairs
from src.figures.style import PALETTE, apply_style, save

PROTOCOLS = [("in_domain", "In-domain"), ("LOGO_mean", "LOGO (mean)"),
             ("LODO_mean", "LODO (mean)"), ("cross_arfake2mlaad", "Cross-corpus")]


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--name", default="fig_fusion_ablation")
    args = ap.parse_args()

    f = paths.REPO_ROOT / "paper" / "tables" / "seeds_ci.csv"
    if not f.exists():
        print(f"{f} not found. Run src.experiments.aggregate first.")
        return 1
    df = pd.read_csv(f)
    pairs = parse_pairs(args.experiments)

    apply_style()
    fig, axes = plt.subplots(1, len(PROTOCOLS), figsize=(3.0 * len(PROTOCOLS), 3.6), sharey=False)
    for ax, (proto, title) in zip(axes, PROTOCOLS):
        vals, errs = [], []
        for exp, _ in pairs:
            r = df[(df["experiment"] == exp) & (df["protocol"] == proto)]
            vals.append(100 * r["EER_mean"].iloc[0] if len(r) else np.nan)
            e = r["EER_ci95"].iloc[0] if len(r) else np.nan
            errs.append(100 * e if e == e else 0.0)
        x = np.arange(len(pairs))
        ax.bar(x, vals, yerr=errs, capsize=3, color=[PALETTE[i % len(PALETTE)] for i in x])
        ax.set_xticks(x, [lab for _, lab in pairs], rotation=45, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("EER (%)")
    save(fig, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
