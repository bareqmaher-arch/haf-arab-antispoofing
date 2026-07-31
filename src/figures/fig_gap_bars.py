"""Grouped bar chart: per-model EER across protocols (in-domain / LOGO / LODO / cross).

Visualises the generalization gap and how fusion + GRL narrows it. Reads paper/tables/summary.csv
(produced by src.experiments.aggregate).

    python -m src.figures.fig_gap_bars
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import paths
from src.figures.style import PALETTE, apply_style, save


def main() -> int:
    import matplotlib.pyplot as plt

    csv = paths.REPO_ROOT / "paper" / "tables" / "summary.csv"
    if not csv.exists():
        print(f"{csv} not found. Run src.experiments.aggregate first.")
        return 1
    df = pd.read_csv(csv)
    cols = ["in_domain_EER", "LOGO_EER", "LODO_EER", "cross_EER"]
    labels = ["In-domain", "LOGO", "LODO", "Cross-dataset"]

    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(df))
    w = 0.2
    for i, (c, lab) in enumerate(zip(cols, labels)):
        ax.bar(x + (i - 1.5) * w, df[c] * 100, w, label=lab, color=PALETTE[i])
    ax.set_xticks(x)
    ax.set_xticklabels(df["experiment"], rotation=25, ha="right")
    ax.set_ylabel("EER (%)")
    ax.set_title("Generalization across protocols")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "fig_gap_bars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
