"""Heatmap of EER (model x protocol) from paper/tables/summary.csv.

    python -m src.figures.fig_heatmap
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import paths
from src.figures.style import apply_style, save


def main() -> int:
    import matplotlib.pyplot as plt

    csv = paths.REPO_ROOT / "paper" / "tables" / "summary.csv"
    if not csv.exists():
        print(f"{csv} not found. Run src.experiments.aggregate first.")
        return 1
    df = pd.read_csv(csv).set_index("experiment")
    cols = ["in_domain_EER", "LOGO_EER", "LODO_EER", "cross_EER"]
    labels = ["In-domain", "LOGO", "LODO", "Cross"]
    M = df[cols].values * 100

    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(df) + 1.5))
    im = ax.imshow(M, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=max(50, np.nanmax(M)))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(df)), df.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v == v:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="EER (%)")
    ax.set_title("EER across models and protocols")
    save(fig, "fig_heatmap")
    return 0


if __name__ == "__main__":
    sys.exit(main())
