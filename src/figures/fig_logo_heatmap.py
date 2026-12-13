"""Heatmap of EER by held-out generator (rows, oldest to newest) and model (columns), LOGO protocol.
Cells show the mean over available seeds; with more than one seed the 95% CI half-width is added.
(Reviewer 1, item 6.)

    python -m src.figures.fig_logo_heatmap --experiments xlsr_only=XLSR whisper_only=Whisper \
        haf_arab=HAF-Arab crossattn_nogrl="HAF-Arab (no GRL)"
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from src.experiments.aggregate import _seed_stats
from src.figures.results_io import generator_order, parse_pairs, results_by_seed
from src.figures.style import apply_style, save


def is_logo(s: str) -> bool:
    return s.startswith("logo_") and "_fs" not in s and "_codec" not in s


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", required=True, help="experiment=Label entries")
    ap.add_argument("--name", default="fig_logo_heatmap")
    args = ap.parse_args()

    pairs = parse_pairs(args.experiments)
    stats = {}
    for exp, _ in pairs:
        runs = results_by_seed(exp)
        for split in {s for r in runs for s in r if is_logo(s)}:
            stats[(exp, split[5:])] = _seed_stats([r[split]["eer"] for r in runs if split in r])
    gens = generator_order(sorted({g for _, g in stats}))
    if not gens:
        print("No LOGO results found.")
        return 1

    M = np.full((len(gens), len(pairs)), np.nan)
    C = np.full_like(M, np.nan)
    for i, g in enumerate(gens):
        for j, (exp, _) in enumerate(pairs):
            st = stats.get((exp, g))
            if st:
                M[i, j], C[i, j] = 100 * st["mean"], 100 * st["ci95"]

    apply_style()
    fig, ax = plt.subplots(figsize=(1.5 * len(pairs) + 2.2, 0.62 * len(gens) + 1.6))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=max(50, np.nanmax(M)), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(pairs)), [lab for _, lab in pairs], rotation=20, ha="right")
    ax.set_yticks(range(len(gens)), gens)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] == M[i, j]:
                txt = f"{M[i, j]:.1f}" + (f"\n±{C[i, j]:.1f}" if C[i, j] == C[i, j] else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 30 else "black")
    fig.colorbar(im, ax=ax, label="EER (%)  [50 = chance]")
    ax.set_ylabel("Held-out generator (oldest → newest)")
    ax.set_title("Leave-one-generator-out EER")
    save(fig, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
