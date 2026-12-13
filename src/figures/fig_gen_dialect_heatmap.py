"""Generator x dialect EER heatmap (Reviewer 2). For each LOGO run of one experiment, the test set
holds bona-fide speech of every dialect plus spoofs of the held-out generator. We compute EER per
test dialect, pairing that dialect's spoofs with that dialect's bona-fide speech only, so the cell
answers: "how hard is an unseen generator in this dialect?".

    python -m src.figures.fig_gen_dialect_heatmap --experiment haf_arab --label HAF-Arab

Writes the figure and paper/tables/gen_dialect_<experiment>.csv. Cells with fewer than
--min-count spoof or bona-fide utterances are left blank rather than shown with a noisy value.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src import paths
from src.eval.metrics import compute_eer
from src.figures.fig_logo_heatmap import is_logo
from src.figures.results_io import generator_order, results_by_seed, scores_for
from src.figures.style import apply_style, save


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--min-count", type=int, default=20)
    args = ap.parse_args()

    runs = results_by_seed(args.experiment)
    splits = sorted({s for r in runs for s in r if is_logo(s)})
    rows = []
    for split in splits:
        df = scores_for(args.experiment, split)
        if df is None:
            print(f"[gen x dia] no scores for {args.experiment}/{split}, skipping")
            continue
        g = split[5:]
        for dia, d in df.groupby("dialect_name"):
            nb, ns = int((d["label"] == 0).sum()), int((d["label"] == 1).sum())
            eer = compute_eer(d["score"], d["label"])[0] if min(nb, ns) >= args.min_count \
                else float("nan")
            rows.append({"generator": g, "dialect": dia, "eer": eer, "n_bona": nb, "n_spoof": ns})
    if not rows:
        print("No LOGO score files found.")
        return 1
    tab = pd.DataFrame(rows)
    out = paths.REPO_ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / f"gen_dialect_{args.experiment}.csv", index=False)

    gens = generator_order(sorted(tab["generator"].unique()))
    dias = sorted(tab["dialect"].unique())
    M = tab.pivot(index="generator", columns="dialect", values="eer").reindex(gens)[dias].values
    M = M * 100

    apply_style()
    fig, ax = plt.subplots(figsize=(0.9 * len(dias) + 2.6, 0.62 * len(gens) + 1.6))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=max(50, np.nanmax(M)), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(dias)), dias, rotation=30, ha="right")
    ax.set_yticks(range(len(gens)), gens)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.1f}" if v == v else "–", ha="center", va="center", fontsize=8,
                    color="white" if v == v and v > 30 else "black")
    fig.colorbar(im, ax=ax, label="EER (%)")
    ax.set_xlabel("Test dialect")
    ax.set_ylabel("Held-out generator (oldest → newest)")
    ax.set_title(f"Unseen-generator EER by dialect — {args.label or args.experiment}")
    save(fig, f"fig_gen_dialect_{args.experiment}")
    # spread across dialects vs across generators: the paper's central contrast in one number pair
    print(f"[gen x dia] mean std across dialects (per generator): "
          f"{np.nanmean(np.nanstd(M, axis=1)):.2f} pts; "
          f"mean std across generators (per dialect): {np.nanmean(np.nanstd(M, axis=0)):.2f} pts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
