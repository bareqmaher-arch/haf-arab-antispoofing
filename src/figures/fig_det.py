"""DET curves (probit-scaled FPR vs FNR) for one or more score files on the same protocol.

    python -m src.figures.fig_det --scores runs/xlsr_only_in_domain_X/scores_in_domain.csv=XLSR \
                                  runs/haf_arab_in_domain_Y/scores_in_domain.csv=HAF-Arab

Each --scores entry is path=Label. Score CSVs come from src.eval.evaluate.

Or let the script find the base-seed score files of each experiment for one protocol, e.g. the
cross-corpus DET requested in review:

    python -m src.figures.fig_det --split cross_arfake2mlaad --name fig_det_cross \
        --experiments xlsr_only=XLSR whisper_only=Whisper haf_arab=HAF-Arab

The EER point of every curve is marked and listed in the legend.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.figures.style import PALETTE, apply_style, save


def det_points(scores, labels):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    return fpr, fnr


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="*", default=[], help="path=Label entries")
    ap.add_argument("--experiments", nargs="*", default=[], help="experiment=Label (with --split)")
    ap.add_argument("--split", default=None, help="protocol for --experiments")
    ap.add_argument("--title", default=None)
    ap.add_argument("--name", default="fig_det")
    args = ap.parse_args()

    from src.eval.metrics import compute_eer
    from src.figures.results_io import parse_pairs, scores_for

    curves = [(pd.read_csv(p), lab or p) for p, lab in parse_pairs(args.scores)]
    for exp, lab in parse_pairs(args.experiments):
        df = scores_for(exp, args.split) if args.split else None
        if df is None:
            print(f"[det] no scores for {exp}/{args.split}, skipping")
            continue
        curves.append((df, lab))
    if not curves:
        print("Nothing to plot: give --scores or --experiments with --split.")
        return 1

    apply_style()
    fig, ax = plt.subplots(figsize=(5, 5))
    ticks = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.8]
    for i, (df, label) in enumerate(curves):
        fpr, fnr = det_points(df["score"].values, df["label"].values)
        eer = compute_eer(df["score"].values, df["label"].values)[0]
        c = PALETTE[i % len(PALETTE)]
        ax.plot(norm.ppf(np.clip(fpr, 1e-5, 1 - 1e-5)),
                norm.ppf(np.clip(fnr, 1e-5, 1 - 1e-5)),
                label=f"{label} (EER {100*eer:.2f}%)", color=c)
        q = norm.ppf(np.clip(eer, 1e-5, 1 - 1e-5))
        ax.plot([q], [q], "o", color=c, ms=4)
    ax.plot(norm.ppf([1e-5, 1 - 1e-5]), norm.ppf([1e-5, 1 - 1e-5]), "k--", alpha=0.3, lw=0.8)
    ax.set_xticks(norm.ppf(ticks), [f"{t*100:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{t*100:g}" for t in ticks])
    ax.set_xlabel("False Alarm (%)")
    ax.set_ylabel("Miss (%)")
    ax.set_xlim(norm.ppf(5e-4), norm.ppf(0.9))
    ax.set_ylim(norm.ppf(5e-4), norm.ppf(0.9))
    ax.set_title(args.title or (f"DET — {args.split}" if args.split else "DET curves"))
    ax.legend()
    save(fig, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
