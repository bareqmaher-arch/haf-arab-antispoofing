"""DET curves (probit-scaled FPR vs FNR) for one or more score files on the same protocol.

    python -m src.figures.fig_det --scores runs/xlsr_only_in_domain_X/scores_in_domain.csv=XLSR \
                                  runs/haf_arab_in_domain_Y/scores_in_domain.csv=HAF-Arab

Each --scores entry is path=Label. Score CSVs come from src.eval.evaluate.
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
    ap.add_argument("--scores", nargs="+", required=True, help="path=Label entries")
    ap.add_argument("--name", default="fig_det")
    args = ap.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(5, 5))
    ticks = [0.01, 0.05, 0.1, 0.2, 0.4, 0.8]
    for i, entry in enumerate(args.scores):
        path, _, label = entry.partition("=")
        df = pd.read_csv(path)
        fpr, fnr = det_points(df["score"].values, df["label"].values)
        ax.plot(norm.ppf(np.clip(fpr, 1e-5, 1 - 1e-5)),
                norm.ppf(np.clip(fnr, 1e-5, 1 - 1e-5)),
                label=label or path, color=PALETTE[i % len(PALETTE)])
    ax.plot(norm.ppf([1e-5, 1 - 1e-5]), norm.ppf([1e-5, 1 - 1e-5]), "k--", alpha=0.3, lw=0.8)
    ax.set_xticks(norm.ppf(ticks), [f"{t*100:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{t*100:g}" for t in ticks])
    ax.set_xlabel("False Alarm (%)")
    ax.set_ylabel("Miss (%)")
    ax.set_title("DET curves")
    ax.legend()
    save(fig, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
