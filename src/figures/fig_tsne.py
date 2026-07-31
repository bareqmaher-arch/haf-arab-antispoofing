"""t-SNE of utterance embeddings, coloured by spoof/bona, generator, and dialect.

Shows whether the GRL objective makes embeddings invariant to generator/dialect (good) while still
separating bona-fide from spoof. Reads embeddings_<split>.npy + scores_<split>.csv from a run dir.

    python -m src.figures.fig_tsne --run-dir runs/haf_arab_in_domain_X --split in_domain
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.figures.style import PALETTE, apply_style, save


def main() -> int:
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--perplexity", type=float, default=30.0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    emb = np.load(run_dir / f"embeddings_{args.split}.npy")
    df = pd.read_csv(run_dir / f"scores_{args.split}.csv")
    if len(df) != len(emb):
        print(f"WARNING: {len(df)} rows vs {len(emb)} embeddings; truncating")
        n = min(len(df), len(emb))
        df, emb = df.iloc[:n], emb[:n]

    perp = min(args.perplexity, max(5, (len(emb) - 1) / 3))
    xy = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(emb)

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title in zip(axes, ["label", "generator", "dialect"],
                              ["Spoof vs Bona-fide", "By generator", "By dialect"]):
        for i, val in enumerate(sorted(df[key].unique())):
            m = df[key].values == val
            ax.scatter(xy[m, 0], xy[m, 1], s=8, alpha=0.6, color=PALETTE[i % len(PALETTE)],
                       label=str(val))
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
        if key != "generator" or df[key].nunique() <= 8:
            ax.legend(markerscale=1.5, fontsize=7, loc="best")
    save(fig, f"fig_tsne_{args.split}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
