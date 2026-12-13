"""Speaker-level (cluster) bootstrap confidence intervals for EER and min-DCF.

Utterances from one speaker are correlated, so resampling utterances independently gives intervals
that are too narrow. We resample whole test speakers with replacement and recompute the metric on
the pooled scores of the drawn speakers. The percentile interval of the resampled values is the
reported 95% CI. Speakers are drawn separately for the bona-fide and spoof halves of the test set so
that every resample keeps both classes (the spoof side of MLAAD has no speakers shared with ArFake).

    python -m src.eval.bootstrap runs/haf_arab_cross_arfake2mlaad/scores_cross_arfake2mlaad.csv

This complements seed-level intervals (src.experiments.aggregate): seeds capture training
randomness, the speaker bootstrap captures which speakers happen to be in the test set.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.eval.metrics import compute_eer, compute_min_dcf


def _groups(df: pd.DataFrame, label: int) -> list[np.ndarray]:
    sub = df[df["label"] == label]
    key = sub["speaker"].fillna("unknown").astype(str) if "speaker" in sub else None
    if key is None or key.nunique() < 2:
        # no usable speaker ids -> fall back to utterance-level resampling
        return [np.array([i]) for i in sub.index.to_numpy()]
    return [idx.to_numpy() for _, idx in sub.groupby(key).groups.items()]


def speaker_bootstrap(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
                      alpha: float = 0.05) -> dict:
    """Return point estimates plus percentile CIs for EER and min-DCF.

    ``df`` needs columns score, label (1 = spoof) and, ideally, speaker.
    """
    df = df.reset_index(drop=True)
    scores = df["score"].to_numpy(dtype=np.float64)
    labels = df["label"].to_numpy().astype(int)
    out = {"eer": compute_eer(scores, labels)[0], "min_dcf": compute_min_dcf(scores, labels),
           "n_boot": int(n_boot)}
    if n_boot <= 0 or len(np.unique(labels)) < 2:
        return out

    bona, spoof = _groups(df, 0), _groups(df, 1)
    out["n_bona_clusters"], out["n_spoof_clusters"] = len(bona), len(spoof)
    rng = np.random.default_rng(seed)
    eers, dcfs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick_b = rng.integers(0, len(bona), len(bona))
        pick_s = rng.integers(0, len(spoof), len(spoof))
        idx = np.concatenate([bona[i] for i in pick_b] + [spoof[i] for i in pick_s])
        eers[b] = compute_eer(scores[idx], labels[idx])[0]
        dcfs[b] = compute_min_dcf(scores[idx], labels[idx])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out["eer_ci"] = [float(np.nanpercentile(eers, lo)), float(np.nanpercentile(eers, hi))]
    out["min_dcf_ci"] = [float(np.nanpercentile(dcfs, lo)), float(np.nanpercentile(dcfs, hi))]
    out["eer_boot_std"] = float(np.nanstd(eers))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = speaker_bootstrap(pd.read_csv(args.scores_csv), args.n_boot, args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
