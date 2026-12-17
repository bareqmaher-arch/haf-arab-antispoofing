"""Linear probes: how much generator / dialect identity is left in the learned embedding.

For each run in the GRL study we take the utterance embeddings the model produced on its test
split (embeddings_<split>.npy, same row order as scores_<split>.csv) and fit a standardised
multinomial logistic regression with 5-fold cross-validation:

  generator probe  cross-corpus test, MLAAD spoofed utterances, 7 unseen TTS systems (chance 14.3%)
  dialect probe    every ArFake utterance in the test split, 8 dialects (chance 12.5%),
                   folds grouped by speaker so no speaker is in both train and test

If gradient reversal removes nuisance information, its runs should probe closer to chance.

    python -m src.revision.probe [--manifests DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src import paths

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.paths import REPO_ROOT

RUNS = REPO_ROOT / "runs"
OUT = REPO_ROOT / "results" / "revision_analysis"
CONFIGS = ["xlsr_only", "whisper_only", "concat_fusion", "crossattn_nogrl", "grl_lam0p05", "grl_lam0p1",
           "grl_lam0p25", "haf_arab", "crossattn_grl_gen", "crossattn_grl_dia"]
SPLITS = ["cross_arfake2mlaad", "logo_ArTST", "logo_XTTS2"]


def probe(X, y, cv, groups=None):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    acc = cross_val_score(clf, X, y, cv=cv, groups=groups, scoring="balanced_accuracy")
    return acc.mean(), acc.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default=str(paths.MANIFESTS_DIR))
    args = ap.parse_args()
    man = pd.concat([pd.read_csv(Path(args.manifests) / f, usecols=["utt_id", "generator", "dialect", "speaker"])
                     for f in ("arfake.csv", "mlaad_ar.csv")]).set_index("utt_id")
    rows = []
    for split in SPLITS:
        for cfg in CONFIGS:
            d = RUNS / f"{cfg}_{split}"
            emb = d / f"embeddings_{split}.npy"
            if not emb.exists():
                continue
            X = np.load(emb).astype(np.float64)
            s = pd.read_csv(d / f"scores_{split}.csv")
            meta = man.loc[s.utt_id]
            row = dict(config=cfg, split=split, dim=X.shape[1])
            spoof_mlaad = (s.label.values == 1) & s.utt_id.str.startswith("mlaad_").values
            if spoof_mlaad.sum() > 100:
                g = meta.generator.values[spoof_mlaad]
                row["gen_bacc"], row["gen_sd"] = probe(X[spoof_mlaad], g,
                                                       StratifiedKFold(5, shuffle=True, random_state=0))
                row["gen_chance"] = 1 / len(set(g))
            ar = s.utt_id.str.startswith("arfake_").values
            row["dia_bacc"], row["dia_sd"] = probe(X[ar], meta.dialect.values[ar], GroupKFold(5),
                                                   groups=meta.speaker.values[ar])
            row["dia_chance"] = 1 / meta.dialect[ar].nunique()
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "probes.csv", index=False)


if __name__ == "__main__":
    main()
