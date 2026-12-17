"""Few-shot mitigation splits for the newest generator (reviewer 1, comment 2).

Starts from the existing leave-one-generator-out split of the held-out generator (fish-speech by
default) and moves k of that generator's utterances into TRAIN. The k utterances come only from
in-domain TRAIN speakers, so the test side (unseen speakers) is untouched and stays identical to the
original LOGO fold. Subsets are nested (k=10 is inside k=50, ...), drawn once with a fixed seed.

    python -m src.revision.fewshot_splits                 # auto-detects the fish-speech LOGO split
    python -m src.revision.fewshot_splits --ks 10,50,200,1000
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src import paths


def find_logo_split(pattern: str) -> str:
    cands = sorted(p.stem for p in paths.SPLITS_DIR.glob("logo_*.csv")
                   if pattern.lower() in p.stem.lower() )
    if len(cands) != 1:
        raise SystemExit(f"Expected exactly one logo split matching '{pattern}', found: {cands}")
    return cands[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator-pattern", default="fish")
    ap.add_argument("--ks", default="10,50,200,1000")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    base = find_logo_split(args.generator_pattern)
    held = base[len("logo_"):]
    logo = pd.read_csv(paths.SPLITS_DIR / f"{base}.csv")
    indom = pd.read_csv(paths.SPLITS_DIR / "in_domain.csv")
    man = pd.read_csv(paths.MANIFESTS_DIR / "arfake.csv")

    train_utts = set(indom.loc[indom["split"] == "train", "utt_id"])
    pool = man[(man["generator"].astype(str) == held) & (man["utt_id"].isin(train_utts))]
    pool_ids = pool["utt_id"].tolist()
    # Guard: none of these may already be in the LOGO split (they were excluded from train/dev).
    assert not set(pool_ids) & set(logo["utt_id"]), "held-out utts leaked into the base LOGO split"
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool_ids))
    print(f"[fewshot] base split {base}: held-out generator '{held}', "
          f"{len(pool_ids)} candidate utts from train speakers")

    for k in [int(x) for x in args.ks.split(",")]:
        if k > len(pool_ids):
            print(f"[fewshot] skip k={k}: only {len(pool_ids)} available")
            continue
        add = [pool_ids[i] for i in order[:k]]
        out = pd.concat([logo, pd.DataFrame({"utt_id": add, "split": "train"})], ignore_index=True)
        name = f"fewshot_{held}_k{k}"   # NOT logo_*, so run_all/aggregate globs ignore it
        out.to_csv(paths.SPLITS_DIR / f"{name}.csv", index=False, encoding="utf-8")
        print(f"[fewshot] {name}: +{k} train utts  {out['split'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
