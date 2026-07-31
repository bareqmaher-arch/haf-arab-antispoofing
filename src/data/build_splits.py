"""Build protocol split files (speaker-disjoint) from the unified manifests.

Outputs one CSV per protocol variant under data/splits/ (small, versioned): columns = utt_id, split
where split in {train, dev, test}. Protocols:

  in_domain            : ArFake, 70/10/20 speaker-disjoint (uses dataset split if provided).
  logo_<generator>     : leave-one-generator-out. Held-out generator's spoofs appear ONLY in test.
  lodo_<dialect>       : leave-one-dialect-out. Held-out dialect appears ONLY in test.
  cross_arfake2mlaad   : train/dev = ArFake (in_domain split), test = MLAAD-Arabic spoof + ArFake
                         bona-fide test speakers (bona pairing documented as a cross-corpus confound).

Run on the desktop after manifests exist:
    python -m src.data.build_splits
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src import paths

REAL_GEN = "bonafide"


def _speaker_partition(df: pd.DataFrame, ratios=(0.7, 0.1, 0.2), seed=1337) -> dict:
    """Assign whole speakers to train/dev/test so no speaker crosses splits."""
    rng = np.random.default_rng(seed)
    speakers = df["speaker"].fillna("unknown").astype(str).unique().tolist()
    rng.shuffle(speakers)
    n = len(speakers)
    n_tr = int(round(ratios[0] * n))
    n_dev = int(round(ratios[1] * n))
    assign = {}
    for i, spk in enumerate(speakers):
        assign[spk] = "train" if i < n_tr else ("dev" if i < n_tr + n_dev else "test")
    return assign


def _write(df_ids: pd.DataFrame, name: str) -> None:
    paths.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SPLITS_DIR / f"{name}.csv"
    df_ids.to_csv(out, index=False, encoding="utf-8")
    counts = df_ids["split"].value_counts().to_dict()
    print(f"[split] {name:24s} -> {out.name}  {counts}")


def build_in_domain(arf: pd.DataFrame, seed: int) -> dict:
    provided = arf["split"].isin(["train", "dev", "test"]).all() and arf["split"].nunique() >= 2
    if provided:
        mapping = dict(zip(arf["utt_id"], arf["split"]))
        print("[split] in_domain: using dataset-provided splits")
    else:
        assign = _speaker_partition(arf, seed=seed)
        mapping = {u: assign[str(s)] for u, s in zip(arf["utt_id"], arf["speaker"].astype(str))}
    df = pd.DataFrame({"utt_id": list(mapping), "split": list(mapping.values())})
    _write(df, "in_domain")
    return mapping


def build_logo(arf: pd.DataFrame, indomain: dict, seed: int) -> None:
    generators = sorted(g for g in arf["generator"].unique() if g != REAL_GEN)
    spk_split = arf["utt_id"].map(indomain)
    for g in generators:
        rows = []
        for utt, gen, lab, sp in zip(arf["utt_id"], arf["generator"], arf["label"], spk_split):
            if sp is None:
                continue
            if sp in ("train", "dev"):
                if gen == g:               # held-out generator excluded from train/dev
                    continue
                rows.append((utt, sp))
            else:  # test: bona-fide + the held-out generator only
                if lab == "bona" or gen == g:
                    rows.append((utt, "test"))
        _write(pd.DataFrame(rows, columns=["utt_id", "split"]), f"logo_{g}")


def build_lodo(arf: pd.DataFrame, seed: int) -> None:
    dialects = sorted(d for d in arf["dialect"].unique() if str(d) not in ("unknown", "nan"))
    for d in dialects:
        train_pool = arf[arf["dialect"] != d]
        test_pool = arf[arf["dialect"] == d]
        # dev = speaker-disjoint 1/8 of the train pool
        assign = _speaker_partition(train_pool, ratios=(0.875, 0.125, 0.0), seed=seed)
        rows = [(u, assign[str(s)] if assign[str(s)] != "test" else "dev")
                for u, s in zip(train_pool["utt_id"], train_pool["speaker"].astype(str))]
        rows += [(u, "test") for u in test_pool["utt_id"]]
        _write(pd.DataFrame(rows, columns=["utt_id", "split"]), f"lodo_{d}")


def build_cross_dataset(arf: pd.DataFrame, indomain: dict, mlaad: pd.DataFrame | None) -> None:
    if mlaad is None:
        print("[split] cross_arfake2mlaad: MLAAD manifest missing, skipping")
        return
    rows = []
    for utt, sp in indomain.items():
        if sp in ("train", "dev"):
            rows.append((utt, sp))
    # test = MLAAD-Arabic spoof + ArFake bona-fide test speakers
    arf_test_bona = arf[(arf["utt_id"].map(indomain) == "test") & (arf["label"] == "bona")]
    rows += [(u, "test") for u in arf_test_bona["utt_id"]]
    rows += [(u, "test") for u in mlaad["utt_id"]]
    _write(pd.DataFrame(rows, columns=["utt_id", "split"]), "cross_arfake2mlaad")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    arf_path = paths.MANIFESTS_DIR / "arfake.csv"
    if not arf_path.exists():
        print(f"ERROR: {arf_path} missing. Run: python -m src.data.manifests --dataset arfake")
        return 1
    arf = pd.read_csv(arf_path)
    mlaad_path = paths.MANIFESTS_DIR / "mlaad_ar.csv"
    mlaad = pd.read_csv(mlaad_path) if mlaad_path.exists() else None

    indomain = build_in_domain(arf, args.seed)
    build_logo(arf, indomain, args.seed)
    build_lodo(arf, args.seed)
    build_cross_dataset(arf, indomain, mlaad)
    print("[split] all protocol splits written to", paths.SPLITS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
