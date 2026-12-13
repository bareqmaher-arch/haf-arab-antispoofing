"""Build protocol split files (speaker-disjoint) from the unified manifests.

Outputs one CSV per protocol variant under data/splits/ (small, versioned): columns = utt_id, split
where split in {train, dev, test}. Protocols:

  in_domain            : ArFake, 70/10/20 speaker-disjoint (uses dataset split if provided).
  logo_<generator>     : leave-one-generator-out. Held-out generator's spoofs appear ONLY in test.
  lodo_<dialect>       : leave-one-dialect-out. Held-out dialect appears ONLY in test.
  cross_arfake2mlaad   : train/dev = ArFake (in_domain split), test = MLAAD-Arabic spoof + ArFake
                         bona-fide test speakers (bona pairing documented as a cross-corpus confound).

Mitigation splits for the revision (Reviewer 1, item 2), built only when asked for:

  logo_<g>_fs<N>       : logo_<g> plus N spoof utterances of the held-out generator g, drawn ONLY
                         from TRAIN speakers. The test side is unchanged, so the result is directly
                         comparable with logo_<g>. (--few-shot 10,50,200 --few-shot-gens fish-speech)
  logo_<g>_codec       : logo_<g> plus codec-transcoded copies of its training utterances, from the
                         manifest written by src.data.codec_augment (needs features extracted for
                         the arfake_codec manifest). The held-out generator never enters training.
  logo_<g>_codec_fs<N> : both of the above.

Run on the desktop after manifests exist:
    python -m src.data.build_splits
    python -m src.data.build_splits --few-shot 10,50,200 --few-shot-gens fish-speech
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


def build_mitigation(arf: pd.DataFrame, indomain: dict, gens: list[str], shots: list[int],
                     codec: pd.DataFrame | None, seed: int) -> None:
    """Few-shot and codec-augmented variants of logo_<g> (train side changes, test side does not)."""
    rng = np.random.default_rng(seed)
    for g in gens:
        base_path = paths.SPLITS_DIR / f"logo_{g}.csv"
        if not base_path.exists():
            print(f"[split] mitigation: logo_{g} not found (known generators: "
                  f"{sorted(arf['generator'].unique())}), skipping")
            continue
        base = pd.read_csv(base_path)
        train_ids = set(base.loc[base["split"] == "train", "utt_id"])

        # pool = held-out generator's spoofs spoken by TRAIN speakers -> no test speaker leaks in
        sp = arf["utt_id"].map(indomain)
        pool = arf[(arf["generator"] == g) & (arf["label"] == "spoof") & (sp == "train")]
        pool_ids = pool["utt_id"].to_numpy()
        rng.shuffle(pool_ids)
        print(f"[split] mitigation {g}: {len(pool_ids)} train-speaker utterances available")

        codec_rows = None
        if codec is not None:
            codec_rows = codec[codec["source_utt"].isin(train_ids)]
            extra = pd.DataFrame({"utt_id": codec_rows["utt_id"], "split": "train"})
            _write(pd.concat([base, extra], ignore_index=True), f"logo_{g}_codec")

        for n in shots:
            if n > len(pool_ids):
                print(f"[split] mitigation {g}: only {len(pool_ids)} utterances, skipping fs{n}")
                continue
            # nested draws: the 10-shot set is contained in the 50-shot set, and so on
            shot = pd.DataFrame({"utt_id": pool_ids[:n], "split": "train"})
            _write(pd.concat([base, shot], ignore_index=True), f"logo_{g}_fs{n}")
            if codec_rows is not None:
                extra = pd.DataFrame({"utt_id": codec_rows["utt_id"], "split": "train"})
                _write(pd.concat([base, extra, shot], ignore_index=True), f"logo_{g}_codec_fs{n}")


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
    ap.add_argument("--few-shot", default="",
                    help="comma list of shot counts for logo_<g>_fs<N>, e.g. 10,50,200")
    ap.add_argument("--few-shot-gens", default="",
                    help="comma list of held-out generators for the mitigation splits")
    ap.add_argument("--mitigation-only", action="store_true",
                    help="only (re)build mitigation splits; keep the released protocol files as-is")
    args = ap.parse_args()

    arf_path = paths.MANIFESTS_DIR / "arfake.csv"
    if not arf_path.exists():
        print(f"ERROR: {arf_path} missing. Run: python -m src.data.manifests --dataset arfake")
        return 1
    arf = pd.read_csv(arf_path)
    mlaad_path = paths.MANIFESTS_DIR / "mlaad_ar.csv"
    mlaad = pd.read_csv(mlaad_path) if mlaad_path.exists() else None

    if args.mitigation_only:
        ind = pd.read_csv(paths.SPLITS_DIR / "in_domain.csv")
        indomain = dict(zip(ind["utt_id"], ind["split"]))
    else:
        indomain = build_in_domain(arf, args.seed)
        build_logo(arf, indomain, args.seed)
        build_lodo(arf, args.seed)
        build_cross_dataset(arf, indomain, mlaad)

    gens = [g.strip() for g in args.few_shot_gens.split(",") if g.strip()]
    shots = [int(x) for x in args.few_shot.split(",") if x.strip()]
    codec_path = paths.MANIFESTS_DIR / "arfake_codec.csv"
    codec = pd.read_csv(codec_path) if codec_path.exists() else None
    if gens:
        build_mitigation(arf, indomain, gens, shots, codec, args.seed)
    print("[split] all protocol splits written to", paths.SPLITS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
