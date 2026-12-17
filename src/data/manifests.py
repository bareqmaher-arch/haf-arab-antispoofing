"""Build unified per-utterance manifests from ArFake and MLAAD.

Unified schema (one CSV per dataset under MANIFESTS_DIR):
    utt_id, dataset, filepath, label, generator, dialect, speaker, split, duration_s
      label     : 'bona' | 'spoof'
      generator : TTS/VC system name, or 'bonafide' for real speech
      dialect   : dialect string, or 'unknown'
      speaker   : speaker id / proxy, or 'unknown'
      split      : 'train' | 'dev' | 'test' | 'unknown' (dataset-provided; protocols re-split later)

Column names are resolved via configs/data_mapping.yaml (candidate lists). This is intentionally
defensive because ArFake's exact schema is confirmed only on the desktop after download. Run:

    python -m src.data.manifests --dataset arfake
    python -m src.data.manifests --dataset mlaad
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from src import paths
from src.config import load_config

MANIFEST_COLS = ["utt_id", "dataset", "filepath", "label", "generator", "dialect", "speaker",
                 "split", "duration_s"]


def _first_present(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _find_tables(root: Path, glob: str) -> list[Path]:
    tabs = sorted(root.glob(glob))
    if not tabs:
        for g in ("**/*.parquet", "**/*.tsv", "**/*.csv"):
            tabs = sorted(root.glob(g))
            if tabs:
                break
    return tabs


def _read_table(p: Path) -> pd.DataFrame:
    s = p.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(p)
    if s == ".tsv":
        return pd.read_csv(p, sep="\t")
    # MLAAD meta.csv is pipe-separated; ArFake CSVs are comma-separated. Sniff from the header.
    header = p.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
    sep = "|" if header.count("|") > header.count(",") else ","
    return pd.read_csv(p, sep=sep)


def _resolve_path(root: Path, raw: str) -> str:
    """Resolve a possibly-relative audio path against the dataset root."""
    p = Path(str(raw))
    if p.is_absolute() and p.exists():
        return str(p)
    for cand in (root / p, root / p.name):
        if cand.exists():
            return str(cand)
    # last resort: search by basename (slow; only if needed)
    return str(root / p)


# ------------------------------------------------------------------ ArFake ----
def build_arfake(mapping: dict) -> pd.DataFrame:
    """Build the ArFake manifest by walking the on-disk file tree (NOT the bundled CSVs).

    Confirmed layout:  <generator>/<dialect>/<spoofed|bonafied>/<fake|original>_<sourceID>_<n>.wav
    The train.csv/test.csv only list ~54.4k of the 68,015 wavs (spoofed is incomplete there), so we
    enumerate every .wav and decode each field from its path. Fields:
      label     : 'bonafied' dir -> bona, 'spoofed' dir -> spoof
      generator : 'bonafide' for real speech, else the top folder minus a '-Dataset' suffix
      dialect   : 2nd path component (Algeria, Egypt, ... Yemen)
      speaker   : '<dialect>_<sourceID>' proxy (no speaker column exists) -> source/speaker-disjoint
                  protocol splits; the middle filename number is shared across a clip's real+fake pair
      split     : left 'unknown' so build_splits re-partitions disjointly (CSV split is not trusted)
    """
    root = paths.RAW_DIR / "ArFake"
    cfg = mapping.get("arfake", {})
    label_dirs = cfg.get("label_dirs", {})
    bona_dirs = {s.lower() for s in label_dirs.get("bona",
                                                   ["bonafied", "bonafide", "bona", "real", "original"])}
    spoof_dirs = {s.lower() for s in label_dirs.get("spoof", ["spoofed", "spoof", "fake"])}
    strip_suffix = cfg.get("generator_strip_suffix", "-Dataset")
    id_re = re.compile(cfg.get("source_id_regex", r"(?:fake|original)_(\d+)_"))

    wavs = sorted(p for p in root.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav files under {root}. Check the download/transfer.")

    rows, skipped_depth, skipped_label = [], 0, 0
    for p in wavs:
        parts = p.relative_to(root).parts
        if len(parts) != 4:            # expect exactly gen/dialect/label/file
            skipped_depth += 1
            continue
        gen_dir, dialect, label_dir, fname = parts
        ld = label_dir.lower()
        if ld in bona_dirs:
            label, generator = "bona", "bonafide"
        elif ld in spoof_dirs:
            label = "spoof"
            generator = (gen_dir[:-len(strip_suffix)]
                         if strip_suffix and gen_dir.endswith(strip_suffix) else gen_dir)
        else:
            skipped_label += 1
            continue
        m = id_re.search(fname)
        src_id = m.group(1) if m else "na"
        rows.append((str(p), label, generator, dialect, f"{dialect}_{src_id}"))

    out = pd.DataFrame(rows, columns=["filepath", "label", "generator", "dialect", "speaker"])
    out["split"] = "unknown"
    out["dataset"] = "arfake"
    out["duration_s"] = float("nan")
    out["utt_id"] = ["arfake_%06d" % i for i in range(len(out))]
    if skipped_depth or skipped_label:
        print(f"[manifest] arfake: skipped {skipped_depth} wav(s) of unexpected depth, "
              f"{skipped_label} with an unrecognized label folder")
    return out[MANIFEST_COLS]


# ------------------------------------------------------------------- MLAAD ----
def build_mlaad(mapping: dict) -> pd.DataFrame:
    root = paths.RAW_DIR / "MLAAD"
    cfg = mapping["mlaad"]
    tables = _find_tables(root, "**/meta.csv") or _find_tables(root, "**/*.csv")
    if not tables:
        raise FileNotFoundError(f"No meta.csv found under {root}.")
    df = pd.concat([_read_table(t) for t in tables], ignore_index=True)

    cand = cfg["candidates"]
    col_file = _first_present(df, cand["filepath"])
    col_lang = _first_present(df, cand["language"])
    col_gen = _first_present(df, cand["generator"])
    col_spk = _first_present(df, cand["speaker"])
    if col_lang is not None:
        df = df[df[col_lang].astype(str).str.lower().str.startswith(cfg["language_filter"])]
    df = df.reset_index(drop=True)

    out = pd.DataFrame()
    out["filepath"] = [_resolve_path(root, x) for x in df[col_file]]
    out["label"] = "spoof"          # MLAAD 'fake' partition = all spoof
    out["generator"] = (df[col_gen].astype(str) if col_gen else "unknown")
    out["dialect"] = "msa"          # MLAAD Arabic is MSA (derived/translated text)
    out["speaker"] = (df[col_spk].astype(str) if col_spk else "unknown")
    out["split"] = "test"           # used for cross-dataset eval only
    out["dataset"] = "mlaad_ar"
    out["duration_s"] = float("nan")
    out["utt_id"] = ["mlaad_%06d" % i for i in range(len(out))]
    return out[MANIFEST_COLS]


BUILDERS = {"arfake": build_arfake, "mlaad": build_mlaad}
# canonical manifest filename per dataset (downstream expects mlaad_ar.csv, matching dataset id)
OUTPUT_NAME = {"arfake": "arfake", "mlaad": "mlaad_ar"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(BUILDERS), required=True)
    ap.add_argument("--mapping", default=str(paths.CONFIGS_DIR / "data_mapping.yaml"))
    args = ap.parse_args()

    paths.ensure_dirs()
    mapping = load_config(args.mapping)
    df = BUILDERS[args.dataset](mapping)

    out_path = paths.MANIFESTS_DIR / f"{OUTPUT_NAME[args.dataset]}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[manifest] wrote {len(df)} rows -> {out_path}")
    print("[manifest] label counts:\n", df["label"].value_counts().to_string())
    if df["generator"].nunique() > 1:
        print("[manifest] generators:\n", df["generator"].value_counts().to_string())
    if df["dialect"].nunique() > 1:
        print("[manifest] dialects:\n", df["dialect"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
