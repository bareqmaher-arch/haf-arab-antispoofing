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
    return pd.read_csv(p)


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
    root = paths.RAW_DIR / "ArFake"
    cfg = mapping["arfake"]
    tables = _find_tables(root, cfg.get("metadata_glob", "**/*.csv"))
    if not tables:
        raise FileNotFoundError(f"No metadata table found under {root}. Run inspect_dataset first.")
    df = pd.concat([_read_table(t) for t in tables], ignore_index=True)

    cand = cfg["candidates"]
    col_file = _first_present(df, cand["filepath"])
    col_lab = _first_present(df, cand["label"])
    col_gen = _first_present(df, cand["generator"])
    col_dia = _first_present(df, cand["dialect"])
    col_spk = _first_present(df, cand["speaker"])
    col_spl = _first_present(df, cand["split"])
    if col_file is None:
        raise KeyError(f"Could not find a filepath column in {list(df.columns)}. "
                       f"Update configs/data_mapping.yaml.")

    bona = {str(v).lower() for v in cfg.get("bona_values", [])}
    real_gen = {"", "nan", "none", "bonafide", "bona-fide", "bona_fide", "real", "genuine", "human"}

    def norm_label(row) -> str:
        # Priority 1: explicit label column.
        if col_lab:
            lab = str(row.get(col_lab, "")).strip().lower()
            if lab != "" and lab != "nan":
                return "bona" if lab in bona else "spoof"
        # Priority 2: infer from generator column (real/empty generator => bona-fide).
        if col_gen:
            gen = str(row.get(col_gen, "")).strip().lower()
            return "bona" if gen in real_gen else "spoof"
        # Fallback: cannot determine -> spoof (conservative; flagged in inspection).
        return "spoof"

    out = pd.DataFrame()
    out["filepath"] = [_resolve_path(root, x) for x in df[col_file]]
    out["label"] = df.apply(norm_label, axis=1)
    out["generator"] = (df[col_gen].astype(str) if col_gen else "unknown")
    out.loc[out["label"] == "bona", "generator"] = "bonafide"
    out["dialect"] = (df[col_dia].astype(str) if col_dia else "unknown")
    out["speaker"] = (df[col_spk].astype(str) if col_spk else "unknown")
    out["split"] = (df[col_spl].astype(str).str.lower() if col_spl else "unknown")
    out["dataset"] = "arfake"
    out["duration_s"] = float("nan")
    out["utt_id"] = ["arfake_%06d" % i for i in range(len(out))]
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(BUILDERS), required=True)
    ap.add_argument("--mapping", default=str(paths.CONFIGS_DIR / "data_mapping.yaml"))
    args = ap.parse_args()

    paths.ensure_dirs()
    mapping = load_config(args.mapping)
    df = BUILDERS[args.dataset](mapping)

    out_path = paths.MANIFESTS_DIR / f"{args.dataset}.csv"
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
