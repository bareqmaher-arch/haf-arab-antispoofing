r"""Inspect a downloaded dataset's on-disk structure and metadata files.

We do NOT hardcode assumptions about ArFake/MLAAD column names. Run this AFTER download to see the
real layout, then finalize the field mapping in configs/data_mapping.yaml before building manifests.

    python -m src.data.inspect_dataset --dataset arfake
    python -m src.data.inspect_dataset --path "<HAF_DATA_ROOT>/raw/ArFake"
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from src import paths

SUBDIRS = {"arfake": "ArFake", "mlaad": "MLAAD"}


def tree(root: Path, max_depth: int = 3, max_entries: int = 40) -> None:
    print(f"\n== directory tree (depth {max_depth}) under {root} ==")
    root = Path(root)
    for p in sorted(root.rglob("*"))[:2000]:
        rel = p.relative_to(root)
        depth = len(rel.parts)
        if depth > max_depth:
            continue
        indent = "  " * (depth - 1)
        kind = "/" if p.is_dir() else ""
        print(f"{indent}{rel.parts[-1]}{kind}")


def audio_counts(root: Path) -> None:
    exts = Counter(p.suffix.lower() for p in root.rglob("*") if p.is_file())
    print("\n== file extensions ==")
    for ext, n in exts.most_common(20):
        print(f"  {ext or '<none>':8s} {n}")


def peek_tables(root: Path) -> None:
    import pandas as pd

    tables = [p for p in root.rglob("*") if p.suffix.lower() in (".csv", ".tsv", ".parquet", ".json")]
    print(f"\n== metadata tables found: {len(tables)} ==")
    for t in tables[:12]:
        print(f"\n-- {t.relative_to(root)} --")
        try:
            if t.suffix.lower() == ".parquet":
                df = pd.read_parquet(t)
            elif t.suffix.lower() == ".json":
                df = pd.read_json(t, lines=t.stat().st_size > 1_000_000)
            else:
                df = pd.read_csv(t, sep="\t" if t.suffix.lower() == ".tsv" else ",", nrows=2000)
        except Exception as e:  # noqa: BLE001
            print(f"   (could not read: {e})")
            continue
        print("   columns:", list(df.columns))
        print("   rows (sampled):", len(df))
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(df.head(3).to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(SUBDIRS))
    ap.add_argument("--path")
    ap.add_argument("--max-depth", type=int, default=3)
    args = ap.parse_args()

    root = Path(args.path) if args.path else paths.RAW_DIR / SUBDIRS[args.dataset]
    if not root.exists():
        print(f"ERROR: {root} does not exist. Download first.")
        return 1
    tree(root, args.max_depth)
    audio_counts(root)
    peek_tables(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
