"""Copy everything the laptop needs for the revision analysis onto the external drive.

    python -m src.revision.collect --dest "<output_dir>"

Copies (never moves, never deletes anything on the desktop):
  runs/**           without checkpoints (*.pt, *.tmp) -> scores_*.csv, eval_*.json, history.json,
                    embeddings_*.npy, config.yaml, vocab.json, summary.json
  data/splits/      the speaker-disjoint split definitions (for the public release, R1-5)
  manifests/        arfake.csv, mlaad_ar.csv (metadata only, no audio)
  results/          aggregated json
  src/, configs/    a snapshot of the desktop code, to compare with the laptop copy
  _desktop_info.txt git status/diff/log, pip freeze, nvidia-smi
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from src import paths

SKIP_SUFFIXES = {".pt", ".tmp", ".ckpt"}


def _copy_tree(src: Path, dst: Path, skip_suffixes=frozenset()) -> tuple[int, int]:
    n, size = 0, 0
    if not src.exists():
        print(f"[collect] (missing) {src}")
        return 0, 0
    for p in src.rglob("*"):
        if p.is_dir() or p.suffix in skip_suffixes or "__pycache__" in p.parts:
            continue
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size == p.stat().st_size:
            continue
        shutil.copy2(p, out)
        n += 1
        size += p.stat().st_size
    print(f"[collect] {src} -> {dst}: {n} files, {size / 1e6:.1f} MB")
    return n, size


def _sh(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=paths.REPO_ROOT, timeout=120)
        return r.stdout + r.stderr
    except Exception as e:  # noqa: BLE001
        return f"<failed: {e}>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    _copy_tree(paths.RUNS_DIR, dest / "runs", SKIP_SUFFIXES)
    _copy_tree(paths.SPLITS_DIR, dest / "data" / "splits")
    _copy_tree(paths.MANIFESTS_DIR, dest / "manifests")
    _copy_tree(paths.REPO_ROOT / "results", dest / "results")
    _copy_tree(paths.REPO_ROOT / "src", dest / "desktop_code" / "src")
    _copy_tree(paths.CONFIGS_DIR, dest / "desktop_code" / "configs")
    if (paths.REPO_ROOT / "paper").exists():
        for p in (paths.REPO_ROOT / "paper").rglob("*.py"):
            out = dest / "desktop_code" / "paper" / p.relative_to(paths.REPO_ROOT / "paper")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)

    info = [
        "== REPO_ROOT / DATA_ROOT", paths.describe(),
        "== git log -5", _sh(["git", "log", "--oneline", "-5"]),
        "== git status", _sh(["git", "status", "--short"]),
        "== git diff (stat)", _sh(["git", "diff", "--stat"]),
        "== git diff", _sh(["git", "diff"]),
        "== run dirs", "\n".join(sorted(p.name for p in paths.RUNS_DIR.iterdir() if p.is_dir()))
        if paths.RUNS_DIR.exists() else "<no runs dir>",
        "== pip freeze", _sh([sys.executable, "-m", "pip", "freeze"]),
        "== nvidia-smi", _sh(["nvidia-smi"]),
    ]
    (dest / "_desktop_info.txt").write_text("\n".join(info), encoding="utf-8")
    print(f"[collect] wrote {dest / '_desktop_info.txt'}")
    print("[collect] DONE. Nothing on the desktop was changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
