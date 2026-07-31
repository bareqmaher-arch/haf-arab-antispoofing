"""Download the gated datasets into the F: data root via the Hugging Face Hub.

Run on the DESKTOP (large downloads). Requires `huggingface-cli login` and that you have accepted
each dataset's conditions on its HF page first (see docs/SETUP.md).

    python -m src.data.download --dataset arfake
    python -m src.data.download --dataset mlaad
    python -m src.data.download --dataset all

Uses snapshot_download (resumable). ArFake ~18 GB; MLAAD is large — for MLAAD we allow an
`--allow-pattern` so you can fetch only the Arabic slice if the repo layout permits.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# ArFake has thousands of small files; the Xet backend requests a token per file and blows past the
# 1000-API-calls-per-5-min quota (HTTP 429). Force the plain-HTTP path, which makes far fewer calls.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# A throttled connection often exceeds the default 10s read timeout -> httpx.ReadTimeout crashes the
# whole run. Give each file more time.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

# Use the Rust-based accelerated downloader if installed (`pip install hf_transfer`). Auto-enabled
# only when importable.
try:
    import hf_transfer  # noqa: F401
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
except ImportError:
    pass

from src import paths

# repo id -> (repo_type, local subdir under RAW_DIR)
REGISTRY = {
    "arfake": ("Mohammed01/ArFake", "dataset", "ArFake"),
    "mlaad": ("mueller91/MLAAD", "dataset", "MLAAD"),
}


def download_one(key: str, allow_patterns: list[str] | None, workers: int = 16,
                 max_retries: int = 500) -> None:
    from huggingface_hub import snapshot_download

    repo_id, repo_type, subdir = REGISTRY[key]
    local_dir = paths.RAW_DIR / subdir
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {key}: {repo_id} -> {local_dir}  (parallel workers={workers})")

    # ArFake = ~54k tiny files -> the bottleneck is per-file overhead, not bandwidth. Download many
    # files concurrently. On a throttled link, individual reads time out and snapshot_download
    # raises; since every completed file is kept, we simply retry (it resumes) until it finishes.
    # This makes ONE launch self-heal through timeouts instead of you re-running it by hand.
    attempt = 0
    while True:
        attempt += 1
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                max_workers=workers,
            )
            print(f"[download] {key}: complete.")
            return
        except KeyboardInterrupt:
            print("\n[download] stopped by user.")
            raise
        except Exception as e:  # noqa: BLE001  (network timeouts, transient 5xx, etc.)
            if attempt >= max_retries:
                print(f"[download] giving up after {attempt} attempts: {type(e).__name__}: {e}")
                raise
            wait = min(30, 3 * attempt)
            print(f"[download] attempt {attempt} interrupted ({type(e).__name__}: {e}). "
                  f"Resuming in {wait}s — files already downloaded are kept.")
            time.sleep(wait)
    print(f"[download] done: {local_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["arfake", "mlaad", "all"], required=True)
    ap.add_argument("--allow-pattern", action="append", default=None,
                    help="glob(s) to restrict download, e.g. '*ar*' for MLAAD Arabic. Repeatable.")
    ap.add_argument("--workers", type=int, default=16,
                    help="parallel download workers (ArFake has ~54k tiny files; 16-32 is much faster)")
    args = ap.parse_args()

    paths.ensure_dirs()
    keys = ["arfake", "mlaad"] if args.dataset == "all" else [args.dataset]
    for k in keys:
        download_one(k, args.allow_pattern, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
