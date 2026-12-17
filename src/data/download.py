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
import sys

from src import paths

# repo id -> (repo_type, local subdir under RAW_DIR)
REGISTRY = {
    "arfake": ("Mohammed01/ArFake", "dataset", "ArFake"),
    "mlaad": ("mueller91/MLAAD", "dataset", "MLAAD"),
}


def download_one(key: str, allow_patterns: list[str] | None,
                 max_workers: int = 2, backoff_s: int = 180) -> None:
    """Resumable snapshot download with 429 retry/backoff.

    ArFake is tens of thousands of tiny .wav files; each is a separate HTTP request. Free HF accounts
    are capped at ~1000 requests / 5 min, so a straight snapshot_download hits 429 within ~2 min.
    We catch 429, sleep to let the rolling window drain, then resume (already-cached files are
    skipped). Runs unattended until the whole repo is fetched.
    """
    import time

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    repo_id, repo_type, subdir = REGISTRY[key]
    local_dir = paths.RAW_DIR / subdir
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {key}: {repo_id} -> {local_dir}")

    attempt = 0
    while True:
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                max_workers=max_workers,
            )
            break
        except HfHubHTTPError as e:
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            if not is_429:
                raise
            attempt += 1
            print(f"[download] 429 rate-limited (retry #{attempt}); sleeping {backoff_s}s to drain "
                  f"the 5-min window, then resuming (cached files are skipped)...", flush=True)
            time.sleep(backoff_s)
    print(f"[download] done: {local_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["arfake", "mlaad", "all"], required=True)
    ap.add_argument("--allow-pattern", action="append", default=None,
                    help="glob(s) to restrict download, e.g. '*ar*' for MLAAD Arabic. Repeatable.")
    args = ap.parse_args()

    paths.ensure_dirs()
    keys = ["arfake", "mlaad"] if args.dataset == "all" else [args.dataset]
    for k in keys:
        download_one(k, args.allow_pattern)
    return 0


if __name__ == "__main__":
    sys.exit(main())
