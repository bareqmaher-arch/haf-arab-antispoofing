"""Generate a tiny SYNTHETIC dataset (random features) to smoke-test the whole local pipeline
without the real gated datasets or heavy compute. Writes under the current HAF_DATA_ROOT, so point
that at a scratch dir first, e.g.:

    HAF_DATA_ROOT=.../scratch/haf_fixture python -m src.checks.make_fixture
    HAF_DATA_ROOT=.../scratch/haf_fixture python -m src.data.build_splits
    HAF_DATA_ROOT=.../scratch/haf_fixture python -m src.training.train \
        --config configs/haf_arab.yaml --split in_domain --epochs 1 --limit 3

This is for CI/plumbing validation only — the numbers are meaningless (random features).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import paths
from src.config import load_config

GENERATORS = ["XTTSv2", "FishSpeech", "VITS"]
DIALECTS = ["egypt", "jordan", "morocco"]


def main() -> int:
    cfg = load_config(paths.CONFIGS_DIR / "haf_arab.yaml")
    T = cfg["features"]["num_frames"]
    wd = cfg["frontends"]["whisper"]["dim"]
    xd = cfg["frontends"]["xlsr"]["dim"]
    paths.ensure_dirs()
    rng = np.random.default_rng(0)

    rows = []
    n_spk = 12
    for s in range(n_spk):
        dialect = DIALECTS[s % len(DIALECTS)]
        # each speaker: 1 bona + 1 per generator
        entries = [("bona", "bonafide")] + [("spoof", g) for g in GENERATORS]
        for label, gen in entries:
            rows.append({"dataset": "arfake", "label": label, "generator": gen,
                         "dialect": dialect, "speaker": f"spk{s:02d}", "split": "unknown",
                         "duration_s": 4.0})
    df = pd.DataFrame(rows)
    df.insert(0, "utt_id", [f"arfake_{i:06d}" for i in range(len(df))])
    df["filepath"] = "SYNTHETIC"
    df = df[["utt_id", "dataset", "filepath", "label", "generator", "dialect", "speaker",
             "split", "duration_s"]]
    df.to_csv(paths.MANIFESTS_DIR / "arfake.csv", index=False, encoding="utf-8")

    # a tiny mlaad_ar manifest for cross-dataset plumbing
    mrows = [{"utt_id": f"mlaad_{i:06d}", "dataset": "mlaad_ar", "filepath": "SYNTHETIC",
              "label": "spoof", "generator": "some_tts", "dialect": "msa",
              "speaker": f"orig{i}", "split": "test", "duration_s": 4.0} for i in range(8)]
    pd.DataFrame(mrows).to_csv(paths.MANIFESTS_DIR / "mlaad_ar.csv", index=False, encoding="utf-8")

    # random cached features for every utt
    for model, d in (("whisper", wd), ("xlsr", xd)):
        out_dir = paths.FEATURES_DIR / model
        out_dir.mkdir(parents=True, exist_ok=True)
        for utt in list(df["utt_id"]) + [m["utt_id"] for m in mrows]:
            f = rng.standard_normal((T, d)).astype(np.float16)
            np.save(out_dir / f"{utt}.npy", f)

    print(f"[fixture] wrote {len(df)} arfake + {len(mrows)} mlaad utts and features "
          f"under {paths.DATA_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
