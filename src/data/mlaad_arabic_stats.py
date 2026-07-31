"""Compute the real size of the MLAAD Arabic subset (undocumented upstream).

This is a small but citable paper contribution: MLAAD publishes no per-language table. We report
#utterances, #TTS models/architectures, and total hours for language == 'ar'. Run on the desktop
after building the MLAAD manifest:

    python -m src.data.mlaad_arabic_stats

Durations: uses the manifest's duration_s if present; otherwise reads audio headers with soundfile
(fast — header only, does not decode samples).
"""
from __future__ import annotations

import sys

import pandas as pd

from src import paths


def audio_duration(path: str) -> float:
    import soundfile as sf
    try:
        info = sf.info(path)
        return info.frames / float(info.samplerate)
    except Exception:  # noqa: BLE001
        return float("nan")


def main() -> int:
    man = paths.MANIFESTS_DIR / "mlaad_ar.csv"
    if not man.exists():
        print(f"ERROR: {man} not found. Run: python -m src.data.manifests --dataset mlaad")
        return 1
    df = pd.read_csv(man)

    if df["duration_s"].isna().all():
        print(f"[stats] computing durations for {len(df)} files (headers only)...")
        df["duration_s"] = df["filepath"].map(audio_duration)

    total_h = df["duration_s"].sum(skipna=True) / 3600.0
    by_gen = df.groupby("generator").agg(
        n=("utt_id", "count"), hours=("duration_s", lambda s: s.sum(skipna=True) / 3600.0)
    ).sort_values("n", ascending=False)

    print("\n==== MLAAD Arabic subset ====")
    print(f"utterances : {len(df)}")
    print(f"generators : {df['generator'].nunique()}")
    print(f"total hours: {total_h:.2f}")
    print("\nper generator:\n", by_gen.to_string())

    out = paths.MANIFESTS_DIR / "mlaad_ar_stats.csv"
    by_gen.to_csv(out, encoding="utf-8")
    print(f"\n[stats] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
