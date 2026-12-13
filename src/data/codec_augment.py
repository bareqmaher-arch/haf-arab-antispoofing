"""Codec augmentation for the mitigation study: transcode ArFake TRAINING audio through
lossy speech/music codecs and write the decoded copies as new utterances.

Why offline: the pipeline trains on cached frozen-front-end features, so waveform augmentation
cannot run inside the training loop. Instead we create the transcoded audio once, extract its
Whisper/XLSR features like any other manifest, and add the copies to the training side of
logo_<g>_codec splits (src.data.build_splits).

Each copy keeps the label, generator, dialect and speaker of its source, so speaker disjointness
is preserved. Copies are only made for utterances in the TRAIN part of in_domain.csv.

Codecs (ffmpeg must be on PATH):
    mp3_32k    MP3, 32 kbit/s           (lossy music codec, social media re-uploads)
    opus_12k   Opus, 12 kbit/s VoIP     (WhatsApp / WebRTC style)
    amrnb      AMR-NB 12.2 kbit/s, 8 kHz (mobile telephony; needs ffmpeg built with libopencore_amrnb)
    g711_mulaw G.711 mu-law, 8 kHz      (landline telephony)
Decoded audio is resampled back to 16 kHz mono PCM.

    python -m src.data.codec_augment --per-utt 1          # one random codec per training utterance
    python -m src.features.extract --model xlsr    --datasets arfake_codec
    python -m src.features.extract --model whisper --datasets arfake_codec
    python -m src.data.build_splits --mitigation-only --few-shot 10,50,200 --few-shot-gens fish-speech
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import paths

CODECS = {
    "mp3_32k": (["-c:a", "libmp3lame", "-b:a", "32k"], ".mp3"),
    "opus_12k": (["-c:a", "libopus", "-b:a", "12k", "-application", "voip"], ".ogg"),
    "amrnb": (["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], ".amr"),
    "g711_mulaw": (["-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw"], ".wav"),
}


def available_codecs() -> list[str]:
    """Codecs this ffmpeg build can encode."""
    try:
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    need = {"mp3_32k": "libmp3lame", "opus_12k": "libopus", "amrnb": "libopencore_amrnb",
            "g711_mulaw": "pcm_mulaw"}
    return [c for c, lib in need.items() if lib in enc]


def transcode(src: str, dst: Path, codec: str, sr: int = 16000) -> bool:
    args, ext = CODECS[codec]
    with tempfile.TemporaryDirectory() as td:
        mid = Path(td) / f"enc{ext}"
        enc = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, *args, str(mid)]
        dec = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(mid),
               "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(dst) + ".tmp.wav"]
        try:
            subprocess.run(enc, check=True)
            subprocess.run(dec, check=True)
        except subprocess.CalledProcessError:
            return False
    Path(str(dst) + ".tmp.wav").replace(dst)          # atomic: a power cut leaves no half file
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-utt", type=int, default=1,
                    help="codec copies per training utterance (random codecs without replacement)")
    ap.add_argument("--codecs", default="", help="comma list; default = all this ffmpeg supports")
    ap.add_argument("--limit", type=int, default=None, help="smoke: only the first N utterances")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg not found on PATH.")
        return 1
    codecs = [c.strip() for c in args.codecs.split(",") if c.strip()] or available_codecs()
    if not codecs:
        print("ERROR: none of the codecs is supported by this ffmpeg build.")
        return 1
    print(f"[codec] codecs: {codecs}")

    arf = pd.read_csv(paths.MANIFESTS_DIR / "arfake.csv")
    ind = pd.read_csv(paths.SPLITS_DIR / "in_domain.csv")
    train_ids = set(ind.loc[ind["split"] == "train", "utt_id"])
    src = arf[arf["utt_id"].isin(train_ids)].reset_index(drop=True)
    if args.limit:
        src = src.head(args.limit)

    out_dir = paths.RAW_DIR / "ArFake_codec"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    k = min(args.per_utt, len(codecs))
    rows, failed = [], 0
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **_):
            return x
    for r in tqdm(src.itertuples(index=False), total=len(src), unit="utt"):
        for codec in rng.choice(codecs, size=k, replace=False):
            utt = f"{r.utt_id}__{codec}"
            dst = out_dir / f"{utt}.wav"
            if not dst.exists() and not transcode(r.filepath, dst, codec):
                failed += 1
                continue
            rows.append({"utt_id": utt, "dataset": "arfake_codec", "filepath": str(dst),
                         "label": r.label, "generator": r.generator, "dialect": r.dialect,
                         "speaker": r.speaker, "split": "train", "duration_s": r.duration_s,
                         "source_utt": r.utt_id, "codec": codec})
    man = pd.DataFrame(rows)
    man.to_csv(paths.MANIFESTS_DIR / "arfake_codec.csv", index=False, encoding="utf-8")
    print(f"[codec] wrote {len(man)} copies ({failed} failed) -> "
          f"{paths.MANIFESTS_DIR / 'arfake_codec.csv'}")
    if len(man):
        print(man["codec"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
