"""Export the protocol split manifests in a form other groups can actually use (Reviewer 1, item 5).

The internal split files (data/splits/<protocol>.csv) list utt_ids such as ``arfake_000123``. Those
ids come from the row order of our local metadata concat, so they mean nothing to anyone else. This
script writes a self-contained release under data/splits/release/:

    <protocol>.csv     dataset, rel_path, label, generator, dialect, speaker, split
    SUMMARY.csv        per protocol x split: #utts, #bona, #spoof, #speakers, generators, dialects
    CHECKSUMS.sha256   sha256 of every released csv
    README.md          column meanings and the speaker-disjointness check result

``rel_path`` is the audio path relative to the dataset root as distributed on Hugging Face, which
is the stable key. No audio is copied. Run after build_splits:

    python -m src.data.export_manifests
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

from src import paths

COLS = ["dataset", "rel_path", "label", "generator", "dialect", "speaker", "split"]
ROOTS = {"arfake": "ArFake", "mlaad_ar": "MLAAD", "arfake_codec": "ArFake_codec"}


def _rel(path: str, dataset: str) -> str:
    root = (paths.RAW_DIR / ROOTS.get(dataset, "")).resolve()
    p = Path(str(path))
    try:
        return p.resolve().relative_to(root).as_posix()
    except (ValueError, OSError):
        return p.name


def _speaker_overlap(df: pd.DataFrame) -> int:
    """Speakers that appear in test AND in train/dev, ignoring missing ids and the MLAAD side."""
    d = df[(df["dataset"] == "arfake") & (df["speaker"].astype(str) != "unknown")]
    test = set(d.loc[d["split"] == "test", "speaker"].astype(str))
    seen = set(d.loc[d["split"] != "test", "speaker"].astype(str))
    return len(test & seen)


def main() -> int:
    frames = [pd.read_csv(paths.MANIFESTS_DIR / f"{n}.csv")
              for n in ROOTS if (paths.MANIFESTS_DIR / f"{n}.csv").exists()]
    if not frames:
        print("ERROR: no manifests found. Run src.data.manifests first.")
        return 1
    man = pd.concat(frames, ignore_index=True).set_index("utt_id")
    man["rel_path"] = [_rel(f, d) for f, d in zip(man["filepath"], man["dataset"])]

    out = paths.SPLITS_DIR / "release"
    out.mkdir(parents=True, exist_ok=True)
    summary, checks, sums = [], [], []
    for f in sorted(paths.SPLITS_DIR.glob("*.csv")):
        sp = pd.read_csv(f)
        df = sp.join(man, on="utt_id", how="inner", rsuffix="_ds")
        df["split"] = sp.set_index("utt_id").loc[df["utt_id"], "split"].to_numpy()
        df = df[COLS].sort_values(["split", "dataset", "rel_path"])
        dst = out / f.name
        df.to_csv(dst, index=False, encoding="utf-8")
        sums.append(f"{hashlib.sha256(dst.read_bytes()).hexdigest()}  {dst.name}")
        overlap = _speaker_overlap(df)
        checks.append((f.stem, overlap, len(sp) - len(df)))
        for split, g in df.groupby("split"):
            summary.append({
                "protocol": f.stem, "split": split, "n_utts": len(g),
                "n_bona": int((g["label"] == "bona").sum()),
                "n_spoof": int((g["label"] == "spoof").sum()),
                "n_speakers": g["speaker"].nunique(),
                "generators": ";".join(sorted(g.loc[g["label"] == "spoof", "generator"]
                                              .astype(str).unique())),
                "dialects": ";".join(sorted(g["dialect"].astype(str).unique())),
            })
    pd.DataFrame(summary).to_csv(out / "SUMMARY.csv", index=False, encoding="utf-8")
    (out / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", encoding="utf-8")

    lines = ["# HAF-Arab protocol manifests", "",
             "One CSV per protocol. Columns: `dataset`, `rel_path` (audio path relative to the "
             "dataset root as distributed on Hugging Face), `label` (bona/spoof), `generator`, "
             "`dialect`, `speaker`, `split` (train/dev/test). No audio is included.", "",
             "`SUMMARY.csv` gives counts per protocol and split. `CHECKSUMS.sha256` lets you "
             "confirm you have the files used in the paper.", "",
             "| protocol | ArFake speakers shared between test and train/dev | ids not found |",
             "|---|---|---|"]
    lines += [f"| {p} | {o} | {m} |" for p, o, m in checks]
    lines += ["", "LODO protocols hold out a dialect, not speakers; zero overlap is expected for "
              "in_domain, logo_* and cross_* only if the source data has speaker labels."]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for p, o, m in checks:
        flag = "" if o == 0 else "   <-- speakers shared between test and train/dev"
        print(f"[release] {p:28s} overlap={o} missing={m}{flag}")
    print(f"[release] wrote {len(checks)} manifests to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
