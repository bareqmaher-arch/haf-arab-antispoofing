"""Table of the generators in ArFake and MLAAD-Arabic: counts, architecture and release year
(Reviewer 1, item 1). Joins manifest counts with the curated configs/generator_info.yaml.

    python -m src.data.generator_table

Writes paper/tables/generators.{csv,md,tex}. Generators with no metadata entry are listed with
blank fields and printed as a warning, so nothing is silently left out of the table.
"""
from __future__ import annotations

import sys

import pandas as pd
import yaml

from src import paths
from src.experiments.aggregate import _to_markdown

FIELDS = ["name", "family", "acoustic", "vocoder", "year", "ref"]


def lookup(gen: str, info: dict) -> dict:
    g = gen.lower().replace("_", "").replace("-", "").replace(" ", "")
    for key, meta in info.items():
        if key in g:
            return meta
    return {}


def main() -> int:
    info = yaml.safe_load((paths.CONFIGS_DIR / "generator_info.yaml").read_text(encoding="utf-8"))
    rows = []
    for ds in ("arfake", "mlaad_ar"):
        p = paths.MANIFESTS_DIR / f"{ds}.csv"
        if not p.exists():
            print(f"[gen-table] {p} missing, skipping {ds}")
            continue
        df = pd.read_csv(p)
        spoof = df[df["label"] == "spoof"]
        for gen, g in spoof.groupby("generator"):
            meta = lookup(str(gen), info)
            hours = g["duration_s"].sum(skipna=True) / 3600 if "duration_s" in g else float("nan")
            rows.append({"dataset": "ArFake" if ds == "arfake" else "MLAAD-Arabic",
                         "generator_id": gen, "n_utts": len(g),
                         "n_speakers": g["speaker"].nunique(), "hours": round(hours, 2),
                         **{f: meta.get(f, "") for f in FIELDS}})
    if not rows:
        print("ERROR: no manifests found.")
        return 1
    out = pd.DataFrame(rows).sort_values(["dataset", "year", "generator_id"], na_position="first")
    missing = out[out["name"] == ""]["generator_id"].tolist()
    if missing:
        print(f"[gen-table] WARNING: no metadata for {missing}; add them to "
              f"configs/generator_info.yaml")
    dst = paths.REPO_ROOT / "paper" / "tables"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "generators.csv", index=False)
    (dst / "generators.md").write_text(_to_markdown(out), encoding="utf-8")
    tex = out[["dataset", "name", "family", "vocoder", "year", "n_utts"]]
    (dst / "generators.tex").write_text(
        tex.to_latex(index=False, escape=True,
                     caption="Spoofing generators in ArFake and MLAAD-Arabic, ordered by release "
                             "year.", label="tab:generators"), encoding="utf-8")
    print(out.to_string(index=False))
    print(f"[gen-table] wrote {dst/'generators.md'} (+ .csv, .tex)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
