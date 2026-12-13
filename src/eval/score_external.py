"""Score an EXTERNAL system's outputs on our protocols (Reviewer 1, item 4).

Use this to put published ASVspoof 5 / ASVspoof 2019 systems on the same test lists: run their
released checkpoint on the audio of a protocol's test side, save one score per file, then:

    python -m src.eval.score_external --scores aasist_scores.csv --protocol logo_fish-speech \
        --name AASIST-ASVspoof2019 [--higher-is-bonafide]

The scores CSV needs a ``score`` column and a key column: ``utt_id`` (our ids) or ``rel_path``
(path relative to the dataset root, as in data/splits/release/). Many anti-spoofing toolkits
output a bona-fide score (higher = more bona fide); pass --higher-is-bonafide to flip it.
Writes results/external/<name>.json with EER, min-DCF, speaker-bootstrap CI and per-generator EER,
in the same layout as run_all results, so aggregate/figures pick them up.
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from src import paths
from src.data.feature_dataset import _load_manifests
from src.eval.bootstrap import speaker_bootstrap
from src.eval.metrics import compute_eer, evaluate_scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--protocol", required=True, help="split name under data/splits/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--higher-is-bonafide", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    sc = pd.read_csv(args.scores)
    man = _load_manifests().reset_index()
    if "utt_id" not in sc.columns:
        if "rel_path" not in sc.columns:
            print("ERROR: scores CSV needs utt_id or rel_path")
            return 1
        from src.data.export_manifests import _rel
        man["rel_path"] = [_rel(f, d) for f, d in zip(man["filepath"], man["dataset"])]
        sc = sc.merge(man[["rel_path", "utt_id"]], on="rel_path", how="inner")

    sp = pd.read_csv(paths.SPLITS_DIR / f"{args.protocol}.csv")
    test = sp[sp["split"] == "test"].merge(man, on="utt_id").merge(sc[["utt_id", "score"]],
                                                                   on="utt_id")
    n_missing = int((sp["split"] == "test").sum() - len(test))
    if n_missing:
        print(f"[external] WARNING: {n_missing} test utterances have no score; they are left out")
    test["label"] = (test["label"] == "spoof").astype(int)
    if args.higher_is_bonafide:
        test["score"] = -test["score"]

    m = evaluate_scores(test["score"], test["label"])
    m["bootstrap"] = speaker_bootstrap(test, n_boot=args.n_boot)
    bona = test[test["label"] == 0]
    m["per_generator_eer"] = {
        g: compute_eer(pd.concat([bona, d])["score"], pd.concat([bona, d])["label"])[0]
        for g, d in test[test["label"] == 1].groupby("generator")}
    m["n_test"], m["n_missing"] = len(test), n_missing

    out = paths.REPO_ROOT / "results" / "external" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    allres[args.protocol] = m
    out.write_text(json.dumps(allres, indent=2), encoding="utf-8")
    print(f"[external] {args.name} on {args.protocol}: EER={100*m['eer']:.2f}%  "
          f"min-DCF={m['min_dcf']:.3f}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
