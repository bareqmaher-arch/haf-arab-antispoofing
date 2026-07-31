"""Run one config across all protocol splits (train + evaluate), collecting metrics.

    python -m src.experiments.run_all --config configs/haf_arab.yaml
    python -m src.experiments.run_all --config configs/xlsr_only.yaml --protocols in_domain,logo,lodo

Protocols are discovered from data/splits/. 'logo' expands to every logo_* split, 'lodo' to every
lodo_*; 'in_domain' and 'cross' map to their single splits. This is the main DESKTOP driver — it can
run for hours. Results land in results/<experiment>.json and are also printed as a table.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src import paths
from src.config import load_config


def discover_protocols(selector: str) -> list[str]:
    all_splits = sorted(p.stem for p in paths.SPLITS_DIR.glob("*.csv"))
    if selector == "all":
        groups = ["in_domain", "logo", "lodo", "cross"]
    elif selector == "fast":
        # story-check subset: in-domain + ONE logo + ONE lodo + cross
        first_logo = next((s for s in all_splits if s.startswith("logo_")), None)
        first_lodo = next((s for s in all_splits if s.startswith("lodo_")), None)
        groups = ["in_domain"] + [g for g in (first_logo, first_lodo) if g] + ["cross"]
    else:
        groups = [g.strip() for g in selector.split(",")]
    out = []
    for g in groups:
        if g in ("logo", "lodo"):
            out += [s for s in all_splits if s.startswith(g + "_")]
        elif g == "cross":
            out += [s for s in all_splits if s.startswith("cross_")]
        elif g in all_splits:
            out.append(g)
    # de-dup, preserve order
    seen, res = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            res.append(s)
    return res


def run_dir_for(experiment: str, split: str) -> Path:
    return paths.RUNS_DIR / f"{experiment}_{split}"


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--protocols", default="all",
                    help="all | fast (in_domain+1 logo+1 lodo+cross) | comma list "
                         "of in_domain,logo,lodo,cross or explicit split names")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke: cap train batches/epoch")
    ap.add_argument("--force", action="store_true", help="redo splits even if already evaluated")
    ap.add_argument("--allow-cpu", action="store_true", help="pass through to training (smoke only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp = cfg.get("experiment", Path(args.config).stem)
    protocols = discover_protocols(args.protocols)
    if not protocols:
        print("No protocol splits found. Run src.data.build_splits first.")
        return 1
    print(f"[run_all] experiment={exp}  protocols ({len(protocols)}): {protocols}")

    py = sys.executable
    results = {}
    t0 = time.time()
    total = len(protocols)
    for i, split in enumerate(protocols, 1):
        run_dir = run_dir_for(exp, split)
        eval_json = run_dir / f"eval_{split}.json"
        # RESUME: skip a split already fully evaluated (survives power loss / restarts).
        if eval_json.exists() and not args.force:
            print(f"\n[{i}/{total} {int(100*i/total)}%] {exp}/{split}: already done, skipping.")
            results[split] = json.loads(eval_json.read_text(encoding="utf-8"))
            results[split]["run_dir"] = str(run_dir)
            continue

        print(f"\n===== [{i}/{total} {int(100*i/total)}%] {exp} / {split} =====")
        train_cmd = [py, "-m", "src.training.train", "--config", args.config, "--split", split]
        if args.epochs:
            train_cmd += ["--epochs", str(args.epochs)]
        if args.limit:
            train_cmd += ["--limit", str(args.limit)]
        if args.force:
            train_cmd += ["--fresh"]
        if args.allow_cpu:
            train_cmd += ["--allow-cpu"]
        run(train_cmd)

        if not run_dir.exists():
            print(f"[run_all] WARNING: no run dir for {split}")
            continue
        run([py, "-m", "src.eval.evaluate", "--run-dir", str(run_dir), "--split", split,
             "--dump-embeddings"])
        if eval_json.exists():
            results[split] = json.loads(eval_json.read_text(encoding="utf-8"))
            results[split]["run_dir"] = str(run_dir)

    out_dir = paths.REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{exp}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[run_all] done in {(time.time()-t0)/60:.1f} min. wrote {out_path}")
    print(f"\n{'protocol':24s} {'EER':>8s} {'min_dcf':>8s} {'bal_acc':>8s}")
    for split, m in results.items():
        def f(x):
            return f"{x:.4f}" if isinstance(x, (int, float)) and x == x else "   n/a"
        print(f"{split:24s} {f(m.get('eer')):>8s} {f(m.get('min_dcf')):>8s} {f(m.get('bal_acc')):>8s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
