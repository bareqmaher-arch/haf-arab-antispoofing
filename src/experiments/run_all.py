"""Run one config across all protocol splits (train + evaluate), collecting metrics.

    python -m src.experiments.run_all --config configs/haf_arab.yaml
    python -m src.experiments.run_all --config configs/xlsr_only.yaml --protocols in_domain,logo,lodo

Protocols are discovered from data/splits/. 'logo' expands to every logo_* split, 'lodo' to every
lodo_*; 'in_domain' and 'cross' map to their single splits. This is the main DESKTOP driver — it can
run for hours. Results land in results/<experiment>.json and are also printed as a table.

Revision additions:
    --seeds 1337,2024,7     one full pass per seed; extra seeds go to results/seeds/<exp>_s<seed>.json
    --set k=v ... --tag T   config overrides under a new experiment name (e.g. GRL lambda sweep)
    'fewshot' / 'codec'     protocol groups for the mitigation study (logo_<g>_fs<N>, logo_<g>_codec)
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
    def is_mitigation(name: str) -> bool:
        return "_fs" in name or name.endswith("_codec") or "_codec_fs" in name

    if selector == "all":
        groups = ["in_domain", "logo", "lodo", "cross"]
    elif selector == "fast":
        # story-check subset: in-domain + ONE logo + ONE lodo + cross
        first_logo = next((s for s in all_splits if s.startswith("logo_") and not is_mitigation(s)),
                          None)
        first_lodo = next((s for s in all_splits if s.startswith("lodo_")), None)
        groups = ["in_domain"] + [g for g in (first_logo, first_lodo) if g] + ["cross"]
    else:
        groups = [g.strip() for g in selector.split(",")]
    out = []
    for g in groups:
        if g in ("logo", "lodo"):
            out += [s for s in all_splits if s.startswith(g + "_") and not is_mitigation(s)]
        elif g == "fewshot":
            out += [s for s in all_splits if s.startswith("logo_") and "_fs" in s]
        elif g == "codec":
            out += [s for s in all_splits if s.startswith("logo_") and "_codec" in s]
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


def run_dir_for(experiment: str, split: str, seed: int, base_seed: int) -> Path:
    from src.training.train import run_dir_name
    return paths.RUNS_DIR / run_dir_name(experiment, split, seed, base_seed)


def results_path(experiment: str, seed: int, base_seed: int) -> Path:
    root = paths.REPO_ROOT / "results"
    if seed == base_seed:
        return root / f"{experiment}.json"
    return root / "seeds" / f"{experiment}_s{seed}.json"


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
    ap.add_argument("--seeds", default=None,
                    help="comma list of seeds, e.g. 1337,2024,7 (default: config seed only)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config overrides passed to training, e.g. model.grl_lambda_generator=0.1")
    ap.add_argument("--tag", default=None, help="experiment-name suffix for override runs")
    args = ap.parse_args()

    from src.training.train import experiment_name
    cfg = load_config(args.config, overrides=args.set)
    base_seed = cfg.get("seed", 1337)
    exp = experiment_name(cfg, args.config, args.tag)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [base_seed]
    protocols = discover_protocols(args.protocols)
    if not protocols:
        print("No protocol splits found. Run src.data.build_splits first.")
        return 1
    print(f"[run_all] experiment={exp}  seeds={seeds}  protocols ({len(protocols)}): {protocols}")

    for seed in seeds:
        rc = run_one_seed(args, exp, seed, base_seed, protocols)
        if rc:
            return rc
    return 0


def run_one_seed(args, exp: str, seed: int, base_seed: int, protocols: list[str]) -> int:
    py = sys.executable
    out_path = results_path(exp, seed, base_seed)
    # keep results of splits run earlier with other --protocols selections
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0 = time.time()
    total = len(protocols)
    for i, split in enumerate(protocols, 1):
        run_dir = run_dir_for(exp, split, seed, base_seed)
        eval_json = run_dir / f"eval_{split}.json"
        # RESUME: skip a split already fully evaluated (survives power loss / restarts).
        if eval_json.exists() and not args.force:
            print(f"\n[{i}/{total} {int(100*i/total)}%] {exp}/{split}: already done, skipping.")
            results[split] = json.loads(eval_json.read_text(encoding="utf-8"))
            results[split]["run_dir"] = str(run_dir)
            results[split]["seed"] = seed
            continue

        print(f"\n===== [{i}/{total} {int(100*i/total)}%] {exp} / {split} / seed {seed} =====")
        train_cmd = [py, "-m", "src.training.train", "--config", args.config, "--split", split,
                     "--seed", str(seed)]
        if args.set:
            train_cmd += ["--set", *args.set]
        if args.tag:
            train_cmd += ["--tag", args.tag]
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
            results[split]["seed"] = seed

    out_path.parent.mkdir(parents=True, exist_ok=True)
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
