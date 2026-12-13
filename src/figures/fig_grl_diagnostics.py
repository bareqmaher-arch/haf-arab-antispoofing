"""Why does gradient reversal hurt? (Reviewer 2.) Two panels from training logs:

  (a) generator-adversary accuracy per epoch on training batches. Accuracy that stays far above
      chance means the reversed gradient never made the embedding generator-invariant; accuracy
      that falls while val EER rises means invariance was bought with spoof evidence.
  (b) held-out-generator EER versus GRL lambda, for tagged sweep runs
      (run_all --tag lam0.1 --set model.grl_lambda_generator=0.1 ...).

    python -m src.figures.fig_grl_diagnostics --split logo_fish-speech \
        --runs haf_arab=GRL-both crossattn_grl_gen=GRL-gen crossattn_grl_gen_spoofonly=GRL-gen(spoof-only) \
        --sweep crossattn_grl_gen_lam0.05=0.05 crossattn_grl_gen_lam0.1=0.1 crossattn_grl_gen=0.5
"""
from __future__ import annotations

import argparse
import json
import sys

from src import paths
from src.figures.results_io import parse_pairs, results_by_seed
from src.figures.style import PALETTE, apply_style, save


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", nargs="+", default=[], help="experiment=Label (panel a)")
    ap.add_argument("--sweep", nargs="*", default=[], help="experiment=lambda (panel b)")
    args = ap.parse_args()

    apply_style()
    n = 2 if args.sweep else 1
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 3.8), squeeze=False)
    ax = axes[0, 0]
    for i, (exp, lab) in enumerate(parse_pairs(args.runs)):
        h = paths.RUNS_DIR / f"{exp}_{args.split}" / "history.json"
        if not h.exists():
            print(f"[grl] {h} missing")
            continue
        hist = json.loads(h.read_text(encoding="utf-8"))
        ep = [r["epoch"] + 1 for r in hist if r.get("gen_adv_acc") is not None]
        acc = [100 * r["gen_adv_acc"] for r in hist if r.get("gen_adv_acc") is not None]
        if not acc:
            print(f"[grl] {exp}: no adversary accuracy logged (run predates this logging)")
            continue
        c = PALETTE[i % len(PALETTE)]
        ax.plot(ep, acc, color=c, label=f"{lab}: adversary acc.")
        ax.plot([r["epoch"] + 1 for r in hist], [100 * r["val_eer"] for r in hist], "--",
                color=c, alpha=0.7, label=f"{lab}: val EER")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("%")
    ax.set_title("(a) Generator adversary vs. validation EER")
    ax.legend(fontsize=7)

    if args.sweep:
        ax = axes[0, 1]
        pts = []
        for exp, lam in parse_pairs(args.sweep):
            runs = results_by_seed(exp)
            vals = [r[args.split]["eer"] for r in runs if args.split in r]
            if vals:
                pts.append((float(lam), 100 * sum(vals) / len(vals)))
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=PALETTE[1])
        ax.set_xscale("log")
        ax.set_xlabel("GRL λ (generator)")
        ax.set_ylabel(f"EER on {args.split} (%)")
        ax.set_title("(b) Held-out EER vs. reversal strength")
    save(fig, f"fig_grl_diagnostics_{args.split}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
