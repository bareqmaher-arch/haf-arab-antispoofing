"""Mitigation study figure (Reviewer 1, item 2): EER on the held-out generator versus the number of
its utterances added to training (0 = plain LOGO), with and without codec augmentation.

    python -m src.figures.fig_mitigation --generator fish-speech \
        --experiments xlsr_only=XLSR whisper_only=Whisper crossattn_nogrl=HAF-Arab
"""
from __future__ import annotations

import argparse
import re
import sys

from src.experiments.aggregate import _seed_stats
from src.figures.results_io import parse_pairs, results_by_seed
from src.figures.style import PALETTE, apply_style, save


def curve(runs: list[dict], gen: str, codec: bool) -> list[tuple[int, float, float]]:
    base = f"logo_{gen}_codec" if codec else f"logo_{gen}"
    pat = re.compile(rf"^{re.escape(base)}(?:_fs(\d+))?$")
    shots = {}
    for r in runs:
        for split, m in r.items():
            mm = pat.match(split)
            if mm:
                shots.setdefault(int(mm.group(1) or 0), []).append(m["eer"])
    out = []
    for n, v in sorted(shots.items()):
        st = _seed_stats(v)
        out.append((n, 100 * st["mean"], 100 * st["ci95"] if st["ci95"] == st["ci95"] else 0.0))
    return out


def main() -> int:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True)
    ap.add_argument("--experiments", nargs="+", required=True)
    args = ap.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    any_pts = False
    for i, (exp, lab) in enumerate(parse_pairs(args.experiments)):
        runs = results_by_seed(exp)
        for codec, style in ((False, "o-"), (True, "s--")):
            pts = curve(runs, args.generator, codec)
            if not pts:
                continue
            any_pts = True
            # x = shots + 1 so the zero-shot point sits on a log axis
            ax.errorbar([p[0] + 1 for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        fmt=style, capsize=3, color=PALETTE[i % len(PALETTE)],
                        label=lab + (" + codec aug." if codec else ""))
    if not any_pts:
        print("No logo_<g>[_codec][_fs<N>] results found.")
        return 1
    ax.set_xscale("log")
    ax.set_xlabel(f"{args.generator} utterances in training (+1, log scale)")
    ax.set_ylabel(f"EER on held-out {args.generator} (%)")
    ax.set_title("Mitigating an unseen LLM-style generator")
    ax.legend(fontsize=8)
    save(fig, f"fig_mitigation_{args.generator}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
