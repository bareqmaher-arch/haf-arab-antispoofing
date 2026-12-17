"""Revision analysis: verified metrics, bootstrap CIs, seed statistics and paired comparisons.

Reads every runs/<run>/scores_<split>.csv and writes results/revision_analysis/:
  runs_metrics.csv   one row per (run, split): EER, min-DCF, 95% bootstrap CIs, check vs eval json
  seeds.csv          per (system, protocol): seeds, mean, sample std, 95% t-interval
  paired.csv         paired bootstrap of EER differences between systems on the same test set

Bootstrap: 1000 resamples. ArFake utterances are resampled by speaker cluster (bona fide and spoofed
utterances of a speaker move together). MLAAD utterances carry no usable speaker (the field is the
English source recording the TTS text came from), so they are resampled one by one. A resample
multiplies each utterance by how many times its cluster was drawn; EER/min-DCF are computed on the
weighted ROC (sklearn sample_weight), the same EER rule as src.eval.metrics.

    python -m src.revision.analyze [--manifests DIR] [--n-boot 1000]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src import paths

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_curve

from src.paths import REPO_ROOT

RUNS = REPO_ROOT / "runs"
OUT = REPO_ROOT / "results" / "revision_analysis"

SYSTEMS = {
    "xlsr_only": "XLSR-only", "whisper_only": "Whisper-only", "concat_fusion": "Concat fusion",
    "crossattn_nogrl": "HAF-Arab", "haf_arab": "HAF-Arab+GRL", "aasist_raw": "AASIST (raw)",
    "crossattn_grl_gen": "GRL generator-only", "crossattn_grl_dia": "GRL dialect-only",
    "grl_lam0p05": "GRL lambda=0.05", "grl_lam0p1": "GRL lambda=0.1", "grl_lam0p25": "GRL lambda=0.25",
}
CONFIG_RE = re.compile(r"^(%s)(?:_s(\d+))?_(.+)$" % "|".join(sorted(SYSTEMS, key=len, reverse=True)))


# ---------------------------------------------------------------- weighted ROC metrics
def wmetrics(scores, labels, w=None):
    """EER and min-DCF exactly as src.eval.metrics (sklearn roc_curve), with optional weights."""
    if w is not None:
        keep = w > 0
        scores, labels, w = scores[keep], labels[keep], w[keep]
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1, sample_weight=w)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return (fpr[i] + fnr[i]) / 2.0, float(np.min(0.5 * fnr + 0.5 * fpr) / 0.5)


def cluster_ids(utt, manifest_speaker):
    """Speaker cluster for ArFake, utterance for everything else."""
    spk = utt.map(manifest_speaker)
    is_ar = utt.str.startswith("arfake_") & spk.notna()
    return np.where(is_ar, "spk:" + spk.astype(str), "utt:" + utt)


def bootstrap_weights(clusters, n_boot, rng):
    codes, uniq = pd.factorize(pd.Series(clusters))
    k = len(uniq)
    draws = rng.integers(0, k, size=(n_boot, k))
    counts = np.stack([np.bincount(d, minlength=k) for d in draws])  # n_boot x k
    return counts[:, codes].astype(np.float64)  # n_boot x n_utt


# ---------------------------------------------------------------- run discovery
def parse_run(name: str):
    m = CONFIG_RE.match(name)
    if not m:
        return None
    return m.group(1), m.group(3)


def run_seed(d: Path) -> int:
    cfg = d / "config.yaml"
    if cfg.exists():
        return int(yaml.safe_load(cfg.read_text(encoding="utf-8")).get("seed", 1337))
    return 1337


def load_speakers(manifests: Path) -> dict:
    m = pd.read_csv(manifests / "arfake.csv", usecols=["utt_id", "speaker"])
    return dict(zip(m.utt_id, m.speaker))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default=str(paths.MANIFESTS_DIR))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    speakers = load_speakers(Path(args.manifests))

    rows, cache = [], {}
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        parsed = parse_run(d.name)
        if parsed is None:
            print(f"[skip] {d.name}")
            continue
        system, _ = parsed
        for f in sorted(d.glob("scores_*.csv")):
            split = f.stem[len("scores_"):]
            sc = pd.read_csv(f)
            x, y = sc.score.to_numpy(np.float64), sc.label.to_numpy(int)
            eer, dcf = wmetrics(x, y)
            ev = d / f"eval_{split}.json"
            eer_json = json.loads(ev.read_text())["eer"] if ev.exists() else np.nan
            clusters = cluster_ids(sc.utt_id, speakers)
            rng = np.random.default_rng(args.seed)  # same resamples for every run on a test set
            W = bootstrap_weights(clusters, args.n_boot, rng)
            bs = np.array([wmetrics(x, y, w) for w in W])
            rows.append(dict(
                run=d.name, system=system, seed=run_seed(d), split=split, n=len(sc),
                n_bona=int((sc.label == 0).sum()), n_spoof=int((sc.label == 1).sum()),
                n_clusters=len(set(clusters)),
                eer=eer, eer_lo=np.nanpercentile(bs[:, 0], 2.5), eer_hi=np.nanpercentile(bs[:, 0], 97.5),
                min_dcf=dcf, dcf_lo=np.nanpercentile(bs[:, 1], 2.5), dcf_hi=np.nanpercentile(bs[:, 1], 97.5),
                eer_json=eer_json, check=abs(eer - eer_json) < 1e-6 if not np.isnan(eer_json) else None,
            ))
            cache[(d.name, split)] = sc.set_index("utt_id")
            print(f"{d.name:55s} {split:32s} EER={100*eer:6.2f} [{100*rows[-1]['eer_lo']:.2f}, "
                  f"{100*rows[-1]['eer_hi']:.2f}]  json={100*eer_json:6.2f}")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "runs_metrics.csv", index=False)
    bad = R[R.check == False]  # noqa: E712
    print(f"\n[check] {len(R)} (run, split) pairs; {len(bad)} disagree with eval json")
    if len(bad):
        print(bad[["run", "split", "eer", "eer_json"]])

    # ------------------------------------------------------------ seed statistics
    S = R[~R.split.str.startswith("fewshot")].copy()
    seeds = []
    for (system, split), g in S.groupby(["system", "split"]):
        g = g.drop_duplicates("seed")
        v, c = 100 * g.eer.to_numpy(), g.min_dcf.to_numpy()
        n = len(v)
        t = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
        sd = v.std(ddof=1) if n > 1 else np.nan
        seeds.append(dict(system=system, split=split, n_seeds=n, seeds="/".join(map(str, g.seed)),
                          eers="/".join(f"{x:.2f}" for x in v), mean=v.mean(), sd=sd,
                          ci_half=t * sd / np.sqrt(n) if n > 1 else np.nan,
                          dcf_mean=c.mean(), dcf_sd=c.std(ddof=1) if n > 1 else np.nan,
                          boot_lo=100 * g.eer_lo.mean() if n == 1 else np.nan,
                          boot_hi=100 * g.eer_hi.mean() if n == 1 else np.nan))
    pd.DataFrame(seeds).to_csv(OUT / "seeds.csv", index=False)

    # ------------------------------------------------------------ paired bootstrap
    pairs = [("crossattn_nogrl", "whisper_only"), ("crossattn_nogrl", "concat_fusion"),
             ("concat_fusion", "whisper_only"), ("haf_arab", "crossattn_nogrl"),
             ("crossattn_nogrl", "xlsr_only"), ("aasist_raw", "crossattn_nogrl")]
    paired = []
    seed1 = R[R.seed == 1337]
    for a, b in pairs:
        for split in sorted(set(seed1[seed1.system == a].split) & set(seed1[seed1.system == b].split)):
            ra = seed1[(seed1.system == a) & (seed1.split == split)].run.iloc[0]
            rb = seed1[(seed1.system == b) & (seed1.split == split)].run.iloc[0]
            A, B = cache[(ra, split)], cache[(rb, split)]
            idx = A.index.intersection(B.index)
            A, B = A.loc[idx], B.loc[idx]
            clusters = cluster_ids(pd.Series(idx), speakers)
            W = bootstrap_weights(clusters, args.n_boot, np.random.default_rng(args.seed))
            xa, ya = A.score.to_numpy(np.float64), A.label.to_numpy(int)
            xb, yb = B.score.to_numpy(np.float64), B.label.to_numpy(int)
            ea, eb = wmetrics(xa, ya)[0], wmetrics(xb, yb)[0]
            diff = np.array([wmetrics(xa, ya, w)[0] - wmetrics(xb, yb, w)[0] for w in W]) * 100
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = 2 * min((diff >= 0).mean(), (diff <= 0).mean())
            paired.append(dict(a=a, b=b, split=split, eer_a=100 * ea, eer_b=100 * eb,
                               diff=100 * (ea - eb), lo=lo, hi=hi, p_boot=min(p, 1.0)))
    P = pd.DataFrame(paired)
    P.to_csv(OUT / "paired.csv", index=False)
    print("\n[paired, seed 1337] EER(a) - EER(b), percentage points, 95% CI")
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
