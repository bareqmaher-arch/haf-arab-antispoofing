"""Aggregate results/*.json (one per experiment) into paper tables.

Builds a summary table: rows = experiments, columns = in-domain EER, mean LOGO EER, mean LODO EER,
cross-dataset EER, and the generalization gap (mean LOGO/LODO - in-domain). Writes markdown + LaTeX
to paper/tables/. Run after run_all for each config:

    python -m src.experiments.aggregate

If extra seeds exist (results/seeds/<exp>_s<seed>.json, written by run_all --seeds), it also writes
paper/tables/seeds_ci.{csv,md,tex}: for every experiment x protocol, EER and min-DCF as
mean, std and a two-sided 95% Student-t interval over seeds, plus the speaker-bootstrap 95% CI of
the base-seed run. paper/tables/logo_per_generator.{csv,md,tex} gives the held-out-generator table
as "mean +/- CI half-width" (EER %).
"""
from __future__ import annotations

import json
import sys
from statistics import mean

import pandas as pd

from src import paths


def _to_markdown(df: pd.DataFrame) -> str:
    """Render a markdown table without the optional 'tabulate' dependency."""
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows]) + "\n"


def _mean_eer(results: dict, prefix: str) -> float:
    # mitigation splits (logo_<g>_fs<N>, logo_<g>_codec) are not part of the LOGO mean
    vals = [m["eer"] for s, m in results.items()
            if s.startswith(prefix) and "_fs" not in s and "_codec" not in s and isinstance(m.get("eer"), (int, float)) and m["eer"] == m["eer"]]
    return mean(vals) if vals else float("nan")


def _first_eer(results: dict, prefix: str) -> float:
    for s, m in results.items():
        if s.startswith(prefix) and isinstance(m.get("eer"), (int, float)):
            return m["eer"]
    return float("nan")


def _metric(m: dict, key: str) -> float:
    v = m.get(key)
    return float(v) if isinstance(v, (int, float)) and v == v else float("nan")


def _seed_stats(vals: list[float]) -> dict:
    """mean, sample std and 95% t half-width over seeds (NaNs dropped)."""
    import numpy as np
    from scipy import stats
    v = np.array([x for x in vals if x == x], dtype=float)
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan"), "n": 0}
    if n == 1:
        return {"mean": float(v[0]), "std": float("nan"), "ci95": float("nan"), "n": 1}
    sd = float(v.std(ddof=1))
    return {"mean": float(v.mean()), "std": sd,
            "ci95": float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)), "n": n}


def load_all_seeds(res_dir) -> dict:
    """{experiment: {seed_label: results_dict}} for base results and results/seeds/."""
    import re
    out: dict = {}
    for f in sorted(res_dir.glob("*.json")):
        out.setdefault(f.stem, {})["base"] = json.loads(f.read_text(encoding="utf-8"))
    seed_dir = res_dir / "seeds"
    if seed_dir.exists():
        for f in sorted(seed_dir.glob("*_s*.json")):
            m = re.match(r"(.+)_s(\d+)$", f.stem)
            if m:
                out.setdefault(m.group(1), {})[f"s{m.group(2)}"] = json.loads(
                    f.read_text(encoding="utf-8"))
    return out


def seed_table(all_res: dict) -> pd.DataFrame:
    rows = []
    for exp, by_seed in sorted(all_res.items()):
        splits = sorted({s for r in by_seed.values() for s in r})
        # protocol means are computed per seed first, then summarised across seeds
        derived = {"LOGO_mean": "logo_", "LODO_mean": "lodo_"}
        for name in splits + list(derived):
            if name in derived:
                pre = derived[name]
                eer = [_mean_eer(r, pre) for r in by_seed.values()]
                dcf = [mean([_metric(m, "min_dcf") for s, m in r.items() if s.startswith(pre)
                             and "_fs" not in s and "_codec" not in s] or [float("nan")])
                       for r in by_seed.values()]
                boot = {}
            else:
                eer = [_metric(r[name], "eer") for r in by_seed.values() if name in r]
                dcf = [_metric(r[name], "min_dcf") for r in by_seed.values() if name in r]
                boot = by_seed.get("base", {}).get(name, {}).get("bootstrap", {})
            if not any(x == x for x in eer):
                continue
            se, sd = _seed_stats(eer), _seed_stats(dcf)
            rows.append({
                "experiment": exp, "protocol": name, "n_seeds": se["n"],
                "EER_mean": se["mean"], "EER_std": se["std"], "EER_ci95": se["ci95"],
                "minDCF_mean": sd["mean"], "minDCF_std": sd["std"], "minDCF_ci95": sd["ci95"],
                "EER_spk_ci_lo": (boot.get("eer_ci") or [float("nan")] * 2)[0],
                "EER_spk_ci_hi": (boot.get("eer_ci") or [float("nan")] * 2)[1],
            })
    return pd.DataFrame(rows)


def logo_generator_table(seed_df: pd.DataFrame) -> pd.DataFrame:
    sub = seed_df[seed_df["protocol"].str.startswith("logo_")
                  & ~seed_df["protocol"].str.contains("_fs|_codec")].copy()
    if sub.empty:
        return sub

    def cell(r):
        if r["n_seeds"] > 1 and r["EER_ci95"] == r["EER_ci95"]:
            return f"{100*r['EER_mean']:.2f} ± {100*r['EER_ci95']:.2f}"
        return f"{100*r['EER_mean']:.2f}"
    sub["cell"] = sub.apply(cell, axis=1)
    sub["generator"] = sub["protocol"].str[len("logo_"):]
    return sub.pivot(index="experiment", columns="generator", values="cell").reset_index()


def write_seed_tables(all_res: dict, out) -> None:
    df = seed_table(all_res)
    if df.empty:
        return
    df.to_csv(out / "seeds_ci.csv", index=False)
    (out / "seeds_ci.md").write_text(_to_markdown(df), encoding="utf-8")
    view = df[["experiment", "protocol", "n_seeds"]].copy()
    view["EER (%)"] = [f"{100*m:.2f} ± {100*c:.2f}" if c == c else f"{100*m:.2f}"
                       for m, c in zip(df["EER_mean"], df["EER_ci95"])]
    view["minDCF"] = [f"{m:.3f} ± {c:.3f}" if c == c else f"{m:.3f}"
                      for m, c in zip(df["minDCF_mean"], df["minDCF_ci95"])]
    (out / "seeds_ci.tex").write_text(
        view.to_latex(index=False, escape=True,
                      caption="EER and min-DCF as mean $\\pm$ 95\\% Student-$t$ half-width over "
                              "training seeds.", label="tab:seeds_ci"), encoding="utf-8")
    gen = logo_generator_table(df)
    if not gen.empty:
        gen.to_csv(out / "logo_per_generator.csv", index=False)
        (out / "logo_per_generator.md").write_text(_to_markdown(gen), encoding="utf-8")
        (out / "logo_per_generator.tex").write_text(
            gen.to_latex(index=False, escape=True,
                         caption="Leave-one-generator-out EER (\\%) per held-out generator, "
                                 "mean $\\pm$ 95\\% CI over seeds.",
                         label="tab:logo_per_generator"), encoding="utf-8")
    n_multi = int((df["n_seeds"] > 1).sum())
    print(f"[aggregate] seed table: {len(df)} rows ({n_multi} with >1 seed) -> {out/'seeds_ci.md'}")


def main() -> int:
    res_dir = paths.REPO_ROOT / "results"
    files = sorted(res_dir.glob("*.json")) if res_dir.exists() else []
    if not files:
        print("No results/*.json found. Run src.experiments.run_all first.")
        return 1

    rows = []
    for f in files:
        results = json.loads(f.read_text(encoding="utf-8"))
        indom = _first_eer(results, "in_domain")
        logo = _mean_eer(results, "logo_")
        lodo = _mean_eer(results, "lodo_")
        cross = _first_eer(results, "cross_")
        gap = mean([x for x in (logo, lodo) if x == x]) - indom if indom == indom else float("nan")
        rows.append({
            "experiment": f.stem,
            "in_domain_EER": indom,
            "LOGO_EER": logo,
            "LODO_EER": lodo,
            "cross_EER": cross,
            "gen_gap": gap,
        })

    df = pd.DataFrame(rows).sort_values("experiment")
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\n==== HAF-Arab results summary (EER) ====")
    print(df.to_string(index=False))

    out = paths.REPO_ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(_to_markdown(df), encoding="utf-8")
    (out / "summary.tex").write_text(
        df.to_latex(index=False, float_format="%.4f",
                    caption="Cross-generator (LOGO), cross-dialect (LODO) and cross-dataset "
                            "generalization (EER). Lower is better.",
                    label="tab:summary"), encoding="utf-8")
    print(f"\n[aggregate] wrote {out/'summary.md'}, summary.tex, summary.csv")
    write_seed_tables(load_all_seeds(res_dir), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
