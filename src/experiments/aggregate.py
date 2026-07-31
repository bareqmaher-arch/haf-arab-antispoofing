"""Aggregate results/*.json (one per experiment) into paper tables.

Builds a summary table: rows = experiments, columns = in-domain EER, mean LOGO EER, mean LODO EER,
cross-dataset EER, and the generalization gap (mean LOGO/LODO - in-domain). Writes markdown + LaTeX
to paper/tables/. Run after run_all for each config:

    python -m src.experiments.aggregate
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
    vals = [m["eer"] for s, m in results.items()
            if s.startswith(prefix) and isinstance(m.get("eer"), (int, float)) and m["eer"] == m["eer"]]
    return mean(vals) if vals else float("nan")


def _first_eer(results: dict, prefix: str) -> float:
    for s, m in results.items():
        if s.startswith(prefix) and isinstance(m.get("eer"), (int, float)):
            return m["eer"]
    return float("nan")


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
    return 0


if __name__ == "__main__":
    sys.exit(main())
