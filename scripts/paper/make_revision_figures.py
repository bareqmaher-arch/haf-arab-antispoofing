r"""Revision figures (IJCDS #1571339793), drawn from the real run artefacts in ..\..\runs and the
analysis tables in results/revision_analysis (python -m src.revision.analyze / probe).

Same house palette and semantics as make_figures_ijcds.py, extended for the two new systems:
    XLSR-only slate, Whisper-only olive, HAF-Arab blue, HAF-Arab+GRL red (as before)
    Concat fusion  teal   - the fusion ablation (two streams, no attention)
    AASIST (raw)   plum   - the external raw-waveform baseline
Writes PDF + PNG into ./figures.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_curve

HERE = pathlib.Path(__file__).parent
REPO = HERE.parent.parent
RUNS = REPO / "runs"
ANA = REPO / "results" / "revision_analysis"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTE = "#1A202C", "#6E7A8A"
FAST, SAFE, GUARD = "#CD3E36", "#2874BA", "#687C3A"
AMBER, PLUM, TEAL, SLATE = "#E99E2C", "#84489E", "#1F8C8C", "#3A4A62"
RULE = "#CED2D8"

NAME = {"xlsr_only": "XLSR-only", "whisper_only": "Whisper-only", "concat_fusion": "Concat fusion",
        "crossattn_nogrl": "HAF-Arab", "haf_arab": "HAF-Arab+GRL", "aasist_raw": "AASIST (raw)"}
COL = {"xlsr_only": SLATE, "whisper_only": GUARD, "concat_fusion": TEAL,
       "crossattn_nogrl": SAFE, "haf_arab": FAST, "aasist_raw": PLUM}
MAIN5 = ["xlsr_only", "whisper_only", "concat_fusion", "crossattn_nogrl", "haf_arab"]
PROTO = {"in_domain": "In-domain", "logo_ArTST": "LOGO: ArTST", "logo_VITS": "LOGO: VITS",
         "logo_XTTS2": "LOGO: XTTS2", "logo_fish-speech-new": "LOGO: fish-speech",
         "cross_arfake2mlaad": "Cross-corpus"}
DIALECTS = ["Algeria", "Egypt", "Jordan", "Mauritania", "Morocco", "Palestine", "UAE", "Yemen"]

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.linewidth": 0.7,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "grid.color": RULE, "grid.linewidth": 0.5,
})
COLW, FULLW = 3.30, 6.90

M = pd.read_csv(ANA / "runs_metrics.csv")
SEEDS = pd.read_csv(ANA / "seeds.csv")
PROBES = pd.read_csv(ANA / "probes.csv")


def leg(ax, **kw):
    kw.setdefault("handlelength", 1.4); kw.setdefault("handletextpad", 0.4)
    kw.setdefault("borderpad", 0.35); kw.setdefault("labelspacing", 0.32)
    return ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, **kw)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    plt.close(fig)
    print("wrote", stem)


def one(system, split, seed=1337):
    r = M[(M.system == system) & (M.split == split) & (M.seed == seed)]
    return r.iloc[0] if len(r) else None


def seed_row(system, split):
    r = SEEDS[(SEEDS.system == system) & (SEEDS.split == split)]
    return r.iloc[0] if len(r) else None


# ===========================================================================
# 1. Fusion ablation over three seeds (R2 fusion ablation, R1-3 seeds)
# ===========================================================================
def fig_fusion_seeds():
    protos = ["cross_arfake2mlaad", "logo_ArTST", "logo_XTTS2", "logo_fish-speech-new"]
    fig, axes = plt.subplots(1, 4, figsize=(FULLW, 2.05))
    for ax, p in zip(axes, protos):
        for i, s in enumerate(MAIN5):
            r = seed_row(s, p)
            vals = np.array([float(v) for v in r.eers.split("/")])
            ax.bar(i, vals.mean(), 0.72, color=COL[s], zorder=2)
            ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1), color=INK, lw=0.9, capsize=2.5, zorder=3)
            ax.scatter(np.full(len(vals), i) + np.array([-0.17, 0, 0.17])[:len(vals)], vals, s=9,
                       facecolor="white", edgecolor=INK, linewidth=0.5, zorder=4)
        ax.set_xticks([])
        ax.spines["bottom"].set_color(RULE)
        ax.set_title(PROTO[p], color=INK)
        ax.grid(axis="y", ls=":", alpha=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("EER (%), 3 seeds")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[s]) for s in MAIN5]
    fig.legend(handles, [NAME[s] for s in MAIN5], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.14), handlelength=1.0)
    save(fig, "fig_fusion_seeds")


# ===========================================================================
# 2. Few-shot recovery on fish-speech (R1-2)
# ===========================================================================
def fig_fewshot():
    ks = [0, 10, 50, 200, 1000]
    xs = [3, 10, 50, 200, 1000]  # k=0 drawn at 3 on the log axis, labelled 0
    fig, ax = plt.subplots(figsize=(COLW, 2.25))
    for s in ["whisper_only", "crossattn_nogrl"]:
        e, lo, hi = [], [], []
        for k in ks:
            r = one(s, "logo_fish-speech-new") if k == 0 else one(s, f"fewshot_fish-speech-new_k{k}")
            e.append(100 * r.eer); lo.append(100 * r.eer_lo); hi.append(100 * r.eer_hi)
        ax.fill_between(xs, lo, hi, color=COL[s], alpha=0.18, lw=0)
        ax.plot(xs, e, "o-", color=COL[s], lw=1.4, ms=3.5, label=NAME[s])
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("fish-speech utterances added to training ($k$)")
    ax.set_ylabel("EER, unseen fish-speech speakers (%)", fontsize=7.5)
    ax.set_ylim(0, 55); ax.grid(ls=":", alpha=0.8)
    leg(ax, loc="upper right")
    save(fig, "fig_fewshot")


# ===========================================================================
# 3. Why GRL fails: EER vs lambda, and what a linear probe still recovers (R2)
# ===========================================================================
def fig_grl():
    lam = [0, 0.05, 0.1, 0.25, 0.5]
    cfg = ["crossattn_nogrl", "grl_lam0p05", "grl_lam0p1", "grl_lam0p25", "haf_arab"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULLW, 2.25))
    for split, c, mk in [("cross_arfake2mlaad", SAFE, "o"), ("logo_XTTS2", FAST, "s"),
                         ("logo_ArTST", SLATE, "^")]:
        e = [100 * one(x, split).eer for x in cfg]
        a1.plot(range(5), e, marker=mk, color=c, lw=1.3, ms=3.8, label=PROTO[split])
    a1.set_xticks(range(5)); a1.set_xticklabels([str(l) for l in lam])
    a1.set_xlabel("GRL strength $\\lambda$ (both heads)"); a1.set_ylabel("EER (%)")
    a1.set_title("(a) Detection error against $\\lambda$", color=INK)
    a1.grid(ls=":", alpha=0.8); leg(a1, loc="upper left")

    P = PROBES[PROBES.split == "cross_arfake2mlaad"].set_index("config")
    dia = [100 * P.loc[x, "dia_bacc"] for x in cfg]
    gen = [100 * P.loc[x, "gen_bacc"] for x in cfg]
    a2.plot(range(5), dia, "o-", color=PLUM, lw=1.3, ms=3.8, label="dialect (8 classes)")
    a2.plot(range(5), gen, "s-", color=AMBER, lw=1.3, ms=3.8, label="unseen generator (7 classes)")
    a2.axhline(12.5, ls="--", lw=0.8, color=PLUM, alpha=0.6)
    a2.axhline(100 / 7, ls=":", lw=0.8, color=AMBER, alpha=0.8)
    a2.scatter([5.1], [100 * P.loc["crossattn_grl_dia", "dia_bacc"]], marker="o", s=22,
               facecolor="white", edgecolor=PLUM, linewidth=1.1, zorder=3)
    a2.scatter([5.1], [100 * P.loc["crossattn_grl_gen", "gen_bacc"]], marker="s", s=22,
               facecolor="white", edgecolor=AMBER, linewidth=1.1, zorder=3)
    a2.annotate("dialect\nhead only", (5.1, 100 * P.loc["crossattn_grl_dia", "dia_bacc"]),
                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.5, color=PLUM)
    a2.annotate("generator\nhead only", (5.1, 100 * P.loc["crossattn_grl_gen", "gen_bacc"]),
                xytext=(0, -12), textcoords="offset points", ha="center", fontsize=6.5, color=AMBER)
    a2.set_xticks(list(range(5)) + [5.1]); a2.set_xticklabels([str(l) for l in lam] + ["0.5\n(one head)"])
    a2.set_xlabel("GRL strength $\\lambda$"); a2.set_ylabel("Linear-probe balanced acc. (%)")
    a2.set_ylim(0, 100)
    a2.set_title("(b) Reversal leaves more nuisance, not less", color=INK)
    a2.grid(ls=":", alpha=0.8); leg(a2, loc="upper left")
    a2.text(0.02, 9.5, "chance", fontsize=6.5, color=MUTE, va="top")
    save(fig, "fig_grl")


# ===========================================================================
# 4. Heatmaps: generator x dialect (R2) and system x held-out dialect (LODO)
# ===========================================================================
def heat(ax, Z, rows, cols, vmax, fmt="{:.1f}"):
    im = ax.imshow(Z, cmap="RdYlGn_r", vmin=0, vmax=vmax, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                r, g, b, _ = im.cmap(im.norm(Z[i, j]))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b  # pick the label colour by cell luminance
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=6.6,
                        color="white" if lum < 0.45 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return im


def per_dialect(run, split):
    ev = json.loads((RUNS / run / f"eval_{split}.json").read_text())
    return [100 * ev["per_dialect_eer"].get(d, np.nan) for d in DIALECTS]


def fig_gen_dialect():
    gens = ["logo_ArTST", "logo_VITS", "logo_XTTS2", "logo_fish-speech-new"]
    fig, axes = plt.subplots(1, 2, figsize=(FULLW, 1.95), sharey=True)
    for ax, s in zip(axes, ["whisper_only", "crossattn_nogrl"]):
        Z = np.array([per_dialect(f"{s}_{g}", g) for g in gens])
        im = heat(ax, Z, [PROTO[g].replace("LOGO: ", "held-out ") for g in gens], DIALECTS, 50)
        ax.set_title(NAME[s], color=INK)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, label="EER (%)")
    cb.outline.set_edgecolor(RULE)
    save(fig, "fig_gen_dialect")


def fig_lodo():
    systems = ["xlsr_only", "whisper_only", "concat_fusion", "crossattn_nogrl"]
    Z = np.array([[100 * one(s, f"lodo_{d}").eer for d in DIALECTS] for s in systems])
    Z = np.c_[Z, Z.mean(axis=1)]
    fig, ax = plt.subplots(figsize=(FULLW * 0.78, 1.75))
    im = heat(ax, Z, [NAME[s] for s in systems], DIALECTS + ["Mean"], 5, fmt="{:.2f}")
    ax.axvline(len(DIALECTS) - 0.5, color="white", lw=2.5)
    ax.set_xlabel("Held-out dialect (LODO)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, label="EER (%)")
    cb.outline.set_edgecolor(RULE)
    save(fig, "fig_lodo_systems")


# ===========================================================================
# 5. System x protocol heatmap with AASIST and concat (R1-6)
# ===========================================================================
def fig_heatmap():
    systems = ["aasist_raw"] + MAIN5
    protos = list(PROTO)
    Z = np.full((len(systems), len(protos)), np.nan)
    for i, s in enumerate(systems):
        for j, p in enumerate(protos):
            r = seed_row(s, p)
            if r is not None and r.n_seeds >= 1 and s != "aasist_raw":
                Z[i, j] = r["mean"]
            else:
                rr = M[(M.system == s) & (M.split == p)]
                if len(rr):
                    Z[i, j] = 100 * rr.eer.iloc[0]
    fig, ax = plt.subplots(figsize=(FULLW * 0.82, 2.2))
    im = heat(ax, Z, [NAME[s] for s in systems], [PROTO[p] for p in protos], 50)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if not np.isfinite(Z[i, j]):
                ax.text(j, i, "not run", ha="center", va="center", fontsize=6.2, color=MUTE)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, label="EER (%)")
    cb.outline.set_edgecolor(RULE)
    save(fig, "fig_heatmap_v2")


# ===========================================================================
# 6. DET curves for every fold, all systems incl. AASIST and concat (R1-6, R2)
# ===========================================================================
def det_axis(ax, hi=0.62):  # noqa: D103
    ticks = [t for t in [0.1, 0.5, 2, 5, 10, 20, 40, 60, 80, 90] if t / 100 < hi]
    pos = norm.ppf(np.array(ticks) / 100.0)
    ax.set_xticks(pos); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticks(pos); ax.set_yticklabels([str(t) for t in ticks])
    lo, top = norm.ppf(0.0008), norm.ppf(hi)
    ax.set_xlim(lo, top); ax.set_ylim(lo, top)
    ax.plot([lo, top], [lo, top], ls=":", lw=0.6, color=RULE, zorder=0)
    ax.grid(True, ls=":", lw=0.5, alpha=0.7)


def det_plot(ax, run, split, **kw):
    d = pd.read_csv(RUNS / run / f"scores_{split}.csv")
    fpr, tpr, _ = roc_curve(d.label, d.score)
    fnr = 1 - tpr
    m = (fpr > 0) & (fnr > 0)
    ax.plot(norm.ppf(fpr[m]), norm.ppf(fnr[m]), **kw)


def fig_det():
    protos = ["cross_arfake2mlaad", "logo_ArTST", "logo_VITS", "logo_XTTS2", "logo_fish-speech-new",
              "in_domain"]
    fig, axes = plt.subplots(2, 3, figsize=(FULLW, 4.55))
    for ax, p in zip(axes.flat, protos):
        for s in ["aasist_raw"] + MAIN5:
            run = f"{s}_in_domain" if (s == "aasist_raw" and p == "cross_arfake2mlaad") else f"{s}_{p}"
            if (RUNS / run / f"scores_{p}.csv").exists():
                det_plot(ax, run, p, color=COL[s], lw=1.6 if s == "crossattn_nogrl" else 1.0,
                         ls="--" if s == "aasist_raw" else "-", label=NAME[s])
        det_axis(ax, hi=0.95 if "fish" in p else 0.62)
        ax.set_title(PROTO[p], color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Miss rate (%)")
    for ax in axes[1]:
        ax.set_xlabel("False alarm rate (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_det_all")


if __name__ == "__main__":
    fig_fusion_seeds()
    fig_fewshot()
    fig_grl()
    fig_gen_dialect()
    fig_lodo()
    fig_heatmap()
    fig_det()
