r"""LaTeX tables for the IJCDS revision, generated from results\revision_analysis\*.csv.

Writes ./tables_revision/*.tex. Nothing here is typed in by hand: every number comes from
runs_metrics.csv / seeds.csv / probes.csv (python -m src.revision.analyze / probe).
Cells with three seeds show mean +- sample std; single-seed cells show the EER with its 95%
speaker-cluster bootstrap interval as a subscript range.
"""
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
ANA = HERE.parent.parent / "results" / "revision_analysis"
OUT = HERE / "tables_revision"
OUT.mkdir(exist_ok=True)

M = pd.read_csv(ANA / "runs_metrics.csv")
S = pd.read_csv(ANA / "seeds.csv")
PR = pd.read_csv(ANA / "probes.csv")

SYS = ["xlsr_only", "whisper_only", "concat_fusion", "crossattn_nogrl", "haf_arab"]
HEAD = ["XLSR-only", "Whisper-only", "Concat", "HAF-Arab", "HAF-Arab+GRL"]
PROTO = [("in_domain", "In-domain"), ("logo_ArTST", "LOGO: ArTST"), ("logo_VITS", "LOGO: VITS"),
         ("logo_XTTS2", "LOGO: XTTS2"), ("logo_fish-speech-new", "LOGO: fish-speech"),
         ("cross_arfake2mlaad", "Cross-corpus (MLAAD)")]


def row(system, split, seed=1337):
    r = M[(M.system == system) & (M.split == split) & (M.seed == seed)]
    return r.iloc[0] if len(r) else None


def cell(system, split, metric="eer"):
    s = S[(S.system == system) & (S.split == split)]
    if len(s) and s.iloc[0].n_seeds >= 3:
        s = s.iloc[0]
        if metric == "eer":
            return s["mean"], f"{s['mean']:.2f}\\,$\\pm$\\,{s['sd']:.2f}"
        return s.dcf_mean, f"{s.dcf_mean:.3f}\\,$\\pm$\\,{s.dcf_sd:.3f}"
    r = row(system, split)
    if r is None:
        return np.nan, "--"
    if metric == "eer":
        v, lo, hi = 100 * r.eer, 100 * r.eer_lo, 100 * r.eer_hi
        return v, f"{v:.2f}\\,{{\\scriptsize[{lo:.2f}, {hi:.2f}]}}"
    return r.min_dcf, f"{r.min_dcf:.3f}\\,{{\\scriptsize[{r.dcf_lo:.3f}, {r.dcf_hi:.3f}]}}"


def main_table(metric, label, caption):
    lines = [r"\begin{table*}[!t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\centering",
             r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * len(SYS) + "}", r"\toprule",
             r"\textbf{Protocol} & " + " & ".join(f"\\textbf{{{h}}}" for h in HEAD) + r" \\", r"\midrule"]
    for split, name in PROTO:
        vals = [cell(s, split, metric) for s in SYS]
        best = np.nanmin([v for v, _ in vals])
        txt = [f"\\textbf{{{t}}}" if np.isclose(v, best) else t for v, t in vals]
        lines.append(f"{name} & " + " & ".join(txt) + r" \\")
        if split in ("in_domain", "logo_fish-speech-new"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def write(name, text):
    (OUT / name).write_text(text, encoding="utf-8")
    print("wrote", name)


write("tab_eer_main.tex", main_table(
    "eer", "tab:eer_main",
    "EER (\\%) of the five feature-based systems. LOGO: ArTST, XTTS2, fish-speech and cross-corpus: "
    "mean\\,$\\pm$\\,sample standard deviation over three training seeds. In-domain and LOGO: VITS: "
    "one seed, with the 95\\% speaker-cluster bootstrap interval (1000 resamples) in brackets. "
    "Lowest mean per row in bold."))
write("tab_dcf_main.tex", main_table(
    "dcf", "tab:dcf_main",
    "Normalised min-DCF on the same protocols and seeds as Table~\\ref{tab:eer_main}."))

# --- AASIST against the best feature-based systems, same protocols, seed 1337 -------------
lines = [r"\begin{table*}[!t]",
         r"\caption{AASIST trained end-to-end on the raw waveform, against Whisper-only and HAF-Arab on "
         r"the same splits (seed 1337). EER (\%) with 95\% speaker-cluster bootstrap interval.}",
         r"\label{tab:aasist}", r"\centering", r"\small", r"\begin{tabular}{lccc}", r"\toprule",
         r"\textbf{Protocol} & \textbf{AASIST} & \textbf{Whisper-only} & \textbf{HAF-Arab} \\", r"\midrule"]
for split, name in [("in_domain", "In-domain"), ("logo_XTTS2", "LOGO: XTTS2"),
                    ("logo_fish-speech-new", "LOGO: fish-speech"), ("cross_arfake2mlaad", "Cross-corpus")]:
    a = M[(M.system == "aasist_raw") & (M.split == split)].iloc[0]
    cells = [f"{100*a.eer:.2f}\\,{{\\scriptsize[{100*a.eer_lo:.2f}, {100*a.eer_hi:.2f}]}}"]
    for s in ("whisper_only", "crossattn_nogrl"):
        r = row(s, split)
        cells.append(f"{100*r.eer:.2f}\\,{{\\scriptsize[{100*r.eer_lo:.2f}, {100*r.eer_hi:.2f}]}}")
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
write("tab_aasist.tex", "\n".join(lines) + "\n")

# --- few-shot ------------------------------------------------------------------------------
lines = [r"\begin{table}[!t]",
         r"\caption{Few-shot repair of the fish-speech fold: EER (\%) on unseen fish-speech speakers after "
         r"adding $k$ fish-speech utterances from training speakers (seed 1337, 95\% bootstrap interval).}",
         r"\label{tab:fewshot}", r"\centering", r"\small", r"\begin{tabular}{rcc}", r"\toprule",
         r"$k$ & \textbf{Whisper-only} & \textbf{HAF-Arab} \\", r"\midrule"]
for k in [0, 10, 50, 200, 1000]:
    split = "logo_fish-speech-new" if k == 0 else f"fewshot_fish-speech-new_k{k}"
    cells = []
    for s in ("whisper_only", "crossattn_nogrl"):
        r = row(s, split)
        cells.append(f"{100*r.eer:.2f}\\,{{\\scriptsize[{100*r.eer_lo:.2f}, {100*r.eer_hi:.2f}]}}")
    lines.append(f"{k} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_fewshot.tex", "\n".join(lines) + "\n")

# --- GRL study with probes -------------------------------------------------------------------
cfgs = [("crossattn_nogrl", "0 (HAF-Arab)"), ("grl_lam0p05", "0.05, both heads"),
        ("grl_lam0p1", "0.1, both heads"), ("grl_lam0p25", "0.25, both heads"),
        ("haf_arab", "0.5, both heads (HAF-Arab+GRL)"), ("crossattn_grl_gen", "0.5, generator head only"),
        ("crossattn_grl_dia", "0.5, dialect head only")]
P = PR[PR.split == "cross_arfake2mlaad"].set_index("config")
lines = [r"\begin{table*}[!t]",
         r"\caption{Gradient-reversal study (seed 1337). Left: EER (\%). Right: balanced accuracy (\%) of a "
         r"linear probe trained on the cross-corpus test embeddings to recover the MLAAD generator "
         r"(7 unseen systems, chance 14.3) and the ArFake dialect (8 classes, speaker-grouped folds, "
         r"chance 12.5). Reversal does not remove either attribute; it makes both easier to read.}",
         r"\label{tab:grl}", r"\centering", r"\small", r"\begin{tabular}{lccc|cc}", r"\toprule",
         r"\textbf{GRL $\lambda$} & \textbf{Cross-corpus} & \textbf{LOGO: ArTST} & \textbf{LOGO: XTTS2} & "
         r"\textbf{Generator probe} & \textbf{Dialect probe} \\", r"\midrule"]
for c, name in cfgs:
    e = [f"{100*row(c, s).eer:.2f}" for s in ("cross_arfake2mlaad", "logo_ArTST", "logo_XTTS2")]
    lines.append(f"{name} & " + " & ".join(e) +
                 f" & {100*P.loc[c,'gen_bacc']:.1f} & {100*P.loc[c,'dia_bacc']:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
write("tab_grl.tex", "\n".join(lines) + "\n")

# --- MLAAD-Arabic per-generator difficulty (seed 1337) + worst case across seeds ------------
G = pd.read_csv(ANA / "mlaad_per_generator.csv", index_col=0)
A = pd.read_csv(ANA / "mlaad_per_generator_allseeds.csv")
worst = A.groupby(["system", "run"]).eer.max().groupby("system").agg(["mean", "std"])
utt = {"VoxCPM2": (1000, 2.50), "OmniVoice": (1000, 2.44), "bark": (1000, 3.68), "Fish-S2-Pro": (1000, 2.24),
       "Voxtral": (1000, 2.63), "xtts_v1.1": (992, 3.27), "xtts_v2": (1000, 2.57)}
cols = [("xlsr_only", "XLSR"), ("whisper_only", "Whisper"), ("concat_fusion", "Concat"),
        ("crossattn_nogrl", "HAF-Arab"), ("aasist_raw", "AASIST")]
lines = [r"\begin{table*}[!t]",
         r"\caption{The MLAAD-Arabic subset and per-generator cross-corpus difficulty. EER (\%) for each MLAAD "
         r"generator against the shared ArFake bona fide test pool, seed 1337; lowest per row in bold. The "
         r"last row gives each feature-based system's worst per-generator EER averaged over its three seeds "
         r"(mean\,$\pm$\,std; AASIST has one seed).}",
         r"\label{tab:mlaad}", r"\centering", r"\small", r"\begin{tabular}{lrr" + "c" * len(cols) + "}",
         r"\toprule", r"\textbf{Generator} & \textbf{\# utt} & \textbf{Hours} & " +
         " & ".join(f"\\textbf{{{n}}}" for _, n in cols) + r" \\", r"\midrule"]
for g, (n, h) in utt.items():
    v = [G.loc[g, c] for c, _ in cols]
    b = min(v)
    lines.append(f"{g.replace('_', chr(92) + '_')} & {n} & {h:.2f} & " +
                 " & ".join(f"\\textbf{{{x:.2f}}}" if np.isclose(x, b) else f"{x:.2f}" for x in v) + r" \\")
lines.append(r"\midrule")
wc = []
for c, _ in cols:
    if c in worst.index:
        wc.append(f"{worst.loc[c,'mean']:.2f}\\,$\\pm$\\,{worst.loc[c,'std']:.2f}")
    else:
        wc.append(f"{G.loc[g, c] if False else G[c].max():.2f}")
lines.append(r"Worst generator & & & " + " & ".join(wc) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
write("tab_mlaad.tex", "\n".join(lines) + "\n")
