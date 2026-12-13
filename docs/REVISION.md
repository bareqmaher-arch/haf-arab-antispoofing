# Revision runbook (IJCDS, conditional acceptance)

This file lists the extra runs the reviewers asked for and the exact commands that produce each
table and figure. Everything reuses the cached features from the main runbook; only the codec
study needs new feature extraction. Run the steps in this order. Each one resumes after a crash,
like the rest of the pipeline.

Seeds used throughout: `1337` (the seed of the submitted results), `2024`, `7`. Runs at seed 1337
keep their old directory names, so nothing that already finished is trained again.

## 1. Confidence intervals across seeds (R1.3, R2)

Two more seeds for the four systems in the main table. This is the longest step.

```bash
python -m src.experiments.run_all --config configs/xlsr_only.yaml    --seeds 1337,2024,7
python -m src.experiments.run_all --config configs/whisper_only.yaml --seeds 1337,2024,7
python -m src.experiments.run_all --config configs/crossattn_nogrl.yaml --seeds 1337,2024,7
python -m src.experiments.run_all --config configs/haf_arab.yaml     --seeds 1337,2024,7
```

If the deadline is tight, run the extra seeds only on the protocols in the main table with
`--protocols in_domain,logo,cross`. LODO errors sit near 2%, far from any comparison the paper
makes, so a single seed there changes no conclusion.

Runs at seed 1337 made before this revision have no speaker bootstrap in their `eval_*.json`.
To add it without retraining, run evaluation again on them (cheap, inference only):

```bash
python -m src.eval.evaluate --run-dir runs/haf_arab_cross_arfake2mlaad --split cross_arfake2mlaad
```

Then:

```bash
python -m src.experiments.aggregate
```

This writes `paper/tables/seeds_ci.{csv,md,tex}`, with EER and min-DCF for every system and
protocol as mean ± 95% Student-t half-width over seeds plus the speaker-bootstrap 95% interval,
and `paper/tables/logo_per_generator.*`, the held-out-generator table in the same format.

Three seeds give a t multiplier of 4.30 and wide intervals. Report them anyway, with the seed
standard deviation beside them.

## 2. Why gradient reversal hurts (R2)

In `crossattn_grl_gen` and `haf_arab` the generator adversary is trained on every sample, and
`bonafide` is one of its classes. Reversing its gradient therefore also pushes the embedding to
hide whether an utterance is bona fide, which is the main task. Three runs test this:

```bash
# (a) adversary sees spoof samples only: removes the conflict
python -m src.experiments.run_all --config configs/crossattn_grl_gen_spoofonly.yaml --protocols in_domain,logo,cross

# (b) reversal strength sweep on the original head
for L in 0.05 0.1 0.25; do
  python -m src.experiments.run_all --config configs/crossattn_grl_gen.yaml --protocols logo \
      --tag lam$L --set model.grl_lambda_generator=$L
done
```

Every run now logs the adversary's training accuracy per epoch (`gen_adv_acc`, `dia_adv_acc` in
`history.json`). Figure:

```bash
python -m src.figures.fig_grl_diagnostics --split logo_fish-speech \
    --runs crossattn_nogrl=NoGRL crossattn_grl_gen=GRL-gen crossattn_grl_gen_spoofonly="GRL-gen (spoof only)" \
    --sweep crossattn_grl_gen_lam0.05=0.05 crossattn_grl_gen_lam0.1=0.1 crossattn_grl_gen_lam0.25=0.25 crossattn_grl_gen=0.5
```

Runs from before this revision have no adversary accuracy in their logs. Panel (a) needs the GRL
runs above, or a `--fresh` rerun of `crossattn_grl_gen` on the split you plot.

How to read it:
- spoof-only beats the original head → the bona-fide class in the adversary explains much of the
  failure;
- spoof-only still loses to no-GRL → generator identity and spoof evidence are entangled in the
  embedding, so removing one removes the other;
- adversary accuracy staying well above chance → invariance was never reached at that λ.

## 3. Mitigation for the newest generator (R1.2)

Replace `fish-speech` with the exact generator name in your manifest (`build_splits` prints it).

Few-shot (no new features needed):

```bash
python -m src.data.build_splits --mitigation-only --few-shot 10,50,200 --few-shot-gens fish-speech
python -m src.experiments.run_all --config configs/crossattn_nogrl.yaml --protocols fewshot --seeds 1337,2024,7
python -m src.experiments.run_all --config configs/xlsr_only.yaml       --protocols fewshot --seeds 1337,2024,7
```

The added utterances come only from training speakers, and the test side is the same as in
`logo_fish-speech`, so the zero-shot and few-shot numbers can be compared directly.

Codec augmentation (needs ffmpeg and one more feature-extraction pass):

```bash
python -m src.data.codec_augment --per-utt 1
python -m src.features.extract --model xlsr    --datasets arfake_codec
python -m src.features.extract --model whisper --datasets arfake_codec
python -m src.data.build_splits --mitigation-only --few-shot 10,50,200 --few-shot-gens fish-speech
python -m src.experiments.run_all --config configs/crossattn_nogrl.yaml --protocols codec --seeds 1337,2024,7
```

Figure:

```bash
python -m src.figures.fig_mitigation --generator fish-speech \
    --experiments xlsr_only=XLSR crossattn_nogrl=HAF-Arab
```

## 4. Generators table (R1.1)

```bash
python -m src.data.generator_table
```

The table merges manifest counts with `configs/generator_info.yaml`. Check every entry in that
file against the dataset cards and the cited papers before it goes into the paper, and add any
MLAAD system the script reports as missing.

## 5. Comparison with published ASVspoof systems (R1.4)

The strongest ASVspoof 5 systems publish results on the English ASVspoof 5 protocols only, so their
numbers cannot be compared directly with ours. What can be done is to run released checkpoints on
our test lists:

1. Export the test files of a protocol (`data/splits/release/<protocol>.csv`, step 6).
2. Run the external model on those files and save `rel_path,score`.
3. Score it with our metrics:

```bash
python -m src.eval.score_external --scores aasist_logo_fish.csv --protocol logo_fish-speech \
    --name AASIST --higher-is-bonafide
```

## 6. Released split manifests (R1.5)

```bash
python -m src.data.export_manifests
git add data/splits/*.csv data/splits/release
```

`data/splits/release/` contains one CSV per protocol keyed by the audio path inside the original
dataset, a `SUMMARY.csv` with counts, a `CHECKSUMS.sha256`, and a README with the
speaker-overlap check. Read the overlap column before committing: it must be 0 for `in_domain`,
`logo_*` and `cross_*`.

## 7. Figures requested in review

```bash
# EER by held-out generator x model (R1.6)
python -m src.figures.fig_logo_heatmap --experiments xlsr_only=XLSR whisper_only=Whisper \
    crossattn_nogrl=HAF-Arab haf_arab=HAF-Arab+GRL

# EER by held-out generator x test dialect (R2)
python -m src.figures.fig_gen_dialect_heatmap --experiment crossattn_nogrl --label HAF-Arab

# DET curves, cross-corpus (R1.6, R2)
python -m src.figures.fig_det --split cross_arfake2mlaad --name fig_det_cross \
    --experiments xlsr_only=XLSR whisper_only=Whisper crossattn_nogrl=HAF-Arab haf_arab=HAF-Arab+GRL

# Fusion / invariance ablation with seed error bars (R2)
python -m src.figures.fig_fusion_ablation --experiments xlsr_only=XLSR whisper_only=Whisper \
    concat_fusion=Concat crossattn_nogrl=CrossAttn crossattn_grl_gen=+GRL-gen \
    crossattn_grl_dia=+GRL-dia haf_arab=+GRL-both
```

All figures are written to `paper/figures/` as vector PDF plus a 300 dpi PNG.
