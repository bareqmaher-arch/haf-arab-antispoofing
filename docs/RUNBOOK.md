# Runbook — end-to-end reproduction

Do setup first (see [SETUP.md](SETUP.md)): virtual environment, torch+CUDA,
`pip install -r requirements.txt`, `HAF_DATA_ROOT`, and `huggingface-cli login` after accepting the
ArFake + MLAAD conditions online.

All commands run from the repo root with the virtual environment active.

> **Strongly recommended:** run the **fast-path first** (`--protocols fast`) — it verifies the data
> mapping and the core story with 2 models × 4 protocols before committing to the full 12–24 h
> sweep below.
>
> Feature extraction and training require a CUDA GPU; run `nvidia-smi -l 2` in a second window to
> monitor GPU utilisation while they run.

## 0. Sanity (laptop-safe)
```powershell
python -m src.paths                 # confirm DATA_ROOT points at F:\...\SoundDeep Fake
python -m src.checks.smoke          # model builds + forward pass (CPU ok)
python -m src.eval.metrics          # EER / min_dcf self-test
```

## 1. Download (resumable; ArFake ~18 GB)
```powershell
python -m src.data.download --dataset arfake
python -m src.data.download --dataset mlaad --allow-pattern "*ar*" --allow-pattern "*.csv"
```

## 2. Inspect real layout, then finalize the column mapping
```powershell
python -m src.data.inspect_dataset --dataset arfake
```
Open `configs/data_mapping.yaml` and confirm/adjust the candidate column names to match what the
inspector printed (filepath / label / generator / dialect / speaker / split). This is the ONE
place that depends on ArFake's exact schema.

## 3. Manifests + MLAAD-Arabic stats (paper contribution #4)
```powershell
python -m src.data.manifests --dataset arfake
python -m src.data.manifests --dataset mlaad
python -m src.data.mlaad_arabic_stats
```
Check the printed label/generator/dialect counts look right before continuing.

## 4. Protocol splits (speaker-disjoint)
```powershell
python -m src.data.build_splits
```

## 5. Feature extraction (frozen front-ends -> fp16 cache) — the long one-time step
Run each model separately (only one front-end in VRAM at a time):
```powershell
python -m src.features.extract --model xlsr    --datasets arfake,mlaad_ar
python -m src.features.extract --model whisper --datasets arfake,mlaad_ar
```
Resumable (skips cached files). Tip: validate on a slice first with `--limit 64`.

## 6. Train + evaluate every model across all protocols
```powershell
python -m src.experiments.run_all --config configs/xlsr_only.yaml        # baseline
python -m src.experiments.run_all --config configs/whisper_only.yaml     # baseline
python -m src.experiments.run_all --config configs/concat_fusion.yaml    # ablation
python -m src.experiments.run_all --config configs/crossattn_nogrl.yaml  # ablation
python -m src.experiments.run_all --config configs/crossattn_grl_gen.yaml
python -m src.experiments.run_all --config configs/crossattn_grl_dia.yaml
python -m src.experiments.run_all --config configs/haf_arab.yaml         # full system
```
Each writes `results/<experiment>.json` and per-run scores/embeddings under `runs/`.

## 7. Tables + figures (real data)
```powershell
python -m src.experiments.aggregate                       # paper/tables/summary.{md,tex,csv}
python -m src.figures.fig_gap_bars
python -m src.figures.fig_heatmap
python -m src.figures.fig_lodo_dialect --experiments xlsr_only=XLSR haf_arab=HAF-Arab
# DET + t-SNE need specific run dirs (pick the newest per experiment):
python -m src.figures.fig_det --scores runs\xlsr_only_in_domain_*\scores_in_domain.csv=XLSR ^
                                       runs\haf_arab_in_domain_*\scores_in_domain.csv=HAF-Arab
python -m src.figures.fig_tsne --run-dir runs\haf_arab_in_domain_* --split in_domain
```

## What "success" looks like (decision thresholds)
- Single models (xlsr_only / whisper_only): large gap — low in-domain EER, high LOGO/LODO/cross EER.
- HAF-Arab: markedly smaller LOGO/LODO/cross EER than single models.
- If HAF-Arab closes >= half the gap -> aim Q1 (ICASSP 2027). Otherwise characterize the gap ->
  IEEE Access / Electronics (Q2). Either way the paper stands.

## Power-loss resilience & progress (built in)
Every long stage is safe to interrupt (power cut, reboot, thermal shutdown) and resumes where it
stopped — just re-run the same command:
- **Download** — `snapshot_download` is resumable; partial files continue.
- **Feature extraction** — skips already-cached utterances; writes each `.npy` **atomically** (tmp +
  rename) so a cut never leaves a corrupt file. A tqdm bar shows `done N/total` + ETA.
- **Training** — saves a full `last.pt` (model+optimizer+scheduler+scaler+epoch) **atomically after
  every epoch**. Re-running resumes from the next epoch (`RESUMING from epoch k/N`); a finished split
  is skipped. Per-epoch line shows a percentage (`[e03/30 10%]`). Use `--fresh` to force a restart.
- **run_all** — skips any protocol split already evaluated and prints overall progress
  (`[3/14 21%]`). Safe to re-launch after a crash; it continues with the remaining splits. Use
  `--force` to redo everything.

## Notes
- Smoke any step locally by appending `--limit N`.
- Everything is deterministic given `seed`; scores/embeddings are logged for every reported number.
- RawBoost (waveform) is only for the optional end-to-end cloud fine-tuning path; the cached
  pipeline uses feature-space augmentation.
