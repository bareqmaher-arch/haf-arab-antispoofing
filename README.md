# HAF-Arab

Code, configuration, and speaker-disjoint split definitions for the study

> **HAF-Arab: The Arabic Audio Anti-Spoofing Generalization Gap Is a Generator Problem, Not a Dialect Problem**

Self-supervised anti-spoofing detectors reach near-zero equal error rate (EER) in the lab, yet they
are rarely tested on Arabic and never under a controlled separation of the two shifts that matter in
deployment: a **new generator** and a **new dialect**. Using the ArFake and MLAAD-Arabic corpora, we
run leave-one-generator-out (LOGO), leave-one-dialect-out (LODO), and cross-corpus protocols on
speaker-disjoint splits, and evaluate **HAF-Arab** — a cross-attention fusion of frozen Whisper and
XLSR front-ends — with and without gradient-reversal generator/dialect invariance.

**Key finding.** In Arabic the generalization gap is almost entirely a *generator* problem. A
held-out dialect is detected within a point of the in-domain rate (~2% EER), while a held-out
generator can drive EER from ~1% to the chance level, worst on the newest LLM-style generators.
Gradient-reversal invariance — a standard generalization tool — *widens* the gap; the Whisper–XLSR
fusion delivers one robust, seed-verified gain on the cross-corpus shift by capping the worst-case
per-generator error that sinks each single model.

## Authors

1. Karrar Maher Khudhair <sup>1</sup> — corresponding author (Karrarmaher@uma.es)
2. Bareq Maher Khudhair <sup>2</sup>

<sup>1</sup> Department of Telecommunication Engineering, University of Málaga, Málaga, Spain
<sup>2</sup> General Company for Private Transport Management, Ministry of Transport, Iraq

## Results (EER %)

| Protocol | XLSR-only | Whisper-only | HAF-Arab | HAF-Arab+GRL |
|---|---|---|---|---|
| In-domain | **1.16** | 1.37 | 1.53 | 1.53 |
| LOGO: ArTST | 0.70 | **0.15** | 0.24 | 2.04 |
| LOGO: VITS | 3.13 | **2.82** | 3.01 | 3.48 |
| LOGO: XTTS2 | 11.28 | 10.62 | **9.51** | 14.76 |
| LOGO: fish-speech | 45.69 | **31.51** | 49.83 | 44.57 |
| LOGO (mean) | 15.20 | **11.28** | 15.64 | 16.21 |
| LODO (mean) | **1.75** | 2.00 | — | — |
| Cross-corpus (MLAAD) | 3.59 | 3.07 | **1.72** | 2.78 |

Three-seed cross-corpus: **HAF-Arab 2.03 ± 0.23** vs best single model 2.83 ± 0.25 (non-overlapping
ranges). Dialect shift (LODO) stays under 3% for every held-out dialect; generator shift (LOGO)
collapses the single models on fish-speech.

## Repository layout

```
src/
  data/         download, manifests, speaker-disjoint splits, MLAAD-Arabic stats
  features/     frozen Whisper + XLSR feature extraction (fp16 cache)
  models/       cross-attention fusion, AASIST back-end, gradient-reversal heads, HAF-Arab
  training/     training loop + feature-space augmentation
  eval/         EER / min-DCF metrics and evaluation
  experiments/  run_all orchestration + aggregation
  figures/      figure scripts
configs/        one YAML per system/experiment
data/splits/    speaker-disjoint split definitions (release/ = portable manifests, see docs/REVISION.md)
docs/           SETUP.md, RUNBOOK.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

PyTorch with CUDA is required for feature extraction and training. See `docs/SETUP.md`.

## Data

This repository ships **code and split definitions only — no audio.** Obtain the datasets from their
original providers and accept their licenses:

- **ArFake** — https://huggingface.co/datasets/Mohammed01/ArFake (Apache-2.0)
- **MLAAD** — https://huggingface.co/datasets/mueller91/MLAAD (CC BY-NC 4.0, non-commercial)

Set `HAF_DATA_ROOT` to your local data root and run `huggingface-cli login` after accepting the
dataset conditions online.

## Reproduction

The full end-to-end sequence is in `docs/RUNBOOK.md`. In brief:

```bash
python -m src.paths                 # confirm HAF_DATA_ROOT
python -m src.checks.smoke          # model builds + forward pass
python -m src.eval.metrics          # EER / min-DCF self-test
python -m src.data.download --dataset arfake
python -m src.data.download --dataset mlaad --allow-pattern "*ar*"
python -m src.data.manifests --dataset arfake
python -m src.data.build_splits
python -m src.features.extract --model xlsr    --datasets arfake,mlaad_ar
python -m src.features.extract --model whisper --datasets arfake,mlaad_ar
python -m src.experiments.run_all --config configs/haf_arab.yaml
python -m src.experiments.aggregate
```

Everything is deterministic given the seed; scores and embeddings are logged for every reported
number.

The extra experiments from the journal revision (seed confidence intervals, speaker bootstrap,
gradient-reversal diagnosis, few-shot and codec mitigation, comparison with external systems,
released manifests and the review figures) are described step by step in
[`docs/REVISION.md`](docs/REVISION.md).

## Citation

```bibtex
@article{khudhair2026hafarab,
  title   = {HAF-Arab: The Arabic Audio Anti-Spoofing Generalization Gap Is a Generator Problem, Not a Dialect Problem},
  author  = {Khudhair, Karrar Maher and Khudhair, Bareq Maher},
  journal = {International Journal of Computing and Digital Systems},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code is released under the **MIT License** (see [LICENSE](LICENSE)). The datasets are **not** covered
by this license and retain their own terms — ArFake (Apache-2.0) and MLAAD (CC BY-NC 4.0). This
repository does not redistribute any dataset audio.
