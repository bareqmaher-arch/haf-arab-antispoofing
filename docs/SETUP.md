# Setup — HAF-Arab

Do this on **both** machines (laptop for dev, desktop for the real runs). The desktop is where
feature extraction, training, and full evaluation actually run.

## 1. Python
Python **3.12** (confirmed on the laptop). Create an isolated environment:

```powershell
cd "D:\PYTHON\Sound Fake"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 2. PyTorch with CUDA — THE MOST IMPORTANT STEP
Everything heavy (feature extraction, training) **runs on the GPU**. If CUDA is not working, the code
now **refuses to run** those steps (a CPU run would take days). So getting `cuda.is_available() ==
True` here is the single most important part of setup — do not move on until it is True.

Do **not** let `requirements.txt` pull torch. Pick the CUDA build matching the machine's driver.
Use cu124 (works with recent drivers via forward compat) unless the desktop needs otherwise:

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```
Expected: `True` for `cuda.is_available()`. If `False`, the CUDA wheel/driver mismatch — reinstall
torch with the correct `--index-url` (cu121 / cu124 / cu126).

## 3. The rest
```powershell
pip install -r requirements.txt
```

## 4. Data root
Datasets and cached features live outside the repo (any local drive with enough space). Point the
code at it:
```powershell
setx HAF_DATA_ROOT "D:\datasets\haf-arab"
```
Open a new shell afterwards so the variable is visible. All scripts read `HAF_DATA_ROOT`
(fallback: `~/haf_arab_data`).

## 5. Hugging Face access (gated datasets)
ArFake and MLAAD are gated (free click-through). You must:
1. Log in / create a free HF account, open each dataset page, and **accept the conditions**:
   - https://huggingface.co/datasets/Mohammed01/ArFake
   - https://huggingface.co/datasets/mueller91/MLAAD
2. Create a read token: https://huggingface.co/settings/tokens
3. Authenticate locally:
```powershell
huggingface-cli login
```

## 6. Sanity check (light — safe on the laptop)
```powershell
python -m src.checks.smoke   # CPU-only tensor shapes + import checks, no model download
```

## Notes
- 8 GB VRAM budget: front-ends are frozen and run one at a time during extraction; training
  operates on cached features. Keep `window_seconds: 4.0` unless you profile more headroom.
- Heavy steps (extract, train, evaluate) are intended for the **desktop**. On the laptop, restrict
  yourself to `--limit` smoke runs.
