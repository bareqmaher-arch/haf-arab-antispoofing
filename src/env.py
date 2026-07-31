"""GPU/device guard. Heavy steps (feature extraction, training) MUST run on CUDA — CPU would take
days on 54k utterances. This enforces that in code, not just docs.
"""
from __future__ import annotations


def require_cuda(allow_cpu: bool = False) -> str:
    """Return the device to use, or hard-fail if no CUDA and CPU not explicitly allowed.

    Raises SystemExit(1) with an actionable message when CUDA is missing and allow_cpu is False.
    Pass allow_cpu=True only for tiny `--limit` smoke tests.
    """
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[gpu] CUDA OK: {name} ({total:.1f} GB), torch {torch.__version__}, cuda {torch.version.cuda}")
        return "cuda"

    msg = (
        "\n========================= CUDA NOT AVAILABLE =========================\n"
        "This step must run on the GPU. Running on CPU would take DAYS.\n"
        "torch.cuda.is_available() == False  -> your torch build has no working CUDA.\n\n"
        "Fix (see docs/SETUP.md):\n"
        "  pip uninstall -y torch torchaudio\n"
        "  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124\n"
        "  python -c \"import torch; print(torch.cuda.is_available())\"   # must print True\n\n"
        "Only for a tiny smoke test (a handful of utterances) may you force CPU with --allow-cpu.\n"
        "=====================================================================\n"
    )
    if allow_cpu:
        print(msg)
        print("[gpu] --allow-cpu set: continuing on CPU (smoke only; do NOT do a full run like this).")
        return "cpu"
    print(msg)
    raise SystemExit(1)
