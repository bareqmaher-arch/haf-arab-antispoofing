"""Lightweight sanity check — safe to run on the laptop (CPU only, no model downloads).

Verifies: imports resolve, paths are sane, config loads, and the model builds + does a forward
pass on a tiny random cached-feature batch. Run:

    python -m src.checks.smoke
"""
from __future__ import annotations

import sys


def main() -> int:
    print("== HAF-Arab smoke check ==")

    # 1. Paths
    from src import paths
    print(paths.describe())

    # 2. Config
    from src.config import load_config, dump_config
    cfg = load_config(paths.CONFIGS_DIR / "haf_arab.yaml")
    print("config: haf_arab.yaml loaded; experiment =", cfg.get("experiment"))
    assert cfg["features"]["num_frames"] == int(
        cfg["audio"]["window_seconds"] * cfg["audio"]["frame_rate_hz"]
    ), "num_frames must equal window_seconds * frame_rate_hz"

    # 3. Torch (CPU) + model forward on random 'cached features'
    try:
        import torch
    except ImportError:
        print("torch not installed yet — install per docs/SETUP.md. Skipping forward pass.")
        print("SMOKE (imports/config/paths): OK")
        return 0

    # Early CUDA signal (heavy steps REQUIRE this to be True on the desktop).
    if torch.cuda.is_available():
        print(f"CUDA: available -> {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    else:
        print("CUDA: NOT available. Fine for this CPU smoke, but extraction/training will refuse "
              "to run until torch.cuda.is_available()==True (see docs/SETUP.md).")

    from src.models.haf_arab import HAFArab

    model = HAFArab.from_config(cfg).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model built: {model.__class__.__name__}, trainable params = {n_params/1e6:.2f}M")

    B, T = 2, cfg["features"]["num_frames"]
    feats = {
        "whisper": torch.randn(B, T, cfg["frontends"]["whisper"]["dim"]),
        "xlsr": torch.randn(B, T, cfg["frontends"]["xlsr"]["dim"]),
    }
    with torch.no_grad():
        out = model(feats)
    print("forward OK. output keys:", list(out.keys()))
    print("spoof logits shape:", tuple(out["spoof_logits"].shape))
    assert out["spoof_logits"].shape[0] == B
    print("SMOKE: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
