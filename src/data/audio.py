"""Audio loading utilities: load mono 16 kHz and crop/pad to a fixed window."""
from __future__ import annotations

import numpy as np


def load_waveform(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio as mono float32 at target_sr. Uses soundfile + resample fallback."""
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        try:
            import torchaudio
            import torch
            wav = torchaudio.functional.resample(
                torch.from_numpy(wav), sr, target_sr
            ).numpy()
        except Exception:  # noqa: BLE001
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def fixed_window(wav: np.ndarray, sr: int, seconds: float, random_crop: bool = False,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Crop or zero-pad a waveform to exactly seconds*sr samples."""
    n = int(round(seconds * sr))
    if len(wav) >= n:
        if random_crop:
            rng = rng or np.random.default_rng()
            start = int(rng.integers(0, len(wav) - n + 1))
        else:
            start = (len(wav) - n) // 2       # center crop
        return wav[start:start + n]
    # pad (tile short clips then pad remainder with zeros)
    out = np.zeros(n, dtype=wav.dtype)
    out[: len(wav)] = wav
    return out
