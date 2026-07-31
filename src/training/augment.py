"""Augmentation.

Two regimes:
- Feature-space augmentation is implemented in ``src/data/feature_dataset.py`` (used in the frozen +
  cached local pipeline, because features are precomputed and waveform augmentation is impossible
  at train time).
- ``RawBoost`` (waveform) below is for the OPTIONAL end-to-end cloud fine-tuning path, where the
  front-end runs live on raw audio. Compact adaptation of Tak et al. (2022), RawBoost:
  linear/non-linear convolutive noise, impulsive signal-dependent noise, stationary noise.

Reference: H. Tak et al., "RawBoost: A Raw Data Boosting and Augmentation Method for Text-Independent
Speaker Verification / Anti-Spoofing," ICASSP 2022.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def _randrange(lo, hi, rng):
    return lo + (hi - lo) * rng.random()


def linear_convolutive_noise(x, rng, n_f=5, min_g=-10, max_g=10, sr=16000):
    y = np.zeros_like(x)
    N = len(x)
    for _ in range(int(rng.integers(1, n_f + 1))):
        order = int(rng.integers(2, 10))
        b = rng.normal(size=order)
        b /= np.sqrt((b ** 2).sum()) + 1e-9
        g = 10 ** (_randrange(min_g, max_g, rng) / 20.0)
        y += g * signal.lfilter(b, [1.0], x)[:N]
    return y


def impulsive_noise(x, rng, p=0.001, max_g=10):
    y = x.copy()
    n = int(p * len(x))
    if n > 0:
        idx = rng.integers(0, len(x), size=n)
        amp = (rng.random(n) * 2 - 1) * (10 ** (max_g / 20.0)) * np.abs(x).mean()
        y[idx] += amp
    return y


def stationary_noise(x, rng, snr_min=10, snr_max=40):
    snr = _randrange(snr_min, snr_max, rng)
    p_sig = (x ** 2).mean() + 1e-12
    p_noise = p_sig / (10 ** (snr / 10.0))
    return x + rng.normal(0, np.sqrt(p_noise), size=len(x))


class RawBoost:
    """algo: 1=lin-conv, 2=impulsive, 3=stationary, 4=1+2 series, 5=all series (default)."""

    def __init__(self, algo: int = 5, sr: int = 16000, seed: int | None = None):
        self.algo = algo
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        a = self.algo
        if a in (1, 4, 5):
            x = linear_convolutive_noise(x, self.rng, sr=self.sr)
        if a in (2, 4, 5):
            x = impulsive_noise(x, self.rng)
        if a in (3, 5):
            x = stationary_noise(x, self.rng)
        m = np.abs(x).max()
        if m > 0:
            x = x / m * 0.9
        return x.astype(np.float32)
