"""Detection metrics for anti-spoofing.

Convention: ``score`` = model's spoof score (higher => more likely spoof), ``label`` = 1 for spoof
(positive class), 0 for bona-fide. All functions accept numpy arrays or lists.

- ``compute_eer``  : Equal Error Rate (primary metric).
- ``compute_min_dcf`` : normalized minimum detection cost (self-contained; priors configurable).
  NOTE: this is a spoof-only detection cost, NOT the ASVspoof t-DCF (which additionally requires an
  ASV system's target/nontarget scores that ArFake does not provide). Documented as such in the paper.
- ``balanced_accuracy`` : at the EER threshold.

Run ``python -m src.eval.metrics`` for a self-test on synthetic separable scores.
"""
from __future__ import annotations

import numpy as np


def compute_eer(scores, labels) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")

    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thr[idx])


def compute_min_dcf(scores, labels, p_spoof: float = 0.5,
                    c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    """Normalized minimum detection cost over all thresholds (spoof = positive)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return float("nan")

    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    p_tar = 1.0 - p_spoof
    dcf = c_miss * p_spoof * fnr + c_fa * p_tar * fpr
    default = min(c_miss * p_spoof, c_fa * p_tar)
    return float(np.min(dcf) / default)


def balanced_accuracy(scores, labels, threshold: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    pred = (scores >= threshold).astype(int)
    accs = []
    for c in (0, 1):
        m = labels == c
        if m.sum() > 0:
            accs.append((pred[m] == c).mean())
    return float(np.mean(accs)) if accs else float("nan")


def evaluate_scores(scores, labels, metrics=("eer", "min_dcf", "bal_acc")) -> dict:
    eer, thr = compute_eer(scores, labels)
    out = {}
    if "eer" in metrics:
        out["eer"] = eer
        out["eer_threshold"] = thr
    if "min_dcf" in metrics:
        out["min_dcf"] = compute_min_dcf(scores, labels)
    if "bal_acc" in metrics:
        out["bal_acc"] = balanced_accuracy(scores, labels, thr)
    return out


def _selftest() -> None:
    rng = np.random.default_rng(0)
    # well-separated: spoof scores high, bona low -> EER near 0
    spoof = rng.normal(3.0, 1.0, 1000)
    bona = rng.normal(-3.0, 1.0, 1000)
    scores = np.concatenate([spoof, bona])
    labels = np.concatenate([np.ones(1000), np.zeros(1000)])
    eer, thr = compute_eer(scores, labels)
    print(f"separable EER = {eer:.4f} (expect ~0), thr={thr:.2f}")
    assert eer < 0.02
    # random -> EER near 0.5
    scores2 = rng.normal(0, 1, 2000)
    eer2, _ = compute_eer(scores2, labels)
    print(f"random EER = {eer2:.4f} (expect ~0.5)")
    assert 0.4 < eer2 < 0.6
    dcf_sep = compute_min_dcf(scores, labels)
    dcf_rand = compute_min_dcf(scores2, labels)
    print(f"min_dcf separable={dcf_sep:.4f} (expect ~0), random={dcf_rand:.4f} (expect ~1)")
    assert dcf_sep < 0.1 and dcf_rand > 0.8
    print("metrics self-test: OK")


if __name__ == "__main__":
    _selftest()
