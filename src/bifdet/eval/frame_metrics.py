"""Frame-level metrics: AUROC, AUPRC, sensitivity at fixed specificity (read off the test ROC), ECE.

`sens_at_spec90` / `sens_at_spec95` are threshold-free summaries of the test ROC curve (the best sensitivity
among thresholds whose test specificity is >= 0.90 / 0.95). They are not the detection threshold. The detection
threshold comes from calibrate.py; its test sensitivity/specificity is reported separately
(`sens_at_theta`, `spec_at_theta`).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sens_at_spec(scores: np.ndarray, labels: np.ndarray, spec: float) -> float:
    y = np.asarray(labels).astype(int)
    if y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, np.asarray(scores, float))
    ok = (1 - fpr) >= spec - 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins on [0, 1]. `probs` must be probabilities."""
    p = np.asarray(probs, float)
    y = np.asarray(labels).astype(int)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("ECE needs probabilities in [0, 1]")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        w = bins == b
        if w.any():
            e += w.mean() * abs(y[w].mean() - p[w].mean())
    return float(e)


def frame_metrics(scores: np.ndarray, labels: np.ndarray, theta: float | None = None,
                  probabilities: bool = True) -> dict[str, float]:
    s = np.asarray(scores, float)
    y = np.asarray(labels).astype(int)
    two = y.min() != y.max()
    out = {
        "n": int(len(y)), "n_pos": int(y.sum()),
        "auroc": float(roc_auc_score(y, s)) if two else float("nan"),
        "auprc": float(average_precision_score(y, s)) if two else float("nan"),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "sens_at_spec90": sens_at_spec(s, y, 0.90),
        "sens_at_spec95": sens_at_spec(s, y, 0.95),
        "ece": ece(s, y) if probabilities else float("nan"),
    }
    if theta is not None:
        out["sens_at_theta"] = float((s[y == 1] >= theta).mean()) if (y == 1).any() else float("nan")
        out["spec_at_theta"] = float((s[y == 0] < theta).mean()) if (y == 0).any() else float("nan")
    return out
