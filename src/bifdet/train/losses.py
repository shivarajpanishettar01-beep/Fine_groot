"""Losses for the trainable rows (torch, imported lazily): BCE, focal, class-balanced weights, label smoothing."""
from __future__ import annotations

import numpy as np


def class_balanced_weights(y: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Cui et al. 2019 effective-number weights per class, normalised to mean 1 over classes."""
    counts = np.bincount(np.asarray(y).astype(int), minlength=2).astype(float)
    eff = (1 - beta ** counts) / (1 - beta)
    w = np.where(counts > 0, 1.0 / np.maximum(eff, 1e-12), 0.0)
    return w / w[w > 0].mean()


def focal_loss(logits, targets, alpha: float = 0.25, gamma: float = 2.0, smoothing: float = 0.0):  # type: ignore[no-untyped-def]
    import torch
    import torch.nn.functional as F

    t = targets.float() * (1 - smoothing) + 0.5 * smoothing
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * t + (1 - p) * (1 - t)
    a = alpha * t + (1 - alpha) * (1 - t)
    return (a * (1 - pt) ** gamma * bce).mean()


def bce_loss(logits, targets, pos_weight: float | None = None, smoothing: float = 0.0):  # type: ignore[no-untyped-def]
    import torch
    import torch.nn.functional as F

    t = targets.float() * (1 - smoothing) + 0.5 * smoothing
    pw = torch.tensor(pos_weight, device=logits.device) if pos_weight is not None else None
    return F.binary_cross_entropy_with_logits(logits, t, pos_weight=pw)


def detection_loss(branch_logit, branch_label, phase_logit=None, phase_label=None, phase_weight: float = 0.5):  # type: ignore[no-untyped-def]
    """Spec: focal(branch) + 0.5 * CE(phase). Phase term only where a phase label is given (>= 0)."""
    import torch.nn.functional as F

    loss = focal_loss(branch_logit, branch_label)
    if phase_logit is not None and phase_label is not None and phase_weight > 0:
        ok = phase_label >= 0
        if ok.any():
            loss = loss + phase_weight * F.cross_entropy(phase_logit[ok], phase_label[ok])
    return loss
