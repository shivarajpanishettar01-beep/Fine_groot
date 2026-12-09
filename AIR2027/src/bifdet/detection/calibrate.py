"""Threshold selection. The ONLY place theta is set.

theta is chosen on the TRAINING session, at the target specificity, and saved to results/calibration/<stem>.json.
Evaluation loads it with `load_threshold`; nothing recomputes it on the test session.

The training-session scores used here must be out-of-sample for the head (leave-one-episode-out inside the
training session; see eval/protocol.py). In-sample scores of a 2048-d logistic head are near-perfectly separated,
which would make theta meaningless.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from bifdet.utils.io import CALIBRATION, read_json, write_json


def select_threshold(scores_train: np.ndarray, labels_train: np.ndarray, target_spec: float = 0.90) -> float:
    """Smallest threshold whose specificity on the training negatives is >= target_spec.

    Specificity at theta = share of negatives with score < theta. Returns the (target_spec)-quantile boundary of
    the negative scores, nudged up to the next distinct value so the achieved specificity is at least the target.
    """
    s = np.asarray(scores_train, dtype=float)
    y = np.asarray(labels_train).astype(int)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        raise ValueError("no negative frames in the training session")
    if not 0 < target_spec < 1:
        raise ValueError("target_spec must be in (0, 1)")
    k = int(np.ceil(target_spec * len(neg)))          # need at least k negatives strictly below theta
    if k >= len(neg):
        return float(np.nextafter(neg[-1], np.inf))
    theta = neg[k - 1] if k > 0 else neg[0]
    # nextafter puts every negative equal to neg[k-1] strictly below theta, so ties cannot lower the specificity
    return float(np.nextafter(theta, np.inf))


def specificity(scores: np.ndarray, labels: np.ndarray, theta: float) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels).astype(int)
    return float((s[y == 0] < theta).mean())


def sensitivity(scores: np.ndarray, labels: np.ndarray, theta: float) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels).astype(int)
    return float((s[y == 1] >= theta).mean()) if (y == 1).any() else float("nan")


def save_threshold(stem: str, theta: float, target_spec: float, train_session: str, info: dict[str, Any]) -> Path:
    return write_json(CALIBRATION / f"{stem}.json", {"theta": theta, "target_spec": target_spec,
                                                     "source": "train_session", "train_session": train_session,
                                                     **info})


def load_threshold(stem: str) -> dict[str, Any]:
    c = read_json(CALIBRATION / f"{stem}.json")
    if c.get("source") != "train_session":
        raise ValueError(f"{stem}: threshold not selected on the training session")
    return c
