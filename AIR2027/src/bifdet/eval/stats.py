"""Uncertainty by episode: cluster bootstrap CIs and paired permutation tests.

Frames within an episode are strongly correlated, so every resampling unit here is the episode.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOT = 2000
N_PERM = 5000


@dataclass(frozen=True)
class CI:
    point: float
    lo: float
    hi: float
    n_used: int        # resamples that had both classes


def bootstrap_by_episode(metric_fn: Callable[[np.ndarray, np.ndarray], float], scores: np.ndarray,
                         labels: np.ndarray, episodes: np.ndarray, n: int = N_BOOT, seed: int = 0,
                         level: float = 0.95) -> CI:
    """Percentile CI of metric_fn(labels, scores) over episode resamples (with replacement).

    Resamples with a single class are skipped. With one test episode the interval is degenerate (lo == hi), and
    that is reported as it is: it says the split cannot measure uncertainty.
    """
    s, y, e = np.asarray(scores, float), np.asarray(labels).astype(int), np.asarray(episodes)
    ids = np.unique(e)
    members = [np.flatnonzero(e == k) for k in ids]
    point = float(metric_fn(y, s)) if y.min() != y.max() else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        w = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[w].min() == y[w].max():
            continue
        vals.append(metric_fn(y[w], s[w]))
    if len(vals) < 10:
        return CI(point, float("nan"), float("nan"), len(vals))
    a = (1 - level) / 2
    return CI(point, float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), len(vals))


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def permutation_test(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray, episodes: np.ndarray,
                     metric_fn: Callable[[np.ndarray, np.ndarray], float] = auroc, n: int = N_PERM,
                     seed: int = 0) -> dict[str, float]:
    """Paired, by episode: under H0 (A and B equally good) swapping A and B inside any episode changes nothing.

    Each permutation swaps the two methods' scores in a random half of the episodes. Statistic = metric(A) -
    metric(B) on the pooled frames. Two-sided p = (1 + #|perm| >= |obs|) / (1 + n). Scores must be on comparable
    scales (both probabilities); rank-based AUROC needs only that within an episode, not across.
    Swapping every episode only flips the sign, so the smallest attainable p is about 2 / 2^episodes. The paper's
    branch-view p-values enumerate all swaps instead (scripts/run_exact_tests.py).
    """
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    y, e = np.asarray(labels).astype(int), np.asarray(episodes)
    if not (len(a) == len(b) == len(y) == len(e)):
        raise ValueError("inputs must be aligned per frame")
    obs = metric_fn(y, a) - metric_fn(y, b)
    ids = np.unique(e)
    members = [np.flatnonzero(e == k) for k in ids]
    rng = np.random.default_rng(seed)
    more = 0
    for _ in range(n):
        aa, bb = a.copy(), b.copy()
        for i in np.flatnonzero(rng.random(len(ids)) < 0.5):
            w = members[i]
            aa[w], bb[w] = b[w], a[w]
        if abs(metric_fn(y, aa) - metric_fn(y, bb)) >= abs(obs) - 1e-12:
            more += 1
    return {"delta": float(obs), "p": float((1 + more) / (1 + n)), "n_perm": n, "n_episodes": int(len(ids)),
            "min_p_possible": float(max(2 / 2 ** len(ids), 1 / (1 + n)))}
