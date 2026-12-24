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


def _pair_wins(s_pos: np.ndarray, i_pos: np.ndarray, s_neg: np.ndarray, i_neg: np.ndarray, n: int) -> np.ndarray:
    """W[i, j] = number of (positive of episode i, negative of episode j) pairs ranked correctly; a tie counts 1/2."""
    w = np.zeros((n, n))
    for j in range(n):
        neg = np.sort(s_neg[i_neg == j])
        if len(neg):
            wins = 0.5 * (np.searchsorted(neg, s_pos, "left") + np.searchsorted(neg, s_pos, "right"))
            w[:, j] = np.bincount(i_pos, weights=wins, minlength=n)
    return w


def sampled_swap_test(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray, episodes: np.ndarray,
                      n: int = 100_000, seed: int = 0, batch: int = 10_000) -> dict[str, float]:
    """The test of `permutation_test` for the pooled AUROC, fast enough for many episodes and many swaps.

    A pooled AUROC is a sum over pairs of episodes (one gives the positive, one the negative), and a swap only chooses
    which method's scores each episode of the pair uses. The four sums (a/a, a/b, b/a, b/b) are counted once per pair,
    so each swap costs one quadratic form instead of a sort of all frames.
    """
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    y = np.asarray(labels).astype(int)
    ids, inv = np.unique(np.asarray(episodes), return_inverse=True)
    if not (len(a) == len(b) == len(y) == len(inv)):
        raise ValueError("inputs must be aligned per frame")
    m, pos, neg = len(ids), y == 1, y == 0
    n_pairs = float(pos.sum()) * float(neg.sum())
    if n_pairs == 0:
        raise ValueError("both classes are needed")
    w = {(u, v): _pair_wins(su[pos], inv[pos], sv[neg], inv[neg], m) for u, su in (("a", a), ("b", b))
         for v, sv in (("a", a), ("b", b))}

    def delta(k: np.ndarray) -> np.ndarray:
        """k: (swaps, episodes), 1 = swapped. Returns AUROC(first) - AUROC(second) of each swap."""
        q = 1.0 - k
        quad = lambda l, mat, r: ((l @ mat) * r).sum(1)  # noqa: E731
        first = quad(q, w["a", "a"], q) + quad(q, w["a", "b"], k) + quad(k, w["b", "a"], q) + quad(k, w["b", "b"], k)
        second = quad(k, w["a", "a"], k) + quad(k, w["a", "b"], q) + quad(q, w["b", "a"], k) + quad(q, w["b", "b"], q)
        return (first - second) / n_pairs

    obs = float(delta(np.zeros((1, m)))[0])
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n:
        c = min(batch, n - done)
        hits += int((np.abs(delta(rng.integers(0, 2, (c, m)).astype(float))) >= abs(obs) - 1e-12).sum())
        done += c
    return {"delta": obs, "p": (1 + hits) / (1 + n), "min_p": max(2 / 2 ** m, 1 / (1 + n)), "n_episodes": m,
            "n_swaps": n}


def to_ranks(scores: np.ndarray) -> np.ndarray:
    """Scores -> average ranks in (0, 1]. A pooled AUROC does not change. Two methods whose probabilities have different
    ranges become comparable, which a swap of their scores inside an episode needs."""
    s = np.asarray(scores, float)
    _, inv, count = np.unique(s, return_inverse=True, return_counts=True)
    last = np.cumsum(count)
    return ((last - (count - 1) / 2)[inv]) / len(s)


def time_matched_auroc(scores: np.ndarray, labels: np.ndarray, times: np.ndarray, episodes: np.ndarray, width: float,
                       n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """AUROC over the (positive, negative) pairs that lie at the same moment of two DIFFERENT episodes.

    A pair counts if the two times differ by at most `width`. Timing says almost nothing about which frame of such a pair
    is the positive, so a detector that only follows time falls to about 0.5. Interval: bootstrap over episodes.
    """
    s, t = np.asarray(scores, float), np.asarray(times, float)
    y, e = np.asarray(labels).astype(int), np.asarray(episodes)
    if not (len(s) == len(t) == len(y) == len(e)):
        raise ValueError("inputs must be aligned per frame")
    ids = np.unique(e)
    m = len(ids)
    wins, pairs = np.zeros((m, m)), np.zeros((m, m))
    pos = [np.flatnonzero((e == k) & (y == 1)) for k in ids]
    neg = [np.flatnonzero((e == k) & (y == 0)) for k in ids]
    for i in range(m):
        for j in range(m):
            if i == j or not len(pos[i]) or not len(neg[j]):
                continue
            near = np.abs(t[pos[i]][:, None] - t[neg[j]][None, :]) <= width
            if near.any():
                d = s[pos[i]][:, None] - s[neg[j]][None, :]
                wins[i, j] = ((d > 0) + 0.5 * (d == 0))[near].sum()
                pairs[i, j] = near.sum()
    total = float(pairs.sum())
    out = {"auroc": float(wins.sum() / total) if total else float("nan"), "n_pairs": int(total),
           "n_episodes": int(((pairs.sum(0) + pairs.sum(1)) > 0).sum()), "width": float(width)}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot if total else 0):
        c = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
        k = c @ pairs @ c
        if k > 0:
            vals.append((c @ wins @ c) / k)
    a = (1 - level) / 2
    out["ci"] = [float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))] if len(vals) >= 10 else [float("nan")] * 2
    return out


def sign_flip_test(diffs: np.ndarray) -> dict[str, float]:
    """Exact two-sided test that paired differences are centred on 0, over all sign flips. For a few sessions only."""
    d = np.asarray(diffs, float)
    if not 1 <= len(d) <= 20:
        raise ValueError("needs 1 to 20 differences")
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    hits = np.abs((signs * d).sum(1)) >= abs(d.sum()) - 1e-12
    return {"mean": float(d.mean()), "p": float(hits.mean()), "min_p": float(2 / 2 ** len(d)), "n": len(d)}
