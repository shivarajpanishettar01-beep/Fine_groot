"""Image-swap ablation: does the policy's output depend on the images it is shown?

For each test chunk the policy is run twice: once on its own observation, once with
the images (all streams, or one stream) taken from a DIFFERENT test episode of the same
vein at a comparable time. State, language and the reference pose are unchanged, so
any change in the commanded path is caused by the images alone.

    change_mm   mean over the horizon of |swapped - baseline| translation, mm
    err_*_mm    mean over the horizon of |prediction - recorded future|, mm

Reading: change ~ 0 and err_swap ~ err_base -> the images do not drive the output
(the policy is running on state/momentum). A large change with err_swap > err_base
means the images carry information the policy uses correctly.

This is still open-loop: the swapped image comes from the demonstrations, so it
answers "is the image used", not "would the robot recover".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def chunk_mm(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over horizon of the translation distance between two chunks (metres in, mm out)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a[:, :3] - b[:, :3], axis=1).mean() * 1000.0)


def partner_map(episodes_by_group: dict[str, Sequence[int]]) -> dict[int, int]:
    """Deterministic partner: within each group, the episode half the list away."""
    out: dict[int, int] = {}
    for eps in episodes_by_group.values():
        eps = sorted(eps)
        n = len(eps)
        assert n >= 2, "need at least two episodes per group to swap images"
        for i, e in enumerate(eps):
            out[e] = eps[(i + max(1, n // 2)) % n]
    return out


def nearest_t(available: Sequence[int], t: int) -> int:
    arr = np.asarray(sorted(available))
    return int(arr[np.abs(arr - t).argmin()])


def summarise(rows: list[dict[str, Any]], seed: int = 0) -> dict[str, Any]:
    """Aggregate per-sample rows {mode, phase, change_mm, err_base_mm, err_swap_mm, episode}."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    by_mode: dict[str, list] = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)

    def block(rs):
        ch = np.array([r["change_mm"] for r in rs])
        eb = np.array([r["err_base_mm"] for r in rs])
        es = np.array([r["err_swap_mm"] for r in rs])
        per_ep = defaultdict(list)
        for r in rs:
            per_ep[r["episode"]].append(r["err_swap_mm"] - r["err_base_mm"])
        d = np.array([np.mean(v) for v in per_ep.values()])
        boots = [rng.choice(d, len(d)).mean() for _ in range(2000)] if len(d) > 1 else [d.mean()]
        return {"n": len(rs), "n_episodes": len(d),
                "change_mm_median": round(float(np.median(ch)), 3),
                "change_mm_mean": round(float(ch.mean()), 3),
                "err_base_mm": round(float(eb.mean()), 3),
                "err_swap_mm": round(float(es.mean()), 3),
                "err_increase_mm_per_episode": round(float(d.mean()), 3),
                "ci95": [round(float(np.percentile(boots, 2.5)), 3),
                         round(float(np.percentile(boots, 97.5)), 3)]}

    for mode, rs in by_mode.items():
        out[mode] = {"all": block(rs)}
        phases = sorted({r["phase"] for r in rs})
        for ph in phases:
            sub = [r for r in rs if r["phase"] == ph]
            if len(sub) >= 5:
                out[mode][ph] = block(sub)
    return out
