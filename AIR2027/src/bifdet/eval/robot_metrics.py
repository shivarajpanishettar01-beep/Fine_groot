"""Robot-level metrics from offline replay of recorded episodes (no robot, no simulation).

Definitions (these must match the Table 2 caption word for word):
- detection_success   = episodes with >= 1 TP / episodes with >= 1 human view onset ("target episodes")
- wrong_vein_fp_rate  = episodes with >= 1 FP / episodes with no human view onset ("non-target episodes": the
                        probe never shows the target view, e.g. it stays on a non-bifurcated vein)
- fp_per_min          = FP events / search minutes; search time = episode time outside the human view windows and
                        outside the joining stretches (v2), where no event can be an FP
- time_to_detection   = first TP time - its human onset (s), mean and std over TP episodes (negative = early;
                        with joining stretches it can be earlier than -1 s)
- detection_stability = share of frames inside the human view windows with score >= theta
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bifdet.detection.rule import events_from_scores, match_events


def replay_episode(t: np.ndarray, scores: np.ndarray, windows: Sequence[tuple[float, float]], theta: float,
                   refractory_s: float = 1.0, tol_s: float = 1.0,
                   joining: Sequence[tuple[float, float]] = ()) -> dict[str, float]:
    t = np.asarray(t, float)
    s = np.asarray(scores, float)
    ev = events_from_scores(s, t, theta, refractory_s)
    m = match_events(ev, [a for a, _ in windows], tol_s, joining)
    inside = np.zeros(len(t), bool)
    for a, b in windows:
        inside |= (t >= a) & (t <= b)
    search = ~inside
    for a, b in joining:
        search &= ~((t >= a) & (t <= b))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    return {
        "target": bool(windows), "n_events": len(ev), "n_tp": m.n_tp, "n_fp": m.n_fp, "n_fn": m.n_fn,
        "ttd": (m.tp[0][1].t - m.tp[0][0]) if m.tp else float("nan"),
        "search_min": float(search.sum() * dt / 60.0),
        "stable_frames": int((s[inside] >= theta).sum()), "window_frames": int(inside.sum()),
        "event_times": [e.t for e in ev],
    }


def robot_metrics(per_episode: pd.DataFrame) -> dict[str, float]:
    """Aggregate `replay_episode` rows (one per episode)."""
    tgt = per_episode[per_episode["target"]]
    non = per_episode[~per_episode["target"]]
    ttd = tgt["ttd"].dropna()
    return {
        "n_target_episodes": int(len(tgt)), "n_nontarget_episodes": int(len(non)),
        "detection_success": float((tgt["n_tp"] > 0).mean()) if len(tgt) else float("nan"),
        "wrong_vein_fp_rate": float((non["n_fp"] > 0).mean()) if len(non) else float("nan"),
        "fp_per_min": float(per_episode["n_fp"].sum() / per_episode["search_min"].sum())
        if per_episode["search_min"].sum() > 0 else float("nan"),
        "time_to_detection_mean": float(ttd.mean()) if len(ttd) else float("nan"),
        "time_to_detection_std": float(ttd.std(ddof=0)) if len(ttd) else float("nan"),
        "detection_stability": float(tgt["stable_frames"].sum() / tgt["window_frames"].sum())
        if len(tgt) and tgt["window_frames"].sum() > 0 else float("nan"),
    }
