"""The one evaluation protocol every method goes through (so every row of Table 1 is scored the same way).

For a method (features + head factory), a task and a split:
1. Training rows = the task's frames of the training session. Test rows = the task's frames of the test session.
2. Fit the head on all training rows; score the test rows.
3. Calibration scores come from the training block only, out-of-sample for the head: leave-one-SESSION-out if the block
   has several sessions (theta then has to hold on a session the head has not seen), else leave-one-episode-out.
   theta = select_threshold(calibration scores, target_spec). Saved to disk with its `theta_source`. An encoder trained
   on the block has seen every calibration session, so for trained rows only the head is out-of-sample.
   If the training session has fewer than 2 episodes with both classes, LOEO is impossible: theta is then chosen
   on the in-sample training scores and the calibration file records `theta_source: in_sample` (a known weakness
   of the existing 2-episode S1 session, reported in the table caption).
4. Write results/scores/<stem>.parquet: the test rows with `score`, plus the frame metadata.

Nothing here reads test labels before the scores are written; frame_metrics reads them afterwards.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from bifdet.data.labels import task_frames
from bifdet.data.splits import Split, check_no_leakage
from bifdet.detection.calibrate import save_threshold, select_threshold, specificity
from bifdet.utils.io import SCORES, score_name

HeadFactory = Callable[[], Any]


def _fit_score(make_head: HeadFactory, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    m = make_head()
    m.fit(x_tr, y_tr)
    return np.asarray(m.predict_proba(x_te)[:, 1], dtype=float)


def loeo_scores(make_head: HeadFactory, x: np.ndarray, y: np.ndarray, episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-group-out scores; `episodes` holds the group of each row (its episode, or its session).
    Returns (scores, scored_mask); folds whose training part has one class are
    skipped (their frames stay unscored)."""
    p = np.full(len(y), np.nan)
    for e in np.unique(episodes):
        te = episodes == e
        tr = ~te
        if tr.sum() == 0 or y[tr].min() == y[tr].max():
            continue
        p[te] = _fit_score(make_head, x[tr], y[tr], x[te])
    ok = ~np.isnan(p)
    return p, ok


def run(method: str, task: str, split: Split, labels: pd.DataFrame, features: np.ndarray,
        make_head: HeadFactory, seed: int = 0, target_spec: float = 0.90, write: bool = True,
        extra: dict[str, Any] | None = None) -> pd.DataFrame:
    """`features` rows are aligned to `labels` (the full frame-label table). NaN rows = no feature for that frame;
    a task frame without a feature raises."""
    rows = task_frames(labels, task)
    tr = rows[split.is_train(rows["session"])]
    te = rows[split.is_test(rows["session"])]
    check_no_leakage(tr, te)
    x_tr, x_te = features[tr.index.to_numpy()], features[te.index.to_numpy()]
    for name, x in (("train", x_tr), ("test", x_te)):
        if np.isnan(x).any():
            raise ValueError(f"{method}/{task}/{split.name}: {name} task frames without features")
    y_tr = tr["label"].to_numpy()
    if y_tr.min() == y_tr.max():
        raise ValueError(f"{task}/{split.name}: training session has one class only")

    score = _fit_score(make_head, x_tr, y_tr, x_te)

    groupings = [("episode", "loeo_train_session")]
    if tr["session"].nunique() > 1:
        groupings.insert(0, ("session", "loso_train_block"))
    for column, theta_source in groupings:
        cal, ok = loeo_scores(make_head, x_tr, y_tr, tr[column].to_numpy())
        if ok.sum() and len(np.unique(y_tr[ok])) == 2:
            s_cal, y_cal = cal[ok], y_tr[ok]
            break
    else:
        theta_source = "in_sample"
        s_cal, y_cal = _fit_score(make_head, x_tr, y_tr, x_tr), y_tr
    theta = select_threshold(s_cal, y_cal, target_spec)
    stem = score_name(method, task, split.name, seed)

    out = te[["session", "episode", "frame_idx", "t", "t_frac", "phase", "label"]].copy()
    out["score"] = score
    out["row"] = te.index.to_numpy()
    out["method"], out["task"], out["split"], out["seed"] = method, task, split.name, seed
    if write:
        SCORES.mkdir(parents=True, exist_ok=True)
        out.to_parquet(SCORES / f"{stem}.parquet", index=False)
        save_threshold(stem, theta, target_spec, split.train_session, {
            "theta_source": theta_source, "train_spec_at_theta": specificity(s_cal, y_cal, theta),
            "n_train_frames": int(len(tr)), "n_train_episodes": int(tr["episode"].nunique()),
            "n_calibration_frames": int(len(y_cal)), **(extra or {})})
    return out
