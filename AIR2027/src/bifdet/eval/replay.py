"""Offline replay of a detector over whole recorded episodes (robot-level evaluation, Table 2).

The head is fit exactly as in eval/protocol.py (training-session task frames), then applied to EVERY frame of
each test-session episode in order, including frames outside the task (probe lifted, sliding, wrong vein): an
online detector sees all of them. theta is loaded from the calibration file of the same (method, task, split,
seed); it is never recomputed here.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from bifdet.data.labels import JOINING, task_frames, view_windows
from bifdet.data.splits import Split
from bifdet.detection.calibrate import load_threshold
from bifdet.eval.robot_metrics import replay_episode, robot_metrics
from bifdet.utils.io import MissingResult, score_name


def replay(method: str, task: str, split: Split, labels: pd.DataFrame, features: np.ndarray,
           make_head: Callable[[], Any], seed: int = 0, refractory_s: float = 1.0, tol_s: float = 1.0,
           window_column: str = "both_branches_visible") -> tuple[pd.DataFrame, dict[str, float]]:
    cal = load_threshold(score_name(method, task, split.name, seed))
    rows = task_frames(labels, task)
    tr = rows[split.is_train(rows["session"])]
    head = make_head()
    head.fit(features[tr.index.to_numpy()], tr["label"].to_numpy())
    test = labels[split.is_test(labels["session"])]
    x = features[test.index.to_numpy()]
    if np.isnan(x).any():
        missing = test[np.isnan(x).any(axis=1)]
        raise MissingResult(f"{method}: {len(missing)} of {len(test)} test-session frames have no feature; replay "
                            "needs every frame of each episode (extract features for all frames, not only the "
                            "labelled task frames)")
    score = head.predict_proba(x)[:, 1]
    wins = view_windows(labels, column=window_column)
    join = view_windows(labels, merge_gap_s=0.0, column=JOINING) if JOINING in labels.columns else {}
    per = []
    for e in sorted(test["episode"].unique()):
        w = (test["episode"] == e).to_numpy()
        r = replay_episode(test.loc[w, "t"].to_numpy(), score[w], wins.get(int(e), []), cal["theta"],
                           refractory_s, tol_s, join.get(int(e), []))
        r["episode"] = int(e)
        per.append(r)
    per_df = pd.DataFrame(per)
    return per_df, {**robot_metrics(per_df), "theta": cal["theta"], "theta_source": cal["theta_source"]}
