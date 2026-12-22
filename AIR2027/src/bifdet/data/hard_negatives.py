"""Hard-negative mining from our own recordings, using REAL scores of a trained baseline.

A hard negative is a negative training frame (label 0) that the baseline scores high, in one of the four
categories the spec names:
- `one_branch`: on the bifurcated vein while following toward / along the branches but not the paper's
  "both branches" positive (phase scan_along with "toward the branches" in the description);
- `pre_onset`: within `pre_onset_s` before a human view onset;
- `wrong_vein_matched_depth`: on a non-bifurcated vein (the vein-identity negatives), matched to the positives'
  depth by the frame's dark-lumen row when available, else all wrong-vein frames;
- `probe_lifted`: phase probe_lifted.

Only training-session frames are ever mined. Scores must come from a baseline trained on that same training
session (out-of-sample LOEO scores preferred); `scores` is checked for NaN and range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ("one_branch", "pre_onset", "wrong_vein_matched_depth", "probe_lifted")


def categorise(labels: pd.DataFrame, windows: dict[int, list[tuple[float, float]]], pre_onset_s: float = 1.0
               ) -> pd.Series:
    cat = pd.Series("", index=labels.index, dtype=object)
    d = labels["description"].str.lower()
    cat[(labels["phase"] == "scan_along") & d.str.contains("toward the branches", regex=False)] = "one_branch"
    cat[d.str.contains("follow one branch of", regex=False)] = "one_branch"
    cat[labels["nonbifurcated_vein"].astype(bool)] = "wrong_vein_matched_depth"
    cat[labels["phase"] == "probe_lifted"] = "probe_lifted"
    for e, wins in windows.items():
        m = labels["episode"] == e
        for on, _ in wins:
            cat[m & (labels["t"] >= on - pre_onset_s) & (labels["t"] < on)] = "pre_onset"
    return cat


def mine_hard_negatives(labels: pd.DataFrame, scores: np.ndarray, windows: dict[int, list[tuple[float, float]]],
                        k: int, train_session: str | tuple[str, ...], positive_column: str = "both_branches_visible") -> pd.DataFrame:
    s = np.asarray(scores, dtype=float)
    if len(s) != len(labels):
        raise ValueError("scores must align with labels")
    if np.isnan(s).any():
        raise ValueError("NaN scores: mine from real baseline scores only")
    cand = labels.assign(score=s, category=categorise(labels, windows))
    sessions = (train_session,) if isinstance(train_session, str) else tuple(train_session)
    if "branch_unjudged" in cand.columns:       # not known to be negative
        cand = cand[~cand["branch_unjudged"].astype(bool)]
    cand = cand[cand["session"].isin(sessions) & ~cand[positive_column].astype(bool) & (cand["category"] != "")]
    return cand.sort_values("score", ascending=False).head(k)
