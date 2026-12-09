"""TIME-ONLY CONTROL (mandatory in every detection table).

Features: time alone. Head: the same standardised logistic regression as the view head. Same split, same
threshold procedure, same detection rule.

Two clocks:
- `frac`: frame index / last frame index of the episode, i.e. position in the episode (0-1). This is the source
  paper's control ("time in episode", RUN4), and the one that reproduces its 0.87. It is NOT causal: it uses the
  episode's length, which an online detector cannot know. It is the stronger bar, so it is the Table 1 row.
- `elapsed`: seconds since the episode start. Causal; the clock an online detector could use. Used for Table 2
  (robot-level replay) and as a second Table 1 row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLOCKS = ("frac", "elapsed")


def time_features(labels: pd.DataFrame, clock: str = "frac") -> np.ndarray:
    if clock == "frac":
        return labels["t_frac"].to_numpy(dtype=float)[:, None]
    if clock == "elapsed":
        return labels["t"].to_numpy(dtype=float)[:, None]
    raise ValueError(f"clock must be one of {CLOCKS}")
