"""The view head of the source paper: StandardScaler + L2 logistic regression, C = 1 (fixed before any held-out
number was seen; rss27 usintent/leakage/view_head.py). The scaler is fit on training frames only."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

C = 1.0


def make_head(C: float = C, class_weight: str | None = None, seed: int = 0) -> Pipeline:  # noqa: N803
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight=class_weight,
                                                              random_state=seed))
