"""2-layer MLP head (32 hidden units), standardised inputs. sklearn, so it runs on cached features on CPU."""
from __future__ import annotations

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

HIDDEN = 32


def make_head(hidden: int = HIDDEN, alpha: float = 1e-3, seed: int = 0) -> Pipeline:
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, max_iter=500,
                                                         early_stopping=False, random_state=seed))
