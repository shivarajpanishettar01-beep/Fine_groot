import numpy as np
import pandas as pd

from bifdet.data.augment import AugmentConfig, augment
from bifdet.data.dataset import causal_window_index
from bifdet.data.hard_negatives import mine_hard_negatives


def test_causal_window_never_crosses_episodes():
    ep = np.array([0, 0, 0, 1, 1])
    fi = np.array([0, 1, 2, 0, 1])
    w = causal_window_index(ep, fi, 3)
    assert w.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4]]


def test_augment_keeps_range_and_shape():
    rng = np.random.default_rng(0)
    x = rng.random((64, 80)).astype(np.float32)
    y = augment(x, AugmentConfig(), rng)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_hard_negatives_only_train_session_negatives():
    lab = pd.DataFrame({"session": ["A", "A", "A", "B"], "episode": [0, 0, 0, 1], "t": [0.0, 0.5, 1.0, 0.0],
                        "phase": ["probe_lifted", "scan_along", "both_branches", "probe_lifted"],
                        "description": ["lift", "scan along toward the branches", "both branches of", "lift"],
                        "nonbifurcated_vein": [False] * 4, "both_branches_visible": [False, False, True, False]})
    hn = mine_hard_negatives(lab, np.array([0.9, 0.8, 0.99, 0.95]), {0: [(1.0, 1.0)], 1: []}, k=10,
                             train_session="A")
    assert set(hn["session"]) == {"A"} and not hn["both_branches_visible"].any()
    assert hn["category"].tolist() == ["pre_onset", "pre_onset"]   # both within 1 s before the onset at 1.0 s
