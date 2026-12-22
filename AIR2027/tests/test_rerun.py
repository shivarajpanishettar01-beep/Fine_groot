"""Parts added for the v2 run: sampled swap test, session-wise calibration, seeds in file names, pixel grid."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from bifdet import methods as M
from bifdet.baselines.pixels import downsample_gray, grid_mean
from bifdet.data.splits import session_split
from bifdet.eval import protocol
from bifdet.eval.stats import sampled_swap_test
from bifdet.heads import logistic
from bifdet.utils.io import feature_name


def test_sampled_swap_test_agrees_with_enumeration():
    rng = np.random.default_rng(0)
    e = np.repeat(np.arange(6), 20)
    y = rng.integers(0, 2, len(e))
    a, b = np.round(y + rng.normal(0, 1.0, len(e)), 1), np.round(rng.normal(0, 1.0, len(e)), 1)      # rounded: with ties
    obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    hits = 0
    for s in product((False, True), repeat=6):
        k = np.array(s)[e]
        hits += abs(roc_auc_score(y, np.where(k, b, a)) - roc_auc_score(y, np.where(k, a, b))) >= abs(obs) - 1e-12
    r = sampled_swap_test(a, b, y, e, n=20_000)
    assert r["delta"] == pytest.approx(obs) and r["n_episodes"] == 6
    assert r["p"] == pytest.approx(hits / 64, abs=0.02)


@pytest.mark.parametrize("sessions,source", [(["a", "a", "a", "a"], "loeo_train_session"),
                                             (["a", "a", "b", "b"], "loso_train_block")])
def test_threshold_leaves_out_sessions_when_the_block_has_several(monkeypatch, sessions, source):
    n = 20
    lab = pd.DataFrame({"session": np.repeat([*sessions, "t"], n), "episode": np.repeat(np.arange(5), n),
                        "frame_idx": np.tile(np.arange(n), 5), "phase": "scan_along", "branch_task": True})
    lab["t"], lab["t_frac"] = lab["frame_idx"] / 30.0, lab["frame_idx"] / (n - 1)
    lab["both_branches_visible"] = lab["frame_idx"] >= n // 2
    saved = {}
    monkeypatch.setattr(protocol, "save_threshold", lambda stem, theta, spec, train, info: saved.update(info))
    monkeypatch.setattr(protocol, "SCORES", type("P", (), {"mkdir": lambda *a, **k: None, "__truediv__": lambda s, o: o})())
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *a, **k: None)
    protocol.run("m", "branch_view", session_split(lab, sorted(set(sessions)), "t"), lab, lab[["t"]].to_numpy(),
                 logistic.make_head)
    assert saved["theta_source"] == source


def test_seeds_have_their_own_files():
    assert feature_name("groot_lora", 1, "branch_view", "s1_to_s2") == "groot_lora__branch_view__s1_to_s2__seed1"
    assert feature_name("act_encoder", 2) == "act_encoder__seed2"
    assert M.score_seed("groot_lora", 2) == 2 and M.score_seed("time_only_frac", 2) == 0


def test_grid_mean_matches_block_average_when_sizes_divide():
    f = np.random.default_rng(0).integers(0, 255, (3, 96, 128)).astype(np.uint8)
    assert np.allclose(grid_mean(f), np.stack([downsample_gray(x) for x in f]), atol=1e-3)
    assert grid_mean(np.full((2, 256, 256), 7, np.uint8)).shape == (2, 48, 64)
