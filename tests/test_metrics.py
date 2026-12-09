import numpy as np
import pytest

from bifdet.detection.calibrate import select_threshold, specificity
from bifdet.eval.frame_metrics import ece, frame_metrics, sens_at_spec
from bifdet.eval.stats import auroc, bootstrap_by_episode, permutation_test


def test_auroc_auprc_hand_computed():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    m = frame_metrics(s, y)
    assert m["auroc"] == pytest.approx(0.75)                    # 3 of 4 pos-neg pairs ordered
    assert m["auprc"] == pytest.approx((1 / 1 + 2 / 3) / 2)     # precision at each positive, averaged


def test_sens_at_spec():
    y = np.array([0] * 10 + [1] * 2)
    s = np.r_[np.arange(10) / 10, 0.95, 0.5]
    assert sens_at_spec(s, y, 0.90) == pytest.approx(0.5)


def test_threshold_reproduces_target_spec_on_train():
    rng = np.random.default_rng(0)
    s = rng.random(1000)
    y = (rng.random(1000) < 0.3).astype(int)
    for spec in (0.8, 0.9, 0.95):
        th = select_threshold(s, y, spec)
        got = specificity(s, y, th)
        assert got >= spec and got - spec < 0.01


def test_threshold_with_ties():
    s = np.array([0.5] * 10 + [0.9])
    y = np.array([0] * 10 + [1])
    th = select_threshold(s, y, 0.9)
    assert specificity(s, y, th) == 1.0


def test_ece_perfect_and_bad():
    assert ece(np.array([0.0, 1.0]), np.array([0, 1])) == 0.0
    assert ece(np.array([1.0, 1.0]), np.array([0, 0])) == 1.0


def test_bootstrap_single_episode_degenerate():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    ci = bootstrap_by_episode(auroc, s, y, np.zeros(4), n=50)
    assert ci.lo == ci.hi == 1.0


def test_permutation_identical_methods_not_significant():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    e = np.repeat(np.arange(10), 20)
    s = rng.random(200)
    r = permutation_test(s, s, y, e, n=200)
    assert r["delta"] == 0 and r["p"] == 1.0


def test_permutation_detects_clear_difference():
    rng = np.random.default_rng(2)
    e = np.repeat(np.arange(12), 30)
    y = rng.integers(0, 2, len(e))
    good = y + rng.normal(0, 0.3, len(e))
    bad = rng.random(len(e))
    r = permutation_test(good, bad, y, e, n=500)
    assert r["delta"] > 0.3 and r["p"] < 0.01
