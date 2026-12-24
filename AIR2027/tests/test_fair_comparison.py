"""Rank swap, time-matched AUROC, equal-size block comparison and the decision rule."""
import numpy as np
import pandas as pd
import pytest

from bifdet.data import splits as S
from bifdet.eval.decision import decide
from bifdet.eval.stats import auroc, sign_flip_test, time_matched_auroc, to_ranks


def test_ranks_keep_the_auroc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)                    # with ties
    assert auroc(y, to_ranks(s)) == pytest.approx(auroc(y, s))
    assert to_ranks([3.0, 1.0, 3.0]).tolist() == pytest.approx([2.5 / 3, 1 / 3, 2.5 / 3])


def test_time_matching_removes_the_clock_but_not_the_image():
    # odd episodes show the view from 40% of the episode on, even ones from 60% on
    t = np.tile(np.linspace(0, 1, 101), 10)
    e = np.repeat(np.arange(10), 101)
    y = (t >= np.where(e % 2, 0.4, 0.6)).astype(int)
    assert auroc(y, t) > 0.9
    clock, image = (time_matched_auroc(s, y, t, e, 0.05, n_boot=50) for s in (t, y.astype(float)))
    assert abs(clock["auroc"] - 0.5) < 0.2 and image["auroc"] == 1.0
    assert clock["n_pairs"] == image["n_pairs"] > 0


def test_time_matching_without_pairs_gives_no_number():
    r = time_matched_auroc([0.1, 0.9], [0, 1], [0.0, 1.0], [0, 1], 0.05)
    assert np.isnan(r["auroc"]) and r["n_pairs"] == 0


def test_sign_flip():
    r = sign_flip_test([0.1, 0.2, 0.3])
    assert r["p"] == pytest.approx(0.25) and r["min_p"] == 0.25
    assert sign_flip_test([0.0, 0.0])["p"] == 1.0


def test_cross_split_has_the_size_of_the_dev_split(monkeypatch):
    bl = {"S1": ("a", "b", "c"), "S2": ("d", "e", "f")}
    monkeypatch.setattr(S, "blocks", lambda: bl)
    lab = pd.DataFrame({"session": list("abcdef"), "episode": range(6)})
    used = []
    for h in bl["S2"]:
        dev, cross = S.named_split(lab, f"s2_dev_{h}"), S.named_split(lab, f"s2_cross_{h}__steps900")
        assert dev.test_sessions == cross.test_sessions == (h,)
        assert len(dev.train_sessions) == len(cross.train_sessions) == 2
        assert set(cross.train_sessions) < set(bl["S1"])
        used += cross.train_sessions
    assert sorted(used) == list("aabbcc")
    assert S.is_cross("s2_cross_d__steps900") and not S.is_dev("s2_cross_d")
    with pytest.raises(KeyError):
        S.named_split(lab, "s2_cross_a")


def test_decision_rule():
    rule = {"min_detection_share": 0.5, "max_false_alarm_share": 0.25, "alpha": 0.05, "beat": ["pixels"]}
    good = {d: {"time_only_frac": {"delta": 0.2, "p": 0.01}, "pixels": {"delta": 0.1, "p": 0.5}} for d in ("ab", "ba")}
    assert decide(good, (5, 10), (1, 4), rule)["passed"]
    assert not decide(good, (4, 10), (1, 4), rule)["passed"]
    assert not decide(good, (5, 10), (2, 4), rule)["passed"]
    bad = {**good, "ba": {**good["ba"], "pixels": {"delta": -0.1, "p": 0.5}}}
    assert not decide(bad, (5, 10), (1, 4), rule)["passed"]
    with pytest.raises(ValueError):
        decide(good, (5, 10), (1, 4), {**rule, "max_false_alarm_share": None})
