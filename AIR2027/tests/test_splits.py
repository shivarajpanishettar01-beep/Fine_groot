import pandas as pd
import pytest

from bifdet.data import splits as S


def _lab():
    return pd.DataFrame({"session": ["A"] * 4 + ["B"] * 4, "episode": [0, 0, 1, 1, 2, 2, 3, 3]})


def test_session_split_disjoint():
    sp = S.session_split(_lab(), "A", "B")
    assert sp.train_episodes == [0, 1] and sp.test_episodes == [2, 3]
    tr, te = S.rows(_lab(), sp)
    assert set(tr["session"]) == {"A"} and set(te["session"]) == {"B"}


def test_same_session_refused():
    with pytest.raises(ValueError):
        S.session_split(_lab(), "A", "A")


def test_leakage_detected():
    tr = pd.DataFrame({"session": ["A"], "episode": [0]})
    te = pd.DataFrame({"session": ["B"], "episode": [0]})
    with pytest.raises(AssertionError):
        S.check_no_leakage(tr, te)


def test_named_splits_map_to_sessions():
    lab = pd.DataFrame({"session": ["session_20261124", "session_20261125"], "episode": [4, 0]})
    sp = S.named_split(lab, "s1_to_s2")
    assert sp.train_session == "session_20261124" and sp.test_episodes == [0]


def test_blocks_of_sessions():
    lab = pd.DataFrame({"session": ["a", "b", "c", "d"], "episode": [0, 1, 2, 3]})
    sp = S.session_split(lab, ["a", "b"], ["c", "d"])
    assert sp.train_episodes == [0, 1] and sp.test_episodes == [2, 3]
    assert sp.is_train(lab["session"]).tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        S.session_split(lab, ["a", "b"], ["b", "c"])


def test_dev_split_stays_inside_the_training_block(monkeypatch):
    monkeypatch.setattr(S, "blocks", lambda: {"S1": ("a", "b", "c"), "S2": ("d",)})
    lab = pd.DataFrame({"session": ["a", "b", "c", "d"], "episode": [0, 1, 2, 3]})
    sp = S.named_split(lab, "s1_dev_b__steps1200")
    assert sp.name == "s1_dev_b__steps1200" and S.is_dev(sp.name)
    assert sp.train_episodes == [0, 2] and sp.test_episodes == [1]
    assert not S.is_dev("s1_to_s2")
    with pytest.raises(KeyError):
        S.named_split(lab, "s1_dev_d")          # a session of the other block
    with pytest.raises(ValueError):
        S.named_split(lab, "s2_dev_d")          # nothing left to train on
