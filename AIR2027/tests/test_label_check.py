import numpy as np

from bifdet.data import label_check as C


def test_order_of_states():
    s = ["trunk"] * 20 + ["split"] * 3 + ["branches"] * 20 + ["trunk"] * 20 + ["other"] * 12 + ["trunk"] * 20
    assert C.one_scan(s) == [(20, 22, "short_state"), (42, 43, "no_split"), (63, 74, "vein2_gap")]
    assert C.one_scan(["trunk"] * 20 + ["split"] * 20 + ["branches"] * 20) == []


def scan(states, y0=0.0, dt=1 / 30):
    """A probe that moves 0.2 mm per frame along the vein."""
    n = len(states)
    return np.array(states, dtype=object), np.c_[np.zeros(n), y0 + np.arange(n) * 0.2, np.zeros(n)], np.arange(n) * dt


GOOD = ["trunk"] * 100 + ["split"] * 20 + ["branches"] * 100


def test_the_same_place_must_look_the_same():
    wrong = GOOD[:40] + ["branches"] * 20 + GOOD[60:]
    bad, share = C.other_scans({"a": scan(GOOD), "b": scan(GOOD), "c": scan(wrong)})
    assert bad["a"] == bad["b"] == [] and bad["c"] == [(40, 59)] and 0 < share < C.MAX_SHARE


def test_a_missing_vein_2_box_is_found():
    lost = GOOD[:40] + ["none"] * 20 + GOOD[60:]
    bad, _ = C.other_scans({"a": scan(GOOD), "b": scan(GOOD), "c": scan(lost)})
    assert bad["c"] == [(40, 59)] and bad["a"] == []


def test_far_away_scans_are_not_compared_and_a_moved_phantom_shows():
    bad, share = C.other_scans({"a": scan(GOOD), "b": scan(GOOD, y0=500.0)})
    assert bad == {"a": [], "b": []} and share == 0
    _, share = C.other_scans({"a": scan(["trunk"] * 60), "b": scan(["branches"] * 60)})
    assert share > C.MAX_SHARE


def test_missing_positions_are_skipped():
    s, p, t = scan(GOOD)
    p[:] = np.nan
    assert C.other_scans({"a": (s, p, t), "b": scan(GOOD)})[0]["a"] == []


def test_other_without_a_vein_2_box_is_none():
    b = {"box": [1, 1, 2, 2], "state": "visible"}
    r = [{"boxes": []}, {"boxes": [{**b, "label": "vein_1"}]}, {"boxes": [{**b, "label": "branch_a"}]}, {}]
    assert C.shown(r, ["other", "other", "other", "unsure"]).tolist() == ["none", "none", "other", "unsure"]
