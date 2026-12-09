"""Unit tests for the us_teleop converter's numeric helpers (synthetic data, no bags)."""

import numpy as np

from sonata_groot import us_teleop as U


def test_vein_task():
    assert U.vein_task("vein_2") == "Scan vein 2 with the ultrasound probe."


def test_vein_task_refuses_unnumbered_folder():
    """Dec 2026 sessions live in `bifurcated_vein/`; without a label sheet there is no instruction."""
    import pytest
    with pytest.raises(ValueError, match="labels_"):
        U.vein_task("bifurcated_vein")


def test_make_grid_is_uniform_and_inside_overlap():
    g = U.make_grid([0.0, 0.13, 0.05], [10.0, 9.9, 9.95], 15.0)
    assert g[0] == 0.13 and g[-1] <= 9.9
    assert np.allclose(np.diff(g), 1 / 15.0)


def test_nearest_index_picks_closest_frame():
    src = np.array([0.0, 0.1, 0.2, 0.3])
    grid = np.array([0.0, 0.04, 0.06, 0.149, 0.31])
    assert U.nearest_index(src, grid).tolist() == [0, 0, 1, 1, 3]


def test_resample_uses_header_clock_and_interpolates():
    t = 1.795e9 + np.linspace(0, 2, 101)          # epoch-scale header stamps
    rel = t - t[0]
    pose = np.zeros((101, 7)); pose[:, 0] = rel; pose[:, 6] = 1.0    # x = t metres, identity quat
    wrench = np.zeros((101, 6)); wrench[:, 2] = 3.0 * rel
    img_t = t[0] + np.arange(0.05, 1.95, 1 / 27.4)
    data = {"pose_t": t, "pose": pose, "wrench_t": t, "wrench": wrench,
            "img_t": {"ultrasound": img_t}, "img": {"ultrasound": [None] * len(img_t)}}
    r = U.resample_episode(data, 15.0)
    assert np.allclose(np.diff(r["grid"]), 1 / 15.0)
    assert np.allclose(r["state"][:, 0], r["grid"], atol=1e-9)
    assert np.allclose(r["force_torque"][:, 2], 3.0 * r["grid"], atol=1e-9)
    assert r["img_offset"]["ultrasound"].max() <= 0.5 / 27.4 + 1e-9


def test_plan_episodes_splits_by_session(tmp_path):
    hdr = "episode,outcome\n"
    for vein, sess, rows in [("vein_1", "s1", "1,success\n2,discard\n3,failure\n"),
                             ("vein_1", "s2", "1,recovery\n2,success\n")]:
        d = tmp_path / vein / sess
        d.mkdir(parents=True)
        (d / "episodes.csv").write_text(hdr + rows)
    eps = U.plan_episodes([tmp_path / "vein_1" / "s1", tmp_path / "vein_1" / "s2"],
                          {("vein_1", "s1")})
    assert [(e.session, e.episode, e.split) for e in eps] == [
        ("s1", 1, "train"), ("s2", 1, "test"), ("s2", 2, "test"), ("s1", 3, "failure")]


# --------------------------------------------------------------------------
# Commanded twist, key marks and the label sheet (CAPTURE_PROTOCOL.md, 2026-12-07)
# --------------------------------------------------------------------------

import pytest


def test_hold_previous_is_a_step_not_a_ramp():
    src_t = np.array([0.0, 0.5, 1.0])
    vals = np.array([[1.0], [2.0], [0.0]])
    grid = np.array([-0.1, 0.0, 0.25, 0.5, 0.99, 1.0, 2.0])
    out = U.hold_previous(src_t, vals, grid)[:, 0]
    assert out.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0]


@pytest.mark.parametrize("text,key,name", [
    ("A", "A", "view_onset"),
    (" b ", "B", "view_complete"),
    ('{"key": "R"}', "R", "recovery_start"),
    ('{"mark": "f", "note": "x"}', "F", "failure_onset"),
    ("gel", "gel", None),
    ("{not json", "{not json", None),
])
def test_parse_mark(text, key, name):
    assert U.parse_mark(text) == (key, name)


def _synthetic(with_twist=True, marks=()):
    t = 1.795e9 + np.linspace(0, 2, 101)
    pose = np.zeros((101, 7)); pose[:, 6] = 1.0
    img_t = t[0] + np.arange(0.05, 1.95, 1 / 27.4)
    data = {"pose_t": t, "pose": pose, "wrench_t": t, "wrench": np.zeros((101, 6)),
            "img_t": {"ultrasound": img_t}, "img": {"ultrasound": [None] * len(img_t)},
            "marks": [{"topic": U.MARKS_TOPIC, "t": t[0] + dt, "key": k,
                       "name": U.MARK_NAMES.get(k), "raw": k} for k, dt in marks]}
    if with_twist:
        tt = t[0] + np.array([0.0, 1.0])                     # 10 mm/s in x, then stop at t=1 s
        data.update(twist_t=tt, twist=np.array([[0.01, 0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0, 0]]))
    return data


def test_resample_holds_twist_and_places_marks_on_the_grid():
    r = U.resample_episode(_synthetic(marks=[("A", 0.70), ("B", 1.50)]), 15.0)
    g = r["grid"] - r["grid"][0]
    tw = r["teleop_twist"]
    abs_t = r["grid"] + r["t0"] - 1.795e9                  # grid in the twist's clock
    assert np.allclose(tw[abs_t < 1.0, 0], 0.01) and np.allclose(tw[abs_t >= 1.0, 0], 0.0)
    a, b = r["marks"]
    assert (a["key"], a["name"], b["name"]) == ("A", "view_onset", "view_complete")
    start = r["grid"][0] + r["t0"] - 1.795e9               # first grid row, same clock
    assert a["t_s"] == pytest.approx(0.70 - start, abs=1e-4)
    assert a["frame"] == int(np.rint(a["t_s"] * 15.0)) and a["inside"] and b["inside"]
    assert len(g) == len(tw)


def test_resample_without_twist_still_works():
    r = U.resample_episode(_synthetic(with_twist=False), 15.0)
    assert "teleop_twist" not in r and r["marks"] == []


LABEL_HDR = "session_id,split,episode,command,start_pose,start_condition,outcome,discard_reason,reached\n"


def _session(tmp_path, episodes, labels=None, name="s1"):
    d = tmp_path / "vein_2" / name
    d.mkdir(parents=True)
    (d / "episodes.csv").write_text("episode,outcome\n" + "".join(f"{e},success\n" for e in episodes))
    if labels is not None:
        (d / f"labels_bif2_{name}.csv").write_text(LABEL_HDR + labels)
    return d


def test_label_sheet_sets_language_and_outcome(tmp_path):
    d = _session(tmp_path, [1, 2, 3, 4], labels=(
        "bif2_s1,train,1,A,1,correct,success,,A\n"
        "bif2_s1,train,2,B,wrong_vein1,recovery,recovery_success,,B\n"
        "bif2_s1,train,3,both,2,correct,failure,,none\n"
        "bif2_s1,train,4,,3,correct,discard,force 16 N,none\n"))
    eps = U.plan_episodes([d], {("vein_2", "s1")})
    got = {e.episode: (e.split, e.outcome, e.language()) for e in eps}
    assert got == {
        1: ("train", "success", "At the bifurcation of vein 2, take branch A."),
        2: ("train", "recovery", "At the bifurcation of vein 2, take branch B."),
        3: ("failure", "failure", "At the bifurcation of vein 2, show both branches."),
    }                                                       # 4 discarded
    assert eps[0].labels["start_pose"] == "1"


def test_no_label_sheet_keeps_the_vein_sentence(tmp_path):
    d = _session(tmp_path, [1])
    (e,) = U.plan_episodes([d], {("vein_2", "s1")})
    assert e.labels is None and e.language() == "Scan vein 2 with the ultrasound probe."


@pytest.mark.parametrize("rows,match", [
    ("bif2_s1,train,1,A,1,correct,succes,,A\n", "outcome"),
    ("bif2_s1,train,1,C,1,correct,success,,A\n", "command"),
    ("bif2_s1,train,1,,1,correct,success,,A\n", "needs a command"),
    ("bif2_s1,train,1,A,1,correct,success,,A\nbif2_s1,train,1,A,1,correct,success,,A\n", "twice"),
    ("bif2_s1,train,1,A,1,correct,success,,A\nbif2_s1,train,9,A,1,correct,success,,A\n", "disagree"),
    ("bif2_s1,test,1,A,1,correct,success,,A\n", "split"),
])
def test_label_sheet_errors_are_refused(tmp_path, rows, match):
    d = _session(tmp_path, [1], labels=rows)
    with pytest.raises(AssertionError, match=match):
        U.plan_episodes([d], {("vein_2", "s1")})


def test_write_meta_declares_twist_only_when_every_episode_has_it(tmp_path):
    base = {"length": 10, "split": "train", "image_shapes": {"ultrasound": [800, 794]}}
    with_t = [dict(base, episode_index=0, has_teleop_twist=True),
              dict(base, episode_index=1, has_teleop_twist=True)]
    info = U.write_meta(tmp_path / "a", with_t, ["t"], ["ultrasound"], 15.0, {})
    assert U.TWIST_COLUMN in info["features"]
    mixed = [with_t[0], dict(base, episode_index=1)]
    info = U.write_meta(tmp_path / "b", mixed, ["t"], ["ultrasound"], 15.0, {})
    assert U.TWIST_COLUMN not in info["features"]


def test_detection_label_sheet_is_ignored(tmp_path):
    """Protocol v2 sheets (type column, no command) belong to the detection repo; the policy converter skips them."""
    (tmp_path / "labels_det_s01_20261210.csv").write_text(
        "session_id,block,episode,type,outcome\ndet_s01_20261210,S1,1,T-long,ok\n")
    assert U.load_labels(tmp_path) is None
