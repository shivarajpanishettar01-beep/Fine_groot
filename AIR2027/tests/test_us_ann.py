import json

import numpy as np
import pytest

from bifdet.data import us_ann as U


def box(label, x0=100.0, x1=200.0, state="visible"):
    return {"label": label, "box": [x0, 50.0, x1, 150.0], "state": state}


@pytest.mark.parametrize("rec,state", [
    ({"boxes": [box("vein_2")], "stage": "trunk"}, "trunk"),
    ({"boxes": [box("vein_2")], "stage": "bifurcation"}, "split"),
    ({"boxes": [box("vein_2")], "stage": "branches"}, "unsure"),                      # the person merged the draft's boxes
    ({"boxes": [box("branch_a"), box("branch_b", 220, 300)], "stage": "trunk"}, "branches"),       # the boxes win
    ({"boxes": [box("branch_a"), box("branch_b", 220, 300), box("vein_3", 400, 500)]}, "branches"),
    ({"boxes": [box("branch_a"), box("branch_b", 560, 640)]}, "other"),               # cut by the image edge
    ({"boxes": [box("branch_a"), box("branch_b", state="not visible")]}, "other"),
    ({"boxes": [box("branch_a"), box("branch_b", 220, 300, "uncertain")]}, "unsure"),
    ({"boxes": [box("branch_a"), box("branch_a", 220, 300)]}, "unsure"),              # same name twice
    ({"boxes": [box("branch_a"), box("vein_2", 220, 300)]}, "unsure"),
    ({"boxes": [box("vein_1")]}, "other"),
    ({"boxes": [], "contact": "full contact"}, "other"),
    ({"boxes": [], "contact": "no contact"}, "unsure"),
    ({"boxes": []}, "unsure"),
])
def test_view_state(rec, state):
    assert U.view_state(rec, image_width=640) == state


def test_split_needs_a_decision():
    s = ["trunk", "split", "branches", "other", "unsure"]
    assert U.branch_visible(s, -1).tolist() == [0, -1, 1, 0, -1]
    assert U.branch_visible(s, 1).tolist() == [0, 1, 1, 0, -1]
    with pytest.raises(ValueError):
        U.branch_visible(s, None)


def test_every_change_needs_a_person():
    s = ["trunk"] * 40 + ["branches"] * 40
    assert U.unreviewed_changes(s, set()) == [0]
    assert U.unreviewed_changes(s, {5}) == [40]
    assert U.unreviewed_changes(s, {33}) == []
    rec = [{"boxes_ok": "yes"}, {}, {}]
    objects = {"a": {"keys": {"1": {"src": "draft"}, "2": {"src": "human"}}}}
    assert U.reviewed_frames(rec, objects) == {0, 2}


def test_frames_are_matched_by_time():
    t_ns = 10 ** 18 + (np.arange(4) * 40e6).astype(np.int64)
    j, gap = U.nearest_frames(np.array([0.0, 0.033, 0.066, 0.1]), t_ns)
    assert j.tolist()[:3] == [0, 1, 2] and gap == pytest.approx(20.0, abs=0.1)


def test_segments_and_back():
    s = np.array(["trunk", "trunk", "split", "branches"], dtype=object)
    g = U.segments(3, np.arange(4), s, U.branch_visible(s, -1))
    assert g[["start_frame", "end_frame"]].to_numpy().tolist() == [[0, 1], [2, 2], [3, 3]]
    assert U.expand(g)["branch_visible"].tolist() == [0, 0, -1, 1]


def test_episode_map(tmp_path):
    a, b = tmp_path / "m.json", tmp_path / "episodes.jsonl"
    a.write_text(json.dumps({"0": "s/ep_0001"}))
    b.write_text(json.dumps({"episode_index": 0, "source": {"eid": "s/ep_0001"}}) + "\n")
    assert U.episode_ids(a) == U.episode_ids(b) == {0: "s/ep_0001"}
