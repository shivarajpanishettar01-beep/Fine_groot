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


def rec(source, state, boxes, stage="trunk"):
    return {"view_state_source": source, "view_state": state, "stage": stage, "boxes": boxes}


TWO = [box("branch_a"), box("branch_b", 220, 300)]


def test_the_persons_state_is_the_label():
    r = [rec("accepted", "trunk", [box("vein_2")]), rec("corrected", "split", [box("vein_2")]),
         rec("corrected", "unsure", TWO), rec("automated", "branches", TWO)]
    states, sources = U.final_states(r, 640)
    assert states == ["trunk", "split", "unsure", "branches"]
    assert sources == ["accepted", "corrected", "corrected", "automated"]
    assert U.unchecked(sources) == [(3, 3)]


def test_old_exports_are_refused():
    with pytest.raises(ValueError, match="export it again"):
        U.final_states([{"boxes": TWO}])


def test_episode_without_vein_2_uses_the_checked_boxes():
    states, sources = U.final_states([rec("automated", "other", [box("vein_1")])] * 3)
    assert states == ["other"] * 3 and sources == ["boxes"] * 3 and U.unchecked(sources) == []


def test_long_contradictions_are_listed():
    n = U.REVIEW_REACH
    ok = [rec("accepted", "split", [box("vein_2")])] * 5
    for k, want in ((n, []), (n + 1, [(5, 5 + n)])):
        r = ok + [rec("corrected", "split", TWO)] * k
        assert U.contradictions(r, *U.final_states(r, 640), 640) == want
    r = [rec("corrected", "unsure", TWO)] * 30
    assert U.contradictions(r, *U.final_states(r, 640), 640) == []


def test_segments_keep_the_source():
    s = np.array(["trunk"] * 3, dtype=object)
    g = U.segments(0, np.arange(3), s, U.branch_visible(s), np.array(["accepted", "corrected", "corrected"], dtype=object))
    assert g["label_source"].tolist() == ["accepted", "corrected"] and g["end_frame"].tolist() == [0, 2]


def test_only_separate_branches_are_positive():
    assert U.branch_visible(["trunk", "split", "branches", "other", "unsure"]).tolist() == [0, -1, 1, 0, -1]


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
    g = U.segments(3, np.arange(4), s, U.branch_visible(s), np.array(["accepted"] * 4, dtype=object))
    assert g[["start_frame", "end_frame"]].to_numpy().tolist() == [[0, 1], [2, 2], [3, 3]]
    assert U.expand(g)["branch_visible"].tolist() == [0, 0, -1, 1]


def test_episode_map(tmp_path):
    a, b = tmp_path / "m.json", tmp_path / "episodes.jsonl"
    a.write_text(json.dumps({"0": "s/ep_0001"}))
    b.write_text(json.dumps({"episode_index": 0, "source": {"eid": "s/ep_0001"}}) + "\n")
    assert U.episode_ids(a) == U.episode_ids(b) == {0: "s/ep_0001"}
