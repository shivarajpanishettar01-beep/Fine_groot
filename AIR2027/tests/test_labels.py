import numpy as np
import pandas as pd
import pytest

from bifdet.data import labels as L

DESCS = [
    "Lower the probe onto the phantom surface.",
    "Keep vein  centered in the transverse view.",
    "Scan along bifurcated vein toward the branches in the transverse view.",
    "Follow the branches of bifurcated vein.",
    "Keep both branches of vein in view.",
    "The probe stays on non bifurcated vein instead of bifurcated vein .",
    "Slide sideways toward vein to bring it to the middle.",
    "Lift the probe off the phantom.",
]


def _episode(descs, n_each=3, ep=0):
    d = [x for x in descs for _ in range(n_each)]
    return pd.DataFrame({"episode_index": ep, "frame_index": np.arange(len(d)), "timestamp": np.arange(len(d)) / 30.0,
                         L.DESCRIPTION_COLUMN: d})


def test_phase_mapping_covers_known_descriptions():
    want = ["probe_lifted", "scan_along", "scan_along", "follow_branches", "both_branches", "wrong_vein",
            "slide_across", "probe_lifted"]
    assert [L.phase_of(d) for d in DESCS] == want


def test_unknown_description_raises():
    with pytest.raises(ValueError):
        L.phase_of("something new")


def test_paper_masks_reproduced():
    lab = L.frame_labels(_episode(DESCS), {0: "S"}, fps=30.0)
    by = lab.groupby("description").first()
    # "branches of" -> positive for both "follow the branches of" and "keep both branches of" (the paper's rule)
    assert by.loc["Follow the branches of bifurcated vein.", "both_branches_visible"]
    assert by.loc["Keep both branches of vein in view.", "both_branches_visible"]
    assert not by.loc["Follow the branches of bifurcated vein.", "both_branches_strict"]
    # toward-branches frames are on the bifurcated vein but outside the branch task
    tb = by.loc["Scan along bifurcated vein toward the branches in the transverse view."]
    assert tb["on_bifurcated_vein"] and not tb["branch_task"]
    nb = by.loc["The probe stays on non bifurcated vein instead of bifurcated vein ."]
    assert nb["nonbifurcated_vein"] and nb["vein_task"] and not nb["on_bifurcated_vein"]
    lifted = by.loc["Lift the probe off the phantom."]
    assert not lifted["branch_task"] and not lifted["vein_task"]


def test_frame_counts_and_time_match_fps():
    lab = L.frame_labels(_episode(DESCS, n_each=30), {0: "S"}, fps=30.0)
    assert len(lab) == 30 * len(DESCS)
    assert lab["t"].iloc[30] == pytest.approx(1.0)
    assert lab["t_frac"].iloc[-1] == 1.0


def test_segments_roundtrip():
    ep = _episode(DESCS, n_each=4)
    seg = L.parse_descriptions(ep)
    assert len(seg) == len(DESCS)
    back = L.segments_to_frame_labels(seg, fps=30.0)
    assert len(back) == len(ep) and list(back["description"]) == list(ep[L.DESCRIPTION_COLUMN])


def test_view_windows_merge_short_gaps():
    lab = pd.DataFrame({"episode": 0, "frame_idx": np.arange(10), "t": np.arange(10) * 0.25,
                        "both_branches_visible": [0, 1, 1, 0, 1, 0, 0, 0, 1, 1]}).astype({"both_branches_visible": bool})
    w = L.view_windows(lab, merge_gap_s=1.0)[0]
    # runs (0.25-0.5) and (1.0) are 0.5 s apart -> merged; (2.0-2.25) starts 1.0 s after -> separate
    assert w == [(0.25, 1.0), (2.0, 2.25)]


def test_session_missing_raises():
    with pytest.raises(KeyError):
        L.frame_labels(_episode(DESCS), {}, fps=30.0)


def test_one_branch_phrase_is_negative_and_parses():
    ep = _episode(["Follow one branch of bifurcated vein.", "Follow the branches of bifurcated vein."])
    lab = L.frame_labels(ep, {0: "S"}, fps=30.0).groupby("description").first()
    one = lab.loc["Follow one branch of bifurcated vein."]
    assert one["phase"] == "one_branch" and not one["both_branches_visible"]
    assert one["branch_task"] and one["on_bifurcated_vein"]      # a task negative, on the bifurcated vein
    assert lab.loc["Follow the branches of bifurcated vein.", "both_branches_visible"]


# CAPTURE_PROTOCOL.md v2 section 5: phrase -> (phase, in branch task, branch positive). Keep in sync with the protocol.
PROTOCOL_V2 = {
    "Lower the probe onto the phantom surface.": ("probe_lifted", False, False),
    "Lift the probe off the phantom.": ("probe_lifted", False, False),
    "Scan along bifurcated vein toward the branches in the transverse view.": ("scan_along", False, False),
    "Scan along bifurcated vein toward the trunk in the transverse view.": ("scan_along", True, False),
    "Keep bifurcated vein centered in the transverse view.": ("scan_along", True, False),
    "Follow one branch of bifurcated vein.": ("one_branch", True, False),
    "Follow the branches of bifurcated vein.": ("follow_branches", True, True),
    "Keep both branches of bifurcated vein in view.": ("both_branches", True, True),
    "The probe stays on non bifurcated vein instead of bifurcated vein .": ("wrong_vein", False, False),
    "Slide sideways from non bifurcated vein toward bifurcated vein to bring it to the middle.": ("slide_across", False, False),
}


def test_protocol_v2_vocabulary():
    lab = L.frame_labels(_episode(list(PROTOCOL_V2)), {0: "S"}, fps=30.0).groupby("description").first()
    for phrase, (phase, in_task, pos) in PROTOCOL_V2.items():
        row = lab.loc[phrase]
        assert (row["phase"], bool(row["branch_task"]), bool(row["both_branches_visible"])) == (phase, in_task, pos), phrase
    wv = lab.loc["The probe stays on non bifurcated vein instead of bifurcated vein ."]
    assert wv["vein_task"] and not wv["on_bifurcated_vein"]


def _with_visible(pairs, n_each=3):
    ep = _episode([d for d, _ in pairs], n_each=n_each)
    ep[L.BRANCH_VISIBLE] = [v for _, v in pairs for _ in range(n_each)]
    return ep


def test_image_label_replaces_phrase_rule():
    pairs = [("Lower the probe onto the phantom surface.", -1),
             ("Scan along bifurcated vein toward the branches in the transverse view.", 0),
             ("Follow the branches of bifurcated vein.", 1),
             ("Scan along bifurcated vein toward the trunk in the transverse view.", 1),
             ("Keep bifurcated vein centered in the transverse view.", -1),
             ("The probe stays on non bifurcated vein instead of bifurcated vein .", 0)]
    lab = L.frame_labels(_with_visible(pairs), {0: "S"}, fps=30.0).groupby("description", sort=False).first()
    got = [(bool(r["branch_task"]), bool(r["both_branches_visible"]), bool(r["branch_unjudged"])) for _, r in lab.iterrows()]
    assert got == [(False, False, False), (True, False, False), (True, True, False), (True, True, False),
                   (False, False, True), (False, False, False)]


def test_image_label_errors():
    with pytest.raises(ValueError):       # not 1, 0 or -1
        L.frame_labels(_with_visible([("Follow the branches of bifurcated vein.", 2)]), {0: "S"}, fps=30.0)
    with pytest.raises(ValueError):       # both branches on another vein
        L.frame_labels(_with_visible([("The probe stays on non bifurcated vein instead of bifurcated vein .", 1)]),
                       {0: "S"}, fps=30.0)


def test_branch_segments_cover_every_frame_once():
    ep = _episode(["Follow the branches of bifurcated vein."], n_each=6)
    seg = pd.DataFrame({"episode": [0, 0], "start_frame": [0, 4], "end_frame": [3, 5], "branch_visible": [0, 1]})
    assert L.branch_visible_from_segments(ep, seg).tolist() == [0, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        L.branch_visible_from_segments(ep, seg.iloc[:1])                      # frames 4-5 unlabelled
    with pytest.raises(ValueError):
        L.branch_visible_from_segments(ep, seg.assign(start_frame=[0, 3]))    # frame 3 twice


def test_phase_classes_unchanged_without_one_branch_frames():
    assert L.phases_in(pd.DataFrame({"phase": ["scan_along"]})) == L.PHASES
    assert L.phases_in(pd.DataFrame({"phase": ["one_branch"]})) == [*L.PHASES, "one_branch"]


def test_joining_frames_are_unscored_and_marked():
    ep = _episode(["Follow the branches of bifurcated vein."], n_each=6)
    seg = pd.DataFrame({"episode": [0, 0, 0], "start_frame": [0, 2, 4], "end_frame": [1, 3, 5],
                        "view_state": ["trunk", "split", "branches"], "branch_visible": [0, -1, 1]})
    ep[L.BRANCH_VISIBLE] = L.branch_visible_from_segments(ep, seg)
    ep[L.VIEW_STATE] = L.view_state_from_segments(ep, seg)
    lab = L.frame_labels(ep, {0: "S"}, fps=30.0)
    assert lab[L.JOINING].tolist() == [False, False, True, True, False, False]
    assert lab["branch_task"].tolist() == [True, True, False, False, True, True]
    ep[L.BRANCH_VISIBLE] = 1
    with pytest.raises(ValueError):
        L.frame_labels(ep, {0: "S"}, fps=30.0)


def test_trunk_is_a_negative_whatever_the_description_says():
    texts = ["Scan along bifurcated vein toward the trunk in the transverse view.",
             "Slide sideways toward vein to bring it to the middle.",
             "The probe stays on non bifurcated vein instead of bifurcated vein ."]
    ep = _with_visible([(d, 0) for d in texts], n_each=2)
    assert L.frame_labels(ep, {0: "S"}, fps=30.0)["branch_task"].tolist() == [True] * 2 + [False] * 4     # no state: as before
    ep[L.VIEW_STATE] = ["trunk", "other"] * 3
    lab = L.frame_labels(ep, {0: "S"}, fps=30.0)
    assert lab["branch_task"].tolist() == [True, True, True, False, True, False]
    assert not lab["both_branches_visible"].any()
    assert lab["on_bifurcated_vein"].tolist() == [True] * 2 + [False] * 4        # the vein columns still follow the text
    ep[L.BRANCH_VISIBLE] = -1
    with pytest.raises(ValueError, match="trunk"):
        L.frame_labels(ep, {0: "S"}, fps=30.0)
