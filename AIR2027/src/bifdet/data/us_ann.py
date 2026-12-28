"""US_ANN export -> `view_state` and `branch_visible` per frame (docs/LABEL_RULE.md).

Reads the files that US_ANN's `export-server` writes for one episode and one annotator:
  frame_states.<annotator>.jsonl   one line per ultrasound frame: t_ns, boxes, stage, contact, boxes_ok, view_state, ...
  boxes.<annotator>.json           box objects with their key frames, and the image size
The state that a person accepted or corrected in US_ANN is the label. The boxes only give the automatic value, and must
not contradict the person. US_ANN asks for the state only on episodes with vein 2; an episode without any vein 2 box takes
its state from the boxes, which a person must then have checked.
The automatic rule is also in US_ANN, usann/server/view_state.py; change both together.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VIEW_STATES = ("trunk", "split", "branches", "other", "unsure")
BRANCHES = ("branch_a", "branch_b")
EDGE_PX = 1.0             # a box this close to the left or right image edge is cut by it
REVIEW_REACH = 10         # frames; US_ANN merges review stops closer than this into one stop (server/intern.py, MERGE)
SOURCES = ("accepted", "corrected", "boxes", "automated")      # the last one is a draft and never a label
SHOWN_AS = {"trunk": "one", "split": "one", "branches": "two", "other": "other"}
SEGMENT_COLUMNS = ["episode", "start_frame", "end_frame", "view_state", "branch_visible", "label_source"]


def view_state(rec: dict[str, Any], image_width: float | None = None) -> str:
    """Automatic state of one line of frame_states.<annotator>.jsonl, from its boxes."""
    boxes = [b for b in rec.get("boxes") or [] if b.get("box") and b.get("state") != "not visible"]
    vein2 = [b for b in boxes if b["label"] in ("vein_2", *BRANCHES)]
    names = sorted(b["label"] for b in vein2)
    if any(b.get("state") == "uncertain" for b in vein2) or len(names) != len(set(names)):
        return "unsure"
    if names == sorted(BRANCHES):
        cut = image_width is not None and any(
            b["box"][0] <= EDGE_PX or b["box"][2] >= image_width - EDGE_PX for b in vein2)
        return "other" if cut else "branches"
    if names == ["vein_2"]:
        # `branches` as the automatic stage beside a single checked box: the person says the vessel is still joined, but
        # nothing says whether it is trunk or split. A missing stage says nothing either.
        return {"trunk": "trunk", "bifurcation": "split"}.get(rec.get("stage"), "unsure")
    if len(names) == 1:
        return "other"                                    # one branch only
    if names:
        return "unsure"                                   # trunk box together with a branch box: contradictory
    if boxes:
        return "other"                                    # another vein only
    return "unsure" if rec.get("contact") in (None, False, 0, "", "no contact") else "other"


def final_states(records: Sequence[dict[str, Any]], image_width: float | None = None) -> tuple[list[str], list[str]]:
    """(state, source) of every frame: the person's state where there is one, else the automatic value."""
    states, sources = [], []
    for i, r in enumerate(records):
        src = r.get("view_state_source")
        if src is None:
            raise ValueError("this export has no view_state: export it again with the US_ANN version that has the "
                             "vein 2 state step")
        if src not in ("accepted", "corrected", "automated") or r.get("view_state") not in VIEW_STATES:
            raise ValueError(f"frame {i}: unknown view_state {r.get('view_state')!r} or source {src!r}")
        states.append(view_state(r, image_width) if src == "automated" else r["view_state"])
        sources.append(src)
    has_vein2 = any(b.get("label") in ("vein_2", *BRANCHES) and b.get("box") for r in records for b in r.get("boxes") or [])
    if not has_vein2 and set(sources) == {"automated"}:
        sources = ["boxes"] * len(sources)
    return states, sources


def _runs(mask: Sequence[bool]) -> list[tuple[int, int]]:
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    d = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(d[::2], d[1::2])]


def unchecked(sources: Sequence[str]) -> list[tuple[int, int]]:
    """Runs of frames whose state nobody has accepted or corrected."""
    return _runs([s == "automated" for s in sources])


def contradictions(records: Sequence[dict[str, Any]], states: Sequence[str], sources: Sequence[str],
                   image_width: float | None = None) -> list[tuple[int, int]]:
    """Runs longer than REVIEW_REACH frames in which the person's state does not fit the boxes. Shorter runs are left to
    the person: a box starts or ends at a key frame, seldom at the exact frame of the change."""
    out = []
    for r, s, src in zip(records, states, sources):
        # trunk or split does not matter here, so any known stage will do; what is left as unsure says nothing
        auto = SHOWN_AS.get(view_state({**r, "stage": "trunk"}, image_width))
        out.append(src in ("accepted", "corrected") and None not in (auto, SHOWN_AS.get(s)) and auto != SHOWN_AS[s])
    return [(a, b) for a, b in _runs(out) if b - a + 1 > REVIEW_REACH]


LABEL = {"branches": 1, "split": -1, "trunk": 0, "other": 0, "unsure": -1}       # docs/LABEL_RULE.md, section 4


def branch_visible(states: Sequence[str]) -> np.ndarray:
    return np.array([LABEL[s] for s in states], dtype=int)


def reviewed_frames(records: Sequence[dict[str, Any]], objects: dict[str, Any]) -> set[int]:
    """Frames a person has looked at: marked "boxes ok", or holding a box that a person drew, moved or removed."""
    out = {i for i, r in enumerate(records) if r.get("boxes_ok") == "yes"}
    for o in objects.values():
        if not o.get("deleted"):
            out |= {int(f) for f, k in (o.get("keys") or {}).items() if k.get("src") not in (None, "draft")}
    return out


def unreviewed_changes(states: Sequence[str], reviewed: set[int]) -> list[int]:
    """First frames of a new state with no reviewed frame within REVIEW_REACH. An episode without any reviewed frame
    returns [0]: a draft that nobody opened must not become a label."""
    if not reviewed:
        return [0]
    r = np.array(sorted(reviewed))
    change = [i for i in range(1, len(states)) if states[i] != states[i - 1]]
    return [i for i in change if np.abs(r - i).min() > REVIEW_REACH]


def nearest_frames(timestamps_s: np.ndarray, t_ns: np.ndarray) -> tuple[np.ndarray, float]:
    """Dataset frame -> nearest ultrasound frame, and the largest distance in ms. Time 0 of a dataset episode is its
    ultrasound frame 0 (US_ANN, scripts/local/lerobot_lang_subset.py)."""
    a = (np.asarray(t_ns, dtype=np.int64) - int(t_ns[0])) / 1e9
    d = np.abs(np.asarray(timestamps_s, float)[:, None] - a[None, :])
    j = d.argmin(1)
    return j, float(d[np.arange(len(j)), j].max() * 1e3)


def segments(episode: int, frames: np.ndarray, states: np.ndarray, visible: np.ndarray, sources: np.ndarray) -> pd.DataFrame:
    """Per-frame states -> runs of equal state and source, both ends included."""
    cut = np.flatnonzero(np.r_[True, (states[1:] != states[:-1]) | (sources[1:] != sources[:-1])])
    end = np.r_[cut[1:] - 1, len(states) - 1]
    return pd.DataFrame({"episode": episode, "start_frame": frames[cut], "end_frame": frames[end],
                         "view_state": states[cut], "branch_visible": visible[cut],
                         "label_source": sources[cut]})[SEGMENT_COLUMNS]


def expand(seg: pd.DataFrame) -> pd.DataFrame:
    """Segments -> one row per frame (episode, frame, view_state, branch_visible)."""
    rows = [(int(s.episode), f, s.view_state, int(s.branch_visible)) for s in seg.itertuples(index=False)
            for f in range(int(s.start_frame), int(s.end_frame) + 1)]
    return pd.DataFrame(rows, columns=["episode", "frame", "view_state", "branch_visible"])


def episode_ids(path: Path) -> dict[int, str]:
    """Dataset episode -> US_ANN episode ("<session>/<ep>"). Either a JSON object {"0": "<session>/<ep>"} or the
    meta/episodes.jsonl of US_ANN's language export, which stores it under source.eid."""
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        out = {int(r["episode_index"]): r["source"]["eid"] for r in rows}
    else:
        out = {int(k): str(v) for k, v in json.loads(path.read_text()).items()}
    if len(set(out.values())) != len(out):
        raise ValueError(f"{path}: one US_ANN episode is listed for two dataset episodes")
    return out


def read_episode(folder: Path, annotator: str) -> tuple[list[dict[str, Any]], dict[str, Any], float | None]:
    """(frame records, box objects, image width) of one exported episode."""
    folder = Path(folder)
    rec = [json.loads(x) for x in (folder / f"frame_states.{annotator}.jsonl").read_text().splitlines() if x.strip()]
    if [r["frame"] for r in rec] != list(range(len(rec))):
        raise ValueError(f"{folder}: frames are not numbered 0..n-1")
    b = json.loads((folder / f"boxes.{annotator}.json").read_text())
    size = b.get("image_size")
    return rec, b.get("objects") or {}, float(size[0]) if size else None
