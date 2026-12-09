"""Operator step descriptions -> phase segments -> per-frame labels.

The labelled dataset has one free-text step description per frame (`observation.meta.step_description`). Two
things are derived from it:

1. **The source paper's task masks, reproduced exactly.** The phrase lists below are copied unchanged from rss27
   `usintent/leakage/visibility.py` (RUN4). They define which frames enter each task and which are positive. The
   faithfulness check (scripts/check_faithfulness.py) depends on them being identical.

   - branch-view task: frames whose description contains "branches of" (positive) or one of the "other view of the
     bifurcated vein" phrases (negative). Every other frame is outside the task.
   - vein-identity task: frames on the bifurcated vein (positive) or on a non-bifurcated vein (negative).

   Note: "branches of" matches both "keep both branches of (bifurcated) vein in view" AND "follow the branches of
   bifurcated vein". So the paper's positive class is wider than "both lumens visible". The strict version
   (`both_branches_strict`) is kept as an ablation label.

   From the Dec 2026 capture on (CAPTURE_PROTOCOL.md section 5), annotators say "follow the branches of ..." ONLY
   when both lumens are visible and separate, and "follow one branch of ..." otherwise. "one branch of" does not
   contain "branches of", so under that vocabulary the paper's rule IS the anatomical label (both lumens visible).

2. **A phase per frame** (`PHASES`), the auxiliary label of the LoRA objective. The mapping from description to
   phase is `PHASE_RULES`, checked in order; the first rule that matches wins. Descriptions that match no rule
   raise, so a new phrase in a new dataset cannot slip through unlabelled.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

DESCRIPTION_COLUMN = "observation.meta.step_description"

# ---- copied unchanged from rss27 usintent/leakage/visibility.py (RUN4) -------------------------------------------
BRANCH_PHRASES = ("branches of",)
BIF_OTHER_PHRASES = ("bifurcated vein centered", "toward the trunk", "keep vein centr", "keep vein centered")
BIF_TOWARD_BRANCH_PHRASES = ("toward the branches",)
NONBIF_PHRASES = ("stays on non bifurcated",)
# -------------------------------------------------------------------------------------------------------------------
# Added for the Dec 2026 vocabulary (absent from the source paper's data, so the reproduction is unaffected):
# one-branch views are on the bifurcated vein and are NEGATIVES of the branch-view task (its hardest negatives).
ONE_BRANCH_PHRASES = ("follow one branch of",)

PHASES = ["wrong_vein", "slide_across", "follow_branches", "scan_along", "both_branches", "probe_lifted"]

# (phase, phrases): first match wins. Lower-cased, whitespace collapsed.
PHASE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("both_branches", ("both branches of",)),
    ("follow_branches", ("follow the branches of", "follow one branch of")),
    ("probe_lifted", ("lower the probe onto", "lift the probe off", "above the phantom without settling")),
    ("wrong_vein", ("stays on non bifurcated", "slides away from", "does not come into the middle")),
    ("slide_across", ("slide sideways",)),
    # scan_along also takes the "keep (bifurcated) vein centred" holds on the bifurcated vein: the spec's phase list
    # has no separate "centred" phase.
    ("scan_along", ("scan along", "keep vein centr", "keep vein center", "keep bifurcated vein centr",
                    "keep bifurcated vein center")),
]


def normalise(desc: pd.Series) -> pd.Series:
    """Lower-case and collapse whitespace (same as visibility.normalise_description)."""
    return desc.astype(str).str.lower().str.replace(r"\s+", " ", regex=True)


def _contains_any(d: pd.Series, phrases: Sequence[str]) -> np.ndarray:
    out = np.zeros(len(d), dtype=bool)
    for p in phrases:
        out |= d.str.contains(p, regex=False).to_numpy()
    return out


def phase_of(description: str) -> str:
    d = " ".join(str(description).lower().split())
    for phase, phrases in PHASE_RULES:
        if any(p in d for p in phrases):
            return phase
    raise ValueError(f"no phase rule matches step description {description!r}; add it to PHASE_RULES")


@dataclass(frozen=True)
class Segment:
    episode: int
    f_start: int          # first frame (inclusive)
    f_end: int            # last frame (inclusive)
    t_start: float
    t_end: float
    phase: str
    description: str


def parse_descriptions(episode: pd.DataFrame) -> list[Segment]:
    """One episode's frames (sorted by frame_index) -> run-length segments of identical step description."""
    ep = episode.sort_values("frame_index")
    desc = ep[DESCRIPTION_COLUMN].astype(str).to_numpy()
    fi = ep["frame_index"].to_numpy()
    t = ep["timestamp"].to_numpy(dtype=float)
    e = int(ep["episode_index"].iloc[0])
    cut = np.flatnonzero(np.r_[True, desc[1:] != desc[:-1]])
    ends = np.r_[cut[1:] - 1, len(desc) - 1]
    return [Segment(e, int(fi[a]), int(fi[b]), float(t[a]), float(t[b]), phase_of(desc[a]), desc[a])
            for a, b in zip(cut, ends)]


def segments_to_frame_labels(segments: Sequence[Segment], fps: float) -> pd.DataFrame:
    """Segments -> one row per frame with the phase and the description (columns: episode, frame_idx, t, phase,
    description). `t` is frame_idx / fps from the episode start."""
    rows = []
    for s in segments:
        for f in range(s.f_start, s.f_end + 1):
            rows.append((s.episode, f, f / fps, s.phase, s.description))
    return pd.DataFrame(rows, columns=["episode", "frame_idx", "t", "phase", "description"])


def frame_labels(df: pd.DataFrame, episode_to_session: dict[int, str], fps: float) -> pd.DataFrame:
    """The labelled dataset's rows (sorted by episode, frame) -> the frame-label table.

    Columns: session, episode, frame_idx, t (s from episode start), t_frac (frame / last frame of the episode; the
    source paper's "time in episode" control), phase, description, on_bifurcated_vein, nonbifurcated_vein,
    both_branches_visible (paper's branch positive), both_branches_strict, branch_task, vein_task.
    """
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    d = normalise(df[DESCRIPTION_COLUMN])
    branches = _contains_any(d, BRANCH_PHRASES)
    bif_other = _contains_any(d, BIF_OTHER_PHRASES) | _contains_any(d, ONE_BRANCH_PHRASES)
    on_bif = branches | bif_other | _contains_any(d, BIF_TOWARD_BRANCH_PHRASES)
    on_nonbif = _contains_any(d, NONBIF_PHRASES) & ~on_bif
    ep = df["episode_index"].to_numpy(dtype=int)
    missing = sorted(set(ep) - set(episode_to_session))
    if missing:
        raise KeyError(f"episodes without a session: {missing}")
    out = pd.DataFrame({
        "session": [episode_to_session[e] for e in ep],
        "episode": ep,
        "frame_idx": df["frame_index"].to_numpy(dtype=int),
        "t": df["frame_index"].to_numpy(dtype=float) / fps,
        "t_frac": df.groupby("episode_index")["frame_index"].transform(lambda s: s / s.max()).to_numpy(),
        "phase": [phase_of(x) for x in df[DESCRIPTION_COLUMN]],
        "description": df[DESCRIPTION_COLUMN].astype(str).to_numpy(),
        "on_bifurcated_vein": on_bif,
        "nonbifurcated_vein": on_nonbif,
        "both_branches_visible": branches,
        "both_branches_strict": _contains_any(d, ("both branches of",)),
        "branch_task": branches | bif_other,
        "vein_task": on_bif | on_nonbif,
    })
    return out


# Task name -> (mask column, label column). The label is only defined where the mask is True.
TASKS: dict[str, tuple[str, str]] = {
    "branch_view": ("branch_task", "both_branches_visible"),
    "branch_view_strict": ("branch_task", "both_branches_strict"),
    "vein_identity": ("vein_task", "on_bifurcated_vein"),
}


def task_frames(labels: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows of the task, with `label` (0/1) added."""
    mask_col, lab_col = TASKS[task]
    sub = labels[labels[mask_col]].copy()
    sub["label"] = sub[lab_col].astype(int)
    return sub


def view_windows(labels: pd.DataFrame, merge_gap_s: float = 1.0, column: str = "both_branches_visible"
                 ) -> dict[int, list[tuple[float, float]]]:
    """Per episode, the human target-view windows (onset, offset) in seconds: runs of `column`, with runs closer
    than `merge_gap_s` merged. Episodes with no positive frame map to []."""
    out: dict[int, list[tuple[float, float]]] = {}
    for e, g in labels.sort_values(["episode", "frame_idx"]).groupby("episode"):
        pos = g[column].to_numpy()
        t = g["t"].to_numpy()
        runs: list[list[float]] = []
        i = 0
        while i < len(pos):
            if pos[i]:
                j = i
                while j + 1 < len(pos) and pos[j + 1]:
                    j += 1
                if runs and t[i] - runs[-1][1] < merge_gap_s:
                    runs[-1][1] = t[j]
                else:
                    runs.append([t[i], t[j]])
                i = j + 1
            else:
                i += 1
        out[int(e)] = [(a, b) for a, b in runs]
    return out
