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

3. **An explicit image label, when the dataset has one** (`branch_visible`, required for every run but the pilot;
   RERUN_V2.md section 1). It replaces the phrase rule for the branch-view task:
     1 = both branch lumens visible and separated by tissue -> scored, positive
     0 = probe in contact, and the above is not true        -> scored as a negative if the probe is on the bifurcated
         vein, "toward the branches" frames included; on another vein or sliding it stays outside the task
    -1 = no contact, or cannot be judged                    -> never scored
   The description still gives the phase and the vein. With it comes `view_state` (docs/LABEL_RULE.md); its state `split`
   (branches still joining) is stored as `branch_joining` and is used by the replay only. A frame in the state `trunk`
   shows the bifurcated vein, so it is scored as a negative whatever the description says.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

DESCRIPTION_COLUMN = "observation.meta.step_description"
BRANCH_VISIBLE = "branch_visible"
BRANCH_VISIBLE_COLUMNS = (BRANCH_VISIBLE, "observation.meta.branch_visible")     # accepted names in the dataset

VIEW_STATE = "view_state"
JOINING = "branch_joining"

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
# Only in data that uses the "follow one branch of" phrase (not in the pilot). A separate phase, because these frames are
# negatives and `follow_branches` frames are positives.
ONE_BRANCH_PHASE = "one_branch"

# (phase, phrases): first match wins. Lower-cased, whitespace collapsed.
PHASE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("both_branches", ("both branches of",)),
    ("follow_branches", ("follow the branches of",)),
    (ONE_BRANCH_PHASE, ONE_BRANCH_PHRASES),
    ("probe_lifted", ("lower the probe onto", "lift the probe off", "above the phantom without settling")),
    ("wrong_vein", ("stays on non bifurcated", "slides away from", "does not come into the middle")),
    ("slide_across", ("slide sideways",)),
    # scan_along also takes the "keep (bifurcated) vein centred" holds on the bifurcated vein: the spec's phase list
    # has no separate "centred" phase.
    ("scan_along", ("scan along", "keep vein centr", "keep vein center", "keep bifurcated vein centr",
                    "keep bifurcated vein center")),
]


def phases_in(labels: pd.DataFrame) -> list[str]:
    """Classes of the phase head: the pilot's six, plus `one_branch` when the data has it."""
    return PHASES + ([ONE_BRANCH_PHASE] if (labels["phase"] == ONE_BRANCH_PHASE).any() else [])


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


def view_state_from_segments(df: pd.DataFrame, segments: pd.DataFrame) -> np.ndarray:
    """The `view_state` column of the same file, one value per row of `df`."""
    names = sorted(segments[VIEW_STATE].unique())
    code = segments[[c for c in segments.columns if c != BRANCH_VISIBLE]].assign(
        **{BRANCH_VISIBLE: segments[VIEW_STATE].map(names.index)})
    return np.array(names, dtype=object)[branch_visible_from_segments(df, code).astype(int)]


def branch_visible_from_segments(df: pd.DataFrame, segments: pd.DataFrame) -> np.ndarray:
    """Reviewed segments (episode, start_frame, end_frame, branch_visible; both ends inclusive) -> one value per row of
    `df`. Every frame must be covered exactly once."""
    need = ["episode", "start_frame", "end_frame", BRANCH_VISIBLE]
    absent = [c for c in need if c not in segments.columns]
    if absent:
        raise ValueError(f"branch-label file lacks columns {absent}; needs {need}")
    ep, fi = df["episode_index"].to_numpy(dtype=int), df["frame_index"].to_numpy(dtype=int)
    out = np.full(len(df), np.nan)
    for e, a, b, v in segments[need].itertuples(index=False, name=None):
        w = (ep == int(e)) & (fi >= int(a)) & (fi <= int(b))
        if not w.any():
            raise ValueError(f"branch labels: episode {e}, frames {a}-{b} match no frame of the dataset")
        if not np.isnan(out[w]).all():
            raise ValueError(f"branch labels: episode {e}, frames {a}-{b} overlap another segment")
        out[w] = v
    if np.isnan(out).any():
        raise ValueError(f"branch labels: unlabelled frames in episodes {sorted(set(ep[np.isnan(out)].tolist()))}")
    return out


def _check_branch_visible(values: pd.Series, on_nonbif: np.ndarray, ep: np.ndarray) -> np.ndarray:
    v = pd.to_numeric(values).to_numpy(dtype=float)
    bad = ~np.isin(v, (-1.0, 0.0, 1.0))
    if bad.any():
        raise ValueError(f"{BRANCH_VISIBLE} must be 1, 0 or -1; other values in episodes {sorted(set(ep[bad].tolist()))}")
    clash = (v == 1) & on_nonbif
    if clash.any():
        raise ValueError(f"{BRANCH_VISIBLE} = 1 on frames described as a non-bifurcated vein, episodes "
                         f"{sorted(set(ep[clash].tolist()))}: correct the label or the description")
    return v.astype(int)


def frame_labels(df: pd.DataFrame, episode_to_session: dict[int, str], fps: float) -> pd.DataFrame:
    """The labelled dataset's rows (sorted by episode, frame) -> the frame-label table.

    Columns: session, episode, frame_idx, t (s from episode start), t_frac (frame / last frame of the episode; the
    source paper's "time in episode" control), phase, description, on_bifurcated_vein, nonbifurcated_vein,
    both_branches_visible (paper's branch positive), both_branches_strict, branch_task, vein_task.
    If `df` has a `branch_visible` column, both_branches_visible and branch_task come from it (module docstring, 3), and
    `branch_unjudged` marks frames that could not be judged (kept out of the hard negatives too).
    If it also has `view_state`, `branch_joining` marks the frames in which the branches are still joined.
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
    phase = np.array([phase_of(x) for x in df[DESCRIPTION_COLUMN]], dtype=object)
    strict = _contains_any(d, ("both branches of",))
    task = branches | bif_other
    unjudged = None
    if BRANCH_VISIBLE in df.columns:
        v = _check_branch_visible(df[BRANCH_VISIBLE], on_nonbif, ep)
        branches = v == 1
        strict = strict & branches
        trunk = (df[VIEW_STATE] == "trunk").to_numpy() if VIEW_STATE in df.columns else np.zeros(len(df), dtype=bool)
        task = branches | ((v == 0) & (on_bif | trunk))
        on_bif = on_bif | branches
        unjudged = (v == -1) & (phase != "probe_lifted")      # a lifted probe certainly shows no branches
    out = pd.DataFrame({
        "session": [episode_to_session[e] for e in ep],
        "episode": ep,
        "frame_idx": df["frame_index"].to_numpy(dtype=int),
        "t": df["frame_index"].to_numpy(dtype=float) / fps,
        "t_frac": df.groupby("episode_index")["frame_index"].transform(lambda s: s / s.max()).to_numpy(),
        "phase": phase,
        "description": df[DESCRIPTION_COLUMN].astype(str).to_numpy(),
        "on_bifurcated_vein": on_bif,
        "nonbifurcated_vein": on_nonbif,
        "both_branches_visible": branches,
        "both_branches_strict": strict,
        "branch_task": task,
        "vein_task": on_bif | on_nonbif,
    })
    if unjudged is not None:
        out["branch_unjudged"] = unjudged
    if VIEW_STATE in df.columns:
        out[JOINING] = (df[VIEW_STATE] == "split").to_numpy()
        if unjudged is None or (v[out[JOINING].to_numpy()] != -1).any():
            raise ValueError("frames in the state `split` must have branch_visible = -1 (docs/LABEL_RULE.md, section 4)")
        if (v[trunk] != 0).any():
            raise ValueError("frames in the state `trunk` must have branch_visible = 0 (docs/LABEL_RULE.md, section 4)")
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
