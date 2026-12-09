"""Which row of the `action` column holds the pose at t+1. Getting this wrong shifts every chunk by one step.

GR00T-H reads action rows `step_index + delta` for each delta in the action
ModalityConfig (`sharded_single_step_dataset.py:91`). The REL_XYZ_ROT6D reference
is the state pose at delta 0. The eval ground truth is always the poses at
t+1..t+H relative to the pose at t (`actions.to_relative_chunk`). So the action
delta_indices depend on what the `action` column holds:

    current_pose   action[t] == pose at t       (TUM SonATA: the action column
                   IS the pose track)           -> delta_indices 1..H
    next_pose      action[t] == state[t+1]      (HKBU, the UR rig, us_teleop,
                   (the next measured pose)        the usann exports)
                                                -> delta_indices 0..H-1

Until 2026-12-07 every profile used 1..H. On next_pose data that trains the
model on state[t+2..t+H+1] while the eval scores it against state[t+1..t+H],
i.e. one grid step ahead (AUDIT_REPORT.md section D). `detect_alignment` reads
the parquet, so a profile that names the wrong alignment fails before training
starts (`check_alignment`, called by scripts/run_train.py).

next_pose with 0..H-1 has one small edge: the converter copies the last state
into the last action row (`us_teleop.py:204`), so the final training chunk of
each episode ends with one zero-motion step. That is one chunk per ~430.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

ALIGNMENTS = ("current_pose", "next_pose")
DEFAULT_ALIGNMENT = "current_pose"
"""The pre-2026-12-07 behaviour, kept as the default so the TUM profiles and
every recorded run keep their meaning. Next-pose datasets must say so."""

TOLERANCE_M = 1e-6
"""Float32 metres. Converted next_pose data matches to exactly 0 (measured on
us_teleop_v12/_bif/_bif_lang/_prelim and the usann exports)."""


def action_delta_indices(alignment: str, horizon: int) -> list[int]:
    """Action delta_indices that make chunk step k the pose at t+k (k = 1..H)."""
    _check_name(alignment)
    horizon = int(horizon)
    assert horizon >= 1, f"horizon must be >= 1, got {horizon}"
    start = 1 if alignment == "current_pose" else 0
    return list(range(start, start + horizon))


def horizon_of(delta_indices: Sequence[int]) -> int:
    """Number of predicted steps. NOT max(delta_indices), which is H-1 for next_pose."""
    return len(list(delta_indices))


def _check_name(alignment: str) -> None:
    assert alignment in ALIGNMENTS, (
        f"action_alignment must be one of {ALIGNMENTS}, got {alignment!r}"
    )


def _columns(dataset_root: Path) -> tuple[str, slice, str, slice]:
    """(action column, xyz slice, state column, xyz slice) of `eef_pose`, from modality.json."""
    modality = json.loads((dataset_root / "meta" / "modality.json").read_text())
    act = modality["action"]["eef_pose"]
    st = modality["state"]["eef_pose"]
    a_col = act.get("original_key", "action")
    s_col = st.get("original_key", "observation.state")
    a0, s0 = int(act.get("start", 0)), int(st.get("start", 0))
    return a_col, slice(a0, a0 + 3), s_col, slice(s0, s0 + 3)


def detect_alignment(
    dataset_root: str | Path,
    *,
    n_episodes: int = 3,
    tolerance_m: float = TOLERANCE_M,
) -> str | None:
    """'current_pose', 'next_pose' or None (neither holds within tolerance).

    Compares the xyz of `action.eef_pose` with `state.eef_pose`, at the same
    row and one row later, on the first `n_episodes` parquet files.
    """
    root = Path(dataset_root)
    a_col, a_sl, s_col, s_sl = _columns(root)
    return _compare(root, a_col, a_sl, s_col, s_sl, n_episodes, tolerance_m)


def raw_alignment(dataset_root: str | Path, *, n_episodes: int = 3,
                  tolerance_m: float = TOLERANCE_M) -> str | None:
    """The same test on the raw `action` and `observation.state` columns, ignoring modality.json.

    None when the dataset has no 7-wide pose in `observation.state` (TUM SonATA keeps joint
    angles there) or neither relation holds.
    """
    import pyarrow.parquet as pq

    root = Path(dataset_root)
    files = sorted(root.glob("data/*/*.parquet"))[:1]
    if not files:
        return None
    names = pq.read_schema(files[0]).names
    if "action" not in names or "observation.state" not in names:
        return None
    info = json.loads((root / "meta" / "info.json").read_text())
    st = info.get("features", {}).get("observation.state", {})
    if list(st.get("names", []))[:3] != ["x", "y", "z"]:
        return None
    return _compare(root, "action", slice(0, 3), "observation.state", slice(0, 3),
                    n_episodes, tolerance_m)


def modality_problem(dataset_root: str | Path) -> str | None:
    """A message when modality.json takes the REL reference pose from the action column
    although the dataset stores the measured pose separately with action[t] == state[t+1].

    That is the TUM SonATA layout applied to UR teleop data: every chunk is then expressed
    against state[t+1] and `pose_delta` is missing. The plain alignment test cannot see it,
    because comparing a column with itself always says 'current_pose'.
    """
    root = Path(dataset_root)
    a_col, a_sl, s_col, s_sl = _columns(root)
    if not (a_col == s_col and a_sl == s_sl):
        return None
    if raw_alignment(root) != "next_pose":
        return None
    return (f"{root / 'meta' / 'modality.json'} reads state.eef_pose from the `{a_col}` column "
            f"itself (the TUM SonATA layout), but this dataset keeps the measured pose in "
            f"observation.state with action[t] == state[t+1]. Rewrite modality.json in the UR "
            f"layout: modality.write_modality_json(root, streams, state_groups="
            f"modality.RIG_STATE_GROUPS, action_groups=modality.RIG_ACTION_GROUPS, overwrite=True) "
            f"-- convert_us_teleop.py writes it this way. Then keep action_alignment: next_pose.")


def _compare(root: Path, a_col: str, a_sl: slice, s_col: str, s_sl: slice,
             n_episodes: int, tolerance_m: float) -> str | None:
    import pyarrow.parquet as pq

    files = sorted(root.glob("data/*/*.parquet"))[: int(n_episodes)]
    assert files, f"no parquet files under {root / 'data'}"

    same, nxt = 0.0, 0.0
    for f in files:
        cols = sorted({a_col, s_col})
        t = pq.read_table(f, columns=cols).to_pandas()
        a = np.stack(t[a_col].to_numpy())[:, a_sl].astype(np.float64)
        s = np.stack(t[s_col].to_numpy())[:, s_sl].astype(np.float64)
        if len(a) < 2:
            continue
        same = max(same, float(np.abs(a - s).max()))
        nxt = max(nxt, float(np.abs(a[:-1] - s[1:]).max()))

    if same <= tolerance_m:
        return "current_pose"
    if nxt <= tolerance_m:
        return "next_pose"
    return None


def check_alignment(alignment: str, dataset_root: str | Path) -> str:
    """Refuse to train when the profile's alignment disagrees with the data. Returns the detected one."""
    _check_name(alignment)
    problem = modality_problem(dataset_root)
    assert problem is None, problem
    detected = detect_alignment(dataset_root)
    assert detected is not None, (
        f"{dataset_root}: action.eef_pose matches state.eef_pose neither at t nor "
        f"at t+1, so the chunk alignment cannot be verified. Inspect the converter "
        f"before training."
    )
    assert detected == alignment, (
        f"{dataset_root} stores action[t] as the {detected.replace('_', ' ')}, but "
        f"embodiment.yaml has action_alignment: {alignment}. Training would learn "
        f"poses one step {'ahead of' if detected == 'next_pose' else 'behind'} what "
        f"the eval scores. Set `action_alignment: {detected}` in embodiment.yaml."
    )
    return detected
