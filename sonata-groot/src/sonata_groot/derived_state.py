"""Derived proprioceptive state: per-step pose delta (probe velocity).

Why this exists
---------------
Ultrasound alone is a weak cue for gross probe motion -- it shows a tissue
cross-section, not where the probe is in the workspace, and in free space (no
acoustic coupling) it carries no signal at all. But the arm *does* know its own
motion, and at deployment that is a genuine onboard sensor, not privileged
information. "Ultrasound-only" should mean *no external cameras*, not *no
proprioception*.

GR00T-H's state groups are slices of real parquet columns, so a derived
quantity has to be materialised as a column. This writes
``observation.state_delta``: the per-step change in end-effector pose,

    [dx, dy, dz, wx, wy, wz]

where the translation part is ``p[t] - p[t-1]`` in the dataset's **native
units** (so GR00T-H's per-embodiment stats normalise it consistently with
everything else), and the rotation part is the **axis-angle** of
``R[t-1]^T @ R[t]`` -- a small-angle-safe angular velocity with no +/-pi seam.
Row 0 is zeros: there is no motion before the first frame.

Leakage
-------
This is strictly *past* motion: ``state_delta[t]`` uses frames t-1 and t, while
the action target is pose at t+1 and later. It cannot see the future.

It is, however, exactly the signal the `copy_last` baseline exploits (momentum,
0.805 sign agreement on TUM). So enabling it **changes what the baselines
mean**: `copy_last` and `constant_velocity` stop being "privileged" rows that
see history the model does not, and become equal-footing competitors. Beating
them then becomes the meaningful bar, and any comparison against a vision-only
run must say which regime it was measured in.

Additive and idempotent: the column is appended, nothing is removed, and
re-running with the same settings rewrites the same values.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from . import actions as A


logger = logging.getLogger(__name__)

STATE_DELTA_COLUMN = "observation.state_delta"
STATE_DELTA_NAMES = ["dx", "dy", "dz", "wx", "wy", "wz"]
STATE_DELTA_WIDTH = 6


def pose_delta(poses: np.ndarray) -> np.ndarray:
    """(T, 6|7) absolute poses -> (T, 6) per-step [dxyz, axis-angle].

    Accepts xyz+Euler (6 wide, SonATA) or xyz+quaternion (7 wide, HKBU / our
    rig). Row 0 is zeros. Units are whatever the input used.
    """
    poses = np.asarray(poses, dtype=np.float64)
    assert poses.ndim == 2 and poses.shape[1] in (A.POSE_DIM, A.POSE_DIM_QUAT), (
        f"expected (T, 6) or (T, 7) poses, got {poses.shape}"
    )
    if poses.shape[1] == A.POSE_DIM_QUAT:
        poses = A.quat_pose_to_euler_pose(poses)

    n = poses.shape[0]
    out = np.zeros((n, STATE_DELTA_WIDTH), dtype=np.float64)
    if n < 2:
        return out

    out[1:, 0:3] = np.diff(poses[:, 0:3], axis=0)

    mats = A.euler_to_matrix(poses[:, 3:6])
    rel = np.einsum("kji,kjl->kil", mats[:-1], mats[1:])     # R[t-1]^T @ R[t]
    out[1:, 3:6] = _axis_angle(rel)
    return out


def _axis_angle(mats: np.ndarray) -> np.ndarray:
    """(N,3,3) rotations -> (N,3) axis-angle vectors (axis * angle, radians)."""
    trace = np.einsum("nii->n", mats)
    cos = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    vec = np.stack([
        mats[:, 2, 1] - mats[:, 1, 2],
        mats[:, 0, 2] - mats[:, 2, 0],
        mats[:, 1, 0] - mats[:, 0, 1],
    ], axis=1)
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    # Near zero rotation the axis is undefined; the vector is ~0 anyway, and
    # near pi the sin factor vanishes -- fall back to the raw vector/2 there.
    scale = np.where(norm[:, 0] > 1e-12, angle / np.maximum(norm[:, 0], 1e-12), 0.0)
    return vec * scale[:, None]


def add_state_delta(
    dataset_root: str | Path,
    *,
    pose_source_column: str = "observation.state",
    column: str = STATE_DELTA_COLUMN,
    apply: bool = False,
) -> dict[str, Any]:
    """Append the per-step pose-delta column to every episode parquet.

    Reads the absolute pose from ``pose_source_column`` (``observation.state``
    for HKBU / our rig, ``action`` for SonATA), computes the delta in native
    units, writes the column back, and registers the feature in
    ``meta/info.json``. Dry-run by default.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(dataset_root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    chunks_size = int(info.get("chunks_size", 1000))
    template = info["data_path"]

    episodes = [
        json.loads(l) for l in
        (root / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()
    ]
    assert episodes, f"no episodes in {root}"

    n_done = 0
    n_rows = 0
    for rec in episodes:
        ep = int(rec["episode_index"])
        path = root / template.format(episode_chunk=ep // chunks_size, episode_index=ep)
        if not path.exists():
            continue
        table = pq.read_table(path)
        if pose_source_column not in table.column_names:
            raise KeyError(
                f"{path} has no {pose_source_column!r}; columns are "
                f"{table.column_names}"
            )
        poses = np.stack([
            np.asarray(v, dtype=np.float64)
            for v in table.column(pose_source_column).to_pylist()
        ])
        delta = pose_delta(poses)
        n_rows += delta.shape[0]

        if apply:
            cols = {name: table.column(name) for name in table.column_names}
            cols[column] = pa.array([r.tolist() for r in delta])
            pq.write_table(pa.table(cols), path)
        n_done += 1

    report = {
        "dataset": str(root),
        "episodes": n_done,
        "rows": n_rows,
        "column": column,
        "pose_source_column": pose_source_column,
        "dry_run": not apply,
    }

    if apply:
        info.setdefault("features", {})[column] = {
            "dtype": "float32",
            "shape": [STATE_DELTA_WIDTH],
            "names": list(STATE_DELTA_NAMES),
        }
        info_path.write_text(json.dumps(info, indent=2) + "\n")
        logger.info("added %s to %d episodes in %s", column, n_done, root)
    return report
