"""Relative end-effector actions with 6D rotation. Build first, test first.

Every number this project reports passes through this file, so it is written to
be boring and checkable rather than clever.

Why this representation and not another
---------------------------------------
It is not a design choice. The Open-H paper (arXiv 2604.21017v3) normalises
every dataset in the corpus to relative end-effector control with 6D rotation
matrices, because relative actions remove the need to learn each embodiment's
forward kinematics and are more robust to workspace variation. GR00T-H's SonATA
config uses exactly that -- `ActionRepresentation.REL_XYZ_ROT6D` with
`ActionFormat.XYZ_ROT6D` -- so this is the model's native input space. Euler
output is available for reporting only; there is no Euler *option*.

Two relative forms live here, and they must not be confused
-----------------------------------------------------------
1. **Per-step** -- `to_relative_eef` / `to_absolute`.
   Row k is the motion from frame k to frame k+1. This is what "how far did the
   probe move in one frame" means, and it is the space the constant-velocity
   and copy-last baselines reason in.

2. **Reference-relative chunks** -- `to_relative_chunk` / `from_relative_chunk`.
   GR00T-H's `REL_XYZ_ROT6D`: every step of the action chunk is expressed
   relative to a *single* reference pose, the pose at the chunk start, not
   relative to its predecessor. This is what the model predicts, so it is the
   space evaluation happens in.

   Verified against GR00T-H `gr00t/data/state_action/pose.py`
   (`convert_to_rel_xyz_rot6d` / `convert_from_rel_xyz_rot6d`), commit d8369db.

The two compose exactly: a reference-relative chunk's translation is the
cumulative sum of the per-step translations, and its rotation is the ordered
product of the per-step rotations. `tests/test_actions.py` pins both down.

Conventions taken from GR00T-H rather than chosen here
-------------------------------------------------------
- Euler is `scipy.spatial.transform.Rotation.from_euler("xyz", ...)` --
  lowercase, i.e. *extrinsic* xyz roll-pitch-yaw.
- rot6d is the first two **columns** of the rotation matrix, in column order.
- Relative translation is a plain base-frame difference, `p[k+1] - p[k]`, not
  rotated into the local end-effector frame. GR00T-H computes
  `action_data[:, :3] - ref_xyz` and nothing else.

Absolute base-frame pose is never a target: the cameras do not observe the
robot base frame, so it is not recoverable from vision.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation


# --------------------------------------------------------------------------
# Conventions and shapes, in one place so nothing rediscovers them.
# --------------------------------------------------------------------------

EULER_SEQ = "xyz"
"""scipy Euler sequence. Lowercase = extrinsic. Matches GR00T-H pose.py."""

POSE_DIM = 6
"""SonATA `action` column: x, y, z, roll, pitch, yaw."""

POSE_DIM_QUAT = 7
"""Our own writer's pose columns: x, y, z, qx, qy, qz, qw. Lossless, and with
no +/-pi seam to unwrap -- see writer.py."""

QUAT_ORDER = "xyzw"
"""scipy's convention, and GR00T-H's default `input_quat_order`."""

XYZ_DIM = 3
ROT6D_DIM = 6
RELATIVE_DIM = XYZ_DIM + ROT6D_DIM
"""9: three relative translation components plus a 6D rotation.

Matches GR00T-H's `EEF_XYZ_ROT6D_DIM`. There is no other width -- the Euler
alternative was removed when the paper settled the representation.
"""

ROT6D_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
"""Identity rotation in rot6d: the first two columns of the 3x3 identity.
Zeros are *not* a rotation, which is why a chunk of "no motion" is not a chunk
of zeros."""

DEFAULT_HORIZON = 50
"""Action horizon in frames. 50 at 30 Hz is 1.67 s.

Open-H paper Table S2, and GR00T-H's shipped SonATA config
(`ACTION_HORIZON = 50`, `delta_indices = list(range(1, 51))`).
"""

FPS = 30.0
"""SonATA frame rate. Timestamps are spaced 33.333 ms with 0.0003 ms of
standard deviation -- an offline-resampled grid, not a live clock."""

CHUNK_END_POLICIES = ("drop", "pad")
"""What to do when fewer than `horizon` steps remain in the episode.

- "drop": the chunk start is not a valid sample. No invented ground truth.
- "pad": repeat the terminal pose, i.e. append zero-motion steps.

Pick one per study and thread it through everything. Mixing the two makes two
runs incomparable in a way no metric will reveal. The default is "drop"; "pad"
must be requested explicitly.
"""

DEFAULT_CHUNK_END_POLICY = "drop"

_TWO_PI = 2.0 * np.pi


def horizon_seconds(horizon: int = DEFAULT_HORIZON, fps: float = FPS) -> float:
    """Wall-clock span of a chunk. Report this next to per-step errors:
    "step 50" means nothing without "1.67 s ahead"."""
    return float(horizon) / float(fps)


# --------------------------------------------------------------------------
# Euler helpers
# --------------------------------------------------------------------------


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wrap angles into [-pi, pi).

    Note the half-open interval: exactly +pi maps to -pi. That is a measure-zero
    input and float data never lands on it exactly, but it does mean
    `wrap_to_pi` is not the identity on the single point +pi.
    """
    angles = np.asarray(angles, dtype=np.float64)
    return (angles + np.pi) % _TWO_PI - np.pi


def unwrap_euler(euler: np.ndarray) -> np.ndarray:
    """Remove +/-pi discontinuities from an Euler trajectory along time.

    Args:
        euler: (T, 3) roll/pitch/yaw in radians.

    Returns:
        (T, 3) continuous angles. euler[0] is unchanged; every later sample is
        shifted by a multiple of 2*pi so that consecutive differences are
        smaller than pi in magnitude.

    Measured on SonATA: 0.24% of frame-to-frame transitions cross a wrap, and
    about 60% of episodes contain at least one. A single unhandled crossing
    injects 6.28 rad into anything that differences the angle columns directly.
    """
    euler = np.asarray(euler, dtype=np.float64)
    if euler.ndim != 2 or euler.shape[1] != 3:
        raise ValueError(f"expected (T, 3) Euler array, got shape {euler.shape}")
    if euler.shape[0] == 0:
        return euler.copy()
    return np.unwrap(euler, axis=0)


# --------------------------------------------------------------------------
# Rotation representation conversions
# --------------------------------------------------------------------------


def euler_to_matrix(euler: np.ndarray) -> np.ndarray:
    """(..., 3) Euler xyz -> (..., 3, 3) rotation matrices."""
    euler = np.asarray(euler, dtype=np.float64)
    flat = euler.reshape(-1, 3)
    mats = Rotation.from_euler(EULER_SEQ, flat).as_matrix()
    return mats.reshape(*euler.shape[:-1], 3, 3)


def matrix_to_euler(matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices -> (..., 3) Euler xyz."""
    matrix = np.asarray(matrix, dtype=np.float64)
    flat = matrix.reshape(-1, 3, 3)
    eul = Rotation.from_matrix(flat).as_euler(EULER_SEQ)
    return eul.reshape(*matrix.shape[:-2], 3)


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): the first two *columns*, flattened.

    Column order matters and is the one GR00T-H uses
    (`rotation_matrices_to_rot6d` takes `m[..., :, 0]` and `m[..., :, 1]`).
    Getting this wrong produces a transposed rotation that still round-trips
    through our own code and disagrees with the model's.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt on the two columns.

    The model emits unconstrained 6-vectors, so decoding has to project back
    onto SO(3) rather than assume it is already there.
    """
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2_proj = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2_proj / np.linalg.norm(a2_proj, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=-1)


def euler_to_rot6d(euler: np.ndarray) -> np.ndarray:
    """(..., 3) Euler -> (..., 6) rot6d."""
    return matrix_to_rot6d(euler_to_matrix(euler))


def rot6d_to_euler(rot6d: np.ndarray) -> np.ndarray:
    """(..., 6) rot6d -> (..., 3) Euler. For reporting only."""
    return matrix_to_euler(rot6d_to_matrix(rot6d))


def quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw quaternion -> (..., 3) Euler xyz."""
    quat = np.asarray(quat, dtype=np.float64)
    flat = quat.reshape(-1, 4)
    norms = np.linalg.norm(flat, axis=1)
    if not np.all(norms > 1e-8):
        raise ValueError("quaternion with near-zero norm cannot be a rotation")
    eul = Rotation.from_quat(flat / norms[:, None]).as_euler(EULER_SEQ)
    return eul.reshape(*quat.shape[:-1], 3)


def euler_to_quat(euler: np.ndarray) -> np.ndarray:
    """(..., 3) Euler xyz -> (..., 4) xyzw quaternion."""
    euler = np.asarray(euler, dtype=np.float64)
    flat = euler.reshape(-1, 3)
    quat = Rotation.from_euler(EULER_SEQ, flat).as_quat()
    return quat.reshape(*euler.shape[:-1], 4)


def quat_pose_to_euler_pose(pose: np.ndarray) -> np.ndarray:
    """(T, 7) xyz+quat -> (T, 6) xyz+Euler.

    Our own recordings store rotation as a quaternion because it is lossless
    and has no seam. SonATA stores Euler, and GR00T-H's SonATA action config
    expects Euler input. This is the one place the two meet.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] != POSE_DIM_QUAT:
        raise ValueError(
            f"expected (T, {POSE_DIM_QUAT}) xyz+quat pose, got {pose.shape}"
        )
    out = np.empty((pose.shape[0], POSE_DIM), dtype=np.float64)
    out[:, 0:3] = pose[:, 0:3]
    out[:, 3:6] = quat_to_euler(pose[:, 3:7])
    return out


def euler_pose_to_quat_pose(pose: np.ndarray) -> np.ndarray:
    """(T, 6) xyz+Euler -> (T, 7) xyz+quat."""
    pose = _check_poses(pose, "pose")
    out = np.empty((pose.shape[0], POSE_DIM_QUAT), dtype=np.float64)
    out[:, 0:3] = pose[:, 0:3]
    out[:, 3:7] = euler_to_quat(pose[:, 3:6])
    return out


def _check_poses(poses: np.ndarray, name: str = "poses") -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != POSE_DIM:
        raise ValueError(f"{name} must have shape (T, {POSE_DIM}), got {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise ValueError(f"{name} contains non-finite values")
    return poses


def _check_relative(relative: np.ndarray, name: str = "relative") -> np.ndarray:
    relative = np.asarray(relative, dtype=np.float64)
    if relative.ndim != 2 or relative.shape[1] != RELATIVE_DIM:
        raise ValueError(
            f"{name} must have shape (N, {RELATIVE_DIM}) -- 3 translation + "
            f"6D rotation -- got {relative.shape}"
        )
    return relative


def average_pose_chunks(chunks: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """(K, H, 6) draws of one chunk -> (H, 6), averaged per step.

    For averaging repeated samples from the diffusion policy. Translation is a
    plain mean; rotation is NOT. Euler angles are not a vector space -- the mean
    of 179 deg and -179 deg is 0 deg, pointing the opposite way, and no amount of
    unwrapping fixes it in three axes at once. So rotations go through
    `Rotation.mean`, which takes the proper mean on SO(3) and hands back a valid
    rotation.

    Why average at all: the sampler's residual noise is what makes the first
    chunk step (~3.3 mm on HKBU) worse than predicting no motion, because true
    step-1 travel is smaller than one unit of that noise. Noise falls as
    sqrt(K); the trajectory does not.
    """
    arr = np.asarray(chunks, dtype=np.float64)
    assert arr.ndim == 3 and arr.shape[-1] == POSE_DIM, (
        f"expected (K, H, {POSE_DIM}) pose chunks, got {arr.shape}"
    )
    if arr.shape[0] == 1:
        return arr[0].copy()

    out = np.empty(arr.shape[1:], dtype=np.float64)
    out[:, :3] = arr[:, :, :3].mean(axis=0)
    for step in range(arr.shape[1]):
        rot = Rotation.from_euler(EULER_SEQ, arr[:, step, 3:6])
        out[step, 3:6] = rot.mean().as_euler(EULER_SEQ)
    return out


# --------------------------------------------------------------------------
# 1. Per-step relative end-effector actions
# --------------------------------------------------------------------------


def to_relative_eef(absolute_pose: np.ndarray) -> np.ndarray:
    """Absolute poses -> per-step relative end-effector actions.

    Args:
        absolute_pose: (T, 6) x, y, z, roll, pitch, yaw. Translation in metres,
            rotation in radians, both in the robot base frame.

    Returns:
        (T-1, 9). Columns 0:3 are `p[k+1] - p[k]`, a base-frame translation
        difference. Columns 3:9 are `R_k^T @ R_{k+1}` as rot6d -- the rotation
        that carries frame k onto frame k+1.

    The Euler columns are unwrapped along time before anything else happens.
    For the rotation block this is strictly belt-and-braces: `R(theta)` and
    `R(theta + 2*pi)` are the same matrix, so composing through matrices is
    already seam-free. It is kept because it is cheap, because it makes the
    function correct for any caller that inspects the unwrapped angles, and
    because a future edit that differences the angle columns directly would
    otherwise silently inject 6.28 rad on 0.24% of transitions.

    T must be at least 2; a one-frame episode has no motion to describe, and
    silently returning an empty array would let it flow into a results table as
    if it were data.
    """
    absolute_pose = _check_poses(absolute_pose, "absolute_pose")
    if absolute_pose.shape[0] < 2:
        raise ValueError(
            f"to_relative_eef needs at least 2 frames, got {absolute_pose.shape[0]}"
        )

    unwrapped = absolute_pose.copy()
    unwrapped[:, 3:6] = unwrap_euler(absolute_pose[:, 3:6])

    out = np.empty((unwrapped.shape[0] - 1, RELATIVE_DIM), dtype=np.float64)
    out[:, 0:3] = np.diff(unwrapped[:, 0:3], axis=0)

    mats = euler_to_matrix(unwrapped[:, 3:6])
    relative_mats = np.einsum("kji,kjl->kil", mats[:-1], mats[1:])  # R_k^T @ R_{k+1}
    out[:, 3:9] = matrix_to_rot6d(relative_mats)
    return out


def to_absolute(initial_pose: np.ndarray, relative: np.ndarray) -> np.ndarray:
    """Per-step relative actions -> absolute poses. Inverse of `to_relative_eef`.

    Args:
        initial_pose: (6,) the pose the sequence starts from.
        relative: (T-1, 9) as produced by `to_relative_eef`.

    Returns:
        (T, 6) absolute poses, starting with `initial_pose`. Euler columns are
        wrapped into [-pi, pi), which is where SonATA stores them, so that
        `to_absolute(p[0], to_relative_eef(p))` reproduces `p` exactly.

    Translation reintegrates by cumulative sum; rotation by composing matrices
    in order, `R_{k+1} = R_k @ rel_k`. Neither needs unwrapping.
    """
    initial_pose = np.asarray(initial_pose, dtype=np.float64)
    if initial_pose.shape != (POSE_DIM,):
        raise ValueError(
            f"initial_pose must have shape ({POSE_DIM},), got {initial_pose.shape}"
        )
    relative = _check_relative(relative)

    n = relative.shape[0] + 1
    out = np.empty((n, POSE_DIM), dtype=np.float64)
    out[0] = initial_pose
    out[1:, 0:3] = initial_pose[0:3] + np.cumsum(relative[:, 0:3], axis=0)

    steps = rot6d_to_matrix(relative[:, 3:9])
    current = euler_to_matrix(initial_pose[3:6])
    mats = np.empty((n, 3, 3), dtype=np.float64)
    mats[0] = current
    for k in range(relative.shape[0]):
        current = current @ steps[k]
        mats[k + 1] = current

    out[1:, 3:6] = wrap_to_pi(matrix_to_euler(mats[1:]))
    return out


# --------------------------------------------------------------------------
# 2. Chunking
# --------------------------------------------------------------------------


def n_valid_chunk_starts(
    n_rows: int, horizon: int = DEFAULT_HORIZON, policy: str = DEFAULT_CHUNK_END_POLICY
) -> int:
    """How many chunk start indices an array of `n_rows` steps admits."""
    _check_policy(policy)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if policy == "drop":
        return max(0, n_rows - horizon + 1)
    return max(0, n_rows)


def valid_chunk_starts(
    n_rows: int, horizon: int = DEFAULT_HORIZON, policy: str = DEFAULT_CHUNK_END_POLICY
) -> np.ndarray:
    """The chunk start indices themselves, as an int array."""
    return np.arange(n_valid_chunk_starts(n_rows, horizon, policy), dtype=int)


def chunk(
    relative: np.ndarray,
    t: int,
    horizon: int = DEFAULT_HORIZON,
    policy: str = DEFAULT_CHUNK_END_POLICY,
) -> np.ndarray:
    """Ground-truth chunk of per-step relative actions starting at `t`.

    Returns exactly `relative[t:t+horizon]` whenever that slice is full. This is
    the single most alignment-sensitive function in the project: an off-by-one
    here shifts every prediction against every target and no metric will look
    obviously wrong.

    Under "pad" a short tail is filled with no-motion rows -- zero translation
    and *identity* rotation, not zeros. Six zeros do not decode to a rotation.
    """
    _check_policy(policy)
    relative = np.asarray(relative, dtype=np.float64)
    if relative.ndim != 2:
        raise ValueError(f"relative must be 2-D, got shape {relative.shape}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    n = relative.shape[0]
    if t < 0 or t >= max(n, 1):
        raise IndexError(f"chunk start {t} out of range for {n} steps")

    piece = relative[t : t + horizon]
    if piece.shape[0] == horizon:
        return piece

    if policy == "drop":
        raise IndexError(
            f"chunk start {t} leaves only {piece.shape[0]} of {horizon} steps "
            f"({n} total). Under the 'drop' policy this start is not a valid "
            f"sample; use valid_chunk_starts() to enumerate them."
        )

    pad = no_motion_chunk(horizon - piece.shape[0], width=relative.shape[1])
    return np.concatenate([piece, pad], axis=0)


def no_motion_chunk(horizon: int = DEFAULT_HORIZON, width: int = RELATIVE_DIM) -> np.ndarray:
    """(horizon, 9) of zero translation and identity rotation.

    The "predict nothing" chunk. Not `np.zeros`: a zero 6-vector is not a
    rotation and Gram-Schmidt on it is undefined.
    """
    out = np.zeros((int(horizon), int(width)), dtype=np.float64)
    if width == RELATIVE_DIM:
        out[:, 3:9] = ROT6D_IDENTITY
    return out


def _check_policy(policy: str) -> None:
    if policy not in CHUNK_END_POLICIES:
        raise ValueError(f"policy must be one of {CHUNK_END_POLICIES}, got {policy!r}")


# --------------------------------------------------------------------------
# 3. Reference-relative chunks (GR00T-H REL_XYZ_ROT6D) -- the model's space
# --------------------------------------------------------------------------


def relative_to(reference_pose: np.ndarray, target_poses: np.ndarray) -> np.ndarray:
    """Express absolute target poses relative to a single reference pose.

    The kernel of `to_relative_chunk`, exposed separately because model output
    arrives as absolute poses that have to be put into the same space as the
    ground truth before anything is compared.

    Args:
        reference_pose: (6,) absolute pose, xyz + Euler.
        target_poses: (H, 6) absolute poses, xyz + Euler.

    Returns:
        (H, 9): `p_k - p_ref` and `R_ref^T @ R_k` as rot6d.
    """
    reference_pose = np.asarray(reference_pose, dtype=np.float64)
    if reference_pose.shape != (POSE_DIM,):
        raise ValueError(
            f"reference_pose must be ({POSE_DIM},), got {reference_pose.shape}"
        )
    targets = _check_poses(target_poses, "target_poses")

    out = np.empty((targets.shape[0], RELATIVE_DIM), dtype=np.float64)
    out[:, 0:3] = targets[:, 0:3] - reference_pose[0:3]

    r_ref = euler_to_matrix(reference_pose[3:6])
    r_tgt = euler_to_matrix(targets[:, 3:6])
    out[:, 3:9] = matrix_to_rot6d(np.einsum("ij,hjk->hik", r_ref.T, r_tgt))
    return out


def to_relative_chunk(
    absolute_pose: np.ndarray,
    t: int,
    horizon: int = DEFAULT_HORIZON,
    policy: str = DEFAULT_CHUNK_END_POLICY,
) -> np.ndarray:
    """Absolute pose trajectory -> one reference-relative action chunk.

    The reference is `absolute_pose[t]`; the targets are
    `absolute_pose[t+1 .. t+horizon]`. The model's chunk matches this only
    when its action delta_indices point at those poses: 1..H when the action
    column is the current pose (SonATA), 0..H-1 when action[t] == state[t+1]
    (us_teleop and the rig). See `action_alignment`.

    Rotation is composed through matrices, which is why this function needs no
    unwrapping: a rotation matrix has no +/-pi discontinuity to cross.

    Under "pad", missing steps repeat the final pose -- the probe stops, it does
    not teleport home.
    """
    _check_policy(policy)
    absolute_pose = _check_poses(absolute_pose, "absolute_pose")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if t < 0 or t >= absolute_pose.shape[0]:
        raise IndexError(
            f"reference index {t} out of range for {absolute_pose.shape[0]} frames"
        )

    idx = np.arange(t + 1, t + 1 + horizon)
    n_available = int(np.sum(idx < absolute_pose.shape[0]))
    if n_available < horizon:
        if policy == "drop":
            raise IndexError(
                f"reference index {t} leaves only {n_available} of {horizon} "
                f"future frames ({absolute_pose.shape[0]} total). Under the "
                f"'drop' policy this start is not a valid sample."
            )
        idx = np.clip(idx, 0, absolute_pose.shape[0] - 1)

    return relative_to(absolute_pose[t], absolute_pose[idx])


def from_relative_chunk(
    relative_chunk: np.ndarray, reference_pose: np.ndarray
) -> np.ndarray:
    """Reference-relative chunk -> absolute poses. Inverse of `to_relative_chunk`.

    Returns (horizon, 6) absolute poses in Euler form, wrapped to [-pi, pi).
    Euler output is discontinuous by construction; keep predictions in rot6d for
    anything but reporting.
    """
    relative_chunk = _check_relative(relative_chunk, "relative_chunk")
    reference_pose = np.asarray(reference_pose, dtype=np.float64)
    if reference_pose.shape != (POSE_DIM,):
        raise ValueError(
            f"reference_pose must have shape ({POSE_DIM},), got {reference_pose.shape}"
        )

    out = np.empty((relative_chunk.shape[0], POSE_DIM), dtype=np.float64)
    out[:, 0:3] = relative_chunk[:, 0:3] + reference_pose[0:3]

    r_rel = rot6d_to_matrix(relative_chunk[:, 3:9])
    r_ref = euler_to_matrix(reference_pose[3:6])
    out[:, 3:6] = wrap_to_pi(matrix_to_euler(np.einsum("ij,hjk->hik", r_ref, r_rel)))
    return out


def relative_chunks_from_episode(
    absolute_pose: np.ndarray,
    horizon: int = DEFAULT_HORIZON,
    policy: str = DEFAULT_CHUNK_END_POLICY,
    starts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Every valid reference-relative chunk in one episode.

    Returns:
        (starts, chunks) where starts is (S,) int and chunks is (S, horizon, 9).
    """
    absolute_pose = _check_poses(absolute_pose, "absolute_pose")
    n_steps = absolute_pose.shape[0] - 1
    if starts is None:
        starts = valid_chunk_starts(n_steps, horizon, policy)
    starts = np.asarray(starts, dtype=int)

    if starts.size == 0:
        return starts, np.zeros((0, horizon, RELATIVE_DIM), dtype=np.float64)

    chunks = np.stack(
        [to_relative_chunk(absolute_pose, int(t), horizon, policy) for t in starts]
    )
    return starts, chunks
