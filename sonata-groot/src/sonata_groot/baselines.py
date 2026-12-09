"""Baselines. Not optional, not a notebook afterthought.

The arm probe moves 0.354 mm per 30 Hz step at the median, 0.28 mm while
sweeping. At that scale a predictor that outputs nothing at all lands close to
the target in any distance metric, and one that repeats the last observed step
lands closer still.

Measured on the real arm test split at horizon 50: `zero_delta` reaches 20.9 mm
translation MAE and `copy_last` 16.6 mm, so copy_last is only 1.26x better
overall -- but 3.4x better at step 1 (0.18 mm against 0.61 mm), converging by
step 50. A model that does not clearly beat `copy_last` has learned nothing, and
a table without these rows cannot show that either way.

These are called from the same function that evaluates the model
(`evaluate.run_evaluation`), over the same sample generator, so they cannot
drift onto a different set of frames.

A note that belongs in every discussion of these numbers
--------------------------------------------------------
`copy_last` and `constant_velocity` read the robot's recent pose history. The
vision-only model does not get that: it sees three camera streams and a
language instruction, and its state input is masked. So these two baselines are
*privileged*. They are the right bar for "is the predicted motion useful", and
the wrong bar for "did the model extract more from the images than a blind
extrapolator would". `zero_delta` is the only one on strictly equal footing.
Report all three and say which is which.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from . import actions as A
from .dataset import EvalSample


class Predictor(Protocol):
    """Anything that turns an evaluation sample into a predicted chunk."""

    name: str

    def __call__(self, sample: EvalSample) -> np.ndarray:
        """Return (horizon, 9), reference-relative with 6D rotation."""
        ...


def _step_motion(sample: EvalSample, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean per-step translation and rotation over the last `n_steps` transitions.

    Returns (translation (3,) in metres, rotation vector (3,) in radians), both
    per single 30 Hz step. Returns zeros when there is no real history.

    Rotation is averaged in axis-angle space after composing through matrices,
    so a history straddling +/-pi in the stored Euler angles is handled by the
    same mechanism as everywhere else: matrices have no seam.
    """
    poses = np.asarray(sample.history_poses, dtype=np.float64)
    available = min(int(n_steps), sample.n_real_history)
    if available < 1:
        return np.zeros(3), np.zeros(3)

    recent = poses[-(available + 1):]
    translation = (recent[-1, 0:3] - recent[0, 0:3]) / available

    r_first = A.euler_to_matrix(recent[0, 3:6])
    r_last = A.euler_to_matrix(recent[-1, 3:6])
    rotvec = Rotation.from_matrix(r_first.T @ r_last).as_rotvec() / available
    return translation, rotvec


def _extrapolate(
    translation_per_step: np.ndarray,
    rotvec_per_step: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Carry a constant per-step motion forward for `horizon` steps.

    Step k gets translation ``k * d`` and rotation ``R_step ** k``, computed as
    ``Rotation.from_rotvec(k * rotvec)`` -- the exact matrix power for a
    rotation, not a linear interpolation of angles.
    """
    k = np.arange(1, horizon + 1, dtype=np.float64)[:, None]
    out = np.zeros((horizon, A.RELATIVE_DIM), dtype=np.float64)
    out[:, 0:3] = k * translation_per_step[None, :]
    mats = Rotation.from_rotvec(k * rotvec_per_step[None, :]).as_matrix()
    out[:, 3:9] = A.matrix_to_rot6d(mats)
    return out


class ZeroDelta:
    """Predict no motion at all.

    The floor. Any method that does not beat this is worse than switching the
    robot off, and because SonATA motion is sub-millimetre per step, this
    baseline scores deceptively well on distance metrics -- which is exactly why
    the sign-agreement column exists. `zero_delta` scores at chance there by
    construction (sign(0) is 0, which never matches +/-1).
    """

    name = "zero_delta"

    def __init__(self, horizon: int = A.DEFAULT_HORIZON):
        self.horizon = int(horizon)
        self._chunk = A.no_motion_chunk(self.horizon)

    def __call__(self, sample: EvalSample) -> np.ndarray:
        return self._chunk.copy()


class CopyLast:
    """Repeat the most recent observed step for the whole horizon.

    Constant velocity with a window of one. Strong here: probe motion at 30 Hz
    is smooth and slow, so the previous 33 ms is an excellent guess at the next
    33 ms, and a decent guess at the next second.
    """

    name = "copy_last"

    def __init__(self, horizon: int = A.DEFAULT_HORIZON):
        self.horizon = int(horizon)

    def __call__(self, sample: EvalSample) -> np.ndarray:
        d_xyz, d_rotvec = _step_motion(sample, 1)
        return _extrapolate(d_xyz, d_rotvec, self.horizon)


class ConstantVelocity:
    """Average the last `window` steps, then extrapolate.

    Less jumpy than `copy_last` when the last frame happened to catch a jitter,
    and slower to react at a genuine change of direction. Which of the two wins
    is itself informative about how smooth the demonstrations are.
    """

    name = "constant_velocity"

    def __init__(self, horizon: int = A.DEFAULT_HORIZON, window: int = 4):
        self.horizon = int(horizon)
        self.window = int(window)
        assert self.window >= 1, f"window must be >= 1, got {window}"

    def __call__(self, sample: EvalSample) -> np.ndarray:
        d_xyz, d_rotvec = _step_motion(sample, self.window)
        return _extrapolate(d_xyz, d_rotvec, self.horizon)


class OracleChunk:
    """Return the ground truth. A wiring check, never a result.

    Any evaluation run that does not score this at exactly zero error has a
    misalignment between prediction and target, and every other row in that
    table is meaningless. `scripts/run_eval.py --baselines-only` includes it.
    """

    name = "oracle"

    def __init__(self, horizon: int = A.DEFAULT_HORIZON):
        self.horizon = int(horizon)

    def __call__(self, sample: EvalSample) -> np.ndarray:
        return np.asarray(sample.target, dtype=np.float64).copy()


def build_baselines(
    horizon: int = A.DEFAULT_HORIZON,
    *,
    window: int = 4,
    include_oracle: bool = True,
) -> "list[Predictor]":
    """The standard baseline set, in the order results tables print them."""
    out: list[Predictor] = [
        ZeroDelta(horizon),
        CopyLast(horizon),
        ConstantVelocity(horizon, window=window),
    ]
    if include_oracle:
        out.append(OracleChunk(horizon))
    return out


PRIVILEGED_BASELINES = frozenset({"copy_last", "constant_velocity"})
"""Baselines that read proprioceptive history the vision-only model never sees."""


class _NamedPredictor:
    """Wrap a bare function as a named predictor."""

    def __init__(self, fn: Callable[[EvalSample], np.ndarray], name: str):
        self._fn = fn
        self.name = name

    def __call__(self, sample: EvalSample) -> np.ndarray:
        return self._fn(sample)


def make_callable(fn: Callable[[EvalSample], np.ndarray], name: str) -> "Predictor":
    """Adapt a plain function into the Predictor protocol.

    Used by evaluate.py to drop a model's `get_action` into the same results
    table as the baselines without either side knowing about the other.
    """
    return _NamedPredictor(fn, name)
