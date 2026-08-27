"""Error measures for predicted action chunks.

Never report a single MSE over the 6-vector. It adds metres to radians, the
units are incommensurable, and rotation dominates the sum arithmetically while
mattering least for a probe that is already in contact. Every number here is
either millimetres or degrees, and the two are never mixed.

What is reported, and why each one is there:

- **Translation MAE/RMSE in mm, rotation MAE/RMSE in degrees.** Separately.
- **Per horizon step.** Step 1 is 33 ms ahead; step H is 0.5-1.7 s ahead. A
  mean over the chunk hides which of the two a model is good at.
- **Per phase** -- approach / contact onset / sweeping / holding. A single mean
  is dominated by holding, which is the easy part.
- **Directional sign agreement.** A policy that predicts near-zero motion
  everywhere scores well on MSE, because the true motion is sub-millimetre per
  step, and scores at chance here. This is the metric that separates "close in
  magnitude" from "moved the right way".
- **Endpoint drift.** Where the chunk ends up, not how it got there.

All functions take reference-relative chunks as produced by
`actions.to_relative_chunk`: shape (H, 3 + rotation_dim), translation in metres
in columns 0:3.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from . import actions as A


M_TO_MM = 1000.0

# Phase segmentation thresholds. Both are properties of the arm subset:
# contact force |F| has a median of 6.18 N and a p99 of 15.9 N, so 1.5 N is
# comfortably above sensor noise and below any real contact. Probe motion has a
# median of 0.354 mm per 30 Hz step (10.6 mm/s), and 0.28 mm while sweeping.
# Measured over 150 arm training episodes, 66,930 transitions.
CONTACT_FORCE_N = 1.5
MOVING_MM_S = 1.0
ONSET_SECONDS = 0.5

PHASES = ("approach", "contact_onset", "sweeping", "holding")


# --------------------------------------------------------------------------
# Phase segmentation
# --------------------------------------------------------------------------


def classify_phases(
    force_magnitude: np.ndarray,
    speed_mm_s: np.ndarray,
    *,
    fps: float = 30.0,
    contact_force_n: float = CONTACT_FORCE_N,
    moving_mm_s: float = MOVING_MM_S,
    onset_seconds: float = ONSET_SECONDS,
) -> np.ndarray:
    """Per-frame phase labels for one episode.

    - `approach`      no contact
    - `contact_onset` the first `onset_seconds` after contact is established
    - `sweeping`      in contact and moving
    - `holding`       in contact and not moving

    Force is used here as an *analysis* signal only. It is never a model input
    in this study; see NOTES.md.
    """
    force_magnitude = np.asarray(force_magnitude, dtype=np.float64).ravel()
    speed_mm_s = np.asarray(speed_mm_s, dtype=np.float64).ravel()
    assert force_magnitude.shape == speed_mm_s.shape, (
        f"force {force_magnitude.shape} and speed {speed_mm_s.shape} must match"
    )

    n = force_magnitude.size
    contact = force_magnitude > contact_force_n
    phases = np.where(
        contact,
        np.where(speed_mm_s > moving_mm_s, "sweeping", "holding"),
        "approach",
    ).astype(object)

    onset_frames = max(1, int(round(onset_seconds * fps)))
    rising = np.flatnonzero(contact & ~np.concatenate([[False], contact[:-1]]))
    for start in rising:
        phases[start : min(n, start + onset_frames)] = "contact_onset"

    return np.asarray(phases, dtype=object)


# --------------------------------------------------------------------------
# Core error measures
# --------------------------------------------------------------------------


def _split(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chunk = np.asarray(chunk, dtype=np.float64)
    assert chunk.ndim == 2 and chunk.shape[1] == A.RELATIVE_DIM, (
        f"expected (H, {A.RELATIVE_DIM}) -- 3 translation + 6D rotation -- "
        f"got {chunk.shape}"
    )
    return chunk[:, 0:3], chunk[:, 3:9]


def translation_error_mm(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(H,) Euclidean translation error per horizon step, in millimetres."""
    p_xyz, _ = _split(pred)
    t_xyz, _ = _split(true)
    return np.linalg.norm(p_xyz - t_xyz, axis=1) * M_TO_MM


def rotation_error_deg(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(H,) geodesic rotation error per horizon step, in degrees.

    The angle of the relative rotation `R_pred^T @ R_true`, which is the only
    rotation error that is invariant to how the rotation was parameterised.
    Comparing Euler triples element-wise would make a wrap look like a 360-degree
    error.
    """
    _, p_rot = _split(pred)
    _, t_rot = _split(true)
    r_p = A.rot6d_to_matrix(p_rot)
    r_t = A.rot6d_to_matrix(t_rot)

    rel = np.einsum("hji,hjk->hik", r_p, r_t)   # R_p^T @ R_t
    trace = np.einsum("hii->h", rel)
    cos = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def endpoint_drift_mm(pred: np.ndarray, true: np.ndarray) -> float:
    """Translation error at the final step of the chunk, in millimetres.

    Because a reference-relative chunk already accumulates displacement from
    the chunk start, reintegrating the predicted deltas and measuring where the
    trajectory ends up is exactly the last row of the chunk. No separate
    integration is needed, and doing one would only add float noise.
    """
    return float(translation_error_mm(pred, true)[-1])


def to_eef_frame(chunk: np.ndarray, reference_pose: np.ndarray) -> np.ndarray:
    """Rotate the translation block of a chunk into the reference EEF frame.

    Base-frame x/y/z say nothing about "lateral" or "in-plane" motion; the probe
    frame does. This gives displacement in probe-mounted axes.

    TODO(workstation): confirm which EEF axis is the probe's lateral (in-plane)
    direction using `observation.meta.probe_cali_mtx`, which carries the
    probe-to-flange transform as tx,ty,tz,qx,qy,qz,qw. Until that is checked,
    treat the three axes as unlabelled and report them as eef_x/y/z.
    """
    xyz, rot = _split(chunk)
    r_ref = A.euler_to_matrix(np.asarray(reference_pose, dtype=np.float64)[3:6])
    local = xyz @ r_ref                       # equals (R_ref^T @ v) per row
    return np.concatenate([local, rot], axis=1)


def sign_agreement(
    pred: np.ndarray,
    true: np.ndarray,
    *,
    deadband_mm: float = 0.1,
) -> dict[str, tuple[int, int]]:
    """Per-axis directional agreement, as (n_agree, n_scored) counts.

    Only steps where the *true* displacement along that axis exceeds
    `deadband_mm` are scored. Below that the true direction is noise and asking
    a model to match its sign is asking it to match a coin flip.

    Counts rather than fractions so that results aggregate correctly across
    samples: summing fractions weights a sample with two scored steps the same
    as one with forty.

    Measured on the arm training split, a 0.1 mm deadband scores 81.5% of
    single steps (median per-step motion is 0.354 mm), and effectively all of
    them by the end of a 50-step chunk.
    """
    p_xyz, _ = _split(pred)
    t_xyz, _ = _split(true)
    p_mm = p_xyz * M_TO_MM
    t_mm = t_xyz * M_TO_MM

    out: dict[str, tuple[int, int]] = {}
    for i, name in enumerate(("x", "y", "z")):
        scored = np.abs(t_mm[:, i]) > deadband_mm
        n = int(scored.sum())
        agree = int(np.sum(np.sign(p_mm[scored, i]) == np.sign(t_mm[scored, i])))
        out[name] = (agree, n)

    total_agree = sum(v[0] for v in out.values())
    total_n = sum(v[1] for v in out.values())
    out["all"] = (total_agree, total_n)
    return out


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


@dataclass
class _Bucket:
    n: int = 0
    trans_abs_sum: float = 0.0
    trans_sq_sum: float = 0.0
    rot_abs_sum: float = 0.0
    rot_sq_sum: float = 0.0
    endpoint_sum: float = 0.0
    sign_agree: int = 0
    sign_scored: int = 0

    def add(self, trans_mm: np.ndarray, rot_deg: np.ndarray,
            endpoint_mm: float, sign: tuple[int, int]) -> None:
        self.n += 1
        self.trans_abs_sum += float(np.mean(trans_mm))
        self.trans_sq_sum += float(np.mean(trans_mm ** 2))
        self.rot_abs_sum += float(np.mean(rot_deg))
        self.rot_sq_sum += float(np.mean(rot_deg ** 2))
        self.endpoint_sum += endpoint_mm
        self.sign_agree += sign[0]
        self.sign_scored += sign[1]

    def summary(self) -> dict[str, float]:
        if self.n == 0:
            return {"n": 0}
        return {
            "n": self.n,
            "trans_mae_mm": self.trans_abs_sum / self.n,
            "trans_rmse_mm": float(np.sqrt(self.trans_sq_sum / self.n)),
            "rot_mae_deg": self.rot_abs_sum / self.n,
            "rot_rmse_deg": float(np.sqrt(self.rot_sq_sum / self.n)),
            "endpoint_drift_mm": self.endpoint_sum / self.n,
            "sign_agreement": (
                self.sign_agree / self.sign_scored if self.sign_scored else float("nan")
            ),
            "sign_scored_steps": self.sign_scored,
        }


def empty_summary() -> dict[str, Any]:
    """The summary of a bucket that saw no samples: `{"n": 0}`.

    Rendered as dashes by `format_table`, so a phase that never occurred in one
    method's samples prints as absent rather than as zero error.
    """
    return _Bucket().summary()


class ChunkMetrics:
    """Streaming accumulator over evaluation samples.

    Keeps overall, per-phase, per-horizon-step and per-sub-task breakdowns in
    one pass so that no result can come from a different set of samples than
    another.
    """

    def __init__(self, horizon: int = A.DEFAULT_HORIZON, *, deadband_mm: float = 0.1):
        self.horizon = int(horizon)
        self.deadband_mm = deadband_mm

        self.overall = _Bucket()
        self.by_phase: dict[str, _Bucket] = defaultdict(_Bucket)
        self.by_sub_task: dict[str, _Bucket] = defaultdict(_Bucket)

        self._step_abs = np.zeros(self.horizon)
        self._step_sq = np.zeros(self.horizon)
        self._step_rot_abs = np.zeros(self.horizon)
        self._step_rot_sq = np.zeros(self.horizon)
        self._step_n = 0

    def update(
        self,
        pred: np.ndarray,
        true: np.ndarray,
        *,
        phase: str = "all",
        sub_task: str = "",
    ) -> None:
        assert pred.shape == true.shape, (
            f"prediction {pred.shape} and target {true.shape} disagree. A "
            f"shape mismatch here means the horizon or rotation representation "
            f"differs between model and ground truth."
        )
        assert pred.shape[0] == self.horizon, (
            f"chunk has {pred.shape[0]} steps, accumulator expects {self.horizon}"
        )

        trans = translation_error_mm(pred, true)
        rot = rotation_error_deg(pred, true)
        endpoint = float(trans[-1])
        sign = sign_agreement(pred, true, deadband_mm=self.deadband_mm)["all"]

        self.overall.add(trans, rot, endpoint, sign)
        self.by_phase[phase].add(trans, rot, endpoint, sign)
        if sub_task:
            self.by_sub_task[sub_task].add(trans, rot, endpoint, sign)

        self._step_abs += trans
        self._step_sq += trans ** 2
        self._step_rot_abs += rot
        self._step_rot_sq += rot ** 2
        self._step_n += 1

    def per_step(self) -> dict[str, np.ndarray]:
        n = max(1, self._step_n)
        return {
            "step": np.arange(1, self.horizon + 1),
            "trans_mae_mm": self._step_abs / n,
            "trans_rmse_mm": np.sqrt(self._step_sq / n),
            "rot_mae_deg": self._step_rot_abs / n,
            "rot_rmse_deg": np.sqrt(self._step_rot_sq / n),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "horizon_seconds": A.horizon_seconds(self.horizon),
            "overall": self.overall.summary(),
            "by_phase": {k: v.summary() for k, v in sorted(self.by_phase.items())},
            "by_sub_task": {
                k: v.summary() for k, v in sorted(self.by_sub_task.items())
            },
            "per_step": {k: v.tolist() for k, v in self.per_step().items()},
        }


# --------------------------------------------------------------------------
# Table rendering
# --------------------------------------------------------------------------

_COLUMNS: tuple[tuple[str, str, int, str], ...] = (
    # key, header, width, value format
    ("n", "n", 8, "{:d}"),
    ("trans_mae_mm", "transMAE/mm", 13, "{:.4f}"),
    ("trans_rmse_mm", "transRMSE/mm", 14, "{:.4f}"),
    ("rot_mae_deg", "rotMAE/deg", 12, "{:.4f}"),
    ("rot_rmse_deg", "rotRMSE/deg", 13, "{:.4f}"),
    ("endpoint_drift_mm", "endpoint/mm", 13, "{:.4f}"),
    ("sign", "sign", 8, "{:.3f}"),
)


def format_table(rows: Sequence[tuple[str, dict[str, Any]]], title: str = "") -> str:
    """Render summary dicts as a fixed-width table.

    Every table this project emits includes the baseline rows. A model number
    without them is uninterpretable: at sub-millimetre motion per step,
    predicting nothing at all already scores well.
    """
    label_w = max([len("method")] + [len(r[0]) for r in rows]) + 2
    header = "method".ljust(label_w) + "".join(
        f"{head:>{width}}" for _, head, width, _ in _COLUMNS
    )
    lines: list[str] = []
    if title:
        lines.append(title)
        lines.append("=" * len(header))
    lines.append(header)
    lines.append("-" * len(header))
    for label, summary in rows:
        cells = []
        for key, _head, width, fmt in _COLUMNS:
            val = summary.get("sign_agreement") if key == "sign" else summary.get(key)
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                cells.append(f"{'-':>{width}}")
            else:
                cells.append(f"{fmt.format(val):>{width}}")
        lines.append(label.ljust(label_w) + "".join(cells))
    return "\n".join(lines)


def format_per_step(
    per_step: dict[str, np.ndarray],
    steps: Iterable[int] | None = None,
    fps: float = A.FPS,
) -> str:
    """Per-horizon-step table, with the wall-clock span of each step.

    At the default horizon of 50 the chunk spans 1.67 s, so the headline
    comparison is step 1 (33 ms ahead) against step 50 (1.67 s ahead). "Step 50"
    on its own means nothing to a reader; the seconds column is not decoration.
    """
    n = len(per_step["step"])
    if steps is None:
        steps = sorted({1, (n + 1) // 2, n})
    lines = [
        "step   ahead/s   transMAE/mm  transRMSE/mm  rotMAE/deg  rotRMSE/deg",
        "-" * 68,
    ]
    for s in steps:
        i = int(s) - 1
        if not 0 <= i < n:
            continue
        lines.append(
            f"{int(s):>4d}   {int(s) / fps:>7.3f}   "
            f"{per_step['trans_mae_mm'][i]:>11.4f}  "
            f"{per_step['trans_rmse_mm'][i]:>12.4f}  "
            f"{per_step['rot_mae_deg'][i]:>10.4f}  "
            f"{per_step['rot_rmse_deg'][i]:>11.4f}"
        )
    return "\n".join(lines)
