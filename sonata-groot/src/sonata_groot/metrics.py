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
    in this study; see docs/NOTES.md.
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


def magnitude_and_direction(
    pred: np.ndarray,
    true: np.ndarray,
    *,
    deadband_mm: float = 0.1,
) -> dict[str, float]:
    """Per-step translation magnitude and direction agreement for one chunk.

    Splits the two failure modes the audit found apart:

    - **magnitude** -- the summed length of predicted vs true per-step
      displacement, in mm. Their ratio says whether the model moves too far or
      not far enough, independent of direction. The vision-only model damps this
      to ~0.75 overall yet over-travels at contact onset.
    - **direction** -- the mean cosine between predicted and true displacement
      vectors, scored only where the true step exceeds `deadband_mm` (below that
      the true direction is noise). Near 1 means "right way", near 0 means
      "orthogonal", independent of how far it went.

    Returned as sums and counts, not means, so buckets aggregate correctly:
    summing a 50-step chunk's means with a 2-step chunk's means would weight
    them equally.
    """
    p_xyz, _ = _split(pred)
    t_xyz, _ = _split(true)
    p_mm = p_xyz * M_TO_MM
    t_mm = t_xyz * M_TO_MM

    pred_mag = np.linalg.norm(p_mm, axis=1)
    true_mag = np.linalg.norm(t_mm, axis=1)

    scored = true_mag > deadband_mm
    denom = pred_mag * true_mag
    # A zero-length prediction has no direction; leave it out of the cosine
    # rather than dividing by zero. It still counts against magnitude ratio.
    ok = scored & (denom > 0.0)
    dots = np.einsum("hi,hi->h", p_mm, t_mm)
    cos = dots[ok] / denom[ok]

    return {
        "mag_pred_sum": float(pred_mag.sum()),
        "mag_true_sum": float(true_mag.sum()),
        "mag_n": int(pred_mag.size),
        "cos_sum": float(cos.sum()),
        "cos_n": int(ok.sum()),
    }


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


@dataclass
class _AxisFit:
    """Streaming least-squares fit of predicted vs true displacement, per axis.

    For each translation axis the model's job is to reproduce the true per-step
    displacement. Regressing predicted on true across every (chunk, step) gives
    two numbers the aggregate MAE cannot:

    - **slope** (through the origin, `sum(t*p)/sum(t*t)`): the systematic scale
      error. 1.0 is faithful; the vision-only model sits near 0.75, and lowest
      on Z, the withheld force-regulated depth axis.
    - **Pearson r**: how much of the true motion the prediction tracks at all,
      scale aside. Direction can be right (high r) while scale is wrong (low
      slope); keeping both is the point.

    Six running sums per axis are enough for both, in one pass.
    """

    n: int = 0
    sum_t: float = 0.0       # true
    sum_p: float = 0.0       # pred
    sum_tt: float = 0.0
    sum_pp: float = 0.0
    sum_tp: float = 0.0

    def add(self, true_mm: np.ndarray, pred_mm: np.ndarray) -> None:
        self.n += int(true_mm.size)
        self.sum_t += float(true_mm.sum())
        self.sum_p += float(pred_mm.sum())
        self.sum_tt += float(np.dot(true_mm, true_mm))
        self.sum_pp += float(np.dot(pred_mm, pred_mm))
        self.sum_tp += float(np.dot(true_mm, pred_mm))

    def summary(self) -> dict[str, float]:
        if self.n == 0:
            return {"n": 0}
        slope = self.sum_tp / self.sum_tt if self.sum_tt > 0 else float("nan")
        # Pearson r from centred moments, guarded against a constant column.
        cov = self.sum_tp - self.sum_t * self.sum_p / self.n
        var_t = self.sum_tt - self.sum_t ** 2 / self.n
        var_p = self.sum_pp - self.sum_p ** 2 / self.n
        denom = float(np.sqrt(var_t * var_p))
        pearson_r = cov / denom if denom > 0 else float("nan")
        return {
            "n": self.n,
            "slope": float(slope),
            "pearson_r": float(pearson_r),
        }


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
    # Magnitude and direction diagnostics, pooled over every (chunk, step) in
    # the bucket. These separate "wrong size" from "wrong way": the audit found
    # the vision-only model recovers direction well (cosine 0.77-0.88) but damps
    # magnitude (ratio ~0.75), worst on Z, while *over*-travelling ~19% at
    # contact onset. A scalar MAE hides both; these two numbers are the whole
    # story, so they are accumulated in the same pass as everything else.
    mag_pred_sum: float = 0.0   # Sum of per-step |pred translation|, mm.
    mag_true_sum: float = 0.0   # Sum of per-step |true translation|, mm.
    mag_n: int = 0              # Steps contributing to the two sums above.
    cos_sum: float = 0.0        # Sum of per-step cos(pred_xyz, true_xyz).
    cos_n: int = 0             # Steps scored (|true| above the deadband).

    def add(self, trans_mm: np.ndarray, rot_deg: np.ndarray,
            endpoint_mm: float, sign: tuple[int, int],
            *, mag_pred_sum: float = 0.0, mag_true_sum: float = 0.0,
            mag_n: int = 0, cos_sum: float = 0.0, cos_n: int = 0) -> None:
        self.n += 1
        self.trans_abs_sum += float(np.mean(trans_mm))
        self.trans_sq_sum += float(np.mean(trans_mm ** 2))
        self.rot_abs_sum += float(np.mean(rot_deg))
        self.rot_sq_sum += float(np.mean(rot_deg ** 2))
        self.endpoint_sum += endpoint_mm
        self.sign_agree += sign[0]
        self.sign_scored += sign[1]
        self.mag_pred_sum += mag_pred_sum
        self.mag_true_sum += mag_true_sum
        self.mag_n += mag_n
        self.cos_sum += cos_sum
        self.cos_n += cos_n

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
            # ratio > 1 over-travels, < 1 damps; cosine is direction only.
            "magnitude_ratio": (
                self.mag_pred_sum / self.mag_true_sum
                if self.mag_true_sum > 0 else float("nan")
            ),
            "direction_cosine": (
                self.cos_sum / self.cos_n if self.cos_n else float("nan")
            ),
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
        self.axis_fit: dict[str, _AxisFit] = {ax: _AxisFit() for ax in ("x", "y", "z")}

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
        mag = magnitude_and_direction(pred, true, deadband_mm=self.deadband_mm)

        self.overall.add(trans, rot, endpoint, sign, **mag)
        self.by_phase[phase].add(trans, rot, endpoint, sign, **mag)
        if sub_task:
            self.by_sub_task[sub_task].add(trans, rot, endpoint, sign, **mag)

        p_mm = pred[:, 0:3] * M_TO_MM
        t_mm = true[:, 0:3] * M_TO_MM
        for i, ax in enumerate(("x", "y", "z")):
            self.axis_fit[ax].add(t_mm[:, i], p_mm[:, i])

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

    def diagnostics(self) -> dict[str, Any]:
        """The action-level diagnostics, gathered for reporting and JSON.

        Per-axis magnitude fit (slope + Pearson r) and, per phase and overall,
        the magnitude ratio and direction cosine. This is the block every
        refinement experiment is judged on, so it is a named output, not a
        derived afterthought.
        """
        phases = [p for p in PHASES if p in self.by_phase]
        phases += sorted(set(self.by_phase) - set(PHASES))
        return {
            "axis_fit": {ax: fit.summary() for ax, fit in self.axis_fit.items()},
            "by_phase": {
                p: {
                    "magnitude_ratio": self.by_phase[p].summary().get("magnitude_ratio"),
                    "direction_cosine": self.by_phase[p].summary().get("direction_cosine"),
                    "n": self.by_phase[p].n,
                }
                for p in phases
            },
            "overall": {
                "magnitude_ratio": self.overall.summary().get("magnitude_ratio"),
                "direction_cosine": self.overall.summary().get("direction_cosine"),
                "n": self.overall.n,
            },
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
            "diagnostics": self.diagnostics(),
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


def format_diagnostics(diag: dict[str, Any], name: str = "") -> str:
    """Render the action diagnostics block: axis fit, then per-phase mag/dir.

    Reads top-to-bottom as the audit's finding: a slope below 1 on the axis
    table (worst on z), a magnitude ratio that dips below 1 while sweeping but
    rises above 1 at contact onset, and a direction cosine that stays high
    throughout. A refinement works when the z slope climbs toward 1 and the
    contact-onset ratio falls toward 1.
    """
    title = f"action diagnostics -- {name}" if name else "action diagnostics"
    lines = [title, "-" * max(len(title), 52)]

    lines.append("per-axis magnitude fit (pred vs GT displacement)")
    lines.append(f"{'axis':<6}{'slope':>10}{'pearson_r':>12}{'n':>12}")
    for ax in ("x", "y", "z"):
        fit = diag["axis_fit"].get(ax, {"n": 0})
        if not fit.get("n"):
            lines.append(f"{ax:<6}{'-':>10}{'-':>12}{0:>12d}")
            continue
        lines.append(
            f"{ax:<6}{fit['slope']:>10.3f}{fit['pearson_r']:>12.3f}{fit['n']:>12d}"
        )

    lines.append("")
    lines.append("per-phase magnitude ratio and direction cosine")
    lines.append(f"{'phase':<16}{'mag_ratio':>11}{'dir_cos':>10}{'n':>10}")
    rows = list(diag["by_phase"].items()) + [("overall", diag["overall"])]
    for phase, vals in rows:
        ratio = vals.get("magnitude_ratio")
        cos = vals.get("direction_cosine")
        ratio_s = f"{ratio:>11.3f}" if _finite(ratio) else f"{'-':>11}"
        cos_s = f"{cos:>10.3f}" if _finite(cos) else f"{'-':>10}"
        lines.append(f"{phase:<16}{ratio_s}{cos_s}{int(vals.get('n', 0)):>10d}")
    return "\n".join(lines)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and np.isfinite(value)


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
