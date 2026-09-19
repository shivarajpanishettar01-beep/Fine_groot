"""Closed-loop-ish evaluation: does the policy come back when the arm drifts?

The question open-loop scoring cannot ask
----------------------------------------
Every number in this project so far is `predicted chunk vs recorded future
poses`, evaluated at states the demonstrator actually visited. It measures
imitation on-distribution and says nothing about recovery, which is what
actually decides whether a policy survives on a robot. Worse, on smooth
demonstrations a momentum extrapolator scores well -- `constant_velocity` reads
no image at all and still beats `copy_last` on this dataset -- so a good
open-loop number is weak evidence that the policy is closing any loop.

What this measures, precisely
-----------------------------
Show the policy the real observation at time `t`, but tell it the end-effector
is at `p + delta` rather than `p`. Nothing about the world changes: same images,
same instruction, same force reading, same ground truth. Only the pose the
policy believes it occupies.

Then compare the two commanded absolute paths:

    recovery(k) = 1 - |A_perturbed[k] - A_baseline[k]| / |delta|

    recovery = 1   the commanded path is unchanged -- the policy noticed the
                   offset and cancelled it exactly
    recovery = 0   the commanded path is the baseline shifted bodily by delta --
                   the policy did not use the pose at all
    recovery < 0   it moved further away than the offset

This is a genuine recovery test and it is computable entirely from logged data,
because the counterfactual lives in the policy's input rather than in the world.

What the chunks are, and why it still works
-------------------------------------------
`GrootPredictor` returns **reference-relative** chunks, not absolute ones: it
re-anchors the model's output against `absolute_pose[t]`, which is the
unperturbed truth and is not affected by the offset. So

    chunk_baseline   = delta(p)
    chunk_perturbed  = delta(p + d) + d

and the difference is `delta(p+d) - delta(p) + d`. A policy whose relative
output does not depend on absolute position gives `delta(p+d) == delta(p)` and
the difference is exactly `d` -- recovery 0. A policy that fully compensates
gives `delta(p+d) = delta(p) - d` and the difference is zero -- recovery 1. The
formula in `recovery_curve` is therefore correct in either space, which is worth
stating because the two are easy to confuse and the sign of the conclusion
depends on it.

MEASURED on V1 `checkpoint-18000`, 60 val samples x 6 offsets: recovery
9.5e-07, i.e. float32 epsilon on a 5 mm offset, and unchanged at 50 mm. The
relative chunk is bit-identical. Verified not to be a harness bug: the
`eef_pose` array reaching `get_action` differs by exactly 0.050000 while the
model's delta does not move at all.

**Do not read that as a defect without this caveat.** The offset tells the
policy where it *is*, never where it *should be*. A relative-action policy with
no goal reference can only respond by inferring "this absolute base-frame
position is improbable given the image", which is a weak and indirect signal.
Recovery near zero may therefore be the correct behaviour of the architecture
rather than a failure of the training. What it does establish is concrete and
matters for deployment: **drift is not self-correcting** -- the executor's
replanning rate has to absorb it, and nothing in the policy will.

What it is NOT
--------------
It is **not** closed-loop control. The observation still comes from the
demonstrated path. A real closed-loop rollout would move the arm, and the next
image would be one nobody recorded -- no amount of logged data supplies it. That
needs a simulator (`sonogym`) or the robot. What this bounds is narrower and
still worth knowing: whether the policy's output depends on proprioception in
the direction that would correct an error, and how fast across the horizon.

A policy trained with `state_dropout_prob = 1.0` must score ~0 here by
construction: its state is replaced by a mask token, so `delta` cannot reach it.
That is the built-in control, and `zero_response_is_expected` records it.

No torch import at module scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Offsets are in metres, applied to the translational part of eef_pose. 5 mm is
# the default because it is roughly 14x the median per-step motion of this
# dataset (0.354 mm) and well inside the safety envelope -- large enough that a
# responding policy must show it, small enough to stay in-distribution.
DEFAULT_OFFSETS_MM: tuple[tuple[float, float, float], ...] = (
    (5.0, 0.0, 0.0),
    (0.0, 5.0, 0.0),
    (0.0, 0.0, 5.0),
    (-5.0, 0.0, 0.0),
    (0.0, -5.0, 0.0),
    (0.0, 0.0, -5.0),
)


@dataclass
class PerturbationResult:
    """One (sample, offset) pair."""

    episode_index: int
    t: int
    phase: str
    offset_mm: tuple[float, float, float]
    # recovery per horizon step, (H,)
    recovery: np.ndarray
    # |A_perturbed - A_baseline| per horizon step, in mm, (H,)
    residual_mm: np.ndarray
    # cosine between the commanded correction and the ideal one (-delta)
    direction_cosine: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "t": self.t,
            "phase": self.phase,
            "offset_mm": list(self.offset_mm),
            "offset_norm_mm": float(np.linalg.norm(self.offset_mm)),
            "recovery_step1": float(self.recovery[0]),
            "recovery_mean": float(self.recovery.mean()),
            "recovery_final": float(self.recovery[-1]),
            "residual_step1_mm": float(self.residual_mm[0]),
            "residual_final_mm": float(self.residual_mm[-1]),
            "direction_cosine": self.direction_cosine,
        }


def recovery_curve(
    baseline_abs: np.ndarray,
    perturbed_abs: np.ndarray,
    offset_m: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """`(recovery, residual_mm)`, both `(H,)`. Pure; no model needed.

    `baseline_abs` and `perturbed_abs` are `(H, >=3)` absolute poses in metres.
    Only translation is used: an offset in position has no defined ideal
    rotational response, and pretending otherwise would invent a target.
    """
    a = np.asarray(baseline_abs, dtype=np.float64)[:, 0:3]
    b = np.asarray(perturbed_abs, dtype=np.float64)[:, 0:3]
    assert a.shape == b.shape, f"chunk shapes disagree: {a.shape} vs {b.shape}"
    d = np.asarray(offset_m, dtype=np.float64)[0:3]
    norm = float(np.linalg.norm(d))
    assert norm > 0, "a zero offset has no recovery to measure"

    residual = np.linalg.norm(b - a, axis=1)
    return 1.0 - residual / norm, residual * 1000.0


def correction_cosine(
    baseline_abs: np.ndarray,
    perturbed_abs: np.ndarray,
    offset_m: Sequence[float],
    *,
    step: int = 0,
) -> float:
    """Cosine between the commanded correction and the ideal one, at one step.

    The policy is shown a pose that is `+delta` from the truth. If it uses the
    pose, the displacement it commands should be `-delta` relative to what it
    would have commanded otherwise. `+1` is a correction in exactly the right
    direction, `0` orthogonal, `-1` exactly wrong.

    Reported separately from `recovery` because the two fail differently: a
    policy can push in the right direction but far too weakly (cosine ~1,
    recovery ~0.1), or move a lot in a useless direction (recovery negative,
    cosine ~0). One number cannot say which.
    """
    a = np.asarray(baseline_abs, dtype=np.float64)[step, 0:3]
    b = np.asarray(perturbed_abs, dtype=np.float64)[step, 0:3]
    d = np.asarray(offset_m, dtype=np.float64)[0:3]

    # What the policy did, over and above shifting with the offset. If it
    # ignored the pose entirely, b - a == d exactly and `commanded` is zero.
    commanded = (b - a) - d
    ideal = -d
    nc, ni = np.linalg.norm(commanded), np.linalg.norm(ideal)
    if nc < 1e-12 or ni < 1e-12:
        return 0.0
    return float(np.dot(commanded, ideal) / (nc * ni))


def evaluate_samples(
    predictor: Any,
    samples: Iterable[Any],
    *,
    offsets_mm: Sequence[Sequence[float]] = DEFAULT_OFFSETS_MM,
    progress: Callable[[int, int], None] | None = None,
) -> list[PerturbationResult]:
    """Run baseline and perturbed predictions over `samples`.

    `predictor` is a `sonata_groot.evaluate.GrootPredictor`; the only thing
    required of it is the `state_offset_m` attribute and being callable on a
    sample. It is restored to `None` on the way out, including on exception --
    a predictor left holding an offset would silently corrupt every subsequent
    evaluation in the process.
    """
    results: list[PerturbationResult] = []
    samples = list(samples)
    original = getattr(predictor, "state_offset_m", None)
    try:
        for i, sample in enumerate(samples):
            predictor.state_offset_m = None
            baseline = np.asarray(predictor(sample), dtype=np.float64)
            for off_mm in offsets_mm:
                off_m = np.asarray(off_mm, dtype=np.float64) / 1000.0
                predictor.state_offset_m = off_m
                perturbed = np.asarray(predictor(sample), dtype=np.float64)
                rec, res = recovery_curve(baseline, perturbed, off_m)
                results.append(PerturbationResult(
                    episode_index=int(sample.episode_index),
                    t=int(sample.t),
                    phase=str(getattr(sample, "phase", "unknown")),
                    offset_mm=tuple(float(x) for x in off_mm),
                    recovery=rec,
                    residual_mm=res,
                    direction_cosine=correction_cosine(baseline, perturbed, off_m),
                ))
            if progress:
                progress(i + 1, len(samples))
    finally:
        predictor.state_offset_m = original
    return results


def summarise(
    results: Sequence[PerturbationResult],
    *,
    state_visible: bool | None = None,
    state_key: str = "eef_pose",
) -> dict[str, Any]:
    """Aggregate, with the interpretation attached rather than left to the reader.

    `state_key` decides which framing is reported, and getting this wrong
    inverts the conclusion. `recovery` is only meaningful when the offset is a
    POSE offset, because the metric divides a displacement in millimetres by an
    offset in millimetres and because the model re-anchors its output on the
    perturbed pose. Offset a key in any other unit -- `force_torque` is newtons
    -- and the output does not re-anchor at all, so the residual is near zero
    and `recovery` reads ~1.000 whether or not the policy responded. Measured:
    a 3 N force offset gave recovery 1.000 and a commanded change of 0.042 mm.
    For those keys the honest number is the SENSITIVITY: how far the commanded
    path moves, in mm, per unit of offset, with no normalisation pretending the
    units match.
    """
    assert results, "nothing to summarise"
    rec1 = np.array([r.recovery[0] for r in results])
    recm = np.array([float(r.recovery.mean()) for r in results])
    recf = np.array([r.recovery[-1] for r in results])
    cos = np.array([r.direction_cosine for r in results])

    def stats(x: np.ndarray) -> dict[str, float]:
        return {"median": float(np.median(x)), "mean": float(x.mean()),
                "p10": float(np.percentile(x, 10)),
                "p90": float(np.percentile(x, 90))}

    by_axis: dict[str, dict[str, float]] = {}
    for name, idx in (("x", 0), ("y", 1), ("z_contact", 2)):
        sel = [r for r in results if abs(r.offset_mm[idx]) > 0]
        if sel:
            by_axis[name] = stats(np.array([r.recovery[0] for r in sel]))

    by_phase: dict[str, dict[str, float]] = {}
    for phase in sorted({r.phase for r in results}):
        sel = [r for r in results if r.phase == phase]
        by_phase[phase] = {"n": len(sel),
                           **stats(np.array([r.recovery[0] for r in sel]))}

    out: dict[str, Any] = {
        "n_pairs": len(results),
        "n_samples": len({(r.episode_index, r.t) for r in results}),
        "offsets_mm": sorted({tuple(r.offset_mm) for r in results}),
        "recovery_step1": stats(rec1),
        "recovery_mean_over_horizon": stats(recm),
        "recovery_final_step": stats(recf),
        "direction_cosine": stats(cos),
        "recovery_step1_by_offset_axis": by_axis,
        "recovery_step1_by_phase": by_phase,
        "zero_response_is_expected": bool(state_visible is False),
    }

    # Sensitivity: the residual itself, which is unit-honest for any key.
    res1 = np.array([r.residual_mm[0] for r in results])
    resf = np.array([float(r.residual_mm.mean()) for r in results])
    offs = np.array([float(np.linalg.norm(r.offset_mm)) for r in results])
    out["state_key"] = state_key
    out["sensitivity_mm_step1"] = stats(res1)
    out["sensitivity_mm_mean_over_horizon"] = stats(resf)
    out["offset_norm"] = float(np.median(offs))

    pose_like = state_key in ("eef_pose", "pose_delta")
    out["metric"] = "recovery" if pose_like else "sensitivity"
    if not pose_like:
        # For a non-pose key, recovery is arithmetically near 1 by construction
        # and must not be reported as a result.
        out.pop("recovery_step1", None)
        out.pop("recovery_mean_over_horizon", None)
        out.pop("recovery_final_step", None)
        out.pop("recovery_step1_by_offset_axis", None)
        out.pop("recovery_step1_by_phase", None)
        s = out["sensitivity_mm_step1"]["median"]
        out["reading"] = (
            f"offset on {state_key!r} ({out['offset_norm']:.3g} units) moves the "
            f"commanded first step by {s:.4f} mm (median). RECOVERY IS NOT "
            f"REPORTED for a non-pose key: the metric divides millimetres by "
            f"the offset's own units and the output does not re-anchor, so it "
            f"reads ~1.0 regardless. Compare this figure against the "
            f"eef_pose run, where the commanded path did not move at all."
        )
        out["zero_response_is_expected"] = bool(state_visible is False)
        return out

    med = out["recovery_step1"]["median"]
    if state_visible is False:
        out["reading"] = (
            "state is masked (state_dropout_prob=1.0), so a recovery near zero "
            "is the correct result and not a finding: the offset cannot reach "
            "the policy. This row is the control."
        )
    elif med < 0.05:
        out["reading"] = (
            f"median first-step recovery {med:.3f}: the policy essentially "
            f"ignores the offset. Its commanded path shifts bodily with the "
            f"drift, which is open-loop behaviour -- it would not correct an "
            f"error on the robot."
        )
    elif med < 0.5:
        out["reading"] = (
            f"median first-step recovery {med:.3f}: the policy responds to the "
            f"offset but under-corrects. It would reduce a drift rather than "
            f"cancel it, and would need the executor's replanning rate to make "
            f"up the difference."
        )
    else:
        out["reading"] = (
            f"median first-step recovery {med:.3f}: the policy substantially "
            f"cancels the offset within the first commanded step."
        )
    return out
