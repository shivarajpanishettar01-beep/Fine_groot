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

CORRECTED 2026-09-21. An `eef_pose` offset on E8/V1/V2 is VACUOUS, not a
finding, and this module reported it as a finding for two days.

MEASURED on V1 `checkpoint-18000` and E8 `checkpoint-20000`, 120 val samples
x 6 offsets each: recovery 9.5367431640625e-07 -- exactly 2^-20, float32
epsilon on a 5 mm offset -- and sensitivity 4.999995 mm. Bit-identical across
depth 0 and depth 4, every axis, every phase. The earlier note claimed this was
"verified not to be a harness bug" because the `eef_pose` array reaching
`get_action` differed by 0.050000. **That verification was insufficient.** It
showed the offset reached the PREDICTOR; it did not show the offset reached the
NETWORK, and it did not.

`build_modality_config` places `eef_pose` in `pass_through_keys` -- GR00T-H
documents those as "used for intermediate calculations, but ARE NOT sent to the
model" -- because it is the REL_XYZ_ROT6D reference the chunk is re-anchored
against. The embedded state of E8, V1 and V2 is `[force_torque]` alone. So the
offset could not have changed the output, and a bit-identical result is the
only arithmetically possible one.

`key_reaches_model` now checks this and `summarise` marks such a run VACUOUS.
The honest summary of what perturbing `eef_pose` established on these arms is:
nothing about the policy. **Perturb an embedded key.** On `force_torque`
(3 N, the one embedded key these arms have) the commanded path moves 0.001 mm
at step 1 and 0.043 mm over the horizon -- small, but measured on an input that
actually arrives.

The architectural caveat still stands for any future arm that DOES embed pose:
the offset tells the policy where it *is*, never where it *should be*, so a
relative-action policy with no goal reference can only respond by inferring
that a base-frame position is improbable given the image. Recovery near zero
would be weak evidence there, not proof of a training failure.

What it is NOT
--------------
It is **not** closed-loop control. The observation still comes from the
demonstrated path. A real closed-loop rollout would move the arm, and the next
image would be one nobody recorded -- no amount of logged data supplies it. That
needs a simulator (`sonogym`) or the robot. What this bounds is narrower and
still worth knowing: whether the policy's output depends on proprioception in
the direction that would correct an error, and how fast across the horizon.

Two constructions force ~0 regardless of the policy, and BOTH are recorded by
`zero_response_is_expected`: `state_dropout_prob = 1.0` (state replaced by a
mask token) and a `state_key` that is a pass-through rather than embedded
state. The second was missing until 2026-09-21 and is what made the `eef_pose`
runs above read as a result.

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


def key_reaches_model(state_modality_config: Any, state_key: str) -> tuple[bool, str]:
    """Does perturbing `state_key` change anything the network actually sees?

    `modality_keys` is NOT the answer. GR00T-H's `ModalityConfig` splits that
    list: `pass_through_keys` are documented in `gr00t.data.types` as "used for
    intermediate calculations, but ARE NOT sent to the model". Our own
    `build_modality_config` puts `eef_pose` there -- it is the REL_XYZ_ROT6D
    reference the chunk is re-anchored against, never an input -- while
    `mean_std_embedding_keys` holds the state the policy is conditioned on.

    Offsetting a pass-through key therefore CANNOT move the network's output,
    and the resulting ~0 response is arithmetic rather than a property of the
    policy. Measured on E8, V1 and V2 (`state_keys_when_not_masked:
    [force_torque]`): recovery 9.54e-07 = float32 epsilon on a 5 mm offset,
    bit-identical across depth 0, 4 and 8. That is the signature of an input
    that never arrived, and it was read as "the policy ignores absolute
    position" before this check existed.

    Returns (reaches_model, reason).
    """
    embedded = list(getattr(state_modality_config, "mean_std_embedding_keys", None) or [])
    sin_cos = list(getattr(state_modality_config, "sin_cos_embedding_keys", None) or [])
    min_max = list(getattr(state_modality_config, "min_max_embedding_keys", None) or [])
    passthru = list(getattr(state_modality_config, "pass_through_keys", None) or [])
    known = set(embedded) | set(sin_cos) | set(min_max)

    if state_key in passthru:
        return False, (
            f"{state_key!r} is a pass_through key: loaded for the action "
            f"reference and never sent to the model. Embedded state is "
            f"{sorted(known) or 'nothing'}."
        )
    if state_key in known:
        return True, f"{state_key!r} is embedded state and reaches the model."
    keys = list(getattr(state_modality_config, "modality_keys", None) or [])
    if state_key in keys:
        return True, (
            f"{state_key!r} is a modality key with no explicit embedding list; "
            f"assuming it reaches the model."
        )
    return False, f"{state_key!r} is not a state key of this checkpoint at all."


def summarise(
    results: Sequence[PerturbationResult],
    *,
    state_visible: bool | None = None,
    state_key: str = "eef_pose",
    reaches_model: bool | None = None,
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
        "zero_response_is_expected": bool(state_visible is False
                                          or reaches_model is False),
        "state_reaches_model": reaches_model,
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
        out["zero_response_is_expected"] = bool(state_visible is False
                                                or reaches_model is False)
        return out

    med = out["recovery_step1"]["median"]
    if reaches_model is False:
        out["reading"] = (
            f"VACUOUS: {state_key!r} does not reach the model (pass-through or "
            f"absent), so the offset cannot change the network's output and a "
            f"recovery of {med:.3g} is arithmetic, not behaviour. This says "
            f"NOTHING about whether the policy corrects error. Perturb an "
            f"embedded state key instead."
        )
    elif state_visible is False:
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
