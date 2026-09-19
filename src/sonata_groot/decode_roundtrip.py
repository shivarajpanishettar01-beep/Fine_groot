"""Does the decode path itself reproduce a pose chunk? Measured, not assumed.

Why this file exists
--------------------
`baselines.OracleChunk` returns `sample.target` unchanged. Scoring it at
exactly 0.000 mm proves that prediction and ground truth are ALIGNED -- same
episode, same chunk start, same units -- and that is all it proves. It never
enters `StateActionProcessor.unapply_action`, so the one transformation the
model's output actually passes through is the one the wiring check skips.

`GrootPredictor`'s docstring reads that oracle row as evidence the decode is
sound. It is not evidence of that. The path a predicted chunk takes is

    normalised (H, 9)
      -> denormalise xyz          (per-timestep mean/std, rot6d PASSED THROUGH)
      -> convert_from_rel_xyz_rot6d(reference)   -> absolute (H, 6) xyz+Euler
      -> A.relative_to(reference) -> (H, 9) reference-relative

and every stage of that is untested by an oracle that starts and ends at the
same array. `docs/PROJECT_REVIEW.md` blamed the unexplained step-1 bias on
"the REL_XYZ_ROT6D reference anchoring in `unapply_action`"; `REPORT_USONLY.md`
blamed diffusion sampling noise. Both are in the repo, they disagree, and the
experiment that separates them is this round trip. If ground truth does not
survive the decode, the floor is in the decode and no training run removes it.

Two tiers, because they fail for different reasons
---------------------------------------------------
`repo_roundtrip` exercises only this repo's own conversions,
`A.from_relative_chunk` then `A.relative_to`. It needs no GR00T-H, no
checkpoint and no GPU, and it isolates one real hazard: the model's output
comes back as **Euler** and is immediately re-encoded to rot6d, so a chunk that
passes near a gimbal-lock configuration crosses a parameterisation the ground
truth never touches.

`processor_roundtrip` exercises the real thing: GR00T-H's own
`apply_action` / `unapply_action` pair, with the checkpoint's own statistics
and `use_relative_action=True`, on CPU. This is the tier that answers the
question, and it also measures normalisation clipping, which `clip_outliers`
applies at +-5 sigma.

What the statistics already say before you run anything
--------------------------------------------------------
`tum_sonata_franka action eef_pose` ships as **(50, 3)** -- fifty timesteps,
three columns. Translation is normalised per timestep; step 1's std is
~1.0/1.4/1.6 mm against step 50's ~30/47/59 mm, a factor of ~30, so an early
step arrives at the loss on the same scale as a late one.

Rotation has no statistics at all, and `unapply_action` says why:

    # For EEF actions with XYZ_ROT6D format, only unnormalize xyz
    # (rot6d was not normalized)

So the rot6d block is emitted and consumed RAW, at one fixed scale for every
step of the chunk. `normalised_sensitivity` measures what that costs: the same
absolute perturbation of the rot6d block produces the same angular error at
step 1 as at step 50, while an equivalent perturbation of the xyz block is
scaled by the per-step std and is therefore ~30x smaller at step 1 than at
step 50. A flat near-field rotation error is the predicted signature of that
asymmetry, not of a reference-anchoring bug.

Nothing here trains, loads model weights, or needs CUDA.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import actions as A
from . import metrics as M
from .dataset import EvalSample


DEFAULT_ACTION_KEY = "eef_pose"

REPO_TOLERANCE_MM = 1e-6
REPO_TOLERANCE_DEG = 1e-4
"""What a lossless conversion looks like in float64. `repo_roundtrip` is a pure
algebraic identity, so anything above this is a defect, not accumulation.

The rotation tolerance is four orders looser than the translation one and that
is arithmetic, not slack. `metrics.rotation_error_deg` recovers the angle as
`arccos((trace - 1) / 2)`, and near the identity -- which is where every early
chunk step lives -- `arccos` has an infinite derivative: a float64 round-off of
~1e-16 in the trace emerges as ~1e-8 rad, i.e. ~6e-7 deg, with nothing wrong.
Measured here at 1.2e-6 deg on synthetic chunks. A tolerance of 1e-6 fails on
round-off alone and would have made this check useless. 1e-4 deg is still
~7,500x below the 0.75 deg of step-1 rotation error this file exists to
explain, so it cannot hide the thing it is looking for."""

PROCESSOR_TOLERANCE_MM = 1e-3
PROCESSOR_TOLERANCE_DEG = 1e-3
"""The processor round trip passes through float32 and a normalise/denormalise
pair, so it is not exact. A micrometre and a millidegree are still far below
the ~0.5 mm / ~0.75 deg step-1 errors this exists to explain: exceed THIS and
the decode is the floor, stay under it and the floor is the model."""


# --------------------------------------------------------------------------
# Tier 1 -- this repo's own conversions. No GR00T-H, no checkpoint.
# --------------------------------------------------------------------------


def repo_roundtrip(target: np.ndarray, reference_pose: np.ndarray) -> np.ndarray:
    """(H, 9) -> absolute (H, 6) Euler -> (H, 9), through the repo's own pair.

    This is the second half of the decode, and the half written here rather
    than in GR00T-H. The Euler hop in the middle is not incidental: it is the
    format `unapply_action` returns and the format `A.relative_to` consumes.
    """
    target = np.asarray(target, dtype=np.float64)
    absolute = A.from_relative_chunk(target, reference_pose)
    return A.relative_to(reference_pose, absolute)


# --------------------------------------------------------------------------
# Tier 2 -- GR00T-H's real processor, on CPU.
# --------------------------------------------------------------------------


def build_state_action_processor(
    statistics: dict,
    modality_config: dict,
    embodiment_tag: str,
    *,
    use_relative_action: bool = True,
    clip_outliers: bool = True,
) -> Any:
    """A `StateActionProcessor` carrying one checkpoint's statistics.

    Built directly rather than through `Gr00tN1d7Processor` so that this needs
    no tokenizer, no vision processor and no model weights -- the state/action
    half is pure numpy and the point is that this check costs no GPU time.

    `use_relative_action` defaults True because that is what every checkpoint in
    this project ships (`processor_config.json`). With it False the REL_XYZ_ROT6D
    conversion is skipped in BOTH directions, the round trip is trivially exact,
    and the check silently measures nothing -- hence the assertion in
    `processor_roundtrip`.
    """
    from gr00t.data.state_action.state_action_processor import StateActionProcessor

    return StateActionProcessor(
        modality_configs={embodiment_tag: modality_config},
        statistics={embodiment_tag: statistics},
        use_relative_action=use_relative_action,
        clip_outliers=clip_outliers,
    )


def _reference_state(reference_pose: np.ndarray) -> np.ndarray:
    """(1, 6) -- the state block `delta_indices=[0]` produces.

    `convert_from_rel_xyz_rot6d` reads `state[key][0]` as the reference frame,
    which is the same `absolute_pose[t]` the ground-truth chunk is expressed
    against. Feeding a different reference here would make the round trip
    measure a frame mismatch rather than the decode.
    """
    reference_pose = np.asarray(reference_pose, dtype=np.float64)
    assert reference_pose.shape == (A.POSE_DIM,), (
        f"reference_pose must be ({A.POSE_DIM},), got {reference_pose.shape}"
    )
    return reference_pose[None, :].astype(np.float32)


def encode(
    target: np.ndarray,
    reference_pose: np.ndarray,
    processor: Any,
    embodiment_tag: str,
    *,
    action_key: str = DEFAULT_ACTION_KEY,
) -> np.ndarray:
    """Ground-truth chunk -> the normalised (H, 9) the model is trained to emit.

    Takes the reference-relative ground truth back out to absolute poses --
    which is what the parquet `action` column holds and what `apply_action`
    expects -- and pushes it through the real encoder.
    """
    absolute = A.from_relative_chunk(np.asarray(target, dtype=np.float64), reference_pose)
    state = {action_key: _reference_state(reference_pose)}
    out = processor.apply_action(
        {action_key: absolute.astype(np.float32)}, embodiment_tag, state=state
    )
    return np.asarray(out[action_key], dtype=np.float64)


def decode(
    normalised: np.ndarray,
    reference_pose: np.ndarray,
    processor: Any,
    embodiment_tag: str,
    *,
    action_key: str = DEFAULT_ACTION_KEY,
) -> np.ndarray:
    """Normalised (H, 9) -> reference-relative (H, 9), the model's exact path.

    `unapply_action` denormalises and converts back to absolute; `relative_to`
    is the step `GrootPredictor.__call__` performs immediately afterwards. A
    prediction and this function's input are the same kind of array, so
    whatever this does to ground truth it also does to a prediction.
    """
    state = {action_key: _reference_state(reference_pose)}
    out = processor.unapply_action(
        {action_key: np.asarray(normalised, dtype=np.float32)},
        embodiment_tag,
        state=state,
    )
    absolute = np.asarray(out[action_key], dtype=np.float64)
    assert absolute.shape[-1] == A.POSE_DIM, (
        f"unapply_action returned width {absolute.shape[-1]}, expected "
        f"{A.POSE_DIM} (xyz + Euler). A width of {A.RELATIVE_DIM} means the "
        f"REL_XYZ_ROT6D -> absolute conversion did not run -- check "
        f"use_relative_action on the processor."
    )
    return A.relative_to(reference_pose, absolute)


def processor_roundtrip(
    target: np.ndarray,
    reference_pose: np.ndarray,
    processor: Any,
    embodiment_tag: str,
    *,
    action_key: str = DEFAULT_ACTION_KEY,
) -> np.ndarray:
    """Ground truth through encode + decode. The check the oracle row skips."""
    assert getattr(processor, "use_relative_action", False), (
        "processor has use_relative_action=False, so apply_action and "
        "unapply_action both skip the REL_XYZ_ROT6D conversion and this round "
        "trip is a no-op that always passes. Every checkpoint in this project "
        "ships use_relative_action=True."
    )
    normalised = encode(
        target, reference_pose, processor, embodiment_tag, action_key=action_key
    )
    return decode(
        normalised, reference_pose, processor, embodiment_tag, action_key=action_key
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def roundtrip_errors(reconstructed: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    """Per-horizon-step reconstruction error, in the report's own units."""
    return {
        "trans_mm": M.translation_error_mm(reconstructed, target),
        "rot_deg": M.rotation_error_deg(reconstructed, target),
    }


def summarise(
    per_step_trans_mm: np.ndarray, per_step_rot_deg: np.ndarray
) -> dict[str, Any]:
    """Aggregate a stack of (N, H) per-step errors into one reportable block.

    `max` is reported next to `mean` and is the number that decides: a decode
    defect that shows on one chunk in a thousand is still a decode defect, and
    averaging it against 999 exact reconstructions hides it.
    """
    trans = np.asarray(per_step_trans_mm, dtype=np.float64)
    rot = np.asarray(per_step_rot_deg, dtype=np.float64)
    assert trans.ndim == 2 and rot.ndim == 2 and trans.shape == rot.shape, (
        f"expected matching (N, H) arrays, got {trans.shape} and {rot.shape}"
    )
    return {
        "n_chunks": int(trans.shape[0]),
        "horizon": int(trans.shape[1]),
        "trans_mm": {
            "mean": float(trans.mean()),
            "max": float(trans.max()),
            "step1_mean": float(trans[:, 0].mean()),
            "step1_max": float(trans[:, 0].max()),
            "per_step_mean": trans.mean(axis=0).tolist(),
        },
        "rot_deg": {
            "mean": float(rot.mean()),
            "max": float(rot.max()),
            "step1_mean": float(rot[:, 0].mean()),
            "step1_max": float(rot[:, 0].max()),
            "per_step_mean": rot.mean(axis=0).tolist(),
        },
    }


def verdict(
    summary: dict[str, Any],
    *,
    tolerance_mm: float,
    tolerance_deg: float,
) -> dict[str, Any]:
    """PASS/FAIL against a tolerance, with the reason spelled out.

    Judged on `max`, not `mean`. This is a wiring check: it is asking whether
    the transformation is lossless, and one lossy chunk answers that.
    """
    worst_mm = float(summary["trans_mm"]["max"])
    worst_deg = float(summary["rot_deg"]["max"])
    ok = worst_mm <= tolerance_mm and worst_deg <= tolerance_deg
    return {
        "pass": bool(ok),
        "worst_trans_mm": worst_mm,
        "worst_rot_deg": worst_deg,
        "tolerance_mm": float(tolerance_mm),
        "tolerance_deg": float(tolerance_deg),
        "reason": (
            "ground truth survives the decode path"
            if ok
            else (
                f"ground truth does NOT survive the decode path: "
                f"{worst_mm:.6g} mm / {worst_deg:.6g} deg of error appears with "
                f"no model involved. Any per-step error at or below this is the "
                f"decode, not the policy."
            )
        ),
    }


# --------------------------------------------------------------------------
# What the model's output precision is worth, per step
# --------------------------------------------------------------------------


def normalised_sensitivity(
    target: np.ndarray,
    reference_pose: np.ndarray,
    processor: Any,
    embodiment_tag: str,
    *,
    sigma: float = 0.01,
    action_key: str = DEFAULT_ACTION_KEY,
) -> dict[str, Any]:
    """Millimetres and degrees per unit of error in the space the model emits.

    Perturbs the normalised chunk -- translation block and rotation block
    separately -- and decodes both, so the two channels can be compared on the
    only footing that matters: what a fixed amount of model output error is
    worth in physical units at each horizon step.

    The asymmetry this exposes is structural, not empirical. Translation is
    denormalised by a per-timestep std, so the same normalised error buys ~30x
    fewer millimetres at step 1 than at step 50. Rotation is not denormalised at
    all, so the same normalised error buys the SAME number of degrees at every
    step. A model with a uniform output noise floor therefore produces a
    translation error that grows with the horizon and a rotation error that is
    flat -- and a flat near-field rotation error is exactly what E8 shows on
    test (0.75 deg at step 1, 0.93 at step 5, against `copy_last`'s 0.04).

    Deterministic: the perturbation is a fixed +sigma on every component, not a
    random draw, so two runs of this function are comparable without a seed.
    """
    base = encode(target, reference_pose, processor, embodiment_tag, action_key=action_key)

    def _decode(arr: np.ndarray) -> np.ndarray:
        return decode(arr, reference_pose, processor, embodiment_tag, action_key=action_key)

    clean = _decode(base)

    xyz = base.copy()
    xyz[:, 0:3] += float(sigma)
    rot = base.copy()
    rot[:, 3:9] += float(sigma)

    xyz_err = roundtrip_errors(_decode(xyz), clean)
    rot_err = roundtrip_errors(_decode(rot), clean)
    return {
        "sigma": float(sigma),
        "translation_block": {
            "trans_mm_per_step": xyz_err["trans_mm"].tolist(),
            "rot_deg_per_step": xyz_err["rot_deg"].tolist(),
        },
        "rotation_block": {
            "trans_mm_per_step": rot_err["trans_mm"].tolist(),
            "rot_deg_per_step": rot_err["rot_deg"].tolist(),
        },
    }


# --------------------------------------------------------------------------
# Predictor form, so it scores as a row beside `oracle`
# --------------------------------------------------------------------------


class RoundTripOracle:
    """Ground truth, pushed through the real decode and back. A wiring check.

    Scores beside `oracle` in the results table and means something different.
    `oracle` at 0.000 mm says prediction and target are aligned. THIS at 0.000
    says the decode is lossless; anything else is a floor under every learned
    row in the same table, and per-step errors at or below it are measuring the
    processor rather than the policy.

    With no `processor`, only this repo's own conversions are exercised, which
    still catches the Euler re-encode. Pass a processor to check the real path.
    """

    name = "roundtrip_oracle"

    def __init__(
        self,
        processor: Any | None = None,
        embodiment_tag: str | None = None,
        *,
        action_key: str = DEFAULT_ACTION_KEY,
        name: str | None = None,
    ):
        if processor is not None and not embodiment_tag:
            raise ValueError("embodiment_tag is required when a processor is given")
        self.processor = processor
        self.embodiment_tag = embodiment_tag
        self.action_key = action_key
        if name:
            self.name = name

    def __call__(self, sample: EvalSample) -> np.ndarray:
        if self.processor is None:
            return repo_roundtrip(sample.target, sample.reference_pose)
        return processor_roundtrip(
            sample.target,
            sample.reference_pose,
            self.processor,
            self.embodiment_tag,
            action_key=self.action_key,
        )


# --------------------------------------------------------------------------
# The [-5, 5] clip, which is unconditional and is a floor on the targets
# --------------------------------------------------------------------------

CLIP_LIMIT = 5.0
"""Where `gr00t.data.utils.normalize_values_meanstd` truncates, in sigma.

    return np.clip(normalized, -5.0, 5.0)

Hardcoded and unconditional -- the processor's `clip_outliers` flag does NOT
gate it, as `check_decode_roundtrip.py --no-clip` shows by producing identical
numbers. It applies to the TRAINING TARGET, not only to inputs: a chunk whose
motion exceeds 5 sigma of its per-timestep std is taught to the model
truncated, and then scored against the untruncated ground truth. The model
cannot win those chunks, and nothing in a training recipe moves that.
"""


def normalised_targets(
    targets: np.ndarray, statistics: dict, *, action_key: str = DEFAULT_ACTION_KEY
) -> np.ndarray:
    """(N, H, 3) z-scored translation, computed here so it is NOT clipped.

    The library's normaliser clips unconditionally, so asking it how far past
    the limit the data goes is impossible -- it answers 5.0 by construction.
    This applies the same per-timestep mean/std and stops there.
    """
    stats = statistics["action"][action_key]
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    xyz = np.asarray(targets, dtype=np.float64)[..., 0:3]
    assert mean.shape == std.shape and mean.shape[-1] == 3, (
        f"expected (H, 3) translation statistics, got {mean.shape}"
    )
    assert xyz.shape[-2:] == mean.shape, (
        f"chunk shape {xyz.shape[-2:]} does not match statistics {mean.shape}: "
        f"the checkpoint and the dataset disagree about the horizon"
    )
    out = np.zeros_like(xyz)
    mask = std != 0
    out[..., mask] = (xyz[..., mask] - mean[mask]) / std[mask]
    out[..., ~mask] = xyz[..., ~mask]
    return out


def clipping_report(
    targets: np.ndarray,
    statistics: dict,
    *,
    action_key: str = DEFAULT_ACTION_KEY,
    limit: float = CLIP_LIMIT,
) -> dict[str, Any]:
    """How much real ground truth the clip truncates, and what it costs.

    `cost_mm` is the honest number: the millimetres the clip removes from the
    target, per step, recovered by denormalising the clipped z against the same
    std. It is a lower bound on the error of any model trained on these targets
    for these chunks, and it lands on exactly the large-motion chunks where
    `docs/ERROR_REDUCTION_REPORT.md` already located the error.
    """
    z = normalised_targets(targets, statistics, action_key=action_key)
    std = np.asarray(statistics["action"][action_key]["std"], dtype=np.float64)

    clipped = np.clip(z, -limit, limit)
    cost_mm = np.linalg.norm((z - clipped) * std, axis=-1) * 1000.0  # (N, H)
    hit = np.abs(z) > limit
    per_chunk = hit.any(axis=(-2, -1))

    return {
        "limit_sigma": float(limit),
        "n_chunks": int(z.shape[0]),
        "max_abs_z": float(np.abs(z).max()),
        "fraction_components_clipped": float(hit.mean()),
        "fraction_chunks_clipped": float(per_chunk.mean()),
        "n_chunks_clipped": int(per_chunk.sum()),
        "cost_mm": {
            "mean_over_all": float(cost_mm.mean()),
            "max": float(cost_mm.max()),
            "mean_over_clipped_chunks": (
                float(cost_mm[per_chunk].mean()) if per_chunk.any() else 0.0
            ),
        },
    }
