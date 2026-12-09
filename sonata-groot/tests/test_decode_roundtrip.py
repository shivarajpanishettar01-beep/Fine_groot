"""Does ground truth survive the decode path, and what does the clip cost?

Two tiers, tested separately because they fail for different reasons.

Tier 1 (`repo_roundtrip`) is pure numpy and runs everywhere. Tier 2 needs
GR00T-H importable but no GPU, no checkpoint weights and no dataset -- the
state/action processor is numpy with a statistics dict, so a synthetic
statistics block exercises the real `apply_action` / `unapply_action` pair.

The load-bearing tests are the ones that fail loudly rather than quietly:
`test_roundtrip_refuses_non_relative_processor` (a processor with
`use_relative_action=False` skips the conversion in BOTH directions, so the
round trip is a no-op that always passes and the check silently measures
nothing) and `test_clip_is_unconditional` (the `clip_outliers` flag does not
gate the [-5, 5] truncation, so believing it does would misattribute a
target-side floor to the model).
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import decode_roundtrip as RT


HORIZON = 8
TAG = "tum_sonata_franka"
KEY = "eef_pose"


def _trajectory(n_steps: int, *, seed: int = 0, scale: float = 3.5e-4) -> np.ndarray:
    """Absolute poses for a smooth sweep with a slow tilt."""
    rng = np.random.default_rng(seed)
    poses = np.empty((n_steps, A.POSE_DIM))
    poses[:, 0:3] = rng.normal(0.0, scale, size=(n_steps, 3)).cumsum(axis=0)
    tilt = rng.normal(0.0, np.radians(0.05), size=(n_steps, 3)).cumsum(axis=0)
    poses[:, 3:6] = A.matrix_to_euler(A.euler_to_matrix(tilt))
    return poses


def _chunk(seed: int = 0, **kw) -> tuple[np.ndarray, np.ndarray]:
    poses = _trajectory(HORIZON + 1, seed=seed, **kw)
    return A.to_relative_chunk(poses, 0, HORIZON), poses[0]


# --------------------------------------------------------------------------
# Tier 1 -- this repo's own conversions
# --------------------------------------------------------------------------


def test_repo_roundtrip_is_lossless():
    target, reference = _chunk()
    back = RT.repo_roundtrip(target, reference)
    errs = RT.roundtrip_errors(back, target)
    assert errs["trans_mm"].max() <= RT.REPO_TOLERANCE_MM
    assert errs["rot_deg"].max() <= RT.REPO_TOLERANCE_DEG


def test_repo_roundtrip_survives_a_large_rotation():
    """The decode returns EULER and re-encodes it. A chunk passing near
    gimbal lock crosses a parameterisation the ground truth never touches, so
    it is the case most likely to lose precision -- pitch at 89.9 degrees."""
    poses = np.zeros((HORIZON + 1, A.POSE_DIM))
    poses[:, 4] = np.radians(89.9)
    poses[:, 3] = np.linspace(0.0, np.radians(5.0), HORIZON + 1)
    target = A.to_relative_chunk(poses, 0, HORIZON)
    back = RT.repo_roundtrip(target, poses[0])
    assert RT.roundtrip_errors(back, target)["rot_deg"].max() <= RT.REPO_TOLERANCE_DEG


def test_repo_roundtrip_detects_a_wrong_reference():
    """A frame mismatch must show up as error, or the check cannot fail."""
    target, reference = _chunk()
    moved = reference.copy()
    moved[0] += 0.01
    back = A.relative_to(reference, A.from_relative_chunk(target, moved))
    assert RT.roundtrip_errors(back, target)["trans_mm"].max() > 1.0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def test_verdict_judges_on_max_not_mean():
    """One lossy chunk in a thousand still means the decode is lossy."""
    trans = np.zeros((1000, HORIZON))
    trans[7, 3] = 5.0
    summary = RT.summarise(trans, np.zeros((1000, HORIZON)))
    assert summary["trans_mm"]["mean"] < 1e-2
    verdict = RT.verdict(summary, tolerance_mm=1e-3, tolerance_deg=1e-3)
    assert not verdict["pass"]
    assert verdict["worst_trans_mm"] == 5.0


def test_summarise_rejects_mismatched_shapes():
    with pytest.raises(AssertionError):
        RT.summarise(np.zeros((4, HORIZON)), np.zeros((5, HORIZON)))


# --------------------------------------------------------------------------
# The clip, which is on the TARGETS
# --------------------------------------------------------------------------


def _statistics(horizon: int = HORIZON) -> dict:
    """Per-timestep translation statistics, the shape the checkpoints ship.

    (H, 3), not (H, 9): rotation has no statistics because `unapply_action`
    passes the rot6d block through unnormalised.
    """
    step = np.arange(1, horizon + 1)[:, None].astype(np.float64)
    return {
        "action": {
            KEY: {
                "mean": (step * np.array([[1e-5, 2e-5, 3e-5]])).tolist(),
                "std": (step * np.array([[1e-3, 1.4e-3, 1.6e-3]])).tolist(),
            }
        },
        "state": {KEY: {"mean": [0.0] * 6, "std": [1.0] * 6}},
    }


def test_normalised_targets_are_not_clipped():
    """The library's normaliser clips unconditionally, so asking IT how far
    past the limit the data reaches always answers 5.0. This must not."""
    stats = _statistics()
    target, _ = _chunk(scale=2e-2)  # deliberately far outside the std above
    z = RT.normalised_targets(target[None, ...], stats)
    assert np.abs(z).max() > RT.CLIP_LIMIT


def test_clipping_report_costs_millimetres():
    stats = _statistics()
    target, _ = _chunk(scale=2e-2)
    report = RT.clipping_report(target[None, ...], stats)
    assert report["n_chunks_clipped"] == 1
    assert report["fraction_chunks_clipped"] == 1.0
    assert report["cost_mm"]["max"] > 0.0


def test_clipping_report_is_silent_on_ordinary_motion():
    stats = _statistics()
    target, _ = _chunk(scale=1e-4)
    report = RT.clipping_report(target[None, ...], stats)
    assert report["n_chunks_clipped"] == 0
    assert report["cost_mm"]["max"] == 0.0


def test_normalised_targets_rejects_a_horizon_mismatch():
    """A checkpoint and a dataset that disagree about the horizon must stop,
    not broadcast into a silently wrong z-score."""
    stats = _statistics(horizon=HORIZON + 1)
    target, _ = _chunk()
    with pytest.raises(AssertionError):
        RT.normalised_targets(target[None, ...], stats)


# --------------------------------------------------------------------------
# Tier 2 -- GR00T-H's real processor. No GPU, no weights, no dataset.
# --------------------------------------------------------------------------

gr00t = pytest.importorskip("gr00t")


def _modality_config(horizon: int = HORIZON) -> dict:
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    return {
        "state": ModalityConfig(
            delta_indices=[0], modality_keys=[KEY], pass_through_keys=[KEY]
        ),
        "action": ModalityConfig(
            delta_indices=list(range(1, horizon + 1)),
            modality_keys=[KEY],
            action_configs=[
                ActionConfig(
                    rep=ActionRepresentation.REL_XYZ_ROT6D,
                    type=ActionType.EEF,
                    format=ActionFormat.XYZ_ROT6D,
                    state_key=KEY,
                    normalization_type="temporal_meanstd",
                    input_rotation_format="euler",
                    reference_rotation_format="euler",
                )
            ],
        ),
    }


def _processor(clip_outliers: bool = True):
    return RT.build_state_action_processor(
        _statistics(), _modality_config(), TAG, clip_outliers=clip_outliers
    )


def test_processor_roundtrip_is_lossless_on_ordinary_motion():
    """The question `OracleChunk` cannot answer. If this fails, the floor is
    in the decode and no training run removes it."""
    target, reference = _chunk(scale=1e-4)
    back = RT.processor_roundtrip(target, reference, _processor(), TAG)
    errs = RT.roundtrip_errors(back, target)
    assert errs["trans_mm"].max() <= RT.PROCESSOR_TOLERANCE_MM
    assert errs["rot_deg"].max() <= RT.PROCESSOR_TOLERANCE_DEG


def test_processor_roundtrip_is_lossy_exactly_where_the_clip_bites():
    """Beyond 5 sigma the truncation is not recoverable, and the round trip
    must SAY so rather than absorbing it."""
    target, reference = _chunk(scale=2e-2)
    back = RT.processor_roundtrip(target, reference, _processor(), TAG)
    assert RT.roundtrip_errors(back, target)["trans_mm"].max() > 1.0


def test_clip_is_unconditional():
    """`clip_outliers=False` does not disable it -- the [-5, 5] clip is
    hardcoded in `normalize_values_meanstd`. Believing the flag works would
    misattribute a target-side floor to the model."""
    target, reference = _chunk(scale=2e-2)
    on = RT.processor_roundtrip(target, reference, _processor(True), TAG)
    off = RT.processor_roundtrip(target, reference, _processor(False), TAG)
    np.testing.assert_allclose(on, off, atol=0.0, rtol=0.0)


def test_roundtrip_refuses_non_relative_processor():
    """With use_relative_action=False both directions skip the conversion, so
    the round trip trivially passes and measures nothing. Refuse it."""
    processor = RT.build_state_action_processor(
        _statistics(), _modality_config(), TAG, use_relative_action=False
    )
    target, reference = _chunk()
    with pytest.raises(AssertionError, match="use_relative_action"):
        RT.processor_roundtrip(target, reference, processor, TAG)


def test_rotation_sensitivity_is_flat_and_translation_is_not():
    """The mechanism behind a flat near-field rotation error: translation is
    denormalised by a per-timestep std and rotation is not denormalised at
    all, so the same model output error costs the same angle at every step."""
    target, reference = _chunk(scale=1e-4)
    sens = RT.normalised_sensitivity(target, reference, _processor(), TAG, sigma=0.01)
    mm = np.asarray(sens["translation_block"]["trans_mm_per_step"])
    deg = np.asarray(sens["rotation_block"]["rot_deg_per_step"])
    assert mm[-1] / mm[0] > 5.0, "translation should scale with the horizon"
    assert 0.98 < deg[-1] / deg[0] < 1.02, "rotation should be flat"


# --------------------------------------------------------------------------
# Predictor form
# --------------------------------------------------------------------------


class _Sample:
    """The two fields RoundTripOracle reads off an EvalSample."""

    def __init__(self, target, reference_pose):
        self.target = target
        self.reference_pose = reference_pose


def test_predictor_without_processor_runs_the_repo_tier():
    target, reference = _chunk()
    predictor = RT.RoundTripOracle()
    assert predictor.name == "roundtrip_oracle"
    out = predictor(_Sample(target, reference))
    np.testing.assert_allclose(out, target, atol=1e-9)


def test_predictor_with_processor_runs_the_real_decode():
    target, reference = _chunk(scale=1e-4)
    predictor = RT.RoundTripOracle(_processor(), TAG)
    out = predictor(_Sample(target, reference))
    assert RT.roundtrip_errors(out, target)["trans_mm"].max() <= RT.PROCESSOR_TOLERANCE_MM


def test_predictor_refuses_a_processor_without_a_tag():
    with pytest.raises(ValueError, match="embodiment_tag"):
        RT.RoundTripOracle(_processor(), None)
