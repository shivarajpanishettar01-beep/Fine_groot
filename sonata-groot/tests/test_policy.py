"""Standalone policy: observation validation, dict assembly, action decoding.

The model call needs a GPU; everything around it does not, and everything around
it is where a deployment bug would actually live -- a missing stream, a float
image, a silently empty instruction, a chunk that came back in the wrong space.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot.policy import (
    Observation,
    build_observation_dict,
    extract_action_chunk,
)


def _obs(**over):
    base = dict(
        images={"ultrasound": np.zeros((480, 640, 3), np.uint8)},
        state={"eef_pose": np.zeros(7), "force_torque": np.zeros(6)},
        instruction="Scan the vascular phantom with the ultrasound probe.",
    )
    base.update(over)
    return Observation(**base)


# --------------------------------------------------------------------------
# Validation -- the contract boundary
# --------------------------------------------------------------------------


def test_valid_observation_passes():
    _obs().validate(video_keys=["ultrasound"], state_keys=["eef_pose", "force_torque"])


def test_missing_stream_is_named():
    obs = _obs(images={"wrist_camera": np.zeros((10, 10, 3), np.uint8)})
    with pytest.raises(AssertionError, match="ultrasound"):
        obs.validate(video_keys=["ultrasound"], state_keys=[])


def test_missing_state_key_is_named():
    obs = _obs(state={"eef_pose": np.zeros(7)})
    with pytest.raises(AssertionError, match="force_torque"):
        obs.validate(video_keys=["ultrasound"], state_keys=["eef_pose", "force_torque"])


def test_float_image_is_rejected():
    """A float image is silently rescaled by the processor -- catch it here."""
    obs = _obs(images={"ultrasound": np.zeros((480, 640, 3), np.float32)})
    with pytest.raises(AssertionError, match="uint8"):
        obs.validate(video_keys=["ultrasound"], state_keys=[])


def test_wrong_image_rank_is_rejected():
    obs = _obs(images={"ultrasound": np.zeros((480, 640), np.uint8)})
    with pytest.raises(AssertionError, match=r"\(H, W, 3\)"):
        obs.validate(video_keys=["ultrasound"], state_keys=[])


def test_empty_instruction_is_rejected():
    with pytest.raises(AssertionError, match="instruction is empty"):
        _obs(instruction="   ").validate(video_keys=["ultrasound"], state_keys=[])


def test_non_finite_state_is_rejected():
    obs = _obs(state={"eef_pose": np.array([0, 0, 0, 0, 0, 0, np.nan])})
    with pytest.raises(AssertionError, match="non-finite"):
        obs.validate(video_keys=["ultrasound"], state_keys=["eef_pose"])


def test_unexpected_image_size_warns_but_passes(caplog):
    """A different resolution is a domain shift, not a crash -- warn and continue."""
    import logging

    obs = _obs(images={"ultrasound": np.zeros((512, 512, 3), np.uint8)})
    with caplog.at_level(logging.WARNING, logger="sonata_groot.policy"):
        obs.validate(video_keys=["ultrasound"], state_keys=[], image_hw=(480, 640))
    assert any("domain shift" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------
# Dict assembly -- must match what the dataset path produces
# --------------------------------------------------------------------------


def test_observation_dict_adds_batch_dim_and_nests_language():
    """Video (B, T, H, W, C) and state (B, T, D), float32 -- what get_action asserts.

    This previously pinned (1, H, W, C) and (1, D): one leading axis, no time
    axis. Those are the shapes `extract_step_data` output needs (it already
    carries T), not the shapes a live single-frame Observation needs, so
    `predict()` -- the robot-facing call -- raised inside
    Gr00tPolicy.check_observation on every live observation while offline
    evaluation was unaffected. Pin the live contract, not the offline one.
    """
    d = build_observation_dict(_obs(), video_keys=["ultrasound"],
                               state_keys=["eef_pose"], language_keys=["task"])
    assert d["video"]["ultrasound"].shape == (1, 1, 480, 640, 3)
    assert d["state"]["eef_pose"].shape == (1, 1, 7)
    assert d["state"]["eef_pose"].dtype == np.float32
    assert d["language"]["task"] == [["Scan the vascular phantom with the ultrasound probe."]]


def test_observation_dict_accepts_a_frame_that_already_has_a_time_axis():
    """(T, H, W, C) in must not gain a second time axis."""
    obs = _obs()
    obs.images["ultrasound"] = obs.images["ultrasound"][None, ...]   # (1, H, W, C)
    d = build_observation_dict(obs, video_keys=["ultrasound"],
                               state_keys=[], language_keys=["task"])
    assert d["video"]["ultrasound"].shape == (1, 1, 480, 640, 3)


def test_observation_dict_omits_state_when_no_state_keys():
    d = build_observation_dict(_obs(), video_keys=["ultrasound"],
                               state_keys=[], language_keys=["task"])
    assert "state" not in d


# --------------------------------------------------------------------------
# Action decoding
# --------------------------------------------------------------------------


def test_decode_euler_chunk():
    chunk = np.arange(16 * 6, dtype=float).reshape(16, 6)
    out = extract_action_chunk({"eef_pose": chunk}, "eef_pose", 16)
    np.testing.assert_allclose(out, chunk)


def test_decode_strips_leading_batch_dim():
    chunk = np.zeros((1, 16, 6))
    assert extract_action_chunk({"eef_pose": chunk}, "eef_pose", 16).shape == (16, 6)


def test_decode_converts_quaternion_to_euler():
    euler = np.zeros((16, 6))
    euler[:, 5] = np.linspace(0, 1.0, 16)
    quat = A.euler_pose_to_quat_pose(euler)
    out = extract_action_chunk({"eef_pose": quat}, "eef_pose", 16)
    assert out.shape == (16, 6)
    np.testing.assert_allclose(out, euler, atol=1e-9)


def test_decode_rejects_relative_width_9():
    """Width 9 means REL_XYZ_ROT6D was never converted back -- must not reshape."""
    with pytest.raises(AssertionError, match="not converted back to absolute"):
        extract_action_chunk({"eef_pose": np.zeros((16, 9))}, "eef_pose", 16)


def test_decode_rejects_wrong_horizon():
    with pytest.raises(AssertionError, match=r"expected \(16, 6\)"):
        extract_action_chunk({"eef_pose": np.zeros((8, 6))}, "eef_pose", 16)


def test_decode_reports_missing_key():
    with pytest.raises(AssertionError, match="expected 'eef_pose'"):
        extract_action_chunk({"something_else": np.zeros((16, 6))}, "eef_pose", 16)


def test_relative_conversion_round_trips():
    """predict_relative's conversion must invert against the same reference."""
    ref = np.array([0.5, 0.1, 0.4, 0.0, 0.0, 0.3])
    absolute = np.tile(ref, (16, 1))
    absolute[:, 0] += np.linspace(0, 0.01, 16)
    rel = A.relative_to(ref, absolute)
    assert rel.shape == (16, A.RELATIVE_DIM)
    back = A.from_relative_chunk(rel, ref)
    np.testing.assert_allclose(back, absolute, atol=1e-9)
