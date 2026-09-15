"""The guarded prediction path: the envelope between the policy and the arm.

These use a stub policy rather than a checkpoint, so they run on CPU with no
GPU, no weights and no dataset. What they pin down is the wiring: reference
frame, units, contact gating, and that a halt commands nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot.policy import GrootHPolicy, Observation
from sonata_groot.safety import EnvelopeLimits

REF = np.array([-0.53, -0.05, 0.46, 0.0, 0.0, 0.0, 1.0])   # xyz + quat, metres


class _Stub(GrootHPolicy):
    """A GrootHPolicy whose predict() returns a fixed absolute chunk."""

    def __init__(self, rel_mm):
        self._rel = np.asarray(rel_mm, dtype=np.float64)

    def predict(self, obs, **kw):                      # noqa: D102
        out = np.zeros((len(self._rel), 6))
        out[:, 0:3] = REF[None, :3] + self._rel / 1000.0
        return out


def _obs(force=None):
    st = {"eef_pose": REF}
    if force is not None:
        st["force_torque"] = np.array([0.0, 0.0, force, 0.0, 0.0, 0.0])
    return Observation(images={"ultrasound": np.zeros((4, 4, 3), np.uint8)},
                       state=st, instruction="scan")


def _ramp(peak, n=16):
    a = np.zeros((n, 3)); a[:, 2] = np.linspace(peak / n, peak, n); return a


def test_a_blowup_is_bounded_before_it_reaches_the_arm():
    poses, res = _Stub(_ramp(28.16)).predict_guarded(_obs(force=3.2))
    assert res.clamped and not res.halted
    z_mm = (poses[:, 2] - REF[2]) * 1000
    assert abs(z_mm).max() <= 2.0 + 1e-6


def test_ordinary_motion_passes_through_unchanged():
    rel = _ramp(0.8)
    poses, res = _Stub(rel).predict_guarded(_obs(force=3.5))
    assert not res.clamped
    np.testing.assert_allclose((poses[:, 0:3] - REF[None, :3]) * 1000, rel, atol=1e-9)


def test_reference_frame_is_the_current_pose_not_the_origin():
    # The policy predicts displacement; the command is displacement + where the
    # probe actually is. Getting this wrong sends the arm to absolute zero.
    poses, _ = _Stub(_ramp(0.5)).predict_guarded(_obs(force=3.0))
    assert np.allclose(poses[0, 0:2], REF[0:2], atol=1e-6)
    assert poses[:, 2].min() > 0.4, "commanded pose must stay near the rig workspace"


def test_a_halt_commands_the_current_pose_not_a_clamp():
    poses, res = _Stub(_ramp(28.0)).predict_guarded(_obs(force=12.0))
    assert res.halted
    np.testing.assert_allclose(poses[:, 0:3], np.tile(REF[:3], (16, 1)), atol=1e-12)


def test_missing_force_assumes_contact_the_conservative_branch():
    # A vision-only checkpoint need not declare force as a state key. The guard
    # must still engage rather than silently releasing the z cap.
    poses, res = _Stub(_ramp(28.0)).predict_guarded(_obs(force=None))
    assert res.clamped
    assert abs((poses[:, 2] - REF[2]) * 1000).max() <= 2.0 + 1e-6


def test_explicit_retract_releases_the_cap():
    poses, res = _Stub(_ramp(40.0)).predict_guarded(_obs(force=4.0),
                                                    allow_retract=True)
    assert not res.clamped
    assert abs((poses[:, 2] - REF[2]) * 1000).max() == pytest.approx(40.0)


def test_missing_eef_pose_is_a_loud_failure():
    o = Observation(images={"ultrasound": np.zeros((4, 4, 3), np.uint8)},
                    state={}, instruction="scan")
    with pytest.raises(AssertionError, match="eef_pose"):
        _Stub(_ramp(1.0)).predict_guarded(o)


def test_custom_limits_are_honoured():
    tight = EnvelopeLimits(z_chunk_mm=0.5, z_step_mm=0.1)
    poses, res = _Stub(_ramp(5.0)).predict_guarded(_obs(force=3.0), limits=tight)
    assert abs((poses[:, 2] - REF[2]) * 1000).max() <= 0.5 + 1e-6
