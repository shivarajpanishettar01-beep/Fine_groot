"""Perturbation-recovery metric.

Pure numpy. The two cases that define the scale are constructed exactly:
a policy that ignores the pose must score 0, and one that cancels the offset
must score 1. Everything else is interpolation between those, so if those two
are right the metric is right.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import perturbation as P


H = 8


def _chunk(start=(0.1, 0.2, 0.3), step=(0.001, 0.0, 0.0)):
    """(H, 6) absolute poses walking in a straight line."""
    xyz = np.array(start) + np.arange(H)[:, None] * np.array(step)
    return np.concatenate([xyz, np.zeros((H, 3))], axis=1)


def test_state_blind_policy_scores_zero():
    # The policy ignores the pose: its commanded path shifts bodily with the
    # offset. This is the open-loop failure the metric exists to name.
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    shifted = base.copy()
    shifted[:, 0:3] += delta
    rec, res = P.recovery_curve(base, shifted, delta)
    assert np.allclose(rec, 0.0)
    assert np.allclose(res, 5.0)          # 5 mm residual at every step
    assert P.correction_cosine(base, shifted, delta) == 0.0


def test_perfect_correction_scores_one():
    # The policy notices the offset and commands the same absolute path.
    delta = np.array([0.0, 0.005, 0.0])
    base = _chunk()
    rec, res = P.recovery_curve(base, base.copy(), delta)
    assert np.allclose(rec, 1.0)
    assert np.allclose(res, 0.0)


def test_half_correction_scores_one_half():
    delta = np.array([0.0, 0.0, 0.004])
    base = _chunk()
    half = base.copy()
    half[:, 0:3] += delta / 2
    rec, _ = P.recovery_curve(base, half, delta)
    assert np.allclose(rec, 0.5)


def test_overshoot_scores_negative():
    # Moved further away than the offset: worse than doing nothing.
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    over = base.copy()
    over[:, 0:3] += delta * 3
    rec, _ = P.recovery_curve(base, over, delta)
    assert np.all(rec < 0)


def test_cosine_is_plus_one_for_a_correction_in_the_right_direction():
    # Commanded correction exactly opposite the offset.
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    corrected = base.copy()            # absolute path unchanged => commanded -delta
    assert P.correction_cosine(base, corrected, delta) == pytest.approx(1.0)


def test_cosine_is_minus_one_when_it_corrects_backwards():
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    wrong = base.copy()
    wrong[:, 0:3] += delta * 2          # commanded +delta instead of -delta
    assert P.correction_cosine(base, wrong, delta) == pytest.approx(-1.0)


def test_cosine_separates_weak_but_correct_from_strong_but_useless():
    # The reason cosine is reported alongside recovery.
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    weak = base.copy(); weak[:, 0:3] += delta * 0.9        # 10% corrected, right way
    sideways = base.copy()
    sideways[:, 0:3] += delta + np.array([0.0, 0.02, 0.0])  # big, wrong way
    rec_w, _ = P.recovery_curve(base, weak, delta)
    rec_s, _ = P.recovery_curve(base, sideways, delta)
    assert rec_w[0] == pytest.approx(0.1)
    assert rec_s[0] < 0                                    # looks terrible
    assert P.correction_cosine(base, weak, delta) == pytest.approx(1.0)
    assert P.correction_cosine(base, sideways, delta) == pytest.approx(0.0, abs=1e-9)


def test_rotation_is_ignored():
    # An offset in position has no defined ideal rotational response; using
    # rotation here would invent a target.
    delta = np.array([0.005, 0.0, 0.0])
    base = _chunk()
    rotated = base.copy()
    rotated[:, 3:6] += 0.5
    rec, _ = P.recovery_curve(base, rotated, delta)
    assert np.allclose(rec, 1.0)


def test_zero_offset_is_rejected():
    base = _chunk()
    with pytest.raises(AssertionError, match="zero offset"):
        P.recovery_curve(base, base, np.zeros(3))


def test_mismatched_shapes_are_rejected():
    with pytest.raises(AssertionError, match="shapes disagree"):
        P.recovery_curve(_chunk(), _chunk()[:4], np.array([0.005, 0, 0]))


# --------------------------------------------------------------------------
# The driver, against a fake predictor
# --------------------------------------------------------------------------


class _Sample:
    def __init__(self, ep=1, t=0, phase="sweeping"):
        self.episode_index, self.t, self.phase = ep, t, phase


class _BlindPredictor:
    """Shifts bodily with the offset: uses the pose only as an anchor."""

    def __init__(self):
        self.state_offset_m = None
        self.calls = 0

    def __call__(self, sample):
        self.calls += 1
        out = _chunk()
        if self.state_offset_m is not None:
            out[:, 0:3] += np.asarray(self.state_offset_m)
        return out


class _CorrectingPredictor:
    """Commands the same absolute path whatever it believes its pose is."""

    def __init__(self):
        self.state_offset_m = None

    def __call__(self, sample):
        return _chunk()


def test_driver_scores_a_blind_predictor_at_zero():
    pred = _BlindPredictor()
    res = P.evaluate_samples(pred, [_Sample(), _Sample(t=5)],
                             offsets_mm=[(5, 0, 0), (0, 0, -5)])
    assert len(res) == 4                       # 2 samples x 2 offsets
    assert pred.calls == 6                     # + 1 baseline per sample
    s = P.summarise(res, state_visible=True)
    assert s["recovery_step1"]["median"] == pytest.approx(0.0)
    assert "essentially\nignores" in s["reading"] or "ignores" in s["reading"]


def test_driver_scores_a_correcting_predictor_at_one():
    res = P.evaluate_samples(_CorrectingPredictor(), [_Sample()],
                             offsets_mm=[(5, 0, 0)])
    s = P.summarise(res, state_visible=True)
    assert s["recovery_step1"]["median"] == pytest.approx(1.0)
    assert "substantially" in s["reading"]


def test_driver_restores_the_offset_even_on_failure():
    # A predictor left holding an offset would silently corrupt every later
    # evaluation in the process.
    class _Boom(_BlindPredictor):
        def __call__(self, sample):
            if self.state_offset_m is not None:
                raise RuntimeError("boom")
            return _chunk()

    pred = _Boom()
    pred.state_offset_m = None
    with pytest.raises(RuntimeError):
        P.evaluate_samples(pred, [_Sample()], offsets_mm=[(5, 0, 0)])
    assert pred.state_offset_m is None


def test_masked_state_is_reported_as_the_control_not_a_finding():
    res = P.evaluate_samples(_BlindPredictor(), [_Sample()],
                             offsets_mm=[(5, 0, 0)])
    s = P.summarise(res, state_visible=False)
    assert s["zero_response_is_expected"] is True
    assert "control" in s["reading"]


def test_summary_splits_by_axis_and_phase():
    res = P.evaluate_samples(
        _BlindPredictor(),
        [_Sample(phase="sweeping"), _Sample(t=9, phase="holding")],
        offsets_mm=[(5, 0, 0), (0, 5, 0), (0, 0, 5)],
    )
    s = P.summarise(res, state_visible=True)
    assert set(s["recovery_step1_by_offset_axis"]) == {"x", "y", "z_contact"}
    assert set(s["recovery_step1_by_phase"]) == {"sweeping", "holding"}
    assert s["n_samples"] == 2
    assert s["n_pairs"] == 6


def _fake_results(recovery: float, n: int = 12):
    """Twelve (sample, offset) pairs at a fixed recovery, on all three axes."""
    out = []
    axes = [(5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0),
            (-5.0, 0, 0), (0, -5.0, 0), (0, 0, -5.0)]
    for i in range(n):
        out.append(P.PerturbationResult(
            episode_index=i // 6, t=i * 10, phase="sweeping",
            offset_mm=axes[i % 6],
            recovery=np.full(16, recovery, dtype=np.float64),
            residual_mm=np.full(16, 5.0 * (1.0 - recovery), dtype=np.float64),
            direction_cosine=1.0 if recovery > 0.5 else 0.0,
        ))
    return out


# --- pass-through keys: the guard that was missing until 2026-09-21 ----------
#
# `eval_perturbation.py` asserted only that the key was in `modality_keys`,
# which includes pass-through keys. Perturbing `eef_pose` on E8/V1/V2 therefore
# produced a bit-identical output -- recovery 9.54e-07, float32 epsilon -- and
# `zero_response_is_expected` came back False, so the run read as "the policy
# ignores absolute position". It could not have read any other way: the key is
# never sent to the model. These pin the guard.


class _MC:
    """Minimal stand-in for GR00T-H's ModalityConfig (no gr00t import needed)."""

    def __init__(self, modality_keys, mean_std_embedding_keys=None,
                 pass_through_keys=None):
        self.modality_keys = modality_keys
        self.mean_std_embedding_keys = mean_std_embedding_keys
        self.sin_cos_embedding_keys = None
        self.min_max_embedding_keys = None
        self.pass_through_keys = pass_through_keys


def _e8_like():
    """The state modality config build_modality_config emits for E8/V1/V2."""
    return _MC(modality_keys=["force_torque", "eef_pose"],
               mean_std_embedding_keys=["force_torque"],
               pass_through_keys=["eef_pose"])


def test_pass_through_key_does_not_reach_model():
    reaches, why = P.key_reaches_model(_e8_like(), "eef_pose")
    assert reaches is False
    assert "pass_through" in why


def test_embedded_key_reaches_model():
    reaches, why = P.key_reaches_model(_e8_like(), "force_torque")
    assert reaches is True


def test_absent_key_does_not_reach_model():
    reaches, _ = P.key_reaches_model(_e8_like(), "joint_angles")
    assert reaches is False


def test_pass_through_key_marks_zero_response_expected():
    """The flag must fire for a pass-through key, not only for masked state.

    This is the exact regression: state_dropout_prob is 0.0 on these arms, so
    the old flag said a zero response was NOT expected while it was the only
    possible outcome.
    """
    results = _fake_results(recovery=0.0)
    out = P.summarise(results, state_visible=True, state_key="eef_pose",
                      reaches_model=False)
    assert out["zero_response_is_expected"] is True
    assert out["state_reaches_model"] is False
    assert "VACUOUS" in out["reading"]


def test_embedded_key_with_zero_recovery_is_still_a_finding():
    """The inverse: a real zero on an embedded key must NOT be called vacuous."""
    results = _fake_results(recovery=0.0)
    out = P.summarise(results, state_visible=True, state_key="eef_pose",
                      reaches_model=True)
    assert out["zero_response_is_expected"] is False
    assert "VACUOUS" not in out["reading"]
    assert "ignores the offset" in out["reading"]
