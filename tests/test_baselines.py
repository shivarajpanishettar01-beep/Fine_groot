"""Baselines and the evaluation wiring. Pure logic, runs anywhere.

The evaluation tests use a stub dataset rather than the real reader, so they
exercise `run_evaluation` -- the function that guarantees baselines and model
see identical samples -- without needing parquet on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import baselines as B
from sonata_groot import evaluate as E
from sonata_groot import metrics as M
from sonata_groot.dataset import DatasetConfig, EvalSample

from conftest import synthetic_trajectory


HORIZON = 8


def make_sample(poses: np.ndarray, t: int, *, horizon: int = HORIZON,
                n_history: int = 4, phase: str = "sweeping") -> EvalSample:
    lo = max(0, t - n_history)
    hist = poses[lo : t + 1]
    n_padded = (n_history + 1) - hist.shape[0]
    if n_padded > 0:
        hist = np.concatenate([np.repeat(hist[:1], n_padded, axis=0), hist], axis=0)
    return EvalSample(
        episode_index=0,
        t=t,
        target=A.to_relative_chunk(poses, t, horizon),
        reference_pose=poses[t],
        history_poses=hist,
        force_magnitude=7.0,
        speed_mm_s=4.0,
        phase=phase,
        split="test",
        sub_task="ulnar artery - forearm - transverse - upwards",
        _n_padded=n_padded,
    )


# --------------------------------------------------------------------------
# Individual baselines
# --------------------------------------------------------------------------


def test_zero_delta_is_no_motion(rng):
    poses = synthetic_trajectory(rng, 60)
    out = B.ZeroDelta(HORIZON)(make_sample(poses, 20))
    assert out.shape == (HORIZON, 9)
    np.testing.assert_array_equal(out[:, 0:3], 0.0)
    # rot6d identity, not zeros: zeros do not decode to a rotation.
    mats = A.rot6d_to_matrix(out[:, 3:9])
    np.testing.assert_allclose(mats, np.broadcast_to(np.eye(3), mats.shape), atol=1e-12)


def test_zero_delta_rotation_is_identity_not_zeros(rng):
    """There is no Euler option any more, and "no motion" is not a zero vector:
    six zeros do not decode to a rotation."""
    poses = synthetic_trajectory(rng, 60)
    out = B.ZeroDelta(HORIZON)(make_sample(poses, 20))
    assert out.shape == (HORIZON, A.RELATIVE_DIM)
    np.testing.assert_allclose(
        out[:, 3:9], np.broadcast_to(A.ROT6D_IDENTITY, (HORIZON, 6)), atol=0
    )


def test_copy_last_is_exact_on_constant_velocity():
    """A trajectory that really does move at a constant rate must be predicted
    perfectly. If it is not, the extrapolation has an off-by-one in k."""
    step = np.array([1e-4, -2e-4, 3e-5])
    rot_step = np.array([0.0, 0.0, 2e-3])
    n = 40
    poses = np.zeros((n, 6))
    poses[:, 0:3] = np.arange(n)[:, None] * step
    poses[:, 3:6] = np.arange(n)[:, None] * rot_step

    sample = make_sample(poses, 20)
    pred = B.CopyLast(HORIZON)(sample)
    np.testing.assert_allclose(pred, sample.target, atol=1e-9)


def test_constant_velocity_is_exact_on_constant_velocity():
    step = np.array([5e-5, 0.0, -1e-4])
    n = 40
    poses = np.zeros((n, 6))
    poses[:, 0:3] = np.arange(n)[:, None] * step
    sample = make_sample(poses, 20)
    pred = B.ConstantVelocity(HORIZON, window=4)(sample)
    np.testing.assert_allclose(pred, sample.target, atol=1e-9)


def test_copy_last_translation_grows_linearly(rng):
    poses = synthetic_trajectory(rng, 60)
    sample = make_sample(poses, 30)
    pred = B.CopyLast(HORIZON)(sample)
    d = poses[30, 0:3] - poses[29, 0:3]
    for k in range(HORIZON):
        np.testing.assert_allclose(pred[k, 0:3], (k + 1) * d, atol=1e-15)


def test_history_baselines_degrade_to_zero_at_t0(rng):
    """With no real history there is no velocity to extrapolate. Inventing one
    would let the baselines look better than they are on the first frames."""
    poses = synthetic_trajectory(rng, 60)
    sample = make_sample(poses, 0)
    assert sample.n_real_history == 0
    for predictor in (B.CopyLast(HORIZON), B.ConstantVelocity(HORIZON)):
        pred = predictor(sample)
        np.testing.assert_allclose(pred[:, 0:3], 0.0, atol=0)
        mats = A.rot6d_to_matrix(pred[:, 3:9])
        np.testing.assert_allclose(
            mats, np.broadcast_to(np.eye(3), mats.shape), atol=1e-12
        )


def test_history_baselines_use_only_available_history(rng):
    """At t=2 with a window of 4 only two real transitions exist."""
    poses = synthetic_trajectory(rng, 60)
    sample = make_sample(poses, 2, n_history=4)
    assert sample.n_real_history == 2
    pred = B.ConstantVelocity(HORIZON, window=4)(sample)
    expected_step = (poses[2, 0:3] - poses[0, 0:3]) / 2.0
    np.testing.assert_allclose(pred[0, 0:3], expected_step, atol=1e-15)


def test_copy_last_handles_wraparound_history():
    """Pose history straddling +/-pi must not produce a ~360 degree per-step
    rotation carried forward through the whole chunk."""
    poses = np.zeros((24, 6))
    poses[:, 5] = A.wrap_to_pi(np.pi - 0.005 + np.arange(24) * 0.002)
    assert np.abs(np.diff(poses[:, 5])).max() > 6.0, "test setup: no wrap present"
    sample = make_sample(poses, 5)
    pred = B.CopyLast(HORIZON)(sample)
    angles = M.rotation_error_deg(pred, B.ZeroDelta(HORIZON)(sample))
    assert angles.max() < 5.0, angles


def test_oracle_is_exactly_zero_error(rng):
    poses = synthetic_trajectory(rng, 60)
    sample = make_sample(poses, 25)
    pred = B.OracleChunk(HORIZON)(sample)
    assert M.translation_error_mm(pred, sample.target).max() == 0.0
    assert M.rotation_error_deg(pred, sample.target).max() < 1e-9


def test_build_baselines_names_are_unique():
    preds = B.build_baselines(HORIZON)
    names = [p.name for p in preds]
    assert names == ["zero_delta", "copy_last", "constant_velocity", "oracle"]
    assert all(p(make_sample(np.zeros((30, 6)), 5)).shape[1] == 9 for p in preds)
    assert B.PRIVILEGED_BASELINES == {"copy_last", "constant_velocity"}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def test_translation_error_is_millimetres():
    true = np.zeros((4, 9))
    true[:, 3:9] = [1, 0, 0, 0, 1, 0]
    pred = true.copy()
    pred[:, 0] = 0.001                       # 1 mm along x
    np.testing.assert_allclose(M.translation_error_mm(pred, true), 1.0, atol=1e-12)


def test_rotation_error_is_degrees_and_wrap_free():
    """Two rotations 0.002 rad apart, straddling the +/-pi seam in Euler."""
    true_euler = np.array([[0.0, 0.0, np.pi - 0.001]])
    pred_euler = np.array([[0.0, 0.0, -np.pi + 0.001]])
    true = np.concatenate([np.zeros((1, 3)), A.euler_to_rot6d(true_euler)], axis=1)
    pred = np.concatenate([np.zeros((1, 3)), A.euler_to_rot6d(pred_euler)], axis=1)
    deg = M.rotation_error_deg(pred, true)
    np.testing.assert_allclose(deg, np.degrees(0.002), atol=1e-6)


def test_zero_delta_scores_at_chance_on_sign(rng):
    """The point of the sign column: a predictor of no motion cannot be right
    about direction, however good its MSE looks."""
    poses = synthetic_trajectory(rng, 200)
    acc = M.ChunkMetrics(HORIZON)
    zero = B.ZeroDelta(HORIZON)
    for t in range(4, 150, 3):
        s = make_sample(poses, t)
        acc.update(zero(s), s.target)
    assert acc.overall.summary()["sign_agreement"] == 0.0


def test_sign_agreement_deadband_scores_fewer_steps():
    true = np.zeros((4, 9))
    true[:, 3:9] = [1, 0, 0, 0, 1, 0]
    true[:, 0] = [0.00001, 0.0005, 0.001, 0.002]   # 0.01, 0.5, 1, 2 mm
    pred = true.copy()
    wide = M.sign_agreement(pred, true, deadband_mm=0.1)
    assert wide["x"] == (3, 3)
    narrow = M.sign_agreement(pred, true, deadband_mm=1.5)
    assert narrow["x"] == (1, 1)


def test_endpoint_drift_is_the_last_step():
    true = np.zeros((5, 9))
    true[:, 3:9] = [1, 0, 0, 0, 1, 0]
    pred = true.copy()
    pred[-1, 0] = 0.003
    assert M.endpoint_drift_mm(pred, true) == pytest.approx(3.0)


def test_metrics_reject_shape_mismatch():
    acc = M.ChunkMetrics(HORIZON)
    good = np.zeros((HORIZON, 9))
    good[:, 3:9] = [1, 0, 0, 0, 1, 0]
    with pytest.raises(AssertionError):
        acc.update(good[:-1], good)


def test_classify_phases_labels():
    force = np.array([0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0])
    speed = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 0.1, 0.1, 9.0])
    phases = M.classify_phases(force, speed, fps=4.0, onset_seconds=0.5)
    assert list(phases[:2]) == ["approach", "approach"]
    assert list(phases[2:4]) == ["contact_onset", "contact_onset"]
    assert phases[4] == "sweeping"
    assert phases[5] == "holding"
    assert phases[7] == "approach"


def test_to_eef_frame_is_a_rotation(rng):
    poses = synthetic_trajectory(rng, 40)
    chunk = A.to_relative_chunk(poses, 10, HORIZON)
    local = M.to_eef_frame(chunk, poses[10])
    assert local.shape == chunk.shape
    np.testing.assert_allclose(
        np.linalg.norm(local[:, 0:3], axis=1),
        np.linalg.norm(chunk[:, 0:3], axis=1),
        atol=1e-15,
    )


# --------------------------------------------------------------------------
# Evaluation wiring
# --------------------------------------------------------------------------


@dataclass
class StubDataset:
    """Minimum surface `run_evaluation` touches: cfg + iter_samples."""

    poses: np.ndarray
    cfg: DatasetConfig

    def iter_samples(self, split=None, episode_indices=None, stride=None,
                     max_episodes=None) -> Iterator[EvalSample]:
        stride = stride or 1
        n = self.poses.shape[0] - 1
        for t in A.valid_chunk_starts(n, self.cfg.horizon)[::stride]:
            yield make_sample(self.poses, int(t), horizon=self.cfg.horizon)

    def held_out_instruction_episodes(self):
        return np.array([], dtype=int)


def _stub(rng, horizon: int = HORIZON) -> StubDataset:
    cfg = DatasetConfig(horizon=horizon, eval_stride=1)  # noqa: E501
    return StubDataset(synthetic_trajectory(rng, 150), cfg)


def test_run_evaluation_scores_every_predictor(rng):
    ds = _stub(rng)
    res = E.run_evaluation(ds, B.build_baselines(HORIZON), split="test")
    assert set(res.accumulators) == {
        "zero_delta", "copy_last", "constant_velocity", "oracle"
    }
    assert res.n_samples > 50
    for acc in res.accumulators.values():
        assert acc.overall.n == res.n_samples
    # Every predictor saw exactly the same samples.
    assert res.accumulators["oracle"].overall.summary()["trans_mae_mm"] == 0.0


def test_run_evaluation_marks_privileged_baselines(rng):
    res = E.run_evaluation(_stub(rng), B.build_baselines(HORIZON), split="test")
    assert res.privileged == {"copy_last", "constant_velocity"}
    assert "copy_last *" in res.table()
    assert "proprioceptive pose history" in res.report()


def test_run_evaluation_rejects_wrong_shaped_predictions(rng):
    bad = B.make_callable(lambda s: np.zeros((HORIZON + 1, 9)), "bad")
    with pytest.raises(AssertionError, match="returned"):
        E.run_evaluation(_stub(rng), [bad], split="test")


def test_run_evaluation_rejects_non_finite_predictions(rng):
    nan = B.make_callable(lambda s: np.full((HORIZON, 9), np.nan), "nan")
    with pytest.raises(AssertionError, match="non-finite"):
        E.run_evaluation(_stub(rng), [nan], split="test")


def test_run_evaluation_rejects_duplicate_names(rng):
    preds = [B.ZeroDelta(HORIZON), B.ZeroDelta(HORIZON)]
    with pytest.raises(AssertionError, match="duplicate"):
        E.run_evaluation(_stub(rng), preds, split="test")


def test_result_serialises_and_reloads(rng, tmp_path):
    import json

    res = E.run_evaluation(_stub(rng), B.build_baselines(HORIZON), split="test")
    path = res.save(tmp_path / "results.json")
    loaded = json.loads(path.read_text())
    assert loaded["horizon"] == HORIZON
    assert set(loaded["methods"]) == set(res.accumulators)
    assert len(loaded["methods"]["zero_delta"]["per_step"]["step"]) == HORIZON


def test_compare_is_relative_to_reference(rng):
    res = {"test": E.run_evaluation(_stub(rng), B.build_baselines(HORIZON), split="test")}
    text = E.compare(res, reference="copy_last")
    assert "copy_last" in text
    # The reference row divides by itself.
    line = [ln for ln in text.splitlines() if ln.startswith("copy_last")][0]
    assert "1.000" in line



def test_state_unit_factor_is_identity_for_same_dataset_and_1000_for_rig_to_hkbu():
    """The third unit bug: 1/model_scale multiplied HKBU state by 1000 on HKBU."""
    from sonata_groot.evaluate import state_unit_factor

    assert state_unit_factor(0.001, 0.001) == 1.0     # HKBU head on HKBU data
    assert state_unit_factor(1.0, 1.0) == 1.0         # TUM/rig head on its own data
    assert state_unit_factor(1.0, 0.001) == 1000.0    # rig metres -> HKBU-mm head
    assert abs(state_unit_factor(0.001, 1.0) - 0.001) < 1e-12   # HKBU mm -> metric head
