"""Temporal z-score normalisation. Pure logic, runs anywhere.

The property these tests exist to protect is the shape: statistics are
`(horizon, n_dims)`, not `(n_dims,)`. A per-dimension-only fit is not obviously
wrong from the outside -- it normalises, it round-trips, the loss goes down --
it just quietly destroys the resolution of near-future predictions.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import normalize as N

from conftest import synthetic_trajectory


HORIZON = 12


def chunks_from(rng, n_frames: int = 400, horizon: int = HORIZON) -> np.ndarray:
    poses = synthetic_trajectory(rng, n_frames)
    _, chunks = A.relative_chunks_from_episode(poses, horizon=horizon)
    return chunks


# --------------------------------------------------------------------------
# Shape -- the whole point
# --------------------------------------------------------------------------


def test_statistics_are_per_timestep_not_per_dimension(rng):
    stats = N.fit(chunks_from(rng), horizon=HORIZON)
    assert stats.mean.shape == (HORIZON, A.RELATIVE_DIM)
    assert stats.std.shape == (HORIZON, A.RELATIVE_DIM)
    assert stats.horizon == HORIZON
    assert stats.n_dims == A.RELATIVE_DIM


def test_per_timestep_spread_grows_with_the_horizon(rng):
    """The reason per-timestep statistics are needed at all.

    A reference-relative chunk accumulates displacement from the chunk start, so
    step 1 moves ~0.35 mm and the last step has moved much further. One
    standard deviation for the whole chunk is dominated by the late steps.
    """
    stats = N.fit(chunks_from(rng, 600, HORIZON), horizon=HORIZON)
    translation_std = stats.std[:, 0:3].mean(axis=1)
    assert translation_std[-1] > 2.0 * translation_std[0], translation_std
    assert np.all(np.diff(translation_std) > -1e-12), "spread should not shrink"


def test_pooling_across_the_chunk_would_lose_early_resolution(rng):
    """Documents the failure mode rather than merely avoiding it.

    Normalising step 1 by the whole-chunk standard deviation squashes it toward
    zero, which is where the gradient signal for near-future motion goes.
    """
    chunks = chunks_from(rng, 600, HORIZON)
    stats = N.fit(chunks, horizon=HORIZON)

    pooled_std = chunks[:, :, 0:3].std()
    per_step_z = (chunks[0, 0, 0:3] - stats.mean[0, 0:3]) / stats.std[0, 0:3]
    pooled_z = (chunks[0, 0, 0:3] - stats.mean[0, 0:3]) / pooled_std
    assert np.abs(pooled_z).max() < np.abs(per_step_z).max()


def test_rejects_one_dimensional_statistics():
    with pytest.raises(AssertionError, match="pooled across the chunk"):
        N.TemporalStats(mean=np.zeros(9), std=np.ones(9), n_samples=10)


def test_shape_mismatch_is_a_stale_statistics_error(rng):
    stats = N.fit(chunks_from(rng), horizon=HORIZON)
    with pytest.raises(ValueError, match="stale"):
        N.normalize(np.zeros((HORIZON + 1, A.RELATIVE_DIM)), stats)


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------


def _unclipped(chunk: np.ndarray, stats: N.TemporalStats) -> np.ndarray:
    return (np.asarray(chunk, dtype=np.float64) - stats.mean) / stats.std


def test_normalize_denormalize_round_trips_within_the_clip_range(rng):
    """Exact wherever the value was inside [-5, 5] after z-scoring.

    Stated that way rather than "round trips", because clipping is deliberately
    not invertible and a test that passed only because its sample happened to
    contain no outliers would be a test of the sample.
    """
    chunks = chunks_from(rng)
    stats = N.fit(chunks, horizon=HORIZON)

    inside = np.abs(_unclipped(chunks, stats)) <= stats.clip
    assert inside.any(), "test setup: nothing was inside the clip range"

    recovered = N.denormalize(N.normalize(chunks, stats), stats)
    np.testing.assert_allclose(recovered[inside], chunks[inside], atol=1e-9)


def test_round_trip_on_a_batch_preserves_shape(rng):
    chunks = chunks_from(rng)
    stats = N.fit(chunks, horizon=HORIZON)
    z = N.normalize(chunks, stats)
    assert z.shape == chunks.shape
    assert N.denormalize(z, stats).shape == chunks.shape


def test_statistics_are_correct_per_timestep(rng):
    """The z-score itself is zero-mean and unit-variance, before clipping.

    Checked on the unclipped z rather than the clipped output: clipping shifts
    the mean of any cell whose spread is near the floor -- the rot6d columns
    sitting at identity in the early steps do exactly that -- and that shift is
    correct behaviour, not a statistics bug.
    """
    chunks = chunks_from(rng, 800, HORIZON)
    stats = N.fit(chunks, horizon=HORIZON)
    z = _unclipped(chunks, stats)

    varying = stats.std > 10 * N.STD_FLOOR
    np.testing.assert_allclose(z.mean(axis=0)[varying], 0.0, atol=1e-8)
    np.testing.assert_allclose(z.std(axis=0)[varying], 1.0, atol=1e-8)


def test_clipping_shifts_only_low_variance_cells(rng):
    """Where clipping bites, and why it is not a defect.

    A cell whose spread is at the floor has z-scores that are numerical noise
    amplified without bound; clipping them to +/-5 is the floor doing its job.
    Cells with real variance should be almost untouched.
    """
    chunks = chunks_from(rng, 800, HORIZON)
    stats = N.fit(chunks, horizon=HORIZON)
    clipped = np.abs(_unclipped(chunks, stats)) > stats.clip

    varying = stats.std > 1e-4
    if varying.any():
        rate = clipped[:, varying].mean()
        assert rate < 0.01, f"{rate:.3%} of well-conditioned cells were clipped"


# --------------------------------------------------------------------------
# Clipping
# --------------------------------------------------------------------------


def test_clipping_bounds_are_respected(rng):
    stats = N.fit(chunks_from(rng), horizon=HORIZON)
    outlier = np.full((HORIZON, A.RELATIVE_DIM), 1e6)
    z = N.normalize(outlier, stats)
    assert z.max() <= stats.clip
    assert z.min() >= -stats.clip
    assert np.all(np.abs(z) <= N.CLIP)


def test_clip_default_is_five():
    """Open-H Table S2: z-scores clipped to [-5, 5]."""
    assert N.CLIP == 5.0


def test_clipping_is_not_invertible_and_says_so(rng):
    chunks = chunks_from(rng)
    stats = N.fit(chunks, horizon=HORIZON)
    outlier = stats.mean + 50.0 * stats.std
    recovered = N.denormalize(N.normalize(outlier, stats), stats)
    assert not np.allclose(recovered, outlier)
    # Clamped to exactly five standard deviations.
    np.testing.assert_allclose(recovered, stats.mean + 5.0 * stats.std, atol=1e-9)
    assert N.clipped_fraction(outlier, stats) == 1.0


def test_clipped_fraction_is_near_zero_on_the_fitting_data(rng):
    chunks = chunks_from(rng, 800, HORIZON)
    stats = N.fit(chunks, horizon=HORIZON)
    assert N.clipped_fraction(chunks, stats) < 0.01


# --------------------------------------------------------------------------
# Fitting discipline
# --------------------------------------------------------------------------


def test_streaming_accumulator_matches_a_direct_computation(rng):
    chunks = chunks_from(rng, 500, HORIZON)
    accumulator = N.TemporalStatsAccumulator(HORIZON, A.RELATIVE_DIM)
    for chunk in chunks:
        accumulator.add(chunk)
    stats = accumulator.result()
    np.testing.assert_allclose(stats.mean, chunks.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(
        stats.std, np.maximum(chunks.std(axis=0), N.STD_FLOOR), rtol=1e-10
    )
    assert stats.n_samples == chunks.shape[0]


def test_accumulator_is_numerically_stable_on_near_constant_columns(rng):
    """Welford, not sum-of-squares.

    The rot6d block at early horizon steps sits at exactly the identity: mean
    1.0, spread of order 1e-6. `E[x^2] - E[x]^2` cancels catastrophically there
    and got the variance wrong in the fifth decimal.
    """
    n, offset, spread = 4000, 1.0, 1e-6
    values = offset + rng.normal(0.0, spread, (n, HORIZON, A.RELATIVE_DIM))
    stats = N.fit(values, horizon=HORIZON)
    np.testing.assert_allclose(stats.std, values.std(axis=0), rtol=1e-9)


def test_add_batch_matches_add_one_at_a_time(rng):
    chunks = chunks_from(rng, 300, HORIZON)
    a = N.TemporalStatsAccumulator(HORIZON, A.RELATIVE_DIM)
    a.add_batch(chunks)
    b = N.TemporalStatsAccumulator(HORIZON, A.RELATIVE_DIM)
    for chunk in chunks:
        b.add(chunk)
    np.testing.assert_allclose(a.result().mean, b.result().mean, atol=1e-13)
    np.testing.assert_allclose(a.result().std, b.result().std, rtol=1e-11)


def test_std_is_floored_never_zero(rng):
    """Constant dimensions must not produce a divide-by-zero.

    Concrete case: at step 1 the relative rotation is almost exactly identity,
    so rot6d columns 0 and 4 sit at 1.0 with no variance.
    """
    constant = np.tile(A.no_motion_chunk(HORIZON), (50, 1, 1))
    stats = N.fit(constant, horizon=HORIZON)
    assert np.all(stats.std > 0)
    assert np.all(np.isfinite(N.normalize(constant[0], stats)))


def test_empty_fit_is_refused():
    with pytest.raises(AssertionError, match="no chunks"):
        N.fit([], horizon=HORIZON)


def test_accumulator_rejects_the_wrong_shape(rng):
    accumulator = N.TemporalStatsAccumulator(HORIZON, A.RELATIVE_DIM)
    with pytest.raises(AssertionError, match="accumulator expects"):
        accumulator.add(np.zeros((HORIZON, 6)))


def test_accumulator_rejects_non_finite(rng):
    accumulator = N.TemporalStatsAccumulator(HORIZON, A.RELATIVE_DIM)
    with pytest.raises(AssertionError, match="non-finite"):
        accumulator.add(np.full((HORIZON, A.RELATIVE_DIM), np.nan))


# --------------------------------------------------------------------------
# Persistence and interoperability
# --------------------------------------------------------------------------


def test_save_and_load_round_trip(rng, tmp_path):
    stats = N.fit(chunks_from(rng), horizon=HORIZON, fitted_on="train (synthetic)")
    path = stats.save(tmp_path / "temporal_stats.json")
    loaded = N.TemporalStats.load(path)
    np.testing.assert_allclose(loaded.mean, stats.mean, atol=1e-12)
    np.testing.assert_allclose(loaded.std, stats.std, atol=1e-12)
    assert loaded.n_samples == stats.n_samples
    assert loaded.clip == stats.clip
    assert loaded.fitted_on == "train (synthetic)"


def test_groot_temporal_stats_layout(rng):
    stats = N.fit(chunks_from(rng), horizon=HORIZON)
    doc = stats.to_groot_temporal_stats()
    block = doc["action"]["eef_pose"]
    assert set(block) == {"mean", "std", "q02", "q98"}
    # (horizon, dim), matching GR00T-H's temporal_stats.json.
    assert np.asarray(block["mean"]).shape == (HORIZON, A.RELATIVE_DIM)
    assert np.asarray(block["q98"]).shape == (HORIZON, A.RELATIVE_DIM)


# --------------------------------------------------------------------------
# Never fit on evaluation data
# --------------------------------------------------------------------------


class _FakeDataset:
    def __init__(self, chunks, horizon):
        from sonata_groot.dataset import DatasetConfig

        self.cfg = DatasetConfig(horizon=horizon)
        self._chunks = chunks

    def iter_samples(self, split=None, stride=None, max_episodes=None):
        from sonata_groot.dataset import EvalSample

        for i, chunk in enumerate(self._chunks):
            yield EvalSample(
                episode_index=0, t=i, target=chunk,
                reference_pose=np.zeros(6), history_poses=np.zeros((5, 6)),
                force_magnitude=0.0, speed_mm_s=0.0,
                phase="sweeping", split=split or "train", sub_task="x",
            )


def test_fitting_on_test_is_refused(rng):
    dataset = _FakeDataset(chunks_from(rng, 200, HORIZON), HORIZON)
    with pytest.raises(AssertionError, match="refusing to fit"):
        N.fit_from_dataset(dataset, split="test")
    with pytest.raises(AssertionError, match="refusing to fit"):
        N.fit_from_dataset(dataset, split="val")


def test_fitting_on_test_is_possible_but_must_be_explicit(rng):
    dataset = _FakeDataset(chunks_from(rng, 200, HORIZON), HORIZON)
    stats = N.fit_from_dataset(dataset, split="test", allow_non_train=True)
    assert stats.mean.shape == (HORIZON, A.RELATIVE_DIM)
    # The split that was used travels with the statistics.
    assert "test" in stats.fitted_on


def test_fit_from_dataset_records_what_it_saw(rng):
    dataset = _FakeDataset(chunks_from(rng, 200, HORIZON), HORIZON)
    stats = N.fit_from_dataset(dataset, split="train")
    assert "train" in stats.fitted_on
    assert str(stats.n_samples) in stats.fitted_on
    assert stats.horizon_seconds == pytest.approx(HORIZON / 30.0)
