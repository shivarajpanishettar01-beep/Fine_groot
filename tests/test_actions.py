"""Pure-logic tests for the conversion layer. These run anywhere.

The one exception is `test_roundtrip_on_real_episodes`, which repeats the
round-trip assertion over 50 real episodes and is marked `needs_data`.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A

from conftest import synthetic_trajectory


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------


def test_relative_absolute_roundtrip(rng):
    poses = synthetic_trajectory(rng, 500)
    relative = A.to_relative_eef(poses)
    assert relative.shape == (499, A.RELATIVE_DIM)
    recovered = A.to_absolute(poses[0], relative)
    assert recovered.shape == poses.shape
    np.testing.assert_allclose(recovered, poses, atol=1e-9)


@pytest.mark.parametrize(
    "start_euler",
    [
        (0.0, 0.0, 0.0),
        (3.13, 0.0, 0.0),      # roll parked just under +pi
        (0.0, 0.0, -3.13),     # yaw parked just above -pi
        (3.10, 0.2, -3.10),    # both, simultaneously
    ],
)
def test_roundtrip_across_wraparound(rng, start_euler):
    """Trajectories that start next to +/-pi will cross it within 500 steps."""
    poses = synthetic_trajectory(rng, 500, step_rad=5e-3, start_euler=start_euler)
    relative = A.to_relative_eef(poses)
    recovered = A.to_absolute(poses[0], relative)
    np.testing.assert_allclose(recovered, poses, atol=1e-9)


def test_relative_translation_is_a_plain_base_frame_difference(rng):
    """GR00T-H computes `action[:, :3] - ref_xyz` and nothing else -- the
    translation is NOT rotated into the local end-effector frame. If we ever
    start rotating it, every translation error silently changes."""
    poses = synthetic_trajectory(rng, 60)
    relative = A.to_relative_eef(poses)
    np.testing.assert_allclose(
        relative[:, 0:3], np.diff(poses[:, 0:3], axis=0), atol=1e-15
    )


# --------------------------------------------------------------------------
# Wraparound
# --------------------------------------------------------------------------


def test_wraparound_produces_a_near_identity_rotation():
    """A hand-built crossing of +pi must not inject a full turn into the target."""
    poses = np.zeros((3, 6))
    poses[0, 5] = np.pi - 0.01
    poses[1, 5] = np.pi - 0.001
    poses[2, 5] = -np.pi + 0.008   # crossed
    relative = A.to_relative_eef(poses)
    mats = A.rot6d_to_matrix(relative[:, 3:9])
    angles = np.arccos(np.clip((np.trace(mats, axis1=1, axis2=2) - 1) / 2, -1, 1))
    assert angles.max() < 0.02, angles


def test_unwrap_euler_leaves_first_sample_alone(rng):
    eul = A.wrap_to_pi(rng.normal(0, 2.0, (50, 3)))
    out = A.unwrap_euler(eul)
    np.testing.assert_allclose(out[0], eul[0], atol=0)


def test_wrap_to_pi_range():
    x = np.linspace(-20.0, 20.0, 4001)
    w = A.wrap_to_pi(x)
    assert w.min() >= -np.pi
    assert w.max() < np.pi
    # Wrapping is idempotent.
    np.testing.assert_allclose(A.wrap_to_pi(w), w, atol=1e-12)


def test_to_relative_eef_rejects_single_frame():
    with pytest.raises(ValueError):
        A.to_relative_eef(np.zeros((1, 6)))


def test_relative_dim_is_nine():
    """3 relative translation + 6D rotation. There is no other width, and no
    Euler alternative -- the paper settled the representation."""
    assert A.RELATIVE_DIM == 9
    assert not hasattr(A, "rotation_repr")
    assert not hasattr(A, "ROTATION_REPRS")


def test_default_horizon_and_wall_clock():
    """Open-H Table S2: horizon 50, which at 30 Hz is 1.67 s."""
    assert A.DEFAULT_HORIZON == 50
    assert A.horizon_seconds() == pytest.approx(50 / 30.0)
    assert A.horizon_seconds(1) == pytest.approx(1 / 30.0)


# --------------------------------------------------------------------------
# Chunk alignment -- an off-by-one here silently invalidates everything
# --------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 2, 8, 16, 50])
@pytest.mark.parametrize("t", [0, 1, 7, 33])
def test_chunk_is_exactly_the_slice(rng, horizon, t):
    relative = rng.normal(0, 1, (120, 9))
    np.testing.assert_array_equal(
        A.chunk(relative, t, horizon), relative[t : t + horizon]
    )


def test_chunk_drop_policy_raises_at_the_tail():
    relative = np.zeros((10, 9))
    A.chunk(relative, 5, 5)                     # exactly fits
    with pytest.raises(IndexError):
        A.chunk(relative, 6, 5)                 # one short


def test_chunk_pad_policy_appends_no_motion_not_zeros():
    """Padding is zero translation and IDENTITY rotation. Six zeros are not a
    rotation and Gram-Schmidt on them is undefined."""
    relative = np.ones((10, 9))
    out = A.chunk(relative, 8, 5, policy="pad")
    assert out.shape == (5, 9)
    np.testing.assert_array_equal(out[:2], 1.0)
    np.testing.assert_array_equal(out[2:, 0:3], 0.0)
    np.testing.assert_allclose(
        out[2:, 3:9], np.broadcast_to(A.ROT6D_IDENTITY, (3, 6)), atol=0
    )
    mats = A.rot6d_to_matrix(out[2:, 3:9])
    np.testing.assert_allclose(mats, np.broadcast_to(np.eye(3), mats.shape), atol=1e-12)


def test_valid_chunk_starts_matches_chunk():
    n, horizon = 40, 12
    starts = A.valid_chunk_starts(n, horizon)
    relative = np.arange(n * 9, dtype=float).reshape(n, 9)
    for t in starts:
        assert A.chunk(relative, int(t), horizon).shape == (horizon, 9)
    with pytest.raises(IndexError):
        A.chunk(relative, int(starts[-1]) + 1, horizon)


def test_valid_chunk_starts_counts():
    assert A.n_valid_chunk_starts(40, 12, "drop") == 29
    assert A.n_valid_chunk_starts(40, 12, "pad") == 40
    assert A.n_valid_chunk_starts(5, 12, "drop") == 0


# --------------------------------------------------------------------------
# Rotation representations
# --------------------------------------------------------------------------


def test_euler_to_6d_to_euler_roundtrip(rng):
    eul = A.wrap_to_pi(rng.normal(0, 1.5, (300, 3)))
    # Keep pitch inside scipy's canonical (-pi/2, pi/2) so the recovered Euler
    # triple is the same branch we started from.
    eul[:, 1] = rng.uniform(-1.4, 1.4, 300)
    recovered = A.rot6d_to_euler(A.euler_to_rot6d(eul))
    np.testing.assert_allclose(recovered, eul, atol=1e-9)


def test_rot6d_is_orthonormal(rng):
    eul = rng.normal(0, 1.0, (64, 3))
    m = A.rot6d_to_matrix(A.euler_to_rot6d(eul))
    eye = np.einsum("hij,hkj->hik", m, m)
    np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(m), 1.0, atol=1e-12)


def test_rot6d_column_order_matches_groot_h(rng):
    """rot6d is the first two COLUMNS of the matrix, in column order.

    GR00T-H's rotation_matrices_to_rot6d concatenates m[..., :, 0] and
    m[..., :, 1]. A row-major reading transposes the rotation, which still
    round-trips through our own code and disagrees with the model's.
    """
    m = A.euler_to_matrix(rng.normal(0, 1.0, (5, 3)))
    r6 = A.matrix_to_rot6d(m)
    np.testing.assert_allclose(r6[:, 0:3], m[:, :, 0], atol=0)
    np.testing.assert_allclose(r6[:, 3:6], m[:, :, 1], atol=0)


def test_rot6d_gram_schmidt_repairs_non_orthonormal_input(rng):
    """The model emits unconstrained 6-vectors; decoding must still be a rotation."""
    noisy = A.euler_to_rot6d(rng.normal(0, 1.0, (32, 3))) + rng.normal(0, 0.05, (32, 6))
    m = A.rot6d_to_matrix(noisy)
    eye = np.einsum("hij,hkj->hik", m, m)
    np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-12)


# --------------------------------------------------------------------------
# Reference-relative chunks
# --------------------------------------------------------------------------


def test_relative_chunk_roundtrip(rng):
    poses = synthetic_trajectory(rng, 200, step_rad=5e-3, start_euler=(3.12, 0.0, -3.12))
    t, horizon = 40, 16
    rel = A.to_relative_chunk(poses, t, horizon)
    assert rel.shape == (horizon, 9)
    back = A.from_relative_chunk(rel, poses[t])
    # Compare rotations as rotations, not as angle triples.
    np.testing.assert_allclose(back[:, 0:3], poses[t + 1 : t + 1 + horizon, 0:3], atol=1e-12)
    m_back = A.euler_to_matrix(back[:, 3:6])
    m_true = A.euler_to_matrix(poses[t + 1 : t + 1 + horizon, 3:6])
    np.testing.assert_allclose(m_back, m_true, atol=1e-9)


def test_relative_chunk_first_row_is_one_step(rng):
    """Row 0 of the chunk is the step from the reference to t+1, not t itself.

    If this ever returns pose[t] - pose[t] = 0, the whole chunk is shifted.
    """
    poses = synthetic_trajectory(rng, 50)
    rel = A.to_relative_chunk(poses, 10, 5)
    np.testing.assert_allclose(rel[0, 0:3], poses[11, 0:3] - poses[10, 0:3], atol=1e-15)
    assert np.abs(rel[0, 0:3]).max() > 0.0


def test_relative_chunk_composes_from_per_step(rng):
    """The two relative forms tie together exactly.

    Translation of a reference-relative chunk is the cumulative sum of the
    per-step translations; its rotation is the ordered product of the per-step
    rotations. If this breaks, the baselines (which think per-step) and the
    model (which predicts reference-relative chunks) are silently in different
    spaces and nothing downstream would notice.
    """
    poses = synthetic_trajectory(rng, 300, step_rad=5e-3, start_euler=(3.13, 0.0, 0.0))
    relative = A.to_relative_eef(poses)
    horizon = 24
    for t in (0, 7, 100, 275):
        rel = A.to_relative_chunk(poses, t, horizon)
        steps = A.chunk(relative, t, horizon)

        np.testing.assert_allclose(
            rel[:, 0:3], np.cumsum(steps[:, 0:3], axis=0), atol=1e-12
        )

        mats = A.rot6d_to_matrix(steps[:, 3:9])
        accumulated = np.eye(3)
        products = []
        for k in range(horizon):
            accumulated = accumulated @ mats[k]
            products.append(accumulated)
        np.testing.assert_allclose(
            A.matrix_to_rot6d(np.stack(products)), rel[:, 3:9], atol=1e-12
        )


def test_relative_chunk_rotation_ignores_wraparound():
    """A pose pair straddling +pi must produce a near-identity relative rotation."""
    poses = np.zeros((2, 6))
    poses[0, 5] = np.pi - 0.001
    poses[1, 5] = -np.pi + 0.001    # 0.002 rad apart, across the seam
    rel = A.to_relative_chunk(poses, 0, 1)
    m = A.rot6d_to_matrix(rel[:, 3:9])[0]
    angle = np.arccos(np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0))
    assert angle < 0.01, angle


def test_relative_chunk_drop_and_pad(rng):
    poses = synthetic_trajectory(rng, 20)
    A.to_relative_chunk(poses, 14, 5)                 # 15..19, exactly fits
    with pytest.raises(IndexError):
        A.to_relative_chunk(poses, 15, 5)             # would need frame 20
    padded = A.to_relative_chunk(poses, 15, 5, policy="pad")
    assert padded.shape == (5, A.RELATIVE_DIM)
    # Padded steps repeat the terminal pose: no further motion, not a jump home.
    np.testing.assert_allclose(padded[-1], padded[-2], atol=1e-15)


def test_relative_chunks_from_episode_shapes(rng):
    poses = synthetic_trajectory(rng, 100)
    starts, chunks = A.relative_chunks_from_episode(poses, horizon=16)
    assert chunks.shape == (len(starts), 16, 9)
    assert starts[0] == 0
    # 99 transitions, horizon 16 -> 84 valid starts.
    assert len(starts) == 84
    np.testing.assert_allclose(chunks[3], A.to_relative_chunk(poses, int(starts[3]), 16))


def test_relative_to_matches_to_relative_chunk(rng):
    """The kernel used to put model output into the target's space must agree
    with the one used to build the targets."""
    poses = synthetic_trajectory(rng, 80)
    t, horizon = 20, 12
    np.testing.assert_allclose(
        A.relative_to(poses[t], poses[t + 1 : t + 1 + horizon]),
        A.to_relative_chunk(poses, t, horizon),
        atol=0,
    )


# --------------------------------------------------------------------------
# Real data -- workstation only
# --------------------------------------------------------------------------


@pytest.mark.needs_data
def test_roundtrip_on_real_episodes(dataset_root):
    """The same round-trip assertion, over 50 real SonATA episodes.

    Synthetic wraparounds are easy to construct correctly. This checks the ones
    that actually occur.
    """
    from sonata_groot.dataset import SonataDataset, load_dataset_config

    cfg = load_dataset_config()
    cfg.root = str(dataset_root)
    ds = SonataDataset(cfg)
    episodes = ds.episode_indices()[:50]
    assert len(episodes) >= 1, "no arm episodes found -- check the phantom filter"

    n_with_wrap = 0
    for ep in episodes:
        poses = ds.absolute_pose(ep)
        assert poses.ndim == 2 and poses.shape[1] == 6, poses.shape
        relative = A.to_relative_eef(poses)
        assert relative.shape == (poses.shape[0] - 1, A.RELATIVE_DIM)
        recovered = A.to_absolute(poses[0], relative)
        np.testing.assert_allclose(recovered, poses, atol=1e-9)

        raw_step = np.abs(np.diff(poses[:, 3:6], axis=0)).max()
        if raw_step > np.pi:
            n_with_wrap += 1
        # Per-step rotations must be small, never anywhere near a full turn.
        mats = A.rot6d_to_matrix(relative[:, 3:9])
        angles = np.arccos(
            np.clip((np.trace(mats, axis1=1, axis2=2) - 1) / 2, -1, 1)
        )
        assert angles.max() < 1.0

    print(f"{n_with_wrap}/{len(episodes)} episodes contained an Euler wraparound")


def test_average_pose_chunks_means_translation_and_is_identity_for_one_draw():
    chunks = np.stack([
        np.tile(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]), (4, 1)),
        np.tile(np.array([3.0, 4.0, 5.0, 0.0, 0.0, 0.0]), (4, 1)),
    ])
    out = A.average_pose_chunks(chunks)
    assert out.shape == (4, 6)
    np.testing.assert_allclose(out[:, :3], np.tile([2.0, 3.0, 4.0], (4, 1)))
    # A single draw must come back untouched, not routed through SO(3).
    one = np.tile(np.array([1.0, 2.0, 3.0, 0.4, -0.2, 0.1]), (4, 1))
    np.testing.assert_allclose(A.average_pose_chunks(one[None]), one)


def test_average_pose_chunks_handles_the_euler_wraparound():
    """The reason rotation is not a plain mean.

    Two yaws either side of the +/-pi seam are 2 degrees apart. Averaging the
    angles arithmetically gives 0 -- pointing the opposite way. The SO(3) mean
    must land near the seam instead.
    """
    near_pi = np.pi - np.deg2rad(1)
    a = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, near_pi]])
    b = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, -near_pi]])
    out = A.average_pose_chunks(np.stack([a, b]))
    assert abs(abs(out[0, 5]) - np.pi) < np.deg2rad(2), (
        f"expected a yaw near +/-pi, got {np.rad2deg(out[0, 5]):.1f} deg -- "
        f"this is the arithmetic-mean bug"
    )


def test_average_pose_chunks_rejects_wrong_shape():
    import pytest

    with pytest.raises(AssertionError):
        A.average_pose_chunks(np.zeros((2, 4, 9)))       # relative, not pose
    with pytest.raises(AssertionError):
        A.average_pose_chunks(np.zeros((4, 6)))          # missing the K axis
