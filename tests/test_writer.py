"""Writer round trip: write a synthetic episode, read it back through
`dataset.py`, assert the two agree.

Pure logic -- no GPU, no downloaded dataset, no video. It does need pandas and
pyarrow, which `environment.yml` installs, so it runs in the default `pytest`
invocation on the workstation.

This is the test that makes the secondary deliverable real: if a dataset our
own rig produces does not survive this, it will not load for training either,
and the failure will surface much later and much less legibly.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pandas", reason="writer round trip needs pandas")
pytest.importorskip("pyarrow", reason="writer round trip needs pyarrow")

from sonata_groot import actions as A
from sonata_groot import modality as Mo
from sonata_groot import writer as W
from sonata_groot.dataset import DatasetConfig, SonataDataset


FPS = 30.0


def make_raw_episode(
    rng: np.random.Generator,
    *,
    n_source: int = 200,
    sub_task: str = "ulnar artery - forearm - transverse - upwards",
    phantom: str = "arm",
    start_yaw: float = 3.13,
) -> W.RawEpisode:
    """A recording with a deliberately irregular source clock.

    The source samples are jittered so that resampling is doing real work
    rather than passing an already-uniform array through.
    """
    t0 = 12.5
    jitter = rng.uniform(-0.004, 0.004, n_source)
    t = t0 + np.arange(n_source) / FPS + jitter
    t = np.sort(t)
    t[0] = t0
    # Strictly increasing after the sort and the pinned first sample.
    t = np.maximum.accumulate(t + np.arange(n_source) * 1e-9)

    joints = np.cumsum(rng.normal(0, 1e-3, (n_source, W.N_JOINTS)), axis=0)
    force = np.zeros((n_source, 6))
    force[:, 2] = np.linspace(0.0, 8.0, n_source)          # ramp into contact

    xyz = np.cumsum(rng.normal(0, 1.37e-4, (n_source, 3)), axis=0)
    euler = np.cumsum(rng.normal(0, 2e-3, (n_source, 3)), axis=0)
    euler[:, 2] += start_yaw                                # park next to +pi
    quat = A.euler_to_quat(euler)
    measured = np.concatenate([xyz, quat], axis=1)
    # The command leads the measurement -- which is the point of keeping them
    # in separate columns.
    commanded = np.concatenate([xyz + 2e-4, quat], axis=1)

    return W.RawEpisode(
        ultrasound_timestamps=t,
        joints=W.RawSignal(t, joints),
        force_torque=W.RawSignal(t, force),
        measured_pose=W.RawSignal(t, measured),
        commanded_pose=W.RawSignal(t, commanded),
        instruction=W.Instruction(
            text="Scan the ulnar artery transversely.",
            task="scanning",
            sub_task=sub_task,
            phantom=phantom,
            cmd_sets=("Scan the ulnar artery.", "Sweep across the ulnar artery."),
        ),
        acquisition=W.ProbeAcquisition(
            center_freq_mhz=7.5, num_elements=192, depth_cm=6.0, linear_fov_mm=51.3
        ),
        calibration={"probe": [0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0]},
    )


def write_dataset(tmp_path, rng, n_episodes: int = 6):
    writer = W.LeRobotWriter(tmp_path / "ours", robot_type="ur5e")
    for i in range(n_episodes):
        writer.add_episode(
            make_raw_episode(
                rng,
                n_source=120 + 20 * i,
                sub_task=f"vessel {i % 3} - forearm - transverse",
            )
        )
    paths = writer.close()
    return writer, paths


def open_dataset(root) -> SonataDataset:
    cfg = DatasetConfig(root=str(root), subset="", horizon=8, eval_stride=1)
    return SonataDataset(cfg)


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------


def test_uniform_grid_is_30hz_and_inside_the_recording():
    t = np.array([10.0, 10.05, 10.2, 11.0, 11.5])
    grid = W.uniform_grid(t, FPS)
    np.testing.assert_allclose(np.diff(grid), 1.0 / FPS, atol=1e-12)
    assert grid[0] == t[0]
    assert grid[-1] <= t[-1] + 1e-12          # never extrapolates
    assert grid[-1] > t[-1] - 1.0 / FPS


def test_resample_linear_is_exact_on_a_ramp():
    t = np.array([0.0, 0.1, 0.35, 0.7, 1.0])
    v = np.stack([3.0 * t, -2.0 * t + 1.0], axis=1)
    grid = W.uniform_grid(t, FPS)
    out = W.resample_linear(W.RawSignal(t, v), grid)
    np.testing.assert_allclose(out[:, 0], 3.0 * grid, atol=1e-12)
    np.testing.assert_allclose(out[:, 1], -2.0 * grid + 1.0, atol=1e-12)


def test_resample_pose_slerp_keeps_unit_quaternions(rng):
    t = np.linspace(0.0, 2.0, 17)
    euler = np.stack([np.zeros_like(t), np.zeros_like(t), 2.0 * t - 1.0], axis=1)
    pose = np.concatenate([np.zeros((t.size, 3)), A.euler_to_quat(euler)], axis=1)
    grid = W.uniform_grid(t, FPS)
    out = W.resample_pose(W.RawSignal(t, pose), grid)
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0, atol=1e-12)
    # Constant angular rate about z: SLERP must reproduce it exactly.
    recovered = A.quat_to_euler(out[:, 3:7])
    np.testing.assert_allclose(recovered[:, 2], 2.0 * grid - 1.0, atol=1e-9)


def test_resample_pose_rejects_zero_norm_quaternion():
    t = np.array([0.0, 0.5, 1.0])
    pose = np.zeros((3, 7))
    with pytest.raises(AssertionError, match="zero-norm"):
        W.resample_pose(W.RawSignal(t, pose), W.uniform_grid(t, FPS))


def test_raw_signal_rejects_non_monotonic_time():
    with pytest.raises(AssertionError, match="strictly increasing"):
        W.RawSignal(np.array([0.0, 0.2, 0.1]), np.zeros((3, 2)))


# --------------------------------------------------------------------------
# Validation -- the divergences that exist to catch real SonATA defects
# --------------------------------------------------------------------------


def test_phantom_enum_rejects_free_text():
    assert W.Phantom.coerce("arm") is W.Phantom.ARM
    assert W.Phantom.coerce("arm_phantom") is W.Phantom.ARM
    # SonATA's actual typo. Rejected at the point of entry.
    with pytest.raises(ValueError, match="unknown phantom"):
        W.Phantom.coerce("arm_phathom")


def test_acquisition_rejects_the_sonata_default_frequency():
    with pytest.raises(AssertionError, match="centre frequency"):
        W.ProbeAcquisition(0.2, 192, 6.0, linear_fov_mm=51.3).validate()


def test_acquisition_requires_exactly_one_geometry():
    with pytest.raises(AssertionError, match="linear array or a curved"):
        W.ProbeAcquisition(7.5, 192, 6.0).validate()
    with pytest.raises(AssertionError, match="linear array or a curved"):
        W.ProbeAcquisition(
            7.5, 192, 6.0, linear_fov_mm=51.3, convex_fov_deg=60.0
        ).validate()


def test_writer_rejects_seven_joint_state(rng, tmp_path):
    """A 7-DoF log is a Panda log. Our arm has six joints; writing it would
    silently reinterpret joint 6 as joint 0 of something else."""
    raw = make_raw_episode(rng)
    raw.joints = W.RawSignal(raw.joints.timestamps, np.zeros((raw.joints.timestamps.size, 7)))
    writer = W.LeRobotWriter(tmp_path / "bad")
    with pytest.raises(AssertionError, match="6-DoF"):
        writer.add_episode(raw)


def test_writer_refuses_to_close_empty(tmp_path):
    writer = W.LeRobotWriter(tmp_path / "empty")
    with pytest.raises(AssertionError, match="no episodes"):
        writer.close()


def test_writer_refuses_to_overwrite_silently(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=3)
    with pytest.raises(AssertionError, match="overwrite=True"):
        W.LeRobotWriter(tmp_path / "ours")


def test_splits_must_cover_every_episode():
    with pytest.raises(AssertionError, match="in no split"):
        W._assert_splits_cover({"train": (0, 4)}, 8)
    with pytest.raises(AssertionError, match="overlaps"):
        W._assert_splits_cover({"train": (0, 5), "test": (4, 7)}, 8)
    W._assert_splits_cover({"train": (0, 5), "test": (6, 7)}, 8)


# --------------------------------------------------------------------------
# The round trip
# --------------------------------------------------------------------------


def test_all_six_meta_files_are_written(tmp_path, rng):
    _, paths = write_dataset(tmp_path, rng)
    expected = {
        "info.json", "episodes.jsonl", "tasks.jsonl",
        "stats.json", "episodes_stats.jsonl", "modality.json",
    }
    assert set(paths) == expected
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0


def test_video_directories_are_named_after_the_full_feature_key(tmp_path, rng):
    """The failure this project already hit once: a short directory name makes
    every substring path filter downstream match nothing, silently."""
    writer, _ = write_dataset(tmp_path, rng, n_episodes=3)
    path = writer.video_path(0, "ultrasound")
    assert "observation.images.ultrasound" in str(path)
    assert path.name == "episode_000000.mp4"


def test_dataset_reads_back_what_writer_wrote(tmp_path, rng):
    writer, _ = write_dataset(tmp_path, rng, n_episodes=6)
    ds = open_dataset(tmp_path / "ours")

    episodes = ds.episodes()
    assert len(episodes) == 6
    assert {e.phantom for e in episodes} == {"arm_phantom"}
    assert all(e.length > 0 for e in episodes)

    on_disk = [
        json.loads(line)
        for line in (ds.subset_root / "meta" / "episodes.jsonl").read_text().splitlines()
    ]
    assert [e.length for e in episodes] == [d["length"] for d in on_disk]


def test_pose_columns_round_trip_through_quaternions(tmp_path, rng):
    """Written as xyz+quat, read back as xyz+Euler, and the rotations agree.

    The commanded and measured poses must remain distinct: a dataset where they
    are the same numbers is exactly the SonATA state leak.
    """
    write_dataset(tmp_path, rng, n_episodes=3)
    ds = open_dataset(tmp_path / "ours")

    commanded = ds.absolute_pose(0)
    assert commanded.shape[1] == 6
    assert ds.has_measured_pose()
    measured = ds.measured_pose(0)
    assert measured.shape == commanded.shape

    np.testing.assert_allclose(
        commanded[:, 0:3] - measured[:, 0:3], 2e-4, atol=1e-6
    )
    # Same orientation, so the rotation blocks agree as rotations.
    m_cmd = A.euler_to_matrix(commanded[:, 3:6])
    m_meas = A.euler_to_matrix(measured[:, 3:6])
    np.testing.assert_allclose(m_cmd, m_meas, atol=1e-6)


def test_stored_rotation_has_no_wraparound_to_unwrap(tmp_path, rng):
    """The reason for divergence 2. The trajectory is parked next to +pi and
    crosses it; stored as a quaternion, nothing has to be unwrapped, and the
    per-step deltas derived at load are small."""
    write_dataset(tmp_path, rng, n_episodes=3)
    ds = open_dataset(tmp_path / "ours")
    poses = ds.absolute_pose(0)
    relative = A.to_relative_eef(poses)
    mats = A.rot6d_to_matrix(relative[:, 3:9])
    angles = np.arccos(np.clip((np.trace(mats, axis1=1, axis2=2) - 1) / 2, -1, 1))
    assert angles.max() < 0.5
    recovered = A.to_absolute(poses[0], relative)
    np.testing.assert_allclose(recovered, poses, atol=1e-9)


def test_force_torque_resolves_through_modality_json(tmp_path, rng):
    """Divergence 4: force/torque lives inside observation.state, and the
    reader finds it there via modality.json without a flag."""
    write_dataset(tmp_path, rng, n_episodes=3)
    ds = open_dataset(tmp_path / "ours")

    column, start, end = ds._force_torque_location()
    assert (column, start, end) == ("observation.state", 6, 12)

    ft = ds.force_torque(0)
    assert ft.shape[1] == 6
    # The synthetic episode ramps fz from 0 to 8 N.
    assert ft[0, 2] == pytest.approx(0.0, abs=0.2)
    assert ft[-1, 2] == pytest.approx(8.0, abs=0.2)


def test_modality_json_matches_the_written_columns(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=3)
    report = Mo.verify_modality_json(tmp_path / "ours")
    resolved = report["resolved"]
    assert resolved["state.joint_angles"] == "observation.state[0:6]"
    assert resolved["state.force_torque"] == "observation.state[6:12]"
    assert resolved["state.eef_pose"] == "observation.eef_pose[0:7]"
    assert resolved["action.eef_pose"] == "action[0:7]"
    assert resolved["video.ultrasound"] == "observation.images.ultrasound"


def test_modality_verification_catches_an_out_of_range_slice(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=3)
    path = tmp_path / "ours" / "meta" / "modality.json"
    doc = json.loads(path.read_text())
    doc["state"]["joint_angles"]["end"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(AssertionError, match="exceeds"):
        Mo.verify_modality_json(tmp_path / "ours")


def test_splits_survive_the_round_trip(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=10)
    ds = open_dataset(tmp_path / "ours")
    ranges = ds.split_ranges()
    assert set(ranges) == {"train", "val", "test"}
    assert sorted(np.concatenate(list(ranges.values())).tolist()) == list(range(10))

    report = ds.split_report()
    assert report["total_episodes"] == 10
    assert sum(v["episodes"] for v in report["splits"].values()) == 10
    assert abs(sum(v["fraction"] for v in report["splits"].values()) - 1.0) < 1e-9


def test_iter_samples_over_written_data(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=10)
    ds = open_dataset(tmp_path / "ours")
    samples = list(ds.iter_samples(split="test", stride=7))
    assert samples, "no evaluation samples from the written dataset"
    for s in samples:
        assert s.target.shape == (ds.cfg.horizon, A.RELATIVE_DIM)
        assert s.phase in ("approach", "contact_onset", "sweeping", "holding")
        assert s.sub_task
    # The force ramp means both contact and non-contact frames are present.
    assert len({s.phase for s in samples}) >= 2


def test_baselines_run_end_to_end_on_written_data(tmp_path, rng):
    from sonata_groot import baselines as B
    from sonata_groot import evaluate as E

    write_dataset(tmp_path, rng, n_episodes=10)
    ds = open_dataset(tmp_path / "ours")
    result = E.run_evaluation(
        ds, B.build_baselines(ds.cfg.horizon), split="test", stride=5
    )
    assert result.n_samples > 0
    assert result.accumulators["oracle"].overall.summary()["trans_mae_mm"] == 0.0
    assert "zero_delta" in result.table()


def test_stats_json_is_frame_weighted(tmp_path, rng):
    """Pooling by frame count, not averaging per-episode means. Getting this
    wrong shifts every normalisation by a small, invisible amount."""
    write_dataset(tmp_path, rng, n_episodes=6)
    stats = json.loads((tmp_path / "ours" / "meta" / "stats.json").read_text())
    per_episode = [
        json.loads(line)
        for line in (tmp_path / "ours" / "meta" / "episodes_stats.jsonl")
        .read_text().splitlines()
    ]
    counts = np.array([e["stats"]["action"]["count"][0] for e in per_episode], float)
    means = np.array([e["stats"]["action"]["mean"] for e in per_episode], float)
    expected = (counts[:, None] * means).sum(axis=0) / counts.sum()
    np.testing.assert_allclose(stats["action"]["mean"], expected, rtol=1e-9)
    assert stats["action"]["count"][0] == int(counts.sum())


def test_info_json_is_lerobot_v21(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=4)
    info = json.loads((tmp_path / "ours" / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert info["fps"] == 30
    assert info["data_path"].endswith("episode_{episode_index:06d}.parquet")
    assert "{video_key}" in info["video_path"]
    assert info["features"]["observation.state"]["shape"] == [12]
    assert info["features"]["action"]["shape"] == [7]
    assert info["features"]["observation.eef_pose"]["shape"] == [7]
    assert info["total_frames"] == sum(
        json.loads(line)["length"]
        for line in (tmp_path / "ours" / "meta" / "episodes.jsonl")
        .read_text().splitlines()
    )


def test_annotation_group_is_present_and_flagged(tmp_path, rng):
    """Divergence 7: written from the start, and documented as inert."""
    write_dataset(tmp_path, rng, n_episodes=3)
    doc = json.loads((tmp_path / "ours" / "meta" / "modality.json").read_text())
    assert set(doc["annotation"]) == {"text", "task", "sub_task"}
    assert doc["annotation"]["sub_task"]["original_key"] == "instruction.sub_task"


def test_sub_task_annotations_can_be_added_to_episodes_jsonl(tmp_path, rng):
    """`sub_task` only works as a language key once episodes.jsonl carries
    spans, because that is where the loader looks for it."""
    write_dataset(tmp_path, rng, n_episodes=4)
    root = tmp_path / "ours"

    dry = Mo.add_sub_task_annotations(root, dry_run=True)
    assert dry["updated"] == 4
    assert "sub_tasks" not in json.loads(
        (root / "meta" / "episodes.jsonl").read_text().splitlines()[0]
    )

    Mo.add_sub_task_annotations(root, dry_run=False)
    entry = json.loads((root / "meta" / "episodes.jsonl").read_text().splitlines()[0])
    assert entry["sub_tasks"] == [
        {"start": 0, "end": entry["length"], "text": "vessel 0 - forearm - transverse"}
    ]
    assert (root / "meta" / "episodes.jsonl.bak").exists()
