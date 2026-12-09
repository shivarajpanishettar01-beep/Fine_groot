"""Real-data tests. Workstation only -- every test here is `needs_data`.

`scripts/verify_dataset.py` runs the same assertions as a standalone check
before anything else touches the data. These are here so that a regression in
`dataset.py` is caught by the suite rather than by a training run.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import metrics as M
from sonata_groot.dataset import SonataDataset, load_dataset_config, video_info


pytestmark = pytest.mark.needs_data


@pytest.fixture(scope="module")
def dataset(dataset_root):
    cfg = load_dataset_config()
    cfg.root = str(dataset_root)
    return SonataDataset(cfg)


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def test_video_keys_resolve_to_full_feature_keys(dataset):
    """The failure that started this: video directories are named after the
    full feature key, so a substring filter matches nothing and the pipeline
    finishes successfully with no data."""
    keys = dataset.video_keys
    assert set(keys) == set(dataset.cfg.streams)
    for short, full in keys.items():
        assert full == f"observation.images.{short}"
        assert full in dataset.info["features"]

    path = dataset.video_path(dataset.episode_indices()[0], "ultrasound")
    assert "observation.images.ultrasound" in str(path)
    assert path.exists(), f"resolved video path does not exist: {path}"


def test_dataset_is_lerobot_v21_at_30hz(dataset):
    assert dataset.info["codebase_version"].startswith("v2")
    assert float(dataset.info["fps"]) == 30.0


def test_streams_are_480x640_av1(dataset):
    ep = int(dataset.episode_indices()[0])
    for stream in dataset.video_keys:
        info = video_info(dataset.video_path(ep, stream))
        assert (info["height"], info["width"]) == (480, 640), info
        assert info["codec"] == "av1", (
            f"{stream} is {info['codec']}, not av1 -- the decode path assumes "
            f"AV1 and ffmpeg"
        )


# --------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------


def test_arm_filter_matches_all_three_spellings(dataset):
    report = dataset.load_report()
    seen = report["phantom_values_seen"]
    arm_like = {k: v for k, v in seen.items() if "arm" in k.lower()}
    assert len(arm_like) >= 1, seen

    # If more than one spelling exists in this subset, all of them must have
    # been matched -- matching only `arm_phantom` drops roughly half.
    matched = {v.lower() for v in report["phantom_values_requested"]}
    unmatched = {k for k in arm_like if k.strip().lower() not in matched}
    assert not unmatched, (
        f"arm-like phantom values not in the filter: {unmatched}. Add them to "
        f"configs/dataset.yaml:phantom_values."
    )
    assert report["episodes_kept"] > 0


def test_bogus_centre_frequencies_are_excluded(dataset):
    """0.2 MHz on a 6.7-8.4 MHz linear array is an unset default."""
    for ep in dataset.episode_indices()[:100]:
        params = dataset.acquisition_params(int(ep))
        assert params["center_freq_mhz"] >= dataset.cfg.min_centre_freq_mhz, (
            f"episode {ep} passed the filter with "
            f"{params['center_freq_mhz']} MHz"
        )
    report = dataset.load_report()
    print(f"dropped {report['dropped_low_centre_freq']} episodes on frequency")


def test_load_report_is_not_silently_empty(dataset):
    report = dataset.load_report()
    assert report["episodes_kept"] > 0
    assert report["episodes_kept"] <= report["episodes_in_metadata"]
    print(report)


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_episodes", [10])
def test_frame_count_equals_row_count(dataset, n_episodes):
    """One parquet row is one frame in every stream. Asserted, not warned."""
    for ep in dataset.episode_indices()[:n_episodes]:
        counts = dataset.assert_frame_counts(int(ep))
        assert len(set(counts.values())) == 1, counts


def test_action_column_is_six_wide_euler(dataset):
    for ep in dataset.episode_indices()[:20]:
        poses = dataset.absolute_pose(int(ep))
        assert poses.shape[1] == 6
        assert np.all(np.isfinite(poses))
        assert np.abs(poses[:, 3:6]).max() <= np.pi + 1e-6, (
            "rotation columns are outside [-pi, pi]; they may not be Euler"
        )


def test_sonata_has_no_measured_pose_column(dataset):
    """The state leak, asserted as a property of the data rather than assumed.

    SonATA has no separate measured-pose column: `modality.json` builds
    `state.eef_pose` out of the `action` column, so state and target are the
    same numbers at the same timestep. That is why this study is vision-only.
    """
    assert not dataset.has_measured_pose()
    modality = dataset.modality_meta()
    if modality:
        assert modality["state"]["eef_pose"]["original_key"] == "action"


def test_timestamps_are_a_uniform_30hz_grid(dataset):
    """Uniform to within float32 storage precision.

    `timestamp` is float32 in info.json. At t = 20 s one ulp is 1.9e-6 s, so
    differencing two stored timestamps carries up to ~4e-6 s of quantisation
    noise no matter how perfect the underlying grid was -- a *synthetic* perfect
    30 Hz grid round-tripped through float32 already shows dt std ~5e-7 s.

    The tolerance is therefore derived from the episode's own duration rather
    than fixed. A fixed 1e-6 bound fails on long episodes purely because they
    reach larger timestamps, which says nothing about the clock.
    """
    for ep in dataset.episode_indices()[:20]:
        df = dataset.frame_table(int(ep), columns=["timestamp"])
        t = np.asarray(df["timestamp"], dtype=np.float64).ravel()
        dt = np.diff(t)

        quantum = float(np.spacing(np.float32(max(t[-1], 1.0))))
        tolerance = max(4.0 * quantum, 1e-7)

        np.testing.assert_allclose(dt, 1.0 / 30.0, atol=max(tolerance, 1e-6))
        assert dt.std() < tolerance, (
            f"episode {ep} timestamp jitter is {dt.std():.2e} s against a "
            f"float32 quantum of {quantum:.2e} s over {t[-1]:.1f} s. That is "
            f"real clock jitter, not storage precision -- the data was supposed "
            f"to be resampled onto a uniform grid offline."
        )


def test_force_torque_is_plausible(dataset):
    """Arm contact force: |F| median 6.48 N, p99 15.8 N."""
    magnitudes = []
    for ep in dataset.episode_indices()[:30]:
        ft = dataset.force_torque(int(ep))
        assert ft.shape[0] == dataset.absolute_pose(int(ep)).shape[0]
        magnitudes.append(np.linalg.norm(ft[:, 0:3], axis=1))
    all_f = np.concatenate(magnitudes)
    assert 0.0 <= np.median(all_f) < 40.0, np.median(all_f)
    print(
        f"|F| median {np.median(all_f):.2f} N, "
        f"p99 {np.percentile(all_f, 99):.2f} N"
    )


def test_probe_motion_is_sub_millimetre_per_step(dataset):
    """Sub-millimetre per 30 Hz step -- measured median 0.354 mm, 10.6 mm/s.
    The whole reason `copy_last` is a strong baseline."""
    steps = []
    for ep in dataset.episode_indices()[:30]:
        poses = dataset.absolute_pose(int(ep))
        steps.append(np.linalg.norm(np.diff(poses[:, 0:3], axis=0), axis=1) * 1000.0)
    all_steps = np.concatenate(steps)
    median = float(np.median(all_steps))
    print(f"median per-step motion {median:.4f} mm ({median * 30:.2f} mm/s)")
    assert 0.0 < median < 5.0, median


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


def test_split_report_is_printed_not_resplit(dataset):
    """SonATA's split covers three phantoms; restricting to arm does not
    preserve 70/10/20. We report what we got and do not re-split."""
    report = dataset.split_report()
    assert report["total_episodes"] > 0
    for name, block in report["splits"].items():
        print(
            f"{name:>12}: {block['episodes']:>5} episodes "
            f"({block['fraction']:.1%}), {block['frames']:>7} frames, "
            f"{block['n_distinct_sub_tasks']} sub-tasks"
        )
    assert set(report["splits"]) & {"train", "val", "test"}
    assert sum(b["episodes"] for b in report["splits"].values()) == report["total_episodes"]


def test_splits_do_not_overlap(dataset):
    ranges = dataset.split_ranges()
    seen: set[int] = set()
    for name, idx in ranges.items():
        overlap = seen & set(idx.tolist())
        assert not overlap, f"split {name} overlaps an earlier split"
        seen |= set(idx.tolist())


def test_held_out_instruction_split(dataset):
    held = dataset.held_out_instruction_episodes()
    test_eps = dataset.episode_indices("test")
    assert set(held.tolist()) <= set(test_eps.tolist())
    print(
        f"held-out instructions: {len(held)} of {len(test_eps)} test episodes"
    )
    if len(held) == 0:
        pytest.skip(
            "every test-split sub_task also occurs in training -- report this, "
            "it means the second evaluation split is not available"
        )
    by_key = Counter(
        e.sub_task for e in dataset.episodes() if e.index in set(held.tolist())
    )
    print(f"held-out sub-tasks: {dict(by_key.most_common(5))}")


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------


def test_iter_samples_shapes_and_phases(dataset):
    samples = []
    for i, sample in enumerate(dataset.iter_samples(split="test", stride=50)):
        samples.append(sample)
        if i >= 500:
            break
    assert samples

    for s in samples:
        assert s.target.shape == (dataset.cfg.horizon, A.RELATIVE_DIM)
        assert np.all(np.isfinite(s.target))
        assert s.phase in M.PHASES
        assert s.history_poses.shape[1] == 6

    phases = Counter(s.phase for s in samples)
    print(f"phase distribution over {len(samples)} samples: {dict(phases)}")
    assert len(phases) >= 2, (
        "only one phase present -- the contact threshold or the speed "
        "threshold is wrong for this data"
    )


def test_targets_are_relative_not_absolute(dataset):
    """A reference-relative chunk starts near zero. If these were absolute base
    frame poses the first row would be metres from the origin."""
    sample = next(dataset.iter_samples(split="test", stride=200))
    first_step_mm = np.linalg.norm(sample.target[0, 0:3]) * 1000.0
    assert first_step_mm < 50.0, (
        f"first chunk step is {first_step_mm:.1f} mm; targets look absolute"
    )


def test_video_decodes_to_real_frames(dataset):
    """An AV1 decode failure that returns black frames is worse than a crash.

    Two frames from different points in the episode must differ; a decoder that
    silently yields the first frame repeatedly, or zeros, fails here.
    """
    from sonata_groot.dataset import extract_frames

    ep = int(dataset.episode_indices()[0])
    n = dataset.absolute_pose(ep).shape[0]
    for stream in dataset.video_keys:
        frames = extract_frames(
            dataset.video_path(ep, stream), [0, min(n - 1, 40)]
        )
        assert frames.shape == (2, 480, 640, 3)
        assert frames.dtype == np.uint8
        assert frames.max() > 0, f"{stream} decoded to all zeros"
        assert not np.array_equal(frames[0], frames[1]), (
            f"{stream}: two different frame indices decoded identically -- the "
            f"backend is probably returning frame 0 for every request"
        )
