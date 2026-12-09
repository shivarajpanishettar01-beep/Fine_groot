"""Per-episode result storage: write, then read back and check it matches.

Runs the full evaluation over a synthetic dataset produced by `writer.py`, so
these exercise the real path -- `evaluate_all_splits` -> `EpisodeRecorder` ->
disk -- rather than the recorder in isolation.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("pandas", reason="needs a written dataset")
pytest.importorskip("pyarrow", reason="needs a written dataset")

from sonata_groot import actions as A
from sonata_groot import baselines as B
from sonata_groot import evaluate as E
from sonata_groot import metrics as M
from sonata_groot import results as Rz

from test_writer import open_dataset, write_dataset


@pytest.fixture
def recorded(tmp_path, rng):
    """A full evaluation with per-episode recording, over 10 episodes."""
    write_dataset(tmp_path, rng, n_episodes=10)
    dataset = open_dataset(tmp_path / "ours")
    predictors = B.build_baselines(dataset.cfg.horizon)
    out = tmp_path / "results"
    results = E.evaluate_all_splits(
        dataset, predictors, splits=["test"], stride=3, output_dir=out
    )
    return dataset, results, out / "test"


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def test_split_directory_has_the_documented_layout(recorded):
    _, _, split_dir = recorded
    assert (split_dir / "manifest.json").exists()
    assert (split_dir / "episodes.csv").exists()
    assert (split_dir / "chunks.csv").exists()

    manifest = json.loads((split_dir / "manifest.json").read_text())
    assert manifest["n_episodes"] > 0
    assert manifest["n_chunks"] > 0
    assert manifest["methods"] == [
        "zero_delta", "copy_last", "constant_velocity", "oracle"
    ]

    for episode in manifest["episodes"]:
        directory = split_dir / "episodes" / f"episode_{episode:06d}"
        assert (directory / "meta.json").exists()
        assert (directory / "chunks.csv").exists()
        assert (directory / "arrays.npz").exists()


def test_every_scored_chunk_appears_once_per_method(recorded):
    _, results, split_dir = recorded
    rows = list(csv.DictReader((split_dir / "chunks.csv").open()))
    n_methods = len(results["test"].accumulators)
    assert len(rows) == results["test"].n_samples * n_methods

    keys = {(r["episode_index"], r["t"], r["method"]) for r in rows}
    assert len(keys) == len(rows), "duplicate (episode, chunk, method) rows"


def test_episode_meta_carries_the_instruction_and_source_paths(recorded):
    dataset, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    episode = manifest["episodes"][0]
    meta = json.loads(
        (split_dir / "episodes" / f"episode_{episode:06d}" / "meta.json").read_text()
    )

    assert meta["episode_index"] == episode
    assert meta["sub_task"]
    assert meta["phantom"] == "arm_phantom"
    assert meta["instruction"]["text"]
    assert meta["length"] > 0
    # Pointers to the source data, not copies of it.
    assert meta["parquet"].endswith(".parquet")
    assert set(meta["videos"]) == set(dataset.video_keys)
    assert "observation.images.ultrasound" in meta["videos"]["ultrasound"]
    assert sum(meta["phase_counts"].values()) == meta["n_chunks"]


# --------------------------------------------------------------------------
# The saved arrays are the same numbers the table was built from
# --------------------------------------------------------------------------


def test_saved_targets_match_the_dataset(recorded):
    dataset, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    episode = manifest["episodes"][0]

    loaded = Rz.load_episode(split_dir, episode)
    arrays = loaded["arrays"]
    poses = dataset.absolute_pose(episode)

    assert manifest["chunk_dim"] == A.RELATIVE_DIM
    assert arrays["target"].shape == (
        len(arrays["t"]), dataset.cfg.horizon, A.RELATIVE_DIM
    )
    for i, t in enumerate(arrays["t"]):
        expected = A.to_relative_chunk(poses, int(t), dataset.cfg.horizon)
        np.testing.assert_allclose(arrays["target"][i], expected, atol=1e-5)
        np.testing.assert_allclose(arrays["reference_pose"][i], poses[int(t)], atol=1e-5)


def test_oracle_predictions_are_saved_and_are_the_target(recorded):
    _, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    arrays = Rz.load_episode(split_dir, manifest["episodes"][0])["arrays"]
    np.testing.assert_allclose(arrays["pred_oracle"], arrays["target"], atol=0)
    assert "pred_zero_delta" in arrays
    assert "pred_copy_last" in arrays


def test_saved_arrays_reconstruct_absolute_poses(recorded):
    """The documented recipe in results.py's docstring actually works."""
    dataset, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    episode = manifest["episodes"][0]
    arrays = Rz.load_episode(split_dir, episode)["arrays"]
    poses = dataset.absolute_pose(episode)

    i, t = 2, int(arrays["t"][2])
    recovered = A.from_relative_chunk(
        arrays["pred_oracle"][i].astype(np.float64),
        arrays["reference_pose"][i].astype(np.float64),
    )
    expected = poses[t + 1 : t + 1 + dataset.cfg.horizon]
    np.testing.assert_allclose(recovered[:, 0:3], expected[:, 0:3], atol=1e-5)


def test_per_chunk_metrics_match_a_direct_recomputation(recorded):
    _, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    episode = manifest["episodes"][0]
    loaded = Rz.load_episode(split_dir, episode)
    arrays = loaded["arrays"]

    rows = [r for r in loaded["chunks"] if r["method"] == "copy_last"]
    for i, row in enumerate(rows):
        trans = M.translation_error_mm(
            arrays["pred_copy_last"][i].astype(np.float64),
            arrays["target"][i].astype(np.float64),
        )
        assert float(row["trans_mae_mm"]) == pytest.approx(np.mean(trans), rel=1e-4)
        assert float(row["trans_step1_mm"]) == pytest.approx(trans[0], rel=1e-4)
        assert float(row["trans_final_mm"]) == pytest.approx(trans[-1], rel=1e-4)
        assert float(row["endpoint_drift_mm"]) == pytest.approx(trans[-1], rel=1e-4)


def test_per_chunk_rows_aggregate_to_the_table(recorded):
    """The per-episode files and the printed table must be one pass, not two.

    If these ever disagree, the saved arrays are from a different set of frames
    than the number that was reported.
    """
    _, results, split_dir = recorded
    rows = list(csv.DictReader((split_dir / "chunks.csv").open()))
    for method, accumulator in results["test"].accumulators.items():
        mine = [r for r in rows if r["method"] == method]
        summary = accumulator.overall.summary()
        assert len(mine) == summary["n"]
        assert np.mean([float(r["trans_mae_mm"]) for r in mine]) == pytest.approx(
            summary["trans_mae_mm"], rel=1e-6
        )
        assert np.mean([float(r["rot_mae_deg"]) for r in mine]) == pytest.approx(
            summary["rot_mae_deg"], rel=1e-6
        )
        scored = sum(int(r["sign_scored"]) for r in mine)
        if scored:
            agree = sum(int(r["sign_agree"]) for r in mine)
            assert agree / scored == pytest.approx(summary["sign_agreement"], rel=1e-9)


def test_episodes_csv_covers_every_method_and_episode(recorded):
    _, _, split_dir = recorded
    manifest = json.loads((split_dir / "manifest.json").read_text())
    rows = list(csv.DictReader((split_dir / "episodes.csv").open()))
    assert len(rows) == manifest["n_episodes"] * len(manifest["methods"])
    assert {int(r["episode_index"]) for r in rows} == set(manifest["episodes"])
    for row in rows:
        if row["method"] == "oracle":
            assert float(row["trans_mae_mm"]) == 0.0
        assert int(row["n_chunks"]) > 0
        assert row["sub_task"]


# --------------------------------------------------------------------------
# Reading helpers
# --------------------------------------------------------------------------


def test_worst_episodes_is_sorted_and_bounded(recorded):
    _, _, split_dir = recorded
    rows = Rz.worst_episodes(split_dir, "copy_last", n=3)
    assert len(rows) <= 3
    values = [float(r["trans_mae_mm"]) for r in rows]
    assert values == sorted(values, reverse=True)


def test_worst_episodes_rejects_an_unknown_method(recorded):
    _, _, split_dir = recorded
    with pytest.raises(AssertionError, match="no rows for method"):
        Rz.worst_episodes(split_dir, "not_a_method")


def test_load_episode_rejects_an_unrecorded_episode(recorded):
    _, _, split_dir = recorded
    with pytest.raises(AssertionError, match="no recorded results"):
        Rz.load_episode(split_dir, 999999)


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------


def test_save_arrays_false_keeps_the_csvs(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=5)
    dataset = open_dataset(tmp_path / "ours")
    out = tmp_path / "slim"
    E.evaluate_all_splits(
        dataset, B.build_baselines(dataset.cfg.horizon),
        splits=["test"], stride=5, output_dir=out, save_arrays=False,
    )
    split_dir = out / "test"
    manifest = json.loads((split_dir / "manifest.json").read_text())
    assert manifest["arrays_saved"] is False
    assert manifest["array_keys"] == []
    for episode in manifest["episodes"]:
        directory = split_dir / "episodes" / f"episode_{episode:06d}"
        assert (directory / "chunks.csv").exists()
        assert not (directory / "arrays.npz").exists()


def test_no_output_dir_means_no_recording(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=5)
    dataset = open_dataset(tmp_path / "ours")
    results = E.evaluate_all_splits(
        dataset, B.build_baselines(dataset.cfg.horizon), splits=["test"], stride=5
    )
    assert results["test"].n_samples > 0
    assert not (tmp_path / "results").exists()


def test_recorder_rejects_a_missing_prediction(tmp_path):
    recorder = Rz.EpisodeRecorder(tmp_path / "r", ["a", "b"], horizon=4)  # noqa: E501

    class _Sample:
        episode_index, t = 0, 0
        target = np.zeros((4, 9))
        reference_pose = np.zeros(6)
        force_magnitude, speed_mm_s = 0.0, 0.0
        phase, split, sub_task = "holding", "test", "x"

    with pytest.raises(AssertionError, match="no prediction from"):
        recorder.add(_Sample(), {"a": np.zeros((4, 9))})


# --- intervals --------------------------------------------------------------
#
# The chunk-weighted split mean carried a 95% interval of ~+/-48% of its value
# while being used to adjudicate 2-6% differences, and produced a false
# conclusion three times (E9, V1, V2). These pin the interval machinery and,
# more importantly, the paired/unpaired distinction that is the actual fix.


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 2.0, size=200)
    ci = Rz.bootstrap_ci(x, seed=0)
    assert ci["n"] == 200
    assert ci["lo"] < ci["mean"] < ci["hi"]
    # a tight sample should give a narrow interval
    assert ci["half_width_pct"] < 10.0


def test_bootstrap_ci_is_deterministic_for_a_seed():
    """Same seed, same answer -- an eval number must be reproducible."""
    x = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0]
    assert Rz.bootstrap_ci(x, seed=3) == Rz.bootstrap_ci(x, seed=3)


def test_bootstrap_is_converged_at_the_default_draw_count():
    """Two seeds must agree at n_boot=10k, and visibly differ at n_boot=50.

    This is the check that the default is large enough to be a measurement
    rather than a sample of its own noise. If seeds disagree at the default,
    the interval is reporting the bootstrap's variance, not the data's.
    """
    x = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0]
    assert Rz.bootstrap_ci(x, seed=3) == Rz.bootstrap_ci(x, seed=4)
    noisy_a = Rz.bootstrap_ci(x, seed=3, n_boot=50)
    noisy_b = Rz.bootstrap_ci(x, seed=4, n_boot=50)
    assert noisy_a != noisy_b


def test_bootstrap_ci_survives_degenerate_input():
    """An eval must not crash on an empty or single-episode split."""
    assert Rz.bootstrap_ci([])["n"] == 0
    assert Rz.bootstrap_ci([3.0])["n"] == 1
    assert Rz.bootstrap_ci([1.0, float("nan"), 3.0])["n"] == 2


def test_wider_spread_gives_a_wider_interval():
    rng = np.random.default_rng(1)
    tight = Rz.bootstrap_ci(rng.normal(10.0, 0.5, size=80), seed=0)
    wide = Rz.bootstrap_ci(rng.normal(10.0, 5.0, size=80), seed=0)
    assert wide["half_width_pct"] > tight["half_width_pct"]


def test_paired_resolves_what_unpaired_cannot():
    """The project's own lesson, as a test.

    Two arms scored on the same episodes, differing by ~4.5%, with the
    per-episode spread this dataset actually has. The unpaired intervals
    overlap heavily; the paired difference excludes zero. Reporting the
    unpaired comparison is what made 'V2 wins validation decisively' out of
    p = 0.513.
    """
    rng = np.random.default_rng(7)
    a = rng.lognormal(mean=np.log(9.7), sigma=0.7, size=84)
    b = a * 0.955 + rng.normal(0, 0.35, size=84)

    ca, cb = Rz.bootstrap_ci(a, seed=0), Rz.bootstrap_ci(b, seed=0)
    overlap = not (ca["hi"] < cb["lo"] or cb["hi"] < ca["lo"])
    assert overlap, "unpaired intervals should overlap at this effect size"

    paired = Rz.bootstrap_paired_ci(a, b, seed=0)
    assert paired["excludes_zero"] is True
    assert paired["lo"] > 0


def test_paired_ci_requires_matching_lengths():
    with pytest.raises(AssertionError):
        Rz.bootstrap_paired_ci([1.0, 2.0, 3.0], [1.0, 2.0])


def test_paired_ci_on_identical_arms_includes_zero():
    x = [1.0, 4.0, 2.0, 7.0, 3.0, 5.0]
    out = Rz.bootstrap_paired_ci(x, x, seed=0)
    assert out["mean_diff"] == 0.0
    assert out["excludes_zero"] is False
