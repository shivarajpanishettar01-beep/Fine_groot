"""Error-analysis: recompute from a real recorded run and check it agrees.

The load-bearing test is ``reproduce_aggregate`` matching the saved
``<split>.json`` -- the same numbers, computed a second way from the arrays --
with the oracle method at exactly 0. That is the Phase 2 baseline-verification
wiring check in miniature.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas", reason="needs a written dataset")
pytest.importorskip("pyarrow", reason="needs a written dataset")

from sonata_groot import baselines as B
from sonata_groot import error_analysis as EA
from sonata_groot import evaluate as E

from test_writer import open_dataset, write_dataset


@pytest.fixture
def run(tmp_path, rng):
    write_dataset(tmp_path, rng, n_episodes=8)
    dataset = open_dataset(tmp_path / "ours")
    predictors = B.build_baselines(dataset.cfg.horizon)
    run_dir = tmp_path / "run"
    results = E.evaluate_all_splits(
        dataset, predictors, splits=["test"], stride=3, output_dir=run_dir,
        include_held_out=False,
    )
    results["test"].save(run_dir / "test.json")
    return run_dir, results["test"]


def test_reproduce_aggregate_matches_saved_table(run):
    run_dir, result = run
    published = result.to_dict()["methods"]
    for method in ("zero_delta", "copy_last", "oracle"):
        rep = EA.reproduce_aggregate(run_dir, "test", method)
        pub = published[method]["overall"]
        for key in ("trans_mae_mm", "rot_mae_deg", "endpoint_drift_mm",
                    "sign_agreement"):
            assert rep[key] == pytest.approx(pub[key], abs=1e-6), (
                f"{method}.{key}: {rep[key]} vs {pub[key]}"
            )


def test_oracle_reproduces_to_zero(run):
    run_dir, _ = run
    rep = EA.reproduce_aggregate(run_dir, "test", "oracle")
    assert rep["trans_mae_mm"] == 0.0
    assert rep["endpoint_drift_mm"] == 0.0


def test_horizon_curve_matches_per_step(run):
    run_dir, result = run
    hc = EA.horizon_curve(run_dir, "test", "copy_last")
    ps = result.to_dict()["methods"]["copy_last"]["per_step"]
    assert list(hc["step"]) == list(ps["step"])
    np.testing.assert_allclose(hc["trans_mae_mm"], ps["trans_mae_mm"], atol=1e-6)


def test_chunk_records_and_buckets(run):
    run_dir, _ = run
    df = EA.chunk_records(run_dir, "test", "copy_last")
    for col in ("episode_index", "t", "phase", "trans_mae_mm", "endpoint_mm",
                "err_x_mm", "true_path_mm"):
        assert col in df.columns
    buckets = EA.failure_buckets(df, metric="trans_mae_mm", group="chunk")
    names = [b.name for b in buckets]
    assert names == ["best_10pct", "median_band", "worst_10pct",
                     "worst_5pct", "worst_1pct"]
    # Worst bucket mean is at least the best bucket mean.
    assert buckets[-1].mean_metric >= buckets[0].mean_metric


def test_correlate_and_action_distribution(run):
    run_dir, _ = run
    df = EA.chunk_records(run_dir, "test", "copy_last")
    cor = EA.correlate(df)
    assert "axis_share" in cor and set(cor["axis_share"]) == {"x", "y", "z"}
    ad = EA.action_distribution(run_dir, "test")
    assert ad["n_steps"] > 0
    assert 0.0 <= ad["fraction_below_0.1mm"] <= 1.0
    assert ad["step_translation_mm"]["p99"] >= ad["step_translation_mm"]["p50"]
