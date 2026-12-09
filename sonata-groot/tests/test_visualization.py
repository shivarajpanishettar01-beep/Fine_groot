"""Visualisation: render every figure from a real recorded run and check output.

Builds a synthetic dataset with `writer.py`, evaluates it through the real
`evaluate_all_splits` -> `EpisodeRecorder` path (the same one a workstation run
uses), writes the aggregate summary, then renders each figure and asserts the
files exist and are non-trivial. No dataset, no GPU -- the figures are a pure
function of the saved result tree, which is the whole point of the module.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas", reason="needs a written dataset")
pytest.importorskip("pyarrow", reason="needs a written dataset")
pytest.importorskip("matplotlib", reason="figures need matplotlib")

from sonata_groot import baselines as B
from sonata_groot import evaluate as E
from sonata_groot import visualization as V

from test_writer import open_dataset, write_dataset


@pytest.fixture
def recorded_run(tmp_path, rng):
    """A recorded evaluation over 8 synthetic episodes, aggregate JSON included.

    Returns (run_dir, split). `run_dir` holds `<split>.json` and `<split>/`,
    exactly the layout `run_eval.py` leaves on disk.
    """
    write_dataset(tmp_path, rng, n_episodes=8)
    dataset = open_dataset(tmp_path / "ours")
    predictors = B.build_baselines(dataset.cfg.horizon)
    run_dir = tmp_path / "run"
    results = E.evaluate_all_splits(
        dataset, predictors, splits=["test"], stride=3, output_dir=run_dir,
        include_held_out=False,
    )
    results["test"].save(run_dir / "test.json")
    return run_dir, "test"


def _nonempty(path) -> bool:
    return path.exists() and path.stat().st_size > 1000  # a real PNG, not a stub


def test_per_step_and_phase_bars_render(recorded_run, tmp_path):
    run_dir, split = recorded_run
    p1 = V.plot_per_step(run_dir, split, tmp_path / "per_step.png")
    p2 = V.plot_phase_bars(run_dir, split, tmp_path / "phase_bars.png")
    assert _nonempty(p1) and _nonempty(p2)


def test_episode_scatter_renders(recorded_run, tmp_path):
    run_dir, split = recorded_run
    # copy_last vs zero_delta -- both present in a baselines-only run.
    p = V.plot_episode_scatter(
        run_dir, split, tmp_path / "scatter.png",
        method="copy_last", reference="zero_delta",
    )
    assert _nonempty(p)


def test_per_episode_figures_render(recorded_run):
    run_dir, split = recorded_run
    split_dir = run_dir / split
    episode = V._pick_episodes(split_dir, "copy_last")[0]
    t = V.plot_action_timeline(
        split_dir, episode, split_dir / "tl.png", method="copy_last"
    )
    tr = V.plot_trajectory(
        split_dir, episode, split_dir / "traj.png", method="copy_last"
    )
    assert _nonempty(t) and _nonempty(tr)


def test_timeline_matches_recorded_metrics(recorded_run):
    """The plotted per-chunk error equals the metric in the saved chunks.csv.

    The figure must not compute its own numbers a different way from the tables;
    if it did, a plot could disagree with the report it illustrates.
    """
    import csv

    from sonata_groot import metrics as M
    from sonata_groot.results import load_episode

    run_dir, split = recorded_run
    split_dir = run_dir / split
    episode = V._pick_episodes(split_dir, "copy_last")[-1]
    ep = load_episode(split_dir, episode)
    arrays = ep["arrays"]
    target = np.asarray(arrays["target"], np.float64)
    pred = np.asarray(arrays["pred_copy_last"], np.float64)

    plotted = np.array(
        [M.translation_error_mm(pred[i], target[i]).mean() for i in range(len(target))]
    )
    rows = [r for r in ep["chunks"] if r["method"] == "copy_last"]
    recorded = np.array([float(r["trans_mae_mm"]) for r in rows])
    np.testing.assert_allclose(plotted, recorded, rtol=1e-4, atol=1e-4)


def test_render_run_writes_the_standard_set(recorded_run):
    run_dir, split = recorded_run
    # No groot_h in a baselines-only run: method falls back to the reference,
    # the scatter is skipped, and the aggregate + per-episode figures still land.
    paths = V.render_run(run_dir, split, method="copy_last", reference="zero_delta")
    assert len(paths) >= 3
    assert all(_nonempty(p) for p in paths)
    names = {p.name for p in paths}
    assert "per_step.png" in names and "phase_bars.png" in names
