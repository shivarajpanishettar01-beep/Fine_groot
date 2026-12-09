"""Tests for the action-level diagnostics: magnitude fit, ratio, direction.

These are the numbers every refinement experiment is judged on (Phase 0.5 of
the plan), so they get the same treatment as the error measures: a known input
with a hand-computed answer, and a check that they aggregate over a streaming
pass exactly as a single batch computation would.

The distinction the diagnostics exist to draw -- a prediction can point the
right way (high correlation, high cosine) while being the wrong size (slope and
ratio below 1) -- is asserted directly, because that split is the entire reason
the audit's scalar MAE was misleading.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import metrics as M


def _identity_rot6d(horizon: int) -> np.ndarray:
    return np.tile(np.array([1.0, 0, 0, 0, 1.0, 0]), (horizon, 1))


def _chunk(xyz_mm: np.ndarray) -> np.ndarray:
    """A reference-relative chunk from an (H, 3) translation in millimetres."""
    horizon = xyz_mm.shape[0]
    return np.concatenate([xyz_mm / M.M_TO_MM, _identity_rot6d(horizon)], axis=1)


# -- per-axis magnitude fit ------------------------------------------------


def test_slope_recovers_a_pure_per_axis_scaling(rng):
    true_xyz = rng.normal(0.0, 1.0, (50, 3))
    scale = np.array([0.80, 0.80, 0.50])
    pred_xyz = true_xyz * scale

    acc = M.ChunkMetrics(50)
    acc.update(_chunk(pred_xyz), _chunk(true_xyz), phase="sweeping")
    fit = acc.diagnostics()["axis_fit"]

    assert fit["x"]["slope"] == pytest.approx(0.80, abs=1e-6)
    assert fit["y"]["slope"] == pytest.approx(0.80, abs=1e-6)
    assert fit["z"]["slope"] == pytest.approx(0.50, abs=1e-6)


def test_pearson_r_is_one_for_a_pure_scaling_even_when_slope_is_not(rng):
    """Direction can be perfect while scale is wrong. That split is the point."""
    true_xyz = rng.normal(0.0, 1.0, (50, 3))
    pred_xyz = true_xyz * 0.5   # half the size, identical direction

    acc = M.ChunkMetrics(50)
    acc.update(_chunk(pred_xyz), _chunk(true_xyz), phase="sweeping")
    fit = acc.diagnostics()["axis_fit"]

    for ax in ("x", "y", "z"):
        assert fit[ax]["pearson_r"] == pytest.approx(1.0, abs=1e-9)
        assert fit[ax]["slope"] == pytest.approx(0.5, abs=1e-6)


def test_slope_is_through_the_origin_not_the_mean():
    """A constant offset with unit gain is slope 1, not slope < 1.

    Through-origin slope answers "does a true step of size s produce a predicted
    step of size s", which is the physical question. A with-intercept fit would
    absorb a systematic bias into the intercept and report a misleadingly clean
    slope.
    """
    true_xyz = np.zeros((50, 3))
    true_xyz[:, 0] = np.linspace(1.0, 5.0, 50)
    pred_xyz = true_xyz.copy()
    pred_xyz[:, 0] += 2.0   # constant +2 mm offset, unit gain

    acc = M.ChunkMetrics(50)
    acc.update(_chunk(pred_xyz), _chunk(true_xyz), phase="sweeping")
    slope = acc.diagnostics()["axis_fit"]["x"]["slope"]

    # sum(t*p)/sum(t*t) with p = t + 2 is 1 + 2*mean(t)/mean(t^2) > 1.
    assert slope > 1.0


# -- magnitude ratio -------------------------------------------------------


def test_magnitude_ratio_below_one_for_damping_above_one_for_overshoot(rng):
    true_xyz = rng.normal(0.0, 1.0, (50, 3))

    damp = M.ChunkMetrics(50)
    damp.update(_chunk(true_xyz * 0.75), _chunk(true_xyz), phase="sweeping")
    assert damp.diagnostics()["overall"]["magnitude_ratio"] == pytest.approx(0.75, abs=1e-6)

    over = M.ChunkMetrics(50)
    over.update(_chunk(true_xyz * 1.19), _chunk(true_xyz), phase="contact_onset")
    assert over.diagnostics()["overall"]["magnitude_ratio"] == pytest.approx(1.19, abs=1e-6)


def test_magnitude_ratio_is_reported_per_phase(rng):
    true_xyz = rng.normal(0.0, 1.0, (50, 3))
    acc = M.ChunkMetrics(50)
    acc.update(_chunk(true_xyz * 0.7), _chunk(true_xyz), phase="sweeping")
    acc.update(_chunk(true_xyz * 1.2), _chunk(true_xyz), phase="contact_onset")

    by_phase = acc.diagnostics()["by_phase"]
    assert by_phase["sweeping"]["magnitude_ratio"] == pytest.approx(0.7, abs=1e-6)
    assert by_phase["contact_onset"]["magnitude_ratio"] == pytest.approx(1.2, abs=1e-6)


# -- direction cosine ------------------------------------------------------


def test_direction_cosine_is_one_when_aligned_and_zero_when_orthogonal():
    horizon = 50
    true_xyz = np.zeros((horizon, 3))
    true_xyz[:, 0] = 1.0            # all motion along +x, well above deadband

    aligned = M.ChunkMetrics(horizon)
    aligned.update(_chunk(true_xyz * 0.3), _chunk(true_xyz), phase="sweeping")
    assert aligned.diagnostics()["overall"]["direction_cosine"] == pytest.approx(1.0, abs=1e-9)

    pred_xyz = np.zeros((horizon, 3))
    pred_xyz[:, 1] = 1.0           # motion along +y instead
    ortho = M.ChunkMetrics(horizon)
    ortho.update(_chunk(pred_xyz), _chunk(true_xyz), phase="sweeping")
    assert ortho.diagnostics()["overall"]["direction_cosine"] == pytest.approx(0.0, abs=1e-9)


def test_direction_cosine_skips_steps_below_the_deadband():
    """A true step smaller than the deadband has no defined direction."""
    horizon = 4
    true_xyz = np.zeros((horizon, 3))
    true_xyz[:, 0] = [1.0, 0.0, 1.0, 0.0]   # two moving steps, two still

    result = M.magnitude_and_direction(
        _chunk(true_xyz), _chunk(true_xyz), deadband_mm=0.1
    )
    assert result["cos_n"] == 2          # only the two supra-deadband steps
    assert result["mag_n"] == horizon    # magnitude counts every step


def test_zero_prediction_has_zero_ratio_and_undefined_direction():
    true_xyz = np.zeros((50, 3))
    true_xyz[:, 0] = 1.0
    zero = np.zeros_like(true_xyz)

    acc = M.ChunkMetrics(50)
    acc.update(_chunk(zero), _chunk(true_xyz), phase="sweeping")
    overall = acc.diagnostics()["overall"]
    assert overall["magnitude_ratio"] == pytest.approx(0.0)
    assert np.isnan(overall["direction_cosine"])   # no scored direction


# -- streaming aggregation -------------------------------------------------


def test_diagnostics_pool_over_chunks_not_mean_of_means(rng):
    """A 50-step chunk and a 50-step chunk of different scale must pool by step.

    The ratio is one summed length over another, so feeding two chunks streams
    to the same answer as concatenating them and computing once.
    """
    a_true = rng.normal(0.0, 1.0, (50, 3))
    b_true = rng.normal(0.0, 3.0, (50, 3))   # larger motion
    a_pred = a_true * 0.6
    b_pred = b_true * 0.9

    acc = M.ChunkMetrics(50)
    acc.update(_chunk(a_pred), _chunk(a_true), phase="sweeping")
    acc.update(_chunk(b_pred), _chunk(b_true), phase="sweeping")
    streamed = acc.diagnostics()["overall"]["magnitude_ratio"]

    pred_len = (np.linalg.norm(a_pred, axis=1).sum()
                + np.linalg.norm(b_pred, axis=1).sum())
    true_len = (np.linalg.norm(a_true, axis=1).sum()
                + np.linalg.norm(b_true, axis=1).sum())
    assert streamed == pytest.approx(pred_len / true_len, rel=1e-9)


def test_summary_and_format_carry_the_diagnostics(rng):
    true_xyz = rng.normal(0.0, 1.0, (50, 3))
    acc = M.ChunkMetrics(50)
    acc.update(_chunk(true_xyz * 0.75), _chunk(true_xyz), phase="sweeping")

    summary = acc.summary()
    assert "diagnostics" in summary
    assert "magnitude_ratio" in summary["diagnostics"]["overall"]

    text = M.format_diagnostics(acc.diagnostics(), name="groot_h")
    assert "per-axis magnitude fit" in text
    assert "mag_ratio" in text
