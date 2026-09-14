"""Loop guards: the accumulator deadband and the overrun watchdog.

Sized from the measured latency distribution (n=12: median 94.1 ms, p95
484.2 ms, max 783.0 ms) and the measured rig holding-phase error (0.236 mm).
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot.runtime import (ChunkExecutor, Command, guarded_chunk,
                                  hold_deadband)
from sonata_groot.safety import EnvelopeLimits, apply_envelope


def _cumulative(steps):
    a = np.zeros((len(steps), 3))
    a[:, 2] = np.cumsum(steps)
    return a


# --------------------------------------------------------------------------
# deadband
# --------------------------------------------------------------------------

def test_position_jitter_around_a_fixed_point_is_flattened_to_exactly_still():
    """A stationary probe: predicted POSITION wobbles about one point.

    Note this is noise in the cumulative column, not in the increments -- which
    is what "the probe should be still" actually means.
    """
    rng = np.random.default_rng(0)
    chunk = np.zeros((32, 3))
    chunk[:, 2] = rng.normal(0.0, 0.04, 32)
    out = hold_deadband(chunk, threshold_mm=0.15)
    assert np.abs(out).max() == 0.0, "stationary probe must be commanded still"


def test_a_random_walk_in_the_increments_is_real_drift_and_is_not_suppressed():
    """Zero-mean INCREMENTS integrate to a random walk that genuinely travels.

    32 steps at sigma=0.04 mm wander ~0.04*sqrt(32) = 0.23 mm. That is real
    displacement, and suppressing it would mean the deadband deletes slow drift
    -- exactly the failure the accumulator design exists to avoid. One
    quantised move is the correct output.
    """
    rng = np.random.default_rng(0)
    out = hold_deadband(_cumulative(rng.normal(0.0, 0.04, 32)), threshold_mm=0.15)
    moved = np.abs(out[:, 2]).max()
    assert 0.15 <= moved < 0.35, f"expected one quantised move, got {moved:.3f}"


def test_sustained_slow_motion_survives_quantised():
    """The case a naive per-step filter would silently delete.

    0.05 mm/step at 18 Hz is 0.9 mm/s -- a real sweep speed. Total travel must
    be preserved to within one quantisation step.
    """
    out = hold_deadband(_cumulative(np.full(16, 0.05)), threshold_mm=0.15)
    assert out[:, 2].max() == pytest.approx(0.8, abs=0.2)
    assert len(np.unique(out[:, 2])) > 1, "a real sweep must not be frozen"


def test_fast_motion_is_untouched():
    c = _cumulative(np.full(16, 0.9))
    assert np.allclose(hold_deadband(c, threshold_mm=0.15), c)


def test_rotation_columns_pass_through():
    c = np.zeros((4, 9))
    c[:, 3:] = 0.5
    assert np.allclose(hold_deadband(c)[:, 3:], 0.5)


def test_zero_threshold_is_identity():
    c = _cumulative(np.full(8, 0.01))
    assert np.allclose(hold_deadband(c, threshold_mm=0.0), c)


# --------------------------------------------------------------------------
# watchdog
# --------------------------------------------------------------------------

def test_holds_before_any_chunk_arrives():
    e = ChunkExecutor(dt_s=1 / 18)
    cmd = e.command(0.0)
    assert cmd.holding and np.allclose(cmd.xyz_mm, 0.0)


def test_measured_p95_latency_overruns_a_16_step_chunk_and_is_caught():
    """16 steps at 18 Hz is 889 ms. The measured max forward is 783 ms.

    A chunk submitted at t=0 is exhausted at 0.889 s; if the next prediction
    started at 0.6 s and took the p95 484 ms it arrives at 1.084 s, leaving a
    195 ms gap. Those ticks must hold the last pose, not extrapolate.
    """
    e = ChunkExecutor(dt_s=1 / 18)
    e.submit(_cumulative(np.full(16, 0.3)), now_s=0.0)
    assert e.command(0.5).kind == "move"
    last = e.command(0.85).xyz_mm.copy()

    gap = e.command(1.0)
    assert gap.holding and "exhausted" in gap.reason
    assert np.allclose(gap.xyz_mm, last), "hold means the LAST pose, not zero"
    assert e.stats["overrun_ticks"] == 1


def test_backwards_clock_does_not_replay_the_end_of_the_chunk():
    e = ChunkExecutor(dt_s=1 / 18)
    e.submit(_cumulative(np.full(16, 0.3)), now_s=10.0)
    assert e.command(9.5).step == 0


def test_forced_hold_discards_the_chunk():
    e = ChunkExecutor(dt_s=1 / 18)
    e.submit(_cumulative(np.full(16, 0.3)), now_s=0.0)
    e.command(0.0)
    assert e.hold("operator override").holding
    assert e.command(0.1).holding, "a discarded chunk must not resume"


# --------------------------------------------------------------------------
# the stack
# --------------------------------------------------------------------------

# The real blow-up from clp-3 t=220 (holding phase), cumulative z in mm.
CLP3_T220_Z = [2.05, 3.59, 5.12, 6.74, 8.30, 9.87, 11.60, 13.34,
               15.10, 16.95, 18.70, 20.41, 22.80, 25.21, 26.70, 28.16]


def test_uncoupled_probe_discards_the_chunk_before_anything_else():
    out, rep = guarded_chunk(_cumulative(np.full(16, 0.3)), force_n=3.0,
                             coupled=False, envelope=apply_envelope)
    assert rep["held"] and np.allclose(out, 0.0)
    assert "envelope" not in rep, "a chunk from noise is not worth bounding"


def test_the_real_blowup_is_still_bounded_through_the_stack():
    c = np.zeros((16, 3))
    c[:, 2] = CLP3_T220_Z
    out, rep = guarded_chunk(c, force_n=3.2, envelope=apply_envelope)
    assert np.abs(out[:, 2]).max() <= EnvelopeLimits().z_chunk_mm + 1e-9
    assert rep["envelope"]["clamped"]


def test_force_stop_halts_and_reports():
    out, rep = guarded_chunk(_cumulative(np.full(16, 0.3)), force_n=99.0,
                             envelope=apply_envelope)
    assert rep["held"] and np.allclose(out, 0.0)


# --------------------------------------------------------------------------
# replanning -- the executed-error table is the whole reason this exists
# --------------------------------------------------------------------------

def test_chunk_is_spent_at_replan_every_not_at_its_horizon():
    """Steps past `replan_every` are the inaccurate ones; they must not run.

    Measured on held-out data: mean error over steps 1-5 is 1.38 mm, over the
    whole 50-step chunk it is 9.70 mm. Executing the tail is the single worst
    thing this loop can do.
    """
    e = ChunkExecutor(dt_s=1 / 30, replan_every=5)
    e.submit(_cumulative(np.full(50, 0.3)), now_s=0.0)
    assert e.command(0.0).step == 0
    assert e.command(4 / 30).step == 4, "all five steps are executable"
    late = e.command(5 / 30)
    assert late.holding and "replan overdue" in late.reason
    assert e.stats["late_replans"] == 1


def test_replan_none_plays_the_whole_chunk_as_before():
    e = ChunkExecutor(dt_s=1 / 30)
    e.submit(_cumulative(np.full(50, 0.3)), now_s=0.0)
    assert e.command(40 / 30).step == 40


def test_needs_replan_fires_early_enough_to_cover_inference():
    """A forward pass is ~94 ms and a step is 33 ms.

    Asking for the next chunk only once the current one is spent guarantees a
    gap, so `lead_steps` starts inference early. With replan_every=5 and
    lead_steps=3 the request goes out two steps in, leaving ~100 ms.
    """
    e = ChunkExecutor(dt_s=1 / 30, replan_every=5)
    e.submit(_cumulative(np.full(50, 0.3)), now_s=0.0)
    assert not e.needs_replan(0.0, lead_steps=3)
    assert not e.needs_replan(1 / 30, lead_steps=3)
    assert e.needs_replan(2 / 30, lead_steps=3), "must ask with ~100 ms to spare"


def test_needs_replan_before_any_chunk():
    assert ChunkExecutor(dt_s=1 / 30, replan_every=5).needs_replan(0.0)


def test_a_fresh_chunk_resets_the_budget():
    e = ChunkExecutor(dt_s=1 / 30, replan_every=5)
    e.submit(_cumulative(np.full(50, 0.3)), now_s=0.0)
    e.command(5 / 30)                              # spent
    e.submit(_cumulative(np.full(50, 0.3)), now_s=5 / 30)
    assert e.command(5 / 30).step == 0


def test_replan_every_is_validated():
    with pytest.raises(AssertionError, match="replan_every"):
        ChunkExecutor(dt_s=1 / 30, replan_every=0)


def test_step_index_is_exact_on_boundaries():
    """int(age // dt) floors 5/30 to step 4 at 30 Hz. A control loop lives on
    these boundaries, so the executor would lag a step at every one."""
    from sonata_groot.runtime import _step_index
    dt = 1 / 30
    for k in range(0, 60):
        assert _step_index(k * dt, dt) == k, f"step {k} misindexed"
    assert _step_index(-1.0, dt) == 0
    assert _step_index(2.4 * dt, dt) == 2, "mid-step still floors"
