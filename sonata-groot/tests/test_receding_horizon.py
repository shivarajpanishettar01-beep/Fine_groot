"""The receding-horizon controller.

One test per stage of the loop, because each stage can be wrong in a way the
others hide: a composition bug looks like a calibration error, a deadband bug
looks like drift, and an ensembling bug looks like noise.

The one worth reading twice is
`test_translation_is_composed_in_base_frame_not_probe_frame`. GR00T-H's action
is a base-frame displacement; rotating it by the reference orientation produces
a plausible-looking path that is wrong everywhere the probe is not axis-aligned.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import safety as S
from sonata_groot.runtime import RecedingHorizonExecutor


DT = 1 / 18.0


def _chunk(dxyz_m: np.ndarray) -> np.ndarray:
    """(H,9) REL_XYZ_ROT6D with identity rotation."""
    h = len(dxyz_m)
    out = np.zeros((h, A.RELATIVE_DIM))
    out[:, 0:3] = dxyz_m
    out[:, 3:9] = A.ROT6D_IDENTITY
    return out


def _ramp(h: int = 8, per_step_m: float = 0.001, axis: int = 0) -> np.ndarray:
    d = np.zeros((h, 3))
    d[:, axis] = per_step_m * np.arange(1, h + 1)
    return _chunk(d)


def _loose() -> S.EnvelopeLimits:
    """Limits that never bind.

    Composition and ensembling are separate mechanisms from clipping, and a
    test that exercises all three at once cannot say which one moved the
    number. The default limits are deliberately tight -- the in-plane cap is
    6 mm per chunk -- so any fixture that travels a realistic distance gets
    scaled, and the test reads as a composition failure. Clipping has its own
    tests below, with the real limits.
    """
    return S.EnvelopeLimits(z_chunk_mm=1e6, z_step_mm=1e6,
                            inplane_chunk_mm=1e6, z_step_free_mm=1e6)


def _exec(**kw) -> RecedingHorizonExecutor:
    kw.setdefault("dt_s", DT)
    kw.setdefault("stride", 4)
    return RecedingHorizonExecutor(**kw)


def _free(**kw) -> RecedingHorizonExecutor:
    """An executor whose envelope never binds."""
    kw.setdefault("limits", _loose())
    return _exec(**kw)


# -- 3. composition --------------------------------------------------------

def test_translation_is_composed_in_base_frame_not_probe_frame():
    """A +x action on a probe yawed 90 degrees must stay +x in base_link."""
    ex = _free()
    ref = np.array([0.0, 0.0, 0.05, 0.0, 0.0, np.pi / 2])
    ex.submit(_ramp(h=4, per_step_m=0.001), ref, reference_step=0,
              force_n=5.0)
    em = ex.step(1)
    assert em.pose_mm == pytest.approx([1.0, 0.0, 50.0], abs=1e-6)


def test_chunk_lands_at_the_reference_plus_its_displacement():
    ex = _free()
    ref = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    ex.submit(_ramp(h=4, per_step_m=0.002), ref, reference_step=0, force_n=5.0)
    assert ex.step(1).pose_mm == pytest.approx([102.0, 200.0, 300.0])
    assert ex.step(2).pose_mm == pytest.approx([104.0, 200.0, 300.0])


# -- 4. temporal ensembling ------------------------------------------------

def test_overlapping_chunks_are_blended_towards_the_freshest():
    ex = _free(ensemble_weight=0.5)
    ref = np.zeros(6)
    ex.submit(_chunk(np.tile([0.010, 0, 0], (6, 1))), ref,
              reference_step=0, force_n=5.0)
    ex.submit(_chunk(np.tile([0.020, 0, 0], (6, 1))), ref,
              reference_step=0, current_step=0, force_n=5.0)
    em = ex.step(1)
    assert em.n_blended == 2
    # Weighted towards the newer (20 mm), so strictly between and above the mean.
    assert 15.0 < em.pose_mm[0] < 20.0


def test_a_single_prediction_is_passed_through_unblended():
    ex = _free()
    ex.submit(_ramp(h=4), np.zeros(6), reference_step=0, force_n=5.0)
    em = ex.step(1)
    assert em.n_blended == 1
    assert em.pose_mm == pytest.approx([1.0, 0.0, 0.0])


def test_zero_weight_averages_every_live_prediction_equally():
    ex = _free(ensemble_weight=0.0)
    ref = np.zeros(6)
    ex.submit(_chunk(np.tile([0.010, 0, 0], (6, 1))), ref, reference_step=0, force_n=5.0)
    ex.submit(_chunk(np.tile([0.020, 0, 0], (6, 1))), ref, reference_step=0,
              current_step=0, force_n=5.0)
    assert ex.step(1).pose_mm[0] == pytest.approx(15.0)


# -- 5. deadband against the LAST EMITTED pose -----------------------------

def test_deadband_accumulates_against_the_last_emitted_not_the_predecessor():
    """A string of sub-threshold steps must not add up to a real move.

    Each step here is 0.05 mm, under the 0.15 mm/step threshold. Compared
    against its predecessor every step is filtered and the probe holds; compared
    against the last emitted pose the same thing happens -- until the
    accumulated difference crosses the threshold, which is the point.
    """
    ex = _free(deadband_mm_s=2.7)              # 0.15 mm per step at 18 Hz
    ex.submit(_ramp(h=8, per_step_m=0.00005), np.zeros(6),
              reference_step=0, force_n=5.0)
    emitted = [ex.step(t) for t in range(1, 7)]
    held = [e for e in emitted if e.deadbanded]
    assert held, "sub-threshold creep must be filtered"
    # The emitted pose only ever moves when the accumulated gap clears the band.
    for e in emitted:
        if e.deadbanded:
            assert e.kind == "hold"
    moves = [e for e in emitted if not e.deadbanded]
    if len(moves) > 1:
        gaps = [float(np.linalg.norm(b.pose_mm - a.pose_mm))
                for a, b in zip(moves, moves[1:])]
        assert min(gaps) >= ex.deadband_mm - 1e-9


def test_real_scanning_motion_is_not_filtered():
    """In-contact p95 is 1.28 mm/s; the band is 2.7 mm/s, so a 5 mm/s sweep passes."""
    ex = _free(deadband_mm_s=2.7)
    ex.submit(_ramp(h=6, per_step_m=0.0003), np.zeros(6),   # 5.4 mm/s
              reference_step=0, force_n=5.0)
    assert not any(ex.step(t).deadbanded for t in range(1, 5))


# -- 6/7. envelope and interlock ------------------------------------------

def test_a_plunge_is_clamped_before_it_is_composed():
    ex = _exec()
    ex.submit(_ramp(h=8, per_step_m=-0.020, axis=2), np.zeros(6),
              reference_step=0, force_n=6.0, predicted_stage=True)
    assert ex.stats["chunks_clamped"] == 1
    reach = max(abs(ex.step(t).pose_mm[2]) for t in range(1, 6))
    assert reach <= S.EnvelopeLimits().z_chunk_mm + 1e-6


def test_a_force_stop_refuses_the_whole_chunk():
    ex = _exec()
    rec = ex.submit(_ramp(h=4), np.zeros(6), reference_step=0, force_n=99.0)
    assert rec["registered"] is False and rec["reason"] == "halted"
    assert ex.step(1).kind == "hold"


def test_interlock_disagreement_reaches_the_trace():
    ex = _exec()
    rec = ex.submit(_ramp(h=8, per_step_m=-0.02, axis=2), np.zeros(6),
                    reference_step=0, force_n=6.0, predicted_stage=False)
    assert rec["envelope"]["interlock"] == "disagree"


# -- staleness -------------------------------------------------------------

def test_a_stale_chunk_is_discarded_not_executed():
    """A prediction that lands after the arm has moved past its reference."""
    ex = _exec(stride=4, max_chunk_age_steps=4)
    rec = ex.submit(_ramp(h=8), np.zeros(6), reference_step=0,
                    current_step=9, force_n=5.0)
    assert rec["registered"] is False and rec["reason"] == "stale"
    assert ex.stats["chunks_discarded_stale"] == 1


def test_a_chunk_inside_the_staleness_bound_is_kept():
    ex = _exec(stride=4, max_chunk_age_steps=4)
    rec = ex.submit(_ramp(h=8), np.zeros(6), reference_step=0,
                    current_step=3, force_n=5.0)
    assert rec["registered"] is True


# -- holds and trace -------------------------------------------------------

def test_a_step_with_no_prediction_holds_the_last_pose():
    ex = _free()
    ex.submit(_ramp(h=2, per_step_m=0.003), np.zeros(6), reference_step=0,
              force_n=5.0)
    ex.step(1)
    last = ex.step(2).pose_mm.copy()
    beyond = ex.step(3)                        # nothing predicts step 3
    assert beyond.kind == "hold"
    assert beyond.pose_mm == pytest.approx(last)
    assert ex.stats["holds"] == 1


def test_startup_holds_at_the_origin_rather_than_guessing():
    ex = _exec()
    em = ex.step(0)
    assert em.kind == "hold" and em.pose_mm == pytest.approx([0, 0, 0])


def test_trace_records_what_shaped_each_command(tmp_path):
    ex = _free()
    ex.submit(_ramp(h=6, per_step_m=0.001), np.zeros(6), reference_step=0,
              force_n=4.2, predicted_stage="sweeping")
    for t in range(1, 5):
        ex.step(t, force_n=4.2, predicted_stage="sweeping", mode_logit=1.7)
    rows = ex.trace()
    assert len(rows) == 4
    assert rows[0]["force_n"] == pytest.approx(4.2)
    assert rows[0]["predicted_stage"] == "sweeping"
    assert rows[0]["mode_logit"] == pytest.approx(1.7)
    assert "pose_mm" in rows[0] and "raw_mm" in rows[0]

    import json
    p = ex.save_trace(tmp_path / "trace.json")
    saved = json.loads(p.read_text())
    assert saved["stats"]["ticks"] == 4
    assert len(saved["steps"]) == 4


def test_old_votes_are_dropped_so_a_long_session_does_not_grow():
    ex = _free()
    for k in range(0, 40, 4):
        ex.submit(_ramp(h=8), np.zeros(6), reference_step=k,
                  current_step=k, force_n=5.0)
        for t in range(k + 1, k + 5):
            ex.step(t)
    assert len(ex._votes) < 20, "votes for past steps must be released"


# -- construction ----------------------------------------------------------

def test_rejects_a_non_positive_dt():
    with pytest.raises(AssertionError, match="dt_s must be positive"):
        RecedingHorizonExecutor(dt_s=0.0)


def test_rejects_a_chunk_of_the_wrong_width():
    ex = _exec()
    with pytest.raises(AssertionError, match="REL_XYZ_ROT6D"):
        ex.submit(np.zeros((4, 3)), np.zeros(6), reference_step=0, force_n=5.0)


def test_rejects_a_reference_pose_of_the_wrong_shape():
    ex = _exec()
    with pytest.raises(AssertionError, match="reference_pose"):
        ex.submit(_ramp(), np.zeros(7), reference_step=0, force_n=5.0)


# -- asynchronous inference -----------------------------------------------

def test_feeder_drops_a_request_while_one_is_in_flight():
    """One prediction at a time. A queue would deliver stale chunks."""
    import time

    from sonata_groot.runtime import AsyncChunkFeeder

    def slow(x):
        time.sleep(0.2)
        return x

    f = AsyncChunkFeeder(slow)
    assert f.request(0, "a") is True
    assert f.request(1, "b") is False, "a second request must be dropped, not queued"
    assert f.busy
    deadline = time.time() + 5
    while f.busy and time.time() < deadline:
        time.sleep(0.01)
    assert f.latest() == (0, "a")
    assert f.stats["dropped_while_busy"] == 1


def test_feeder_latest_is_non_blocking_and_empties():
    import time

    from sonata_groot.runtime import AsyncChunkFeeder

    f = AsyncChunkFeeder(lambda x: x)
    assert f.latest() is None, "nothing predicted yet must not block"
    f.request(3, "chunk")
    deadline = time.time() + 5
    while f.latest.__self__.busy and time.time() < deadline:  # type: ignore[attr-defined]
        time.sleep(0.01)
    got = f.latest()
    assert got == (3, "chunk")
    assert f.latest() is None, "a delivered chunk is taken, not repeated"


def test_a_failed_prediction_is_counted_and_does_not_propagate():
    """Inference that raises must hold the loop, not kill it."""
    import time

    from sonata_groot.runtime import AsyncChunkFeeder

    def boom(_):
        raise RuntimeError("CUDA gremlin")

    f = AsyncChunkFeeder(boom)
    f.request(0, "x")
    deadline = time.time() + 5
    while f.busy and time.time() < deadline:
        time.sleep(0.01)
    assert f.latest() is None
    assert f.stats["failed"] == 1
    assert "CUDA gremlin" in (f.stats["last_error"] or "")
    assert f.request(1, "y") is True, "the feeder must recover for the next step"
