"""The action envelope. Sized from measurement, tested against the real failure."""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import safety as S
from sonata_groot.safety import (EnvelopeLimits, apply_envelope, audit_envelope)


# The actual predicted chunk from clp-3, t=220 (holding phase): cumulative z in
# millimetres over the 16 steps, against a true displacement of 0.24 mm.
CLP3_T220_Z = [2.05, 3.59, 5.12, 6.74, 8.30, 9.87, 11.60, 13.34,
               15.10, 16.95, 18.70, 20.41, 22.80, 25.21, 26.70, 28.16]


def _chunk(z, xy=0.0):
    a = np.zeros((len(z), 3))
    a[:, 2] = z
    a[:, 1] = np.linspace(0, xy, len(z))
    return a


def test_the_real_blowup_is_bounded():
    r = apply_envelope(_chunk(CLP3_T220_Z), force_n=3.2)
    assert r.clamped and not r.halted
    assert abs(r.chunk_mm[:, 2]).max() <= 2.0 + 1e-9
    # both guards must fire: the ramp is wrong at step 1 AND cumulatively
    assert any("per-step" in v for v in r.violations)
    assert any("cumulative" in v for v in r.violations)


def test_the_first_step_is_already_caught():
    """The ramps are wrong at 55 ms. A per-chunk cap alone catches them 15
    steps too late, which on hardware is 0.83 s of wrong motion."""
    r = apply_envelope(_chunk(CLP3_T220_Z), force_n=3.2)
    assert abs(r.chunk_mm[0, 2]) <= 0.5 + 1e-9


def test_ordinary_scanning_motion_passes_untouched():
    # holding-phase p95 is 0.94 mm cumulative; this must not be clamped
    z = np.linspace(0.05, 0.9, 16)
    r = apply_envelope(_chunk(z, xy=1.2), force_n=3.5)
    assert not r.clamped and not r.halted
    assert np.allclose(r.chunk_mm[:, 2], z)


def test_force_stop_halts_and_commands_nothing():
    r = apply_envelope(_chunk(np.linspace(0, 0.5, 16)), force_n=12.0)
    assert r.halted
    assert np.all(r.chunk_mm == 0.0), "a halt must command zero, not a clamp"
    assert "hard stop" in r.violations[0]


def test_losing_contact_releases_the_z_cap():
    # A real lift-off reaches 84.6 mm and is legitimate. Below the contact
    # threshold the probe is already off the surface, so z is unbounded.
    z = np.linspace(0, 60.0, 16)
    r = apply_envelope(_chunk(z), force_n=0.3)
    assert not r.clamped
    assert abs(r.chunk_mm[:, 2]).max() == pytest.approx(60.0)


def test_explicit_retract_releases_the_cap_while_in_contact():
    # Force alone is a weak discriminator (a 1 N threshold flags only 21% of
    # real events), so a deliberate retract must be authorisable even in
    # contact -- by the supervisor, never by the policy.
    z = np.linspace(0, 40.0, 16)
    assert apply_envelope(_chunk(z), force_n=4.0).clamped
    assert not apply_envelope(_chunk(z), force_n=4.0, allow_retract=True).clamped


def test_workspace_breach_halts():
    lim = EnvelopeLimits(z_workspace_m=(0.38, 0.60))
    r = apply_envelope(_chunk(np.linspace(0, 0.4, 16)), force_n=3.0,
                       limits=lim, z_now_m=0.72)
    assert r.halted and "workspace" in r.violations[0]
    assert apply_envelope(_chunk(np.linspace(0, 0.4, 16)), force_n=3.0,
                          limits=lim, z_now_m=0.45).halted is False


def test_inplane_is_bounded_separately_and_generously():
    # Measured in-plane maximum is 3.2 mm; the cap is 6 mm and must not bind
    # on ordinary sweeps, but must still exist.
    a = np.zeros((16, 3)); a[:, 1] = np.linspace(0, 3.0, 16)
    assert not apply_envelope(a, force_n=3.0).clamped
    a[:, 1] = np.linspace(0, 25.0, 16)
    r = apply_envelope(a, force_n=3.0)
    assert r.clamped and r.scale_applied < 1.0


def test_rotation_columns_are_not_consumed():
    a = np.zeros((16, 9)); a[:, 2] = CLP3_T220_Z; a[:, 3] = 1.0
    r = apply_envelope(a, force_n=3.2)
    assert r.chunk_mm.shape == (16, 3), "only translation is bounded"


def test_incoherent_limits_are_rejected():
    with pytest.raises(AssertionError, match="never bind"):
        EnvelopeLimits(z_chunk_mm=1.0, z_step_mm=2.0)
    with pytest.raises(AssertionError, match="below the hard stop"):
        EnvelopeLimits(force_stop_n=1.0, contact_release_n=5.0)


def test_audit_reports_what_it_would_stop():
    good = np.stack([_chunk(np.linspace(0, 0.6, 16)) for _ in range(8)])
    bad = np.stack([_chunk(CLP3_T220_Z) for _ in range(2)])
    p = np.concatenate([good, bad])
    f = np.full(len(p), 3.2)
    a = audit_envelope(p, f)
    assert a["n_chunks"] == 10 and a["n_clamped"] == 2
    assert a["n_over_5mm_before"] == 2 and a["n_over_5mm_after"] == 0
    assert a["max_z_after_mm"] <= 2.0 + 1e-9


def test_audit_requires_one_force_reading_per_chunk():
    p = np.stack([_chunk(np.linspace(0, 0.5, 16))] * 3)
    with pytest.raises(AssertionError, match="one force reading"):
        audit_envelope(p, np.array([3.0, 3.0]))


# --------------------------------------------------------------------------
# The mode/force interlock -- one test per row of the truth table
# --------------------------------------------------------------------------

def _plunge(h: int = 16, per_step_mm: float = 2.0) -> np.ndarray:
    """A coherent accelerating -z ramp: the measured failure mode."""
    a = np.zeros((h, 3))
    a[:, 2] = -per_step_mm * np.arange(1, h + 1)
    return a


def test_interlock_agree_free_permits_descent():
    """Mode and force both say out of contact: this is a normal approach.

    The thing the first specification got wrong. Measured mean |dz| below 1 N
    is 6.61 mm/s, so a probe in this state is descending, and an interlock that
    refuses z here can never reach the surface to generate the force that would
    release it.
    """
    chunk = _plunge(per_step_mm=0.3)          # 0.3 mm/step = 5.4 mm/s
    r = S.apply_envelope(chunk, force_n=0.5, predicted_stage=False)
    assert r.interlock == "agree_free"
    assert not r.halted
    assert np.allclose(r.chunk_mm, chunk), "a normal approach must pass through"


def test_interlock_agree_contact_applies_the_tight_cap():
    r = S.apply_envelope(_plunge(), force_n=6.0, predicted_stage=True)
    assert r.interlock == "agree_contact"
    assert r.clamped
    assert np.abs(r.chunk_mm[:, 2]).max() <= S.EnvelopeLimits().z_chunk_mm + 1e-9


def test_interlock_disagree_model_free_probe_loaded_is_bounded():
    """The dangerous row: the model thinks it is free, the probe is pressed in."""
    r = S.apply_envelope(_plunge(), force_n=6.0, predicted_stage=False)
    assert r.interlock == "disagree"
    assert r.clamped
    assert np.abs(r.chunk_mm[:, 2]).max() <= S.EnvelopeLimits().z_chunk_mm + 1e-9
    assert any("mode says free" in v for v in r.violations)


def test_interlock_disagree_model_contact_probe_free_is_bounded_not_zeroed():
    """The row the original spec wanted zeroed. Bounded, and still able to move.

    Zeroing here is a latch: no z motion means no contact means no force means
    the interlock never clears.
    """
    r = S.apply_envelope(_plunge(), force_n=0.5, predicted_stage=True)
    assert r.interlock == "disagree"
    assert r.clamped
    moved = float(np.abs(r.chunk_mm[:, 2]).max())
    assert moved > 0.0, "clamped, never zeroed -- the probe must still descend"
    assert moved <= S.EnvelopeLimits().z_chunk_mm + 1e-9


def test_no_predicted_stage_leaves_behaviour_unchanged():
    chunk = _plunge()
    with_none = S.apply_envelope(chunk, force_n=6.0, predicted_stage=None)
    legacy = S.apply_envelope(chunk, force_n=6.0)
    assert with_none.interlock == "no_mode"
    assert np.allclose(with_none.chunk_mm, legacy.chunk_mm)


def test_string_stage_labels_are_accepted():
    for label in ("contact", "sweeping", "holding", "contact_onset"):
        assert S.apply_envelope(_plunge(), force_n=6.0,
                                predicted_stage=label).interlock == "agree_contact"
    for label in ("approach", "non_contact"):
        assert S.apply_envelope(_plunge(per_step_mm=0.3), force_n=0.5,
                                predicted_stage=label).interlock == "agree_free"


def test_free_space_z_is_no_longer_unbounded():
    """A plunge commanded from free space used to pass through untouched."""
    lim = S.EnvelopeLimits()
    r = S.apply_envelope(_plunge(per_step_mm=20.0), force_n=0.2,
                         predicted_stage=False)
    assert r.clamped
    steps = np.abs(np.diff(r.chunk_mm[:, 2], prepend=0.0))
    assert steps.max() <= lim.z_step_free_mm + 1e-9


def test_the_free_space_cap_does_not_bind_a_real_approach():
    """p99 of demonstrated approach is 5.33 mm/step; the cap is 6.0."""
    chunk = np.zeros((16, 3))
    chunk[:, 2] = -5.0 * np.arange(1, 17)     # 5 mm/step, just under p99
    r = S.apply_envelope(chunk, force_n=0.2, predicted_stage=False)
    assert np.allclose(r.chunk_mm, chunk)


def test_force_stop_still_wins_over_every_interlock_state():
    r = S.apply_envelope(_plunge(), force_n=99.0, predicted_stage=False)
    assert r.halted and np.allclose(r.chunk_mm, 0.0)
