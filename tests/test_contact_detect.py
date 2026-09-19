"""Image-only contact detection, scored against force-derived labels.

Pure numpy. Synthetic frames with a known separation, so the AUC and the
threshold are checkable against arithmetic rather than against a previous run.

The load-bearing test is `test_auc_is_half_for_a_constant_detector`: a detector
that outputs the same number for every frame must score exactly 0.5, not
accidentally 0 or 1. Getting tie handling wrong there is how a useless detector
gets reported as perfect.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import contact_detect as CD


def _frames(n=60, sep=0.4, noise=0.05, seed=0, ep=1):
    """Half in contact at high coupling, half in air at low, plus noise."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        contact = i % 2 == 0
        force = 8.0 if contact else 0.2
        base = 0.5 + sep / 2 if contact else 0.5 - sep / 2
        out.append(CD.LabelledFrame(
            episode_index=ep, frame=i,
            coupling=float(base + rng.normal(0, noise)),
            force_n=force, speed_mm_s=10.0,
        ))
    return out


def test_label_definition_and_ambiguous_band():
    f = CD.LabelledFrame(1, 0, 0.5, force_n=8.0, speed_mm_s=0.0)
    assert f.in_contact and not f.ambiguous
    f = CD.LabelledFrame(1, 0, 0.5, force_n=0.2, speed_mm_s=0.0)
    assert not f.in_contact and not f.ambiguous
    # right at the boundary: the label is not trustworthy, so it is excluded
    f = CD.LabelledFrame(1, 0, 0.5, force_n=CD.CONTACT_FORCE_N + 0.5,
                         speed_mm_s=0.0)
    assert f.in_contact and f.ambiguous


def test_separable_frames_give_high_auc():
    r = CD.roc(_frames(sep=0.6, noise=0.02))
    assert r["auc"] > 0.99
    assert r["separation"] == pytest.approx(0.6, abs=0.05)
    assert r["best_youden"]["accuracy"] > 0.95


def test_auc_is_half_for_a_constant_detector():
    # The test that matters: no information must score 0.5 exactly. Ties are
    # the whole difficulty -- a naive `>=` sweep can report 1.0 here.
    frames = [
        CD.LabelledFrame(1, i, 0.5, force_n=(8.0 if i % 2 == 0 else 0.2),
                         speed_mm_s=0.0)
        for i in range(40)
    ]
    assert CD.roc(frames)["auc"] == pytest.approx(0.5)


def test_auc_is_low_when_the_detector_is_inverted():
    frames = _frames(sep=0.6, noise=0.02)
    flipped = [CD.LabelledFrame(f.episode_index, f.frame, -f.coupling,
                                f.force_n, f.speed_mm_s) for f in frames]
    assert CD.roc(flipped)["auc"] < 0.01


def test_ambiguous_frames_are_dropped_and_counted():
    frames = _frames(n=20)
    frames += [CD.LabelledFrame(1, 100 + i, 0.5,
                                force_n=CD.CONTACT_FORCE_N + 0.1,
                                speed_mm_s=0.0) for i in range(5)]
    r = CD.roc(frames)
    assert r["n_ambiguous_dropped"] == 5
    assert r["n_in_contact"] + r["n_in_air"] == 20


def test_one_class_only_is_refused_with_a_useful_message():
    frames = [CD.LabelledFrame(1, i, 0.5, force_n=8.0, speed_mm_s=0.0)
              for i in range(10)]
    with pytest.raises(AssertionError, match="need both classes"):
        CD.roc(frames)


# --------------------------------------------------------------------------
# Episode-relative normalisation: the part that is supposed to transfer
# --------------------------------------------------------------------------


def test_episode_relative_survives_a_per_episode_gain_change():
    # Two episodes, same separation, but one is scaled 4x -- the measured 4.8x
    # cross-domain spread in miniature. The absolute cut must degrade and the
    # episode-relative one must not.
    a = _frames(n=40, sep=0.4, noise=0.01, seed=1, ep=1)
    b = [CD.LabelledFrame(2, f.frame, f.coupling * 4.0, f.force_n, f.speed_mm_s)
         for f in _frames(n=40, sep=0.4, noise=0.01, seed=2, ep=2)]
    fit = CD.fit_threshold(a + b)
    assert fit["episode_relative"]["auc"] > fit["absolute"]["auc"]
    assert fit["episode_relative"]["auc"] > 0.95


def test_fit_reports_the_label_provenance():
    fit = CD.fit_threshold(_frames())
    assert "force" in fit["labels"]["source"]
    assert "NOT used at inference" in fit["labels"]["source"]
    assert "4.8x" in fit["recommendation"]


# --------------------------------------------------------------------------
# Hysteresis: latency traded against flicker
# --------------------------------------------------------------------------


def _flickery(n=60, period=10):
    """In contact throughout, with an ISOLATED single-frame dropout every
    `period` frames -- speckle, not a real lift. A gate narrower than the gap
    between dropouts should reject every one of them."""
    out = [CD.LabelledFrame(1, i, 0.1 if (i % period == 0 and i) else 0.9,
                            force_n=8.0, speed_mm_s=0.0)
           for i in range(n)]
    # a genuine, sustained in-air stretch so both classes exist
    out += [CD.LabelledFrame(1, n + i, 0.1, force_n=0.2, speed_mm_s=0.0)
            for i in range(20)]
    return out


def test_hysteresis_rejects_isolated_dropouts():
    frames = _flickery()
    raw = CD.hysteresis_error(frames, cut=0.5, consecutive=1)
    gated = CD.hysteresis_error(frames, cut=0.5, consecutive=3)
    assert gated["state_flips_gated"] < raw["state_flips_single_frame"]
    assert gated["error_rate_gated"] < raw["error_rate_single_frame"]


def test_a_gate_wider_than_the_flicker_period_never_latches():
    # The misconfiguration to know about. With the score alternating faster
    # than `consecutive`, the run counter resets before it ever reaches the
    # threshold, so the gate is frozen in whatever state it started in --
    # and the error rate gets WORSE than no gating at all. This is why the
    # driver reports error AND flips AND latency for several widths rather
    # than picking one.
    fast = [CD.LabelledFrame(1, i, 0.9 if i % 3 else 0.1,
                             force_n=8.0, speed_mm_s=0.0) for i in range(60)]
    fast += [CD.LabelledFrame(1, 60 + i, 0.1, force_n=0.2, speed_mm_s=0.0)
             for i in range(10)]
    raw = CD.hysteresis_error(fast, cut=0.5, consecutive=1)
    wide = CD.hysteresis_error(fast, cut=0.5, consecutive=3)
    assert wide["state_flips_gated"] == 0                 # frozen
    assert wide["error_rate_gated"] > raw["error_rate_single_frame"]


def test_hysteresis_reports_transition_latency():
    # A real transition, held: the gate must follow it, and say how late.
    frames = ([CD.LabelledFrame(1, i, 0.1, force_n=0.2, speed_mm_s=0.0)
               for i in range(20)]
              + [CD.LabelledFrame(1, 20 + i, 0.9, force_n=8.0, speed_mm_s=0.0)
                 for i in range(20)])
    h = CD.hysteresis_error(frames, cut=0.5, consecutive=4)
    assert h["transition_latency_frames"]["n"] >= 1
    assert h["transition_latency_frames"]["median"] == pytest.approx(3.0)


def test_hysteresis_ignores_ambiguous_frames_when_scoring():
    frames = _frames(n=20)
    frames += [CD.LabelledFrame(1, 200 + i, 0.9,
                                force_n=CD.CONTACT_FORCE_N + 0.1,
                                speed_mm_s=0.0) for i in range(10)]
    h = CD.hysteresis_error(frames, cut=0.5, consecutive=1)
    assert h["n_scored"] == 20
