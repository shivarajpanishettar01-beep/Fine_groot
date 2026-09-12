"""Signal confidence and the coupling gate.

The interesting tests here are the ones driven by real rig frames: the absolute
score varies 4.8x between imaging domains that are all perfectly coupled, which
is what forced the gate to be baseline-relative rather than absolute.
"""

from __future__ import annotations

import glob

import numpy as np
import pytest

from sonata_groot.confidence import (CouplingGate, confidence_map,
                                     coupling_score)

VIDEOS = "../data/openh/Ultrasound/rig_force_18hz_v2/videos/*/observation.images.ultrasound.mp4"


def _speckle(rng, shape=(128, 128), scale=0.12, bright_top=1.0):
    a = np.clip(rng.gamma(2.0, scale, shape), 0, 1)
    a[: shape[0] // 8] = np.clip(a[: shape[0] // 8] * bright_top, 0, 1)
    return (a * 255).astype(np.uint8)


# --------------------------------------------------------------------------
# scale handling -- the trap that cost an hour
# --------------------------------------------------------------------------

def test_uint8_three_channel_frame_is_accepted():
    """cv2 hands back (H,W,3) uint8; the channel mean makes it float64.

    Deciding the 0-255 vs 0-1 scale AFTER that reduction rejected every real
    video frame. The dtype must be read off the input.
    """
    rng = np.random.default_rng(0)
    frame = np.repeat(_speckle(rng)[:, :, None], 3, axis=2)
    d = coupling_score(frame)
    assert 0.0 < d["score"] <= 1.0


def test_float_image_outside_unit_range_is_rejected_not_rescaled():
    bad = np.full((32, 32), 1.4, dtype=np.float32)
    with pytest.raises(AssertionError, match="normalised to"):
        coupling_score(bad)


# --------------------------------------------------------------------------
# confidence_map physics
# --------------------------------------------------------------------------

def test_confidence_decays_with_depth_under_a_bright_structure():
    img = np.zeros((64, 32), dtype=np.uint8)
    img[10:14, :] = 255                      # a bright reflector
    c = confidence_map(img)
    assert c[:10].mean() > 0.99, "nothing above the reflector absorbs signal"
    assert c[20:].mean() < c[:10].mean(), "the reflector must cast a shadow"


def test_empty_image_keeps_high_confidence_which_is_why_echo_is_also_scored():
    """A black frame has nothing to absorb the beam, so confidence stays ~1.

    This is exactly why `score` multiplies confidence-adjacent quality by echo
    presence: confidence alone calls an uncoupled probe excellent.
    """
    black = np.zeros((64, 64), dtype=np.uint8)
    assert confidence_map(black).mean() > 0.99
    assert coupling_score(black)["score"] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------

def test_gate_authorises_nothing_before_it_is_calibrated():
    rng = np.random.default_rng(2)
    g = CouplingGate(baseline_frames=10)
    for _ in range(9):
        st = g.update(_speckle(rng))
        assert not st.coupled, "an uncalibrated gate must not authorise motion"
    assert g.update(_speckle(rng)).coupled


def test_gate_trips_on_loss_of_signal_and_recovers_with_hysteresis():
    rng = np.random.default_rng(3)
    g = CouplingGate(baseline_frames=5, trip_frames=3, release_frames=5)
    for _ in range(5):
        g.update(_speckle(rng))
    dark = np.zeros((128, 128), dtype=np.uint8)

    assert g.update(dark).coupled, "one bad frame is not evidence"
    assert g.update(dark).coupled, "two bad frames are not evidence"
    assert not g.update(dark).coupled, "three consecutive bad frames trip it"

    for _ in range(4):
        assert not g.update(_speckle(rng)).coupled, "recovery is deliberate"
    assert g.update(_speckle(rng)).coupled


def test_gate_refuses_thresholds_that_would_chatter():
    with pytest.raises(AssertionError, match="must exceed"):
        CouplingGate(trip_frac=0.5, release_frac=0.4)


def test_zero_baseline_is_never_locked_in():
    """Warming up on black frames must not define 'normal' as zero."""
    g = CouplingGate(baseline_frames=3)
    for _ in range(6):
        st = g.update(np.zeros((32, 32), dtype=np.uint8))
    assert g.baseline is None and not st.coupled


# --------------------------------------------------------------------------
# real data
# --------------------------------------------------------------------------

@pytest.mark.needs_data
def test_absolute_score_varies_across_imaging_domains_so_the_gate_is_relative():
    """Measured 2026-09-12 over 10 rig episodes, every frame coupled.

    clp (vascular phantom) medians 0.084-0.111; reboa medians 0.017-0.021.
    An absolute threshold set for either group is wrong for the other.
    """
    cv2 = pytest.importorskip("cv2")
    paths = sorted(glob.glob(VIDEOS))
    if len(paths) < 10:
        pytest.skip("rig_force_18hz_v2 not built")

    medians = {}
    worst_ratio = 1.0
    for p in paths:
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scores = []
        for i in np.linspace(0, max(n - 1, 0), 20).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                scores.append(coupling_score(frame)["score"])
        cap.release()
        s = np.asarray(scores)
        medians[p.split("/")[-2]] = float(np.median(s))
        worst_ratio = min(worst_ratio, float((s / np.median(s)).min()))

    spread = max(medians.values()) / min(medians.values())
    assert spread > 3.0, (
        f"domains no longer separate ({spread:.1f}x) -- if the data changed, "
        f"re-check whether an absolute threshold is now viable"
    )
    # Every coupled frame stays well above the trip fraction of its own
    # baseline. This is the margin the default trip_frac=0.35 relies on.
    assert worst_ratio > 0.5, f"coupled frame fell to {worst_ratio:.3f} of baseline"
