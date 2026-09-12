"""Ultrasound signal confidence, and the coupling gate built on it.

The dominant failure of an unattended ultrasound scanner is not scanning the
wrong place -- it is **scanning nothing**: the probe lifts a fraction of a
millimetre, the gel bridge breaks, and the B-mode goes to noise while the
policy happily keeps predicting displacements from an image that contains no
anatomy. Nothing in the action pipeline notices, because the envelope in
`sonata_groot.safety` bounds *how far* a command may move, not *whether the
observation was worth acting on*.

Karamalis et al. introduced the ultrasound confidence map: a per-pixel estimate
of how much of the emitted signal plausibly reached that pixel and returned,
from a random-walk model of sound propagation. Chatelain & Krupa then used it as
the feature in a visual-servoing law for image-quality optimisation, and it is
now the standard quality observable in robotic ultrasound.

**What this module does and does not implement.** The published map solves a
random-walk / graph-Laplacian system over the image lattice. That is a linear
solve per frame and is not something to put in a 55 ms control loop on this
hardware. Implemented here instead is the **attenuation approximation**:
confidence decays along each scanline with the signal absorbed above it. It
keeps the property the gate needs -- confidence collapses below a shadow and in
an uncoupled image -- at a few hundred microseconds per frame, and it drops the
property it does not need, namely a calibrated per-pixel value.

Treat `confidence_map` as a *relative* quality field, never as a physical
measurement. The thing to trust is `coupling_score`, and the way to use it is
`CouplingGate`, which requires agreement across consecutive frames before it
changes its mind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "confidence_map",
    "coupling_score",
    "CouplingGate",
    "GateState",
]


def _as_gray(image: np.ndarray) -> np.ndarray:
    """(H,W) float32 in [0,1] from (H,W), (H,W,1) or (H,W,3).

    Scale is decided by **dtype, not by the values**. An integer frame is 0-255
    and is divided; a float frame must already be in [0,1] and is rejected
    otherwise. The tempting `if a.max() > 1.0: a /= 255` heuristic is a trap: a
    float frame that happens to peak at 1.4 gets divided by 255, every score
    collapses toward zero, and a coupling gate reading it would trip on a
    perfectly good image. Fail loudly instead.
    """
    a = np.asarray(image)
    assert a.ndim in (2, 3), f"expected (H,W[,C]), got {a.shape}"
    # Read the scale off the INPUT dtype, before any channel reduction:
    # `uint8_frame.mean(axis=2)` returns float64, so deciding afterwards would
    # see a float array holding 0-255 values and reject a valid uint8 frame.
    integral = np.issubdtype(a.dtype, np.integer)
    if a.ndim == 3:
        assert a.shape[2] in (1, 3), f"expected 1 or 3 channels, got {a.shape[2]}"
        # B-mode is greyscale; a 3-channel copy is the same plane three times.
        a = a[..., 0] if a.shape[2] == 1 else a.mean(axis=2)
    if integral:
        return np.clip(a.astype(np.float32) / 255.0, 0.0, 1.0)
    a = a.astype(np.float32)
    hi = float(a.max()) if a.size else 0.0
    assert hi <= 1.0 + 1e-6, (
        f"float image must be normalised to [0,1], got max {hi:.3f}. "
        f"Pass uint8 for 0-255 data, or divide by 255 yourself -- guessing the "
        f"scale from the values silently corrupts every score below."
    )
    return np.clip(a, 0.0, 1.0)


def confidence_map(
    image: np.ndarray,
    *,
    alpha: float = 2.0,
    noise_floor: float = 0.02,
) -> np.ndarray:
    """Per-pixel signal confidence in [0,1], shape (H,W).

    Rows are depth (row 0 nearest the transducer), columns are scanlines. Along
    each scanline the confidence is the fraction of emitted signal that has not
    yet been absorbed:

        c(d) = exp(-alpha * cumulative_intensity_above(d))

    so a bright structure casts a shadow beneath it (the physical behaviour the
    gate keys on), and a scanline that returns nothing keeps high confidence
    with *no* echo -- which is why `coupling_score` multiplies confidence by
    echo presence rather than reading confidence alone.

    Args:
        image: B-mode frame, (H,W[,C]), uint8 or float.
        alpha: attenuation strength. Higher casts darker shadows.
        noise_floor: intensities at or below this are treated as no echo, so
            speckle noise in an uncoupled image does not accumulate into a
            spurious shadow.

    Returns:
        float32 (H,W) in [0,1], 1.0 at the transducer face.
    """
    g = _as_gray(image)
    assert alpha >= 0.0, "alpha must be non-negative"
    signal = np.where(g > noise_floor, g, 0.0)
    # Cumulative absorbed signal ABOVE each row: exclusive prefix sum down the
    # column, normalised by depth so `alpha` means the same thing for a 200-row
    # and a 600-row image.
    absorbed = np.cumsum(signal, axis=0) - signal
    absorbed = absorbed / max(g.shape[0], 1)
    return np.exp(-alpha * absorbed).astype(np.float32)


def coupling_score(
    image: np.ndarray,
    *,
    sector_mask: np.ndarray | None = None,
    near_field_frac: float = 0.15,
    noise_floor: float = 0.02,
) -> dict[str, float]:
    """How well is the probe acoustically coupled to the tissue?

    Three numbers, because they fail in different ways and the gate wants the
    conjunction:

    ``near_field``
        Mean intensity in the top `near_field_frac` of the sector. This is the
        contact indicator: coupling is lost at the face first, and the near
        field goes dark before the rest of the image does.
    ``echo_fraction``
        Fraction of sector pixels carrying any echo above `noise_floor`. An
        uncoupled image is mostly black; a shadowed but coupled one is not.
    ``mean_confidence``
        Mean of `confidence_map` over the sector. Low means much of the field
        is in shadow -- poor window, bone, or gas -- even when contact is fine.

    ``score`` is the product of the first two, which is the quantity
    `CouplingGate` thresholds: it is near zero when either the face is dry or
    the image is empty, and only approaches 1 when the probe is both in contact
    and returning signal.

    Args:
        sector_mask: optional bool (H,W), True inside the imaging sector. Pass
            it whenever it is known -- the corners of a sector image are black
            by construction and drag every mean down. `sonata_groot.rig`
            already derives sector masks per imaging domain.
    """
    g = _as_gray(image)
    if sector_mask is None:
        m = np.ones(g.shape, dtype=bool)
    else:
        m = np.asarray(sector_mask, dtype=bool)
        assert m.shape == g.shape, f"mask {m.shape} != image {g.shape}"
    assert 0.0 < near_field_frac <= 1.0, "near_field_frac must be in (0,1]"
    assert m.any(), "sector mask selects no pixels"

    rows = max(int(round(g.shape[0] * near_field_frac)), 1)
    near_m = m.copy()
    near_m[rows:, :] = False
    # A mask that starts below the near field (unusual, but a cropped frame can
    # do it) leaves no near-field pixels; fall back to the whole sector rather
    # than dividing by zero.
    near = float(g[near_m].mean()) if near_m.any() else float(g[m].mean())

    echo = float((g[m] > noise_floor).mean())
    conf = float(confidence_map(g, noise_floor=noise_floor)[m].mean())
    return {
        "near_field": near,
        "echo_fraction": echo,
        "mean_confidence": conf,
        "score": near * echo,
    }


@dataclass
class GateState:
    """One gate decision, with the evidence that produced it."""

    coupled: bool
    score: float
    consecutive_bad: int = 0
    consecutive_good: int = 0
    detail: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"coupled": self.coupled, "score": round(self.score, 6),
                "consecutive_bad": self.consecutive_bad,
                "consecutive_good": self.consecutive_good,
                "detail": {k: round(v, 6) for k, v in self.detail.items()}}


class CouplingGate:
    """Hysteretic contact gate, thresholded **relative to a session baseline**.

    ### Why relative, and not an absolute score

    The first version of this class used absolute thresholds. Ten real rig
    episodes killed that design immediately. Sampling 60 frames from each
    episode of `rig_force_18hz_v2` (600 coupled frames, no decoupling anywhere
    in the recordings):

    | group | episodes | median `score` |
    |---|---|---|
    | `clp-*` (vascular phantom) | 0,1,6,7,8,9 | 0.084 - 0.111 |
    | `reboa-*` | 2,3,4,5 | 0.017 - 0.021 |

    **A 4.8x spread between two imaging domains, with every frame coupled.**
    Any absolute threshold placed for one group is either permanently tripped or
    permanently useless for the other -- and this project already knows these
    are three distinct imaging domains (sector-mask IoU 0.99-1.00 within group,
    0.58-0.77 across). Depth, gain and preset move the absolute score far more
    than losing contact would.

    The same 600 frames make the relative design safe: expressed as a ratio to
    its own episode median, **no coupled frame fell below 0.596** (p1 = 0.620).
    So `trip_frac=0.35` sits 1.7x below the worst coupled frame ever observed
    here, and `release_frac=0.55` still sits below normal variation.

    ### Calibration

    The gate spends its first `baseline_frames` frames measuring the median
    score of the current probe/preset/phantom, and reports `coupled=False`
    until it has them -- an uncalibrated gate authorises nothing. Call
    `calibrate()` directly with known-good frames to skip the warm-up, e.g.
    from the operator pressing "in contact" during setup.

    ### What is still unvalidated

    **No recording in this project contains a decoupling event**, so the trip
    side is justified by margin, not by a labelled positive. Before trusting it
    on the arm: record ten seconds of deliberate lift-off, run `coupling_score`
    over it, and confirm the two clusters separate at the configured fraction.
    Until then treat a trip as "something changed, ask the human", which is the
    correct action anyway.

    Intended use, in the supervisor and NOT in the policy:

        gate = CouplingGate()
        st = gate.update(frame, sector_mask=mask)
        if not st.coupled:
            hold_pose()            # stop commanding motion, tell the operator
    """

    def __init__(
        self,
        *,
        trip_frac: float = 0.35,
        release_frac: float = 0.55,
        trip_frames: int = 3,
        release_frames: int = 5,
        baseline_frames: int = 20,
    ) -> None:
        assert release_frac > trip_frac, (
            f"release_frac ({release_frac}) must exceed trip_frac ({trip_frac}) "
            f"or the gate will chatter frame to frame"
        )
        assert 0.0 < trip_frac < 1.0, "trip_frac is a fraction of the baseline"
        assert trip_frames >= 1 and release_frames >= 1, "frame counts must be >= 1"
        assert baseline_frames >= 1, "baseline needs at least one frame"
        self.trip_frac = float(trip_frac)
        self.release_frac = float(release_frac)
        self.trip_frames = int(trip_frames)
        self.release_frames = int(release_frames)
        self.baseline_frames = int(baseline_frames)
        self._baseline: float | None = None
        self._warmup: list[float] = []
        # Starting UNCOUPLED is the safe default: a gate that begins trusting
        # the probe authorises motion on frame one, before it has seen anything.
        self._coupled = False
        self._bad = 0
        self._good = 0

    @property
    def coupled(self) -> bool:
        return self._coupled

    @property
    def baseline(self) -> float | None:
        """Median score of the calibration frames, or None while warming up."""
        return self._baseline

    def calibrate(
        self, images: "list[np.ndarray]", *, sector_mask: np.ndarray | None = None
    ) -> float:
        """Set the baseline from known-coupled frames. Returns the baseline."""
        scores = [coupling_score(im, sector_mask=sector_mask)["score"] for im in images]
        assert scores, "calibrate() needs at least one frame"
        b = float(np.median(scores))
        assert b > 0.0, (
            "calibration frames scored 0 -- they are not coupled ultrasound, "
            "so every later frame would look infinitely better than baseline"
        )
        self._baseline = b
        self._warmup = []
        self._coupled = True
        self._bad = self._good = 0
        return b

    def update(
        self, image: np.ndarray, *, sector_mask: np.ndarray | None = None
    ) -> GateState:
        """Feed one frame; get the current decision."""
        detail = coupling_score(image, sector_mask=sector_mask)
        s = detail["score"]

        if self._baseline is None:
            self._warmup.append(s)
            if len(self._warmup) >= self.baseline_frames:
                b = float(np.median(self._warmup))
                # A warm-up that saw nothing cannot define "normal". Keep
                # collecting rather than locking in a zero baseline.
                if b > 0.0:
                    self._baseline = b
                    self._coupled = True
                else:
                    self._warmup = []
            return GateState(coupled=self._coupled, score=s, detail=detail,
                             consecutive_bad=self._bad, consecutive_good=self._good)

        ratio = s / self._baseline
        if ratio < self.trip_frac:
            self._bad += 1
            self._good = 0
        elif ratio > self.release_frac:
            self._good += 1
            self._bad = 0
        else:
            # In the hysteresis band: no evidence either way, hold the decision
            # and forget partial streaks so noise cannot accumulate into a trip.
            self._bad = 0
            self._good = 0

        if self._coupled and self._bad >= self.trip_frames:
            self._coupled = False
        elif not self._coupled and self._good >= self.release_frames:
            self._coupled = True

        detail["ratio_to_baseline"] = ratio
        return GateState(coupled=self._coupled, score=s, consecutive_bad=self._bad,
                         consecutive_good=self._good, detail=detail)

    def reset(self, *, keep_baseline: bool = True) -> None:
        """Forget the decision. Keeps the baseline unless told otherwise."""
        if not keep_baseline:
            self._baseline = None
            self._warmup = []
        self._coupled = self._baseline is not None
        self._bad = 0
        self._good = 0
