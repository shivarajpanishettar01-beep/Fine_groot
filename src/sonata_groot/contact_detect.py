"""Is the probe in the air or on the skin, from the ultrasound image alone.

Why this exists
---------------
`metrics.classify_phases` decides contact from the **force magnitude** in
`tcp_wrench`. That is the right answer when a wrench exists, and it is what
every phase number in this project rests on. But the deployment case the user
actually has is an ultrasound stream, a wrist camera and poses -- and a policy
that must know whether it is imaging anything at all, on a rig where the
force channel may be absent or untrusted.

`sonata_groot.confidence` already produces the observable for this:
`coupling_score` collapses when the gel bridge breaks, because an uncoupled
B-mode frame is reverberation and noise rather than tissue. What was missing is
the part that makes it usable: **a threshold with a measured error rate.**

So: use force to LABEL, and the image to PREDICT. Force never appears at
inference; it only supplies the ground truth that the image-side detector is
scored against. That is the whole method, and it is why this module needs a
dataset with a wrench even though its output does not.

What is deliberately not claimed
--------------------------------
The coupling score is **not** comparable across imaging domains. It was measured
to span 4.8x between domains with every frame coupled, so a single absolute
threshold fitted on TUM is wrong on the rig by construction. What transfers is
the *shape* -- the separation, the ROC, the hysteresis width -- and the
baseline-relative gate in `confidence.CouplingGate`. `fit_threshold` therefore
reports both an absolute cut and a cut normalised by the episode's own high
quantile, and the second is the one to carry across domains.

No torch import at module scope.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Newtons. `metrics.classify_phases` uses the same notion of "in contact"; this
# is stated here rather than imported so the label definition is visible at the
# point it is used.
CONTACT_FORCE_N = 3.0

# Frames within this band of the threshold are excluded from scoring. Contact
# onset is not instantaneous -- the gel bridge forms over a few frames -- and
# grading a detector on frames whose own label is ambiguous measures the
# labeller, not the detector.
AMBIGUOUS_BAND_N = 1.0


@dataclass(frozen=True)
class LabelledFrame:
    """One frame: the image-side score, and the force-side label."""

    episode_index: int
    frame: int
    coupling: float
    force_n: float
    speed_mm_s: float

    @property
    def in_contact(self) -> bool:
        return self.force_n >= CONTACT_FORCE_N

    @property
    def ambiguous(self) -> bool:
        return abs(self.force_n - CONTACT_FORCE_N) < AMBIGUOUS_BAND_N


def roc(
    frames: Sequence[LabelledFrame], *, drop_ambiguous: bool = True
) -> dict[str, Any]:
    """ROC of `coupling` against the force-derived contact label.

    Returns the curve, the AUC, and the threshold maximising Youden's J. AUC is
    computed from the rank statistic (Mann-Whitney U), which needs no binning
    and is exact for ties.
    """
    use = [f for f in frames if not (drop_ambiguous and f.ambiguous)]
    pos = np.array([f.coupling for f in use if f.in_contact], dtype=np.float64)
    neg = np.array([f.coupling for f in use if not f.in_contact], dtype=np.float64)
    assert pos.size and neg.size, (
        f"need both classes: {pos.size} in-contact and {neg.size} in-air frames "
        f"after dropping {len(frames) - len(use)} ambiguous. Sample more "
        f"episodes, or widen the force band."
    )

    # AUC via the rank sum. Ties get average ranks, so a detector that outputs a
    # constant scores exactly 0.5 rather than accidentally 0 or 1.
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty_like(allv, dtype=np.float64)
    ranks[order] = np.arange(1, allv.size + 1, dtype=np.float64)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(counts.size)
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    u = ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0
    auc = float(u / (pos.size * neg.size))

    # Orientation is an empirical question, not an assumption. An AUC well
    # BELOW 0.5 means the feature separates the classes perfectly well and the
    # sign is simply the other way round -- which is exactly what happened to
    # `mean_confidence` here: an uncoupled frame is nearly empty, the
    # attenuation model has almost nothing to absorb, and confidence therefore
    # stays HIGH in the air and falls in tissue. Reporting 0.156 as a failure
    # would have thrown away an 0.844 detector.
    oriented = "higher_means_contact" if auc >= 0.5 else "lower_means_contact"
    auc_oriented = auc if auc >= 0.5 else 1.0 - auc

    # Sweep in the orientation the data actually has. Sweeping `>= c` on a
    # feature that runs the other way maximises Youden's J at a degenerate
    # endpoint (TPR 1.0, FPR 1.0) and reports a threshold that classifies
    # nothing -- which is what this did before the orientation was measured.
    sign = 1.0 if auc >= 0.5 else -1.0
    spos, sneg = pos * sign, neg * sign
    cuts = np.unique(np.concatenate([spos, sneg]))
    curve = []
    best = {"youden_j": -np.inf}
    for c in cuts:
        tp = int((spos >= c).sum()); fn = int(spos.size - tp)
        fp = int((sneg >= c).sum()); tn = int(sneg.size - fp)
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        j = tpr - fpr
        curve.append({"cut": float(c * sign), "tpr": tpr, "fpr": fpr})
        if j > best["youden_j"]:
            best = {"youden_j": float(j), "cut": float(c * sign), "tpr": tpr,
                    "fpr": fpr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "accuracy": (tp + tn) / max(tp + fn + fp + tn, 1),
                    "rule": ("coupling >= cut" if sign > 0
                             else "coupling <= cut")}
    return {
        "n_in_contact": int(pos.size),
        "n_in_air": int(neg.size),
        "n_ambiguous_dropped": len(frames) - len(use),
        "auc": auc,
        "auc_oriented": auc_oriented,
        "orientation": oriented,
        "best_youden": best,
        "median_coupling_in_contact": float(np.median(pos)),
        "median_coupling_in_air": float(np.median(neg)),
        "separation": float(np.median(pos) - np.median(neg)),
        "curve": curve if len(curve) <= 400 else curve[:: len(curve) // 400 + 1],
    }


def fit_threshold(frames: Sequence[LabelledFrame]) -> dict[str, Any]:
    """An absolute cut and a per-episode-relative cut, with the caveat attached.

    The relative cut divides each frame's score by its own episode's 90th
    percentile before thresholding. That is the form to carry to another
    imaging domain: the absolute cut is fitted to this probe and this depth
    setting, and the coupling score was measured to span 4.8x across domains
    with every frame coupled.
    """
    absolute = roc(frames)

    by_ep: dict[int, list[LabelledFrame]] = {}
    for f in frames:
        by_ep.setdefault(f.episode_index, []).append(f)
    rel: list[LabelledFrame] = []
    for ep, fs in by_ep.items():
        ref = float(np.percentile([f.coupling for f in fs], 90)) or 1.0
        rel.extend(
            LabelledFrame(f.episode_index, f.frame, f.coupling / ref,
                          f.force_n, f.speed_mm_s)
            for f in fs
        )
    relative = roc(rel)
    return {
        "absolute": absolute,
        "episode_relative": relative,
        "recommendation": (
            "Use the episode-relative cut on any new probe, depth setting or "
            "phantom, and re-fit the absolute one per deployment. The absolute "
            "AUC above is an upper bound that assumes the imaging domain does "
            "not change; the coupling score spans 4.8x across domains with "
            "every frame coupled, so it will."
        ),
        "labels": {
            "definition": f"in_contact := |F| >= {CONTACT_FORCE_N} N",
            "ambiguous_band_n": AMBIGUOUS_BAND_N,
            "source": "tcp_wrench / force_torque; force is NOT used at inference",
        },
    }


def hysteresis_error(
    frames: Sequence[LabelledFrame],
    *,
    cut: float,
    consecutive: int = 3,
    higher_means_contact: bool = True,
) -> dict[str, Any]:
    """Error rate of `confidence.CouplingGate`-style N-frame agreement.

    A single-frame threshold flickers on speckle. The gate requires `consecutive`
    frames to agree before it changes state, which trades latency for stability;
    this reports both sides of that trade, in frames and in flips, so the
    setting is chosen from a measurement rather than a guess.

    Frames are assumed to be in acquisition order within each episode.
    """
    by_ep: dict[int, list[LabelledFrame]] = {}
    for f in frames:
        by_ep.setdefault(f.episode_index, []).append(f)

    flips_raw = flips_gated = 0
    wrong_raw = wrong_gated = total = 0
    latencies: list[int] = []
    for fs in by_ep.values():
        fs = sorted(fs, key=lambda f: f.frame)
        raw = [(f.coupling >= cut) if higher_means_contact
               else (f.coupling <= cut) for f in fs]
        truth = [f.in_contact for f in fs]
        state = raw[0]
        run = 0
        gated: list[bool] = []
        for r in raw:
            if r == state:
                run = 0
            else:
                run += 1
                if run >= consecutive:
                    state = r
                    run = 0
            gated.append(state)
        flips_raw += sum(1 for a, b in zip(raw, raw[1:]) if a != b)
        flips_gated += sum(1 for a, b in zip(gated, gated[1:]) if a != b)
        for r, g, tr, f in zip(raw, gated, truth, fs):
            if f.ambiguous:
                continue
            total += 1
            wrong_raw += int(r != tr)
            wrong_gated += int(g != tr)
        # latency: frames between a true transition and the gate following it
        for i in range(1, len(truth)):
            if truth[i] != truth[i - 1]:
                j = next((k for k in range(i, len(gated)) if gated[k] == truth[i]),
                         None)
                if j is not None:
                    latencies.append(j - i)
    return {
        "cut": cut,
        "higher_means_contact": higher_means_contact,
        "consecutive": consecutive,
        "n_scored": total,
        "error_rate_single_frame": wrong_raw / max(total, 1),
        "error_rate_gated": wrong_gated / max(total, 1),
        "state_flips_single_frame": flips_raw,
        "state_flips_gated": flips_gated,
        "transition_latency_frames": {
            "n": len(latencies),
            "median": float(np.median(latencies)) if latencies else None,
            "p90": float(np.percentile(latencies, 90)) if latencies else None,
        },
    }


def variance_sector_mask(
    frames: Sequence[np.ndarray], *, quantile: float = 0.5
) -> np.ndarray:
    """A sector mask from temporal variance, for images with static overlay.

    `confidence.coupling_score` asks for a sector mask and TUM supplies none.
    Scoring the whole 480x640 frame saturates every component near 1.0, because
    the frame is never dark: measured on 299 val frames, `near_field *
    echo_fraction` has median 0.9989 in air as well as in contact, and the
    resulting AUC is 0.438 -- worse than chance.

    The standard derivation ("non-black pixels, maxed over frames", as
    `rig.py` uses for DATA-US-POS) does not fix that, because the offending
    content is permanently BRIGHT, not permanently black: a depth ruler, a
    logo, burned-in text. What separates imaging from furniture is that imaging
    content *changes* and furniture does not. So: keep pixels whose temporal
    standard deviation is above the `quantile` of all pixels' standard
    deviations.

    Needs several frames from the SAME imaging domain; a mask derived across
    probe or depth changes describes neither.
    """
    stack = np.stack([_as_gray_u8(f) for f in frames], axis=0).astype(np.float64)
    assert stack.shape[0] >= 3, (
        f"need at least 3 frames to estimate temporal variance, got "
        f"{stack.shape[0]}"
    )
    sd = stack.std(axis=0)
    cut = float(np.quantile(sd, quantile))
    mask = sd > cut
    if not mask.any():                      # a perfectly static stream
        mask = np.ones_like(mask, dtype=bool)
    return mask


def _as_gray_u8(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] == 3:
        a = a[..., 0]                       # B-mode is grey; any channel will do
    assert a.ndim == 2, f"expected (H,W) or (H,W,3), got {a.shape}"
    return a
