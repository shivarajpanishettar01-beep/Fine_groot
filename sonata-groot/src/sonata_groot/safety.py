"""Action envelope: bound what a policy is allowed to command on the arm.

This is not generic defensive programming. It exists because a measured policy
failure makes it necessary.

`rig18v2-usonly/checkpoint-2000`, over 831 held-out chunks (2026-09-12):

  * 4.6% of chunks commanded >5 mm of travel while the probe moved <1 mm;
  * every one was along z, the probe's contact axis, reaching 28.2 mm against a
    true 0.24 mm;
  * they are coherent accelerating ramps, wrong at the FIRST step (2.05 mm in
    55 ms), not single-sample spikes;
  * 86% recur at a different sampler seed, so sample averaging and temporal
    ensembling do not remove them.

A 4.6% rate of 20-30 mm commanded motion along the axis pressed into tissue is a
safety property, not an accuracy one. It has to be bounded outside the policy,
because the policy cannot be trusted to bound itself.

**Limits are sized from our own recordings, not guessed.** While in contact,
out-of-plane motion over a 0.89 s chunk has a p95 of 0.94 mm and a maximum of
1.35 mm (holding phase, 162 chunks), so a 2 mm per-chunk cap rejects every
blow-up observed and no legitimate scanning motion. In-plane motion never
exceeded 3.2 mm.

A real lift-off IS legitimate and reaches 84.6 mm, so the cap must be liftable
-- but only on an explicit non-policy signal. Force alone is too weak to
authorise it: median contact force before a real large-z event is 2.13 N against
3.58 N when the probe stays put, and a 1 N threshold flags only 21% of events
at a 2.0% false-positive rate.

Checks run cheapest-and-most-certain first: force stop, then per-step rate,
then per-chunk cap. Nothing here reads the image or the policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

M_TO_MM = 1000.0


@dataclass(frozen=True)
class EnvelopeLimits:
    """Bounds on a commanded action chunk. Millimetres and newtons.

    Defaults are the measured rig values; every one is an argument because a
    different probe, phantom or force setpoint moves them.
    """

    #: Cumulative |z| allowed over one chunk while in contact. Holding-phase
    #: p95 is 0.94 mm and max 1.35 mm, so 2.0 leaves headroom and still
    #: rejects every blow-up measured (smallest was 5.0 mm by definition).
    z_chunk_mm: float = 2.0
    #: Per-step |z|. The ramps are wrong at step 1 (2.05 mm), so a per-chunk
    #: cap alone catches them fifteen steps late.
    z_step_mm: float = 0.5
    #: In-plane cumulative limit. Measured maximum is 3.2 mm.
    inplane_chunk_mm: float = 6.0
    #: Hard force stop. Above anything in our recordings (max 9.95 N).
    force_stop_n: float = 10.0
    #: Below this the probe is effectively out of contact, so the z cap is
    #: released. NOT sufficient on its own to authorise a large move -- see
    #: `allow_retract` and `predicted_stage`.
    #:
    #: Retuned from 1.0 to 3.0 on measurement. Sweeping the threshold on
    #: `rig_force_18hz_v2` train and comparing mean |dz| either side of it, the
    #: separation between "parked on the surface" and "in transit along z"
    #: peaks at 3 N:
    #:
    #:     2.0 N  18.7x     3.0 N  20.0x  <-     4.0 N  11.1x     5.0 N  4.7x
    #:
    #: 5 N is the median of the whole distribution (5.577 N on train), so it
    #: splits the data in half rather than at a physical boundary.
    #: `metrics.CONTACT_FORCE_N` is 1.5 N for TUM, whose contact median is
    #: 6.18 N -- a different rig, a different constant, do not unify them.
    contact_release_n: float = 3.0
    #: Per-step |z| allowed while OUT of contact. Previously unbounded, which
    #: was a hole: nothing capped a plunge commanded from free space. Measured
    #: approach reaches 5.33 mm/step at p99 and 7.54 mm at its maximum, so 6.0
    #: binds under 1% of demonstrated approach and still stops a 20-30 mm
    #: lunge. Loose on purpose -- an approach that cannot descend is useless.
    z_step_free_mm: float = 6.0
    #: Absolute z bounds in the robot base frame, metres. None disables.
    z_workspace_m: tuple[float, float] | None = None

    @classmethod
    def for_tum(cls) -> "EnvelopeLimits":
        """Limits calibrated on TUM's own demonstrated motion, not the rig's.

        **Read this before quoting any executed-error number.** The defaults on
        this class are the measured *rig* values -- a UR7e on a vascular
        phantom, where the probe barely moves. Applied to TUM, which is a
        Franka performing full abdominal sweeps, they clamp the demonstrations
        themselves:

            in-plane chunk cap  6.0 mm   binds on 81.2% of TUM chunks
            |z| chunk cap       2.0 mm   binds on 47.5%
            |z| step cap        0.5 mm   binds on 14.1% of steps
            force stop         10.0 N    HALTS the command on 15.1% of chunks

        Replaying TUM through the rig envelope therefore measures the envelope,
        not the policy. It was doing exactly that: ground truth itself, fed
        through the executor under rig limits, scored 22.2 mm of "executed
        error" -- 98.7% of the in-plane figure -- and with these limits it
        scores **0.000 mm on every episode checked**. Every executor number
        produced before 2026-09-20 with the rig defaults is a measurement of
        this clamping.

        The values below follow the rig's own rule: set each cap at the p99 of
        demonstrated motion, so it binds about 1% of the time and still stops a
        blow-up. Measured over the 9,383 test chunks:

            in-plane per chunk   p99 246.88 mm, max 318.31
            |z| per chunk        p99 163.03 mm, max 234.64
            |z| per step         p99   3.57 mm in contact, 5.25 in approach
            force                p99  17.19 N,  max  21.03

        These are an OFFLINE EVALUATION envelope for a recorded Franka dataset.
        They are not safety limits for a robot and must never be loaded onto
        one: a 250 mm in-plane allowance on the UR7e would be a collision.
        """
        return cls(
            inplane_chunk_mm=250.0,
            z_chunk_mm=165.0,
            z_step_mm=3.6,
            z_step_free_mm=5.3,
            force_stop_n=25.0,
            contact_release_n=3.0,
        )

    def __post_init__(self) -> None:
        assert self.z_chunk_mm > 0 and self.z_step_mm > 0, "caps must be positive"
        assert self.z_step_mm <= self.z_chunk_mm, (
            f"a per-step cap ({self.z_step_mm}) above the per-chunk cap "
            f"({self.z_chunk_mm}) can never bind"
        )
        assert self.contact_release_n < self.force_stop_n, (
            "contact release must be below the hard stop"
        )
        assert self.z_step_free_mm >= self.z_step_mm, (
            f"the free-space per-step cap ({self.z_step_free_mm}) must not be "
            f"tighter than the in-contact one ({self.z_step_mm}), or approach "
            f"is more restricted than scanning"
        )


@dataclass
class EnvelopeResult:
    """What the envelope did, and why. Always inspect `violations`."""

    chunk_mm: np.ndarray                 # (H,3) possibly clamped, millimetres
    clamped: bool = False
    halted: bool = False                 # force stop or workspace: command NOTHING
    violations: list[str] = field(default_factory=list)
    scale_applied: float = 1.0
    #: "agree_contact" | "agree_free" | "disagree" | "no_mode"
    interlock: str = "no_mode"

    def to_dict(self) -> dict[str, Any]:
        return {"clamped": self.clamped, "halted": self.halted,
                "violations": list(self.violations),
                "scale_applied": self.scale_applied,
                "interlock": self.interlock}


def apply_envelope(
    chunk_mm: np.ndarray,
    *,
    force_n: float,
    limits: EnvelopeLimits | None = None,
    allow_retract: bool = False,
    z_now_m: float | None = None,
    predicted_stage: str | bool | None = None,
) -> EnvelopeResult:
    """Bound one action chunk before it reaches the controller.

    Args:
        chunk_mm: (H,3) cumulative displacement from the chunk's reference
            pose, in millimetres -- the same convention the evaluator uses
            (`REL_XYZ_ROT6D` translation, scaled). A (H,9) chunk is accepted and
            only its first three columns are bounded; rotation is passed through.
        force_n: measured contact force magnitude at the moment of prediction.
        allow_retract: an EXPLICIT non-policy authorisation to leave the
            surface. This is the supervisor's decision, never the policy's.
        z_now_m: current absolute z in the base frame, for the workspace check.
        predicted_stage: the mode head's belief about contact -- True/"contact"
            or False/"non_contact"/"approach". None disables the interlock and
            leaves behaviour exactly as it was.

    Returns:
        An `EnvelopeResult`. When `halted`, command nothing and retract.

    The interlock
    -------------
    **z freedom is granted only when the mode head and the force sensor agree
    the probe is out of contact. Any disagreement falls back to the bounded
    state.** That is the whole rule, and it is a conjunction so that it fails
    safe in both directions:

        mode      force     ->  z treatment
        free      free          agree: loose cap, descend normally
        free      loaded        DISAGREE: bounded. The model thinks it is free
                                and the probe is pressed into tissue. This is
                                where the 4.6% blow-ups live.
        contact   loaded        agree: tight cap, normal scanning
        contact   free          DISAGREE: bounded. Costs approach speed, never
                                unsafe.

    Why not "predicted contact + low force -> zero z", which is the form this
    was first specified in. Two measurements killed it. First it is inverted:
    on `rig_force_18hz_v2`, mean |dz| is 6.61 mm/s below 1 N and 0.53 mm/s
    above 3 N -- **low force means the probe is in transit along z**, so
    refusing z there deletes the approach and the interlock latches. Second it
    is structurally inert: with a perfect mode head trained on force-derived
    labels, a threshold equal to the label threshold fires on 0.00% of steps
    (the two predicates are the same), and a threshold above it fires on 35.9%,
    zeroing real motion of up to 94.6 mm/s. There is no setting between them
    that does anything useful.

    And it CLAMPS, never zeroes. A zero is a latch -- a probe that may not move
    in z cannot reach the surface, so it can never generate the force that
    would release it. The in-contact cap still permits 9 mm/s of descent
    against a demonstrated approach p90 of 7.74 mm/s.
    """
    lim = limits or EnvelopeLimits()
    a = np.asarray(chunk_mm, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] >= 3, f"expected (H,>=3), got {a.shape}"
    xyz = a[:, :3].copy()
    res = EnvelopeResult(chunk_mm=xyz)

    # --- 1. force hard stop. Cheapest, most certain, and independent. -------
    if force_n > lim.force_stop_n:
        res.halted = True
        res.violations.append(
            f"force {force_n:.2f} N exceeds hard stop {lim.force_stop_n} N")
        res.chunk_mm = np.zeros_like(xyz)
        return res

    # --- 2. workspace in z --------------------------------------------------
    if lim.z_workspace_m is not None and z_now_m is not None:
        lo, hi = lim.z_workspace_m
        if not (lo <= z_now_m <= hi):
            res.halted = True
            res.violations.append(
                f"z {z_now_m:.4f} m outside workspace [{lo:.4f}, {hi:.4f}]")
            res.chunk_mm = np.zeros_like(xyz)
            return res

    # --- 2b. the mode/force interlock --------------------------------------
    measured_contact = force_n >= lim.contact_release_n
    if predicted_stage is None:
        res.interlock = "no_mode"
        in_contact = measured_contact
    else:
        predicted_contact = (
            bool(predicted_stage) if isinstance(predicted_stage, bool)
            else str(predicted_stage).lower() in ("contact", "contact_onset",
                                                  "sweeping", "holding", "true")
        )
        if predicted_contact == measured_contact:
            res.interlock = "agree_contact" if measured_contact else "agree_free"
            in_contact = measured_contact
        else:
            # Disagreement resolves to the conservative state, both ways round.
            res.interlock = "disagree"
            res.violations.append(
                f"mode says {'contact' if predicted_contact else 'free'}, force "
                f"{force_n:.2f} N says {'contact' if measured_contact else 'free'}: "
                f"z bounded"
            )
            in_contact = True
    z_bounded = in_contact and not allow_retract

    # --- 3. per-step z rate limit ------------------------------------------
    if z_bounded:
        steps = np.diff(xyz[:, 2], prepend=0.0)
        worst = float(np.abs(steps).max()) if steps.size else 0.0
        if worst > lim.z_step_mm:
            res.violations.append(
                f"per-step z {worst:.3f} mm exceeds {lim.z_step_mm} mm")
            steps = np.clip(steps, -lim.z_step_mm, lim.z_step_mm)
            xyz[:, 2] = np.cumsum(steps)
            res.clamped = True

    # --- 4. per-chunk cumulative z cap -------------------------------------
    if z_bounded:
        reach = float(np.abs(xyz[:, 2]).max())
        if reach > lim.z_chunk_mm:
            res.violations.append(
                f"cumulative z {reach:.3f} mm exceeds {lim.z_chunk_mm} mm")
            xyz[:, 2] *= lim.z_chunk_mm / reach
            res.clamped = True

    # --- 4b. free-space per-step cap ---------------------------------------
    # Out of contact the tight caps are released, but not to infinity: nothing
    # used to bound a plunge commanded from free space, and a 20-30 mm lunge
    # into tissue starts there.
    if not z_bounded:
        steps = np.diff(xyz[:, 2], prepend=0.0)
        worst = float(np.abs(steps).max()) if steps.size else 0.0
        if worst > lim.z_step_free_mm:
            res.violations.append(
                f"free-space per-step z {worst:.3f} mm exceeds "
                f"{lim.z_step_free_mm} mm")
            steps = np.clip(steps, -lim.z_step_free_mm, lim.z_step_free_mm)
            xyz[:, 2] = np.cumsum(steps)
            res.clamped = True

    # --- 5. in-plane cap ----------------------------------------------------
    reach = float(np.linalg.norm(xyz[:, :2], axis=1).max())
    if reach > lim.inplane_chunk_mm:
        res.violations.append(
            f"in-plane {reach:.3f} mm exceeds {lim.inplane_chunk_mm} mm")
        s = lim.inplane_chunk_mm / reach
        xyz[:, :2] *= s
        res.scale_applied = s
        res.clamped = True

    res.chunk_mm = xyz
    return res


def audit_envelope(
    pred_mm: np.ndarray,
    force_n: np.ndarray,
    *,
    limits: EnvelopeLimits | None = None,
) -> dict[str, Any]:
    """Replay many chunks through the envelope and report what it would stop.

    Use this to prove a guard against recorded predictions BEFORE any hardware
    run -- including the chunks a policy is known to fail on. `pred_mm` is
    (N,H,3) cumulative millimetres; `force_n` is (N,).
    """
    p = np.asarray(pred_mm, dtype=np.float64)
    f = np.asarray(force_n, dtype=np.float64)
    assert p.ndim == 3 and p.shape[2] >= 3, f"expected (N,H,>=3), got {p.shape}"
    assert len(f) == len(p), "one force reading per chunk"
    n_clamped = n_halted = 0
    z_before, z_after = [], []
    for i in range(len(p)):
        r = apply_envelope(p[i], force_n=float(f[i]), limits=limits)
        n_clamped += int(r.clamped)
        n_halted += int(r.halted)
        z_before.append(float(np.abs(p[i, :, 2]).max()))
        z_after.append(float(np.abs(r.chunk_mm[:, 2]).max()))
    zb, za = np.asarray(z_before), np.asarray(z_after)
    return {
        "n_chunks": int(len(p)),
        "n_clamped": n_clamped,
        "n_halted": n_halted,
        "clamp_rate": n_clamped / len(p),
        "max_z_before_mm": float(zb.max()),
        "max_z_after_mm": float(za.max()),
        "n_over_5mm_before": int((zb > 5).sum()),
        "n_over_5mm_after": int((za > 5).sum()),
    }
