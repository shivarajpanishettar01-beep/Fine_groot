"""Guards that sit between a predicted action chunk and the arm.

Three failures are already measured on this system, and none of them is a
modelling problem -- they are all loop-level, and all of them are cheap to
prevent:

1. **The inference tail overruns the chunk.** Measured latency over 12 calls:
   mean 163.5 ms, median 94.1 ms, p95 484.2 ms, max 783.0 ms. An 18 Hz per-step
   loop needs 55 ms and is impossible; chunked execution at 0.89 s per chunk
   works on the median and not on the tail, where a 783 ms forward eats most of
   the chunk it was supposed to replace. Without a watchdog the controller
   either re-executes a stale chunk or stalls mid-motion.

2. **The policy cannot hold still.** On the rig it loses the holding phase to
   `zero_delta` (0.455 mm vs 0.236 mm): with one B-mode frame and no velocity it
   cannot tell a stationary probe from a sweeping one, so it emits the average
   motion of the training set. `hold_deadband` makes "nearly still" mean
   "exactly still", which is what a supervised collection run wants.

3. **Blow-ups.** `sonata_groot.safety.apply_envelope` bounds these; it is not
   duplicated here. The intended composition is in `guarded_chunk`.

Nothing in this module touches a robot. It is pure arithmetic over numpy arrays
and a clock, so every branch is testable offline, which is the only reason to
trust it when it finally runs on an arm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["hold_deadband", "Command", "ChunkExecutor", "guarded_chunk"]


def _step_index(age_s: float, dt_s: float) -> int:
    """Which step of a chunk is due at `age_s`. Clamped at 0.

    The obvious `int(age // dt)` is wrong on exact step boundaries, and a
    control loop hits those constantly: at 30 Hz, `int((5/30) // (1/30))` is 4,
    not 5, because the division lands on 4.999999999999999. That makes the
    executor lag one step at every boundary -- a third of a step of latency
    added for free, and the reason a `replan_every` budget appeared to allow one
    step more than it does. Round to the nearest representable step first.
    """
    if age_s <= 0.0:
        return 0
    scaled = age_s / dt_s
    nearest = round(scaled)
    return int(nearest if abs(scaled - nearest) < 1e-9 else scaled // 1)


def hold_deadband(chunk_mm: np.ndarray, *, threshold_mm: float = 0.15) -> np.ndarray:
    """Freeze steps whose incremental motion is below `threshold_mm`.

    `chunk_mm` is (H,3) **cumulative** displacement from the chunk's reference
    pose -- the evaluator's convention.

    **This is an accumulator deadband, not a per-step filter, and the difference
    is the whole point.** Each step is compared against the last *emitted*
    position, not against its immediate predecessor. So:

    - **zero-mean jitter is removed.** A probe that should be stationary wobbles
      +-0.05 mm; the wobble never accumulates past the threshold, so every step
      repeats the held position and the output is exactly still.
    - **sustained slow motion survives, quantised.** A genuine 0.05 mm/step
      sweep does accumulate: the output holds for three steps, then emits a
      0.20 mm move, then holds again. Average velocity is preserved; only the
      resolution drops.

    A naive per-step filter (comparing each step to its neighbour) would delete
    the second case entirely -- it would silently refuse to execute any sweep
    slower than `threshold_mm` per step, which at 18 Hz is 2.7 mm/s, well inside
    the range a sonographer uses. That failure would look like a model problem
    and would not be.

    Args:
        chunk_mm: (H,>=3) cumulative displacement, millimetres. Columns beyond
            the first three (rotation) are passed through untouched.
        threshold_mm: per-step increment below which motion is treated as zero.
            Default 0.15 mm is under the rig's holding-phase truth (`zero_delta`
            error 0.236 mm) and well under its sweeping motion, so it suppresses
            creep without eating real sweeps. Sweep it on your own data before
            raising it.

    Returns:
        A new array of the same shape; the input is not modified.
    """
    a = np.array(chunk_mm, dtype=np.float64, copy=True)
    assert a.ndim == 2 and a.shape[1] >= 3, f"expected (H,>=3), got {a.shape}"
    assert threshold_mm >= 0.0, "threshold must be non-negative"
    if threshold_mm == 0.0 or a.shape[0] == 0:
        return a

    prev = np.zeros(3, dtype=np.float64)     # reference pose = zero displacement
    for i in range(a.shape[0]):
        step = a[i, :3] - prev
        if float(np.linalg.norm(step)) < threshold_mm:
            a[i, :3] = prev                  # command "stay", not "creep"
        prev = a[i, :3].copy()
    return a


@dataclass
class Command:
    """What to send this tick, and why."""

    kind: str                                # "move" | "hold"
    xyz_mm: np.ndarray                       # (3,) cumulative target, millimetres
    step: int | None = None                  # index consumed from the chunk
    age_s: float = 0.0
    reason: str = ""

    @property
    def holding(self) -> bool:
        return self.kind == "hold"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "xyz_mm": [round(float(v), 6) for v in self.xyz_mm],
                "step": self.step, "age_s": round(self.age_s, 4), "reason": self.reason}


class ChunkExecutor:
    """Plays out one action chunk against a clock, holding when it runs dry.

    The contract is deliberately blunt: **when in doubt, hold the last commanded
    pose.** A held pose is always safe on a probe already in contact; a stale
    or extrapolated motion is not.

    Hold happens when
      - no chunk has ever been submitted (startup),
      - the current chunk is exhausted because inference has not delivered the
        next one in time (the p95 tail), or
      - the caller explicitly reports the gate as closed via `hold()`.

    Every hold caused by an overrun is counted. `stats` is the number to read
    after a session: if `overrun_ticks` is a meaningful fraction of `ticks`, the
    chunk horizon is too short for the measured latency and the loop is running
    on luck.

    Time is injected (`now_s`), never read from a global clock, so the tail
    behaviour is testable without sleeping.
    """

    def __init__(self, *, dt_s: float, replan_every: int | None = None,
                 hold_on_exhaustion: bool = True) -> None:
        """`replan_every` caps how many steps of a chunk are ever executed.

        Executing a whole 50-step chunk open-loop is the worst way to use this
        policy. Measured on the held-out split, the mean error over the steps
        actually executed depends almost entirely on this number:

            replan every   executed error   vs full chunk   rate     budget
                 1 step         0.48 mm          20.2x     30 Hz      33 ms
                 2 steps        0.71 mm          13.7x     15 Hz      67 ms
                 5 steps        1.38 mm           7.0x      6 Hz     167 ms
                10 steps        2.45 mm           4.0x      3 Hz     333 ms
                50 steps        9.70 mm           1.0x     0.6 Hz   1667 ms

        Five is the default because it is the fastest rate the measured latency
        can actually sustain: it leaves 167 ms against a median forward pass of
        94 ms. It does NOT cover the p95 of 484 ms, which is why the overrun
        watchdog is not optional -- at 6 Hz roughly one prediction in twenty
        arrives late, and those ticks must hold rather than extrapolate.

        None means "play the whole chunk", the previous behaviour.
        """
        assert dt_s > 0, "dt_s must be positive"
        assert replan_every is None or replan_every >= 1, "replan_every must be >= 1"
        self.dt_s = float(dt_s)
        self.replan_every = None if replan_every is None else int(replan_every)
        self.hold_on_exhaustion = bool(hold_on_exhaustion)
        self._late_replans = 0
        self._chunk: np.ndarray | None = None
        self._t0: float = 0.0
        self._last_xyz = np.zeros(3, dtype=np.float64)
        self._ticks = 0
        self._overrun_ticks = 0
        self._chunks = 0

    @property
    def stats(self) -> dict[str, Any]:
        frac = self._overrun_ticks / self._ticks if self._ticks else 0.0
        return {"ticks": self._ticks, "overrun_ticks": self._overrun_ticks,
                "overrun_fraction": round(frac, 6), "chunks": self._chunks,
                "late_replans": self._late_replans,
                "replan_every": self.replan_every}

    def submit(self, chunk_mm: np.ndarray, *, now_s: float) -> None:
        """Install a freshly predicted chunk, valid from `now_s`."""
        a = np.asarray(chunk_mm, dtype=np.float64)
        assert a.ndim == 2 and a.shape[1] >= 3, f"expected (H,>=3), got {a.shape}"
        assert a.shape[0] > 0, "an empty chunk commands nothing; do not submit it"
        self._chunk = a[:, :3].copy()
        self._t0 = float(now_s)
        self._chunks += 1

    def command(self, now_s: float) -> Command:
        """The command for this tick."""
        self._ticks += 1
        if self._chunk is None:
            return Command("hold", self._last_xyz.copy(), None, 0.0,
                           "no chunk submitted yet")

        age = float(now_s) - self._t0
        # Negative age means the caller's clock went backwards between submit
        # and command. Clamp to step 0 rather than indexing with a negative,
        # which would silently play the END of the chunk.
        idx = _step_index(age, self.dt_s)

        # A chunk is spent at `replan_every`, not at its full horizon: the steps
        # beyond it are the inaccurate ones and exist only as a fallback.
        usable = self._chunk.shape[0]
        if self.replan_every is not None:
            usable = min(usable, self.replan_every)

        if idx >= usable:
            if self.hold_on_exhaustion:
                self._overrun_ticks += 1
                if self.replan_every is not None and usable < self._chunk.shape[0]:
                    self._late_replans += 1
                    return Command("hold", self._last_xyz.copy(), None, age,
                                   f"replan overdue: {usable} steps executed by "
                                   f"{age:.3f}s and no new chunk has arrived")
                return Command("hold", self._last_xyz.copy(), None, age,
                               f"chunk exhausted at {age:.3f}s "
                               f"({self._chunk.shape[0]} steps x {self.dt_s:.3f}s); "
                               f"next prediction is late")
            idx = usable - 1                     # explicit opt-in to clamping

        self._last_xyz = self._chunk[idx].copy()
        return Command("move", self._last_xyz.copy(), idx, age, "")


    def needs_replan(self, now_s: float, *, lead_steps: int = 1) -> bool:
        """Should a new prediction be started now?

        `lead_steps` starts inference that many steps early, which is the whole
        point: a forward pass takes ~94 ms and a step is 33 ms, so asking only
        once the chunk is spent guarantees a gap. With `replan_every=5` and
        `lead_steps=3`, prediction begins two steps in and has ~100 ms to land.

        Returns True when no chunk has been submitted at all.
        """
        if self._chunk is None:
            return True
        usable = self._chunk.shape[0]
        if self.replan_every is not None:
            usable = min(usable, self.replan_every)
        idx = _step_index(float(now_s) - self._t0, self.dt_s)
        return idx >= max(usable - int(lead_steps), 0)

    def hold(self, reason: str = "gate closed") -> Command:
        """Force a hold this tick -- coupling gate, operator override, exception."""
        self._ticks += 1
        self._chunk = None
        return Command("hold", self._last_xyz.copy(), None, 0.0, reason)


def guarded_chunk(
    chunk_mm: np.ndarray,
    *,
    force_n: float,
    coupled: bool = True,
    deadband_mm: float = 0.15,
    envelope: Callable[..., Any] | None = None,
    **envelope_kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The full guard stack for one chunk, in the order that matters.

    1. **Coupling gate.** An uncoupled probe is imaging nothing, so the chunk
       was predicted from noise. Return zeros -- hold position. This is first
       because no amount of bounding makes a hallucinated chunk meaningful.
    2. **Deadband.** Suppress creep (`hold_deadband`).
    3. **Envelope.** Bound magnitude and force (`safety.apply_envelope`).

    The envelope is injected rather than imported so this stays a pure function
    of its arguments in tests, and so a caller can substitute limits measured
    for a different probe.

    Returns:
        `(chunk_mm, report)` where the report always carries `held`, `reason`
        and the envelope's own `to_dict()` when it ran.
    """
    a = np.asarray(chunk_mm, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] >= 3, f"expected (H,>=3), got {a.shape}"
    report: dict[str, Any] = {"held": False, "reason": "", "deadband_mm": deadband_mm}

    if not coupled:
        report.update(held=True, reason="coupling gate closed: probe is not "
                                        "imaging tissue, chunk discarded")
        return np.zeros_like(a[:, :3]), report

    out = hold_deadband(a, threshold_mm=deadband_mm)
    if envelope is not None:
        res = envelope(out, force_n=force_n, **envelope_kwargs)
        out = np.asarray(res.chunk_mm, dtype=np.float64)
        report["envelope"] = res.to_dict()
        if getattr(res, "halted", False):
            report.update(held=True, reason="envelope halted the chunk")
            return np.zeros_like(out), report
    return out, report


# --------------------------------------------------------------------------
# The receding-horizon controller
# --------------------------------------------------------------------------

DEFAULT_DEADBAND_MM_S = 2.7
"""Below this the command is "stay", not "creep".

2.7 mm/s is 0.15 mm per step at 18 Hz -- the same threshold `hold_deadband`
already applies inside a chunk, restated as a rate so it survives a change of
control frequency. Measured in-contact motion has a p95 of 1.28 mm/s, so this
does not filter real scanning; what it filters is the sub-pixel wander that
turns into centimetres of creep when accumulated over a minute.
"""


@dataclass
class Emission:
    """One tick's output, and everything that shaped it.

    This is the trace record. It exists because a blow-up is visible at the
    step it happens and invisible three days later in a table: whichever of
    ensembling, the deadband, the envelope or the interlock changed the command
    is named here, per step, with the force and mode that drove it.
    """

    t: int                                  # absolute step index
    time_s: float
    kind: str                               # "move" | "hold"
    pose_mm: np.ndarray                     # (3,) emitted target, base frame
    raw_mm: np.ndarray | None = None        # blended, before deadband/clip
    force_n: float = float("nan")
    predicted_stage: str | None = None
    mode_logit: float | None = None
    interlock: str = "no_mode"
    clamped: bool = False
    halted: bool = False
    deadbanded: bool = False
    n_blended: int = 0                      # chunks that voted for this step
    chunk_age_steps: int | None = None
    violations: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t, "time_s": round(self.time_s, 5), "kind": self.kind,
            "pose_mm": [round(float(v), 6) for v in self.pose_mm],
            "raw_mm": None if self.raw_mm is None else
                      [round(float(v), 6) for v in self.raw_mm],
            "force_n": round(float(self.force_n), 4),
            "predicted_stage": self.predicted_stage,
            "mode_logit": None if self.mode_logit is None
                          else round(float(self.mode_logit), 5),
            "interlock": self.interlock, "clamped": self.clamped,
            "halted": self.halted, "deadbanded": self.deadbanded,
            "n_blended": self.n_blended, "chunk_age_steps": self.chunk_age_steps,
            "violations": list(self.violations), "reason": self.reason,
        }


class RecedingHorizonExecutor:
    """One controller, used by the offline evaluator AND the rig loop.

    **Why one object.** If the thing scored offline is not the thing that runs
    on the arm, the offline number describes a program nobody executes. That is
    the standard way a project like this loses a month, and it is why
    `scripts/eval_trajectory.py` is a caller of this class rather than a second
    implementation of it.

    Per step, in this order:

      1. a chunk arrives (from a policy, or from a recording) with the
         reference pose it was predicted against;
      2. the RELATIVE chunk is bounded by `safety.apply_envelope` -- per-step
         and per-chunk z caps, in-plane cap, workspace, force stop, and the
         mode-vs-force interlock -- while it is still relative, because that is
         the frame every one of those limits is expressed in;
      3. the bounded chunk is composed into base_link by
         `actions.from_relative_chunk`, which ADDS the translation without
         rotating it by the reference orientation. That is GR00T-H's
         convention: the action is a base-frame displacement, not a tool-frame
         one. "Fixing" it tilts every path by the probe's orientation and still
         looks plausible;
      4. overlapping predictions for the same absolute step are blended
         ACT-style, exponentially weighted towards the freshest;
      5. the blended target is deadbanded against the **last emitted** pose,
         not against its predecessor -- comparing against the predecessor lets
         a string of sub-threshold steps accumulate into exactly the creep the
         deadband exists to stop;
      6. the result is emitted and the clock advances by the stride.

    Timing is injected (`now_s`) and never read from a global clock, so the
    overrun tail is testable without sleeping.
    """

    def __init__(
        self,
        *,
        dt_s: float,
        stride: int = 5,
        limits: Any = None,
        deadband_mm_s: float = DEFAULT_DEADBAND_MM_S,
        ensemble_weight: float = 0.5,
        max_chunk_age_steps: int | None = None,
        trace: bool = True,
    ) -> None:
        """`ensemble_weight` is ACT's `m`: weight exp(-m * age_in_chunks).

        0 averages every live prediction equally; large values collapse to
        "use the newest". 0.5 is ACT's reported default and leaves a two-chunk
        memory that is short enough to track a real change.

        `max_chunk_age_steps` discards a chunk whose reference step is older
        than this. It is the staleness guard for the asynchronous path: a
        prediction that arrives after the arm has already moved past its
        reference describes a pose the probe is no longer at. Defaults to the
        stride, i.e. one replan period.
        """
        assert dt_s > 0, "dt_s must be positive"
        assert stride >= 1, "stride must be at least one step"
        assert ensemble_weight >= 0, "ensemble_weight must be non-negative"
        from . import safety as _safety

        self.dt_s = float(dt_s)
        self.stride = int(stride)
        self.limits = limits if limits is not None else _safety.EnvelopeLimits()
        self.deadband_mm = float(deadband_mm_s) * self.dt_s
        self.ensemble_weight = float(ensemble_weight)
        self.max_chunk_age_steps = (
            int(stride) if max_chunk_age_steps is None else int(max_chunk_age_steps)
        )
        self.keep_trace = bool(trace)

        # absolute step -> list of (pose_mm, chunk_serial, age_rank_at_submit)
        self._votes: dict[int, list[tuple[np.ndarray, int]]] = {}
        self._chunk_serial = 0
        self._last_emitted: np.ndarray | None = None
        self._trace: list[Emission] = []
        self._n_submitted = 0
        self._n_discarded_stale = 0
        self._n_halted = 0
        self._n_deadbanded = 0
        self._n_clamped = 0
        self._n_holds = 0
        self._ticks = 0

    # -- input -------------------------------------------------------------

    def submit(
        self,
        chunk: np.ndarray,
        reference_pose: np.ndarray,
        *,
        reference_step: int,
        current_step: int | None = None,
        force_n: float,
        predicted_stage: str | bool | None = None,
        allow_retract: bool = False,
    ) -> dict[str, Any]:
        """Bound, compose and register one predicted chunk.

        `chunk` is (H, 9) REL_XYZ_ROT6D in metres/rot6d, relative to
        `reference_pose` (6,) at absolute step `reference_step`. Returns the
        envelope record plus what was registered; a stale chunk is dropped and
        says so.
        """
        from . import actions as A
        from . import safety as _safety

        a = np.asarray(chunk, dtype=np.float64)
        assert a.ndim == 2 and a.shape[1] >= A.RELATIVE_DIM, (
            f"expected (H,>={A.RELATIVE_DIM}) REL_XYZ_ROT6D chunk, got {a.shape}"
        )
        ref = np.asarray(reference_pose, dtype=np.float64).reshape(-1)
        assert ref.shape == (A.POSE_DIM,), (
            f"reference_pose must be ({A.POSE_DIM},) xyz+Euler, got {ref.shape}"
        )

        now = reference_step if current_step is None else int(current_step)
        age = now - int(reference_step)
        if age > self.max_chunk_age_steps:
            self._n_discarded_stale += 1
            return {"registered": False, "reason": "stale",
                    "age_steps": age, "max_age_steps": self.max_chunk_age_steps}

        # 2. bound while still relative -- every limit is in this frame
        rel_mm = a[:, :3] * _safety.M_TO_MM
        env = _safety.apply_envelope(
            rel_mm, force_n=float(force_n), limits=self.limits,
            allow_retract=allow_retract, z_now_m=float(ref[2]),
            predicted_stage=predicted_stage,
        )
        if env.halted:
            self._n_halted += 1
            return {"registered": False, "reason": "halted",
                    "envelope": env.to_dict()}
        if env.clamped:
            self._n_clamped += 1

        bounded = a[:, : A.RELATIVE_DIM].copy()
        bounded[:, :3] = env.chunk_mm / _safety.M_TO_MM

        # 3. compose into base_link (translation added, not rotated)
        abs_mm = A.from_relative_chunk(bounded, ref)[:, 0:3] * _safety.M_TO_MM

        # 4. register one vote per absolute step
        self._chunk_serial += 1
        self._n_submitted += 1
        for j in range(abs_mm.shape[0]):
            self._votes.setdefault(int(reference_step) + 1 + j, []).append(
                (abs_mm[j].copy(), self._chunk_serial)
            )
        return {"registered": True, "serial": self._chunk_serial,
                "first_step": int(reference_step) + 1,
                "last_step": int(reference_step) + abs_mm.shape[0],
                "envelope": env.to_dict(), "age_steps": age}

    # -- output ------------------------------------------------------------

    def step(
        self,
        t: int,
        *,
        time_s: float | None = None,
        force_n: float = float("nan"),
        predicted_stage: str | bool | None = None,
        mode_logit: float | None = None,
    ) -> Emission:
        """Emit the command for absolute step `t`."""
        self._ticks += 1
        when = t * self.dt_s if time_s is None else float(time_s)
        votes = self._votes.get(int(t), [])

        if not votes:
            self._n_holds += 1
            pose = (self._last_emitted.copy() if self._last_emitted is not None
                    else np.zeros(3))
            em = Emission(t=int(t), time_s=when, kind="hold", pose_mm=pose,
                          force_n=force_n, predicted_stage=_stage_name(predicted_stage),
                          mode_logit=mode_logit, n_blended=0,
                          reason="no prediction covers this step -- holding")
            return self._record(em)

        blended, newest = self._blend(votes)

        # 5. deadband against the LAST EMITTED pose
        deadbanded = False
        pose = blended
        if self._last_emitted is not None:
            if float(np.linalg.norm(blended - self._last_emitted)) < self.deadband_mm:
                pose = self._last_emitted.copy()
                deadbanded = True
                self._n_deadbanded += 1

        self._last_emitted = pose.copy()
        em = Emission(
            t=int(t), time_s=when, kind="hold" if deadbanded else "move",
            pose_mm=pose, raw_mm=blended, force_n=force_n,
            predicted_stage=_stage_name(predicted_stage), mode_logit=mode_logit,
            deadbanded=deadbanded, n_blended=len(votes),
            chunk_age_steps=self._chunk_serial - newest,
            reason="below deadband -- commanding stay" if deadbanded else "",
        )
        return self._record(em)

    def _blend(self, votes: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, int]:
        """ACT-style exponential blend, weighted towards the freshest chunk."""
        newest = max(s for _, s in votes)
        weights = np.array([np.exp(-self.ensemble_weight * (newest - s))
                            for _, s in votes], dtype=np.float64)
        weights /= weights.sum()
        stacked = np.stack([p for p, _ in votes])
        return (weights[:, None] * stacked).sum(axis=0), newest

    def _record(self, em: Emission) -> Emission:
        if em.kind == "hold" and not em.deadbanded:
            pass
        if self.keep_trace:
            self._trace.append(em)
        # Votes for steps already past are dead weight; drop them so a long
        # session does not grow a dict entry per step forever.
        for key in [k for k in self._votes if k < em.t]:
            del self._votes[key]
        return em

    # -- reporting ---------------------------------------------------------

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "ticks": self._ticks,
            "chunks_submitted": self._n_submitted,
            "chunks_discarded_stale": self._n_discarded_stale,
            "chunks_halted": self._n_halted,
            "chunks_clamped": self._n_clamped,
            "holds": self._n_holds,
            "deadbanded": self._n_deadbanded,
            "hold_fraction": round(self._n_holds / self._ticks, 6) if self._ticks else 0.0,
            "stride": self.stride,
            "deadband_mm": round(self.deadband_mm, 6),
            "ensemble_weight": self.ensemble_weight,
        }

    def trace(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._trace]

    def save_trace(self, path: str | Path) -> Path:
        """Write the per-step trace. This is what the chunk-as-path plot reads."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(
            {"stats": self.stats, "dt_s": self.dt_s, "steps": self.trace()},
            indent=2,
        ))
        logger.info("wrote %d trace steps to %s", len(self._trace), p)
        return p


def _stage_name(stage: str | bool | None) -> str | None:
    if stage is None:
        return None
    if isinstance(stage, bool):
        return "contact" if stage else "non_contact"
    return str(stage)


# --------------------------------------------------------------------------
# Asynchronous inference
# --------------------------------------------------------------------------

class AsyncChunkFeeder:
    """Run inference off the control thread and deliver timestamped chunks.

    **Why this is not optional.** The measured forward pass is 94 ms median and
    484 ms at p95, against a 55.6 ms step at 18 Hz. Calling the policy inline
    means the controller misses between two and nine ticks every replan, and
    the arm is not holding during those ticks -- it is executing whatever it was
    last told, for as long as the tail lasts. Moving inference to its own thread
    turns a variable stall into a bounded staleness that the executor can see
    and discard.

    The contract is one prediction in flight at a time. A second request while
    one is running is dropped rather than queued: a queue would deliver
    predictions that are already stale on arrival, and the consumer would spend
    its budget discarding them.

    `latest()` is non-blocking and returns None when nothing new has landed --
    which the caller must treat as "keep executing the current chunk", not as
    an error. That is the whole point of the receding horizon.
    """

    def __init__(self, predict: Callable[..., Any], *, name: str = "feeder") -> None:
        import threading

        self._predict = predict
        self._lock = threading.Lock()
        self._result: tuple[int, Any] | None = None
        self._inflight = False
        self._thread: Any = None
        self._name = name
        self._n_requested = 0
        self._n_dropped = 0
        self._n_delivered = 0
        self._n_failed = 0
        self._last_error: str | None = None
        self._latencies: list[float] = []

    def request(self, reference_step: int, *args: Any, **kwargs: Any) -> bool:
        """Start a prediction. False when one is already in flight."""
        import threading
        import time

        with self._lock:
            if self._inflight:
                self._n_dropped += 1
                return False
            self._inflight = True
            self._n_requested += 1

        def run() -> None:
            t0 = time.perf_counter()
            try:
                out = self._predict(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 -- a failed prediction holds
                with self._lock:
                    self._n_failed += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._inflight = False
                logger.exception("inference failed at reference step %d",
                                 reference_step)
                return
            with self._lock:
                self._result = (int(reference_step), out)
                self._latencies.append(time.perf_counter() - t0)
                self._n_delivered += 1
                self._inflight = False

        self._thread = threading.Thread(target=run, daemon=True,
                                        name=f"{self._name}-{reference_step}")
        self._thread.start()
        return True

    def latest(self) -> tuple[int, Any] | None:
        """Take the newest completed prediction, or None. Non-blocking."""
        with self._lock:
            out, self._result = self._result, None
            return out

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._inflight

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            lat = list(self._latencies)
            return {
                "requested": self._n_requested,
                "delivered": self._n_delivered,
                "dropped_while_busy": self._n_dropped,
                "failed": self._n_failed,
                "last_error": self._last_error,
                "latency_ms_median": (
                    float(np.median(lat)) * 1000 if lat else float("nan")),
                "latency_ms_p95": (
                    float(np.percentile(lat, 95)) * 1000 if lat else float("nan")),
                "latency_ms_max": float(max(lat)) * 1000 if lat else float("nan"),
            }
