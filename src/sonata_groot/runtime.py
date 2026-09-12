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
from typing import Any, Callable

import numpy as np

__all__ = ["hold_deadband", "Command", "ChunkExecutor", "guarded_chunk"]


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

    def __init__(self, *, dt_s: float, hold_on_exhaustion: bool = True) -> None:
        assert dt_s > 0, "dt_s must be positive"
        self.dt_s = float(dt_s)
        self.hold_on_exhaustion = bool(hold_on_exhaustion)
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
                "overrun_fraction": round(frac, 6), "chunks": self._chunks}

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
        idx = int(max(age, 0.0) // self.dt_s)

        if idx >= self._chunk.shape[0]:
            if self.hold_on_exhaustion:
                self._overrun_ticks += 1
                return Command("hold", self._last_xyz.copy(), None, age,
                               f"chunk exhausted at {age:.3f}s "
                               f"({self._chunk.shape[0]} steps x {self.dt_s:.3f}s); "
                               f"next prediction is late")
            idx = self._chunk.shape[0] - 1       # explicit opt-in to clamping

        self._last_xyz = self._chunk[idx].copy()
        return Command("move", self._last_xyz.copy(), idx, age, "")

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
