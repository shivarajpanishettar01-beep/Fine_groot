"""Detection rule: threshold crossing with a refractory window, and matching events to the human view onset.

`events_from_scores`: an event fires at frame i when score[i] >= theta and score[i-1] < theta (an upward crossing;
frame 0 counts if it starts above theta), and at least `refractory_s` has passed since the previous event.
Crossings inside the refractory window are ignored.

`match_events`: for each human onset, the first event within +/- tol_s of it is a TP. Every other event is an FP.
An onset with no event within +/- tol_s is an FN. This is the spec's definition, applied literally: a second
event near the same onset counts as an FP.

Joining stretches (v2 only; docs/LABEL_RULE.md, state `split`): the two branches are still joined, so the frame is not
scored. The bifurcation is already in the image, so an event there is never an FP. If the stretch leads straight into a
view, its first event is the TP of that view, however long the stretch is. Without `joining` the rule is the pilot's.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Event:
    t: float
    frame: int
    score: float


@dataclass
class Match:
    tp: list[tuple[float, Event]] = field(default_factory=list)    # (onset, event)
    fp: list[Event] = field(default_factory=list)
    fn: list[float] = field(default_factory=list)                   # onsets missed

    @property
    def n_tp(self) -> int:
        return len(self.tp)

    @property
    def n_fp(self) -> int:
        return len(self.fp)

    @property
    def n_fn(self) -> int:
        return len(self.fn)


def events_from_scores(scores: Sequence[float], times: Sequence[float], theta: float,
                       refractory_s: float = 1.0) -> list[Event]:
    s = np.asarray(scores, dtype=float)
    t = np.asarray(times, dtype=float)
    if s.shape != t.shape:
        raise ValueError("scores and times differ in length")
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("times must increase")
    above = s >= theta
    out: list[Event] = []
    last = -np.inf
    for i in range(len(s)):
        crossing = above[i] and (i == 0 or not above[i - 1])
        if crossing and t[i] - last >= refractory_s:
            out.append(Event(float(t[i]), i, float(s[i])))
            last = t[i]
    return out


JOIN_GAP_S = 0.2       # a joining stretch that ends at most this long before an onset leads straight into it


def match_events(events: Sequence[Event], onsets: Sequence[float], tol_s: float = 1.0,
                 joining: Sequence[tuple[float, float]] = ()) -> Match:
    """`joining`: (start, end) of the stretches in which the branches are still joined, in seconds."""
    m = Match()
    used: set[int] = set()
    for on in sorted(onsets):
        start = min((a for a, b in joining if a < on and 0 <= on - b <= JOIN_GAP_S), default=on)
        hit = next((k for k, ev in enumerate(events) if k not in used and
                    (abs(ev.t - on) <= tol_s or start <= ev.t <= on)), None)
        if hit is None:
            m.fn.append(float(on))
        else:
            used.add(hit)
            m.tp.append((float(on), events[hit]))
    m.fp = [ev for k, ev in enumerate(events)
            if k not in used and not any(a <= ev.t <= b for a, b in joining)]
    return m
