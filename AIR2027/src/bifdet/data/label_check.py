"""Suspicious frames in a US_ANN export: places where a person should look again. It never changes a label.

Each reason is a run of frames:
  short_state      a state that lasts less than MIN_RUN frames
  no_split         trunk next to branches with no split between them
  vein2_gap        up to MAX_GAP frames without a vein 2 box between frames that show vein 2: a box may be missing
  other_scans_say  at the same probe position, most other scans of the session show the opposite (trunk against branches,
                   or vein 2 against no vein 2 box)
The position reason assumes that the phantom does not move inside a session. If more than MAX_SHARE of the compared frames
disagree, the phantom has probably moved, and that session is left out of this reason.
All limits are proposed values, not measured ones.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from bifdet.data.us_ann import BRANCHES, _runs

MIN_RUN = 8              # frames, about 0.3 s; US_ANN smooths its own drafts at the same length (frame_desc.py, MIN_RUN)
MAX_GAP = 30             # frames, about 1 s
RADIUS_MM = 2.0          # two probe positions closer than this are "the same place"
OWN_GAP_S = 2.0          # a scan is compared with itself only this long before or after
MAX_SHARE = 0.3
VEIN2 = ("trunk", "split", "branches")
OPPOSITE = {"trunk": ("branches",), "branches": ("trunk",), "none": VEIN2}
SAME = {"trunk": ("trunk",), "branches": ("branches",), "none": ("none",)}


def state_runs(states: Sequence[str]) -> list[tuple[int, int, str]]:
    s = np.asarray(states, dtype=object)
    cut = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    end = np.r_[cut[1:] - 1, len(s) - 1]
    return [(int(a), int(b), str(s[a])) for a, b in zip(cut, end)]


def one_scan(states: Sequence[str]) -> list[tuple[int, int, str]]:
    """(first frame, last frame, reason) from the order of the states alone."""
    runs = state_runs(states)
    out = [(a, b, "short_state") for a, b, _ in runs if b - a + 1 < MIN_RUN]
    for (_, b, s), (c, _, t) in zip(runs, runs[1:]):
        if {s, t} == {"trunk", "branches"}:
            out.append((b, c, "no_split"))
    for (_, _, s), (a, b, m), (_, _, t) in zip(runs, runs[1:], runs[2:]):
        if m == "other" and s in VEIN2 and t in VEIN2 and MIN_RUN <= b - a + 1 <= MAX_GAP:
            out.append((a, b, "vein2_gap"))
    return sorted(out)


def shown(records: Sequence[dict[str, Any]], states: Sequence[str]) -> np.ndarray:
    """The state, with "none" for `other` frames without any vein 2 box. One branch or a cut branch stays `other`."""
    out = np.asarray(states, dtype=object).copy()
    for i, r in enumerate(records):
        if out[i] == "other" and not any(b.get("box") and b.get("state") != "not visible" and
                                         b["label"] in ("vein_2", *BRANCHES) for b in r.get("boxes") or []):
            out[i] = "none"
    return out


def other_scans(scans: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[dict[str, list[tuple[int, int]]], float]:
    """Scans of ONE session: {name: (shown states, probe position mm (n, 3), time s)}. Each scan has one vote at a place.
    Returns the runs in which the votes are against the frame, and the share of compared frames that they make up."""
    kinds = ("none", *VEIN2)
    xyz = {k: np.asarray(p, dtype=float) for k, (_, p, _) in scans.items()}
    ok = {k: np.isfinite(p).all(1) for k, p in xyz.items()}
    trees = {(k, s): (np.flatnonzero(ok[k] & (scans[k][0] == s))) for k in scans for s in kinds}
    index = {ks: cKDTree(xyz[ks[0]][i]) for ks, i in trees.items() if len(i)}
    bad, compared = {}, 0
    for name, (state, _, t) in scans.items():
        flag = np.zeros(len(state), dtype=bool)
        for kind in OPPOSITE:
            rows = np.flatnonzero(ok[name] & (state == kind))
            if not len(rows):
                continue
            votes = np.zeros((len(rows), 2))                       # scans that say the same, scans that say the opposite
            for other in scans:
                n = np.zeros((len(rows), 2))
                for col, group in enumerate((SAME[kind], OPPOSITE[kind])):
                    for s in group:
                        if (other, s) not in index:
                            continue
                        near = index[other, s].query_ball_point(xyz[name][rows], RADIUS_MM)
                        if other == name:
                            u = t[trees[other, s]]
                            n[:, col] += [int((np.abs(u[j] - t[r]) >= OWN_GAP_S).sum()) if j else 0
                                          for j, r in zip(near, rows)]
                        else:
                            n[:, col] += [len(j) for j in near]
                votes[:, 0] += (n[:, 0] >= n[:, 1]) & (n[:, 0] > 0)
                votes[:, 1] += n[:, 1] > n[:, 0]
            compared += int((votes.sum(1) > 0).sum())
            flag[rows] = votes[:, 1] > votes[:, 0]
        bad[name] = flag
    share = sum(int(f.sum()) for f in bad.values()) / compared if compared else 0.0
    return {k: [r for r in _runs(f) if r[1] - r[0] + 1 >= MIN_RUN] for k, f in bad.items()}, share
