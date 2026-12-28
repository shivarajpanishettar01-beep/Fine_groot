#!/usr/bin/env python
"""List the frames of a US_ANN export that a person should look at again (src/bifdet/data/label_check.py for the reasons).

    python scripts/suspicious_frames.py --export <us_ann exports/NAME> --annotator <name> [--out suspicious.csv]

--annotator: several names are tried in order for each episode, as in scripts/convert_us_ann.py.
Reads every episode of the export; drafts that nobody has checked are listed too, so it can be used before the review as
well as after it. Open the episode in US_ANN, look at the frames, and correct the state there if it is wrong. A frame that is
right stays in the list: the list is a reminder, not an error. No label is changed here.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from bifdet.data import label_check as C
from bifdet.data import us_ann as U
from bifdet.utils.io import RESULTS

COLUMNS = ["us_ann_episode", "annotator", "start_frame", "end_frame", "start_s", "reason", "view_state", "label_source"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--annotator", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=RESULTS / "suspicious_frames.csv")
    a = ap.parse_args()
    found, meta, sessions, no_position = [], {}, defaultdict(dict), []
    for folder in sorted({p.parent for p in a.export.glob("*/*/frame_states.*.jsonl")}):
        eid = f"{folder.parent.name}/{folder.name}"
        who = next((n for n in a.annotator if (folder / f"frame_states.{n}.jsonl").exists()), None)
        if who is None:
            print(f"PROBLEM {eid}: no export by {', '.join(a.annotator)}")
            continue
        rec, _, width = U.read_episode(folder, who)
        try:
            states, sources = U.final_states(rec, width)
        except ValueError as err:
            print(f"PROBLEM {eid} ({who}): {err}")
            continue
        t = (np.array([r["t_ns"] for r in rec], dtype=np.int64) - int(rec[0]["t_ns"])) / 1e9
        meta[eid] = (who, states, sources, t)
        found += [(eid, *r) for r in C.one_scan(states)]
        found += [(eid, x, y, "state_against_boxes") for x, y in U.contradictions(rec, states, sources, width)]
        if any("probe_mm" in r for r in rec):
            xyz = np.array([r.get("probe_mm") or [np.nan] * 3 for r in rec], dtype=float)
            sessions[folder.parent.name][eid] = (C.shown(rec, states), xyz, t)
        else:
            no_position.append(eid)
    if not meta:
        print("no episode could be read")
        return 1
    for name, scans in sessions.items():
        bad, share = C.other_scans(scans)
        if share > C.MAX_SHARE:
            print(f"WARNING session {name}: {share:.0%} of the compared frames disagree about the same place. The phantom has "
                  "probably moved between scans; the position check is left out for this session.")
            continue
        found += [(eid, x, y, "other_scans_say") for eid, r in bad.items() for x, y in r]
    if no_position:
        print(f"WARNING no probe position in {len(no_position)} episode(s), so no position check: {', '.join(no_position)}")
    rows = []
    for eid, x, y, why in sorted(found):
        who, states, sources, t = meta[eid]
        rows.append((eid, who, x, y, round(float(t[x]), 2), why, "/".join(dict.fromkeys(states[x:y + 1])),
                     "/".join(dict.fromkeys(sources[x:y + 1]))))
    d = pd.DataFrame(rows, columns=COLUMNS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(d.to_string(index=False) if len(d) else "nothing suspicious")
    print(f"{len(d)} places in {d['us_ann_episode'].nunique()} of {len(meta)} episodes -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
