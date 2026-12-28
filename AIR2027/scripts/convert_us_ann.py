#!/usr/bin/env python
"""US_ANN export -> reviewed branch labels, the CSV that scripts/build_labels.py --branch-labels reads.

    python scripts/convert_us_ann.py --export <us_ann exports/NAME> --dataset <LeRobot export> --episodes <map> \
        --annotator <name> --out data/v2/labels/branch_segments.csv

--episodes: JSON {"0": "<session>/<ep>", ...} or the meta/episodes.jsonl of US_ANN's language export.
--annotator: several names are tried in order for each episode, e.g. the lead first, then the annotators.

The label is the vein 2 state that a person accepted or corrected in US_ANN, for every frame. Nothing is written, and the
frames are listed, if frames are unchecked or if the state contradicts the boxes for more than ten frames. Episodes without
any vein 2 box have no state step: there, the boxes must have been checked near every change. The column label_source says
where each label comes from (accepted, corrected, boxes; automated only in a draft). With --draft the file is written all the same, as <out>.draft.csv: for looking at, not for training.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bifdet.data import us_ann as U
from bifdet.data.dataset import load_frames_table

MAX_GAP_MS = 50.0        # about 1.5 frames at 30 Hz; a larger gap means the wrong episode or a wrong time origin


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--annotator", nargs="+", required=True)
    ap.add_argument("--only", type=int, nargs="+", default=None, help="dataset episodes, e.g. the second rater's 10%%")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    ids = U.episode_ids(a.episodes)
    df = load_frames_table(a.dataset)
    want = sorted(a.only if a.only is not None else df["episode_index"].unique())
    parts, problems = [], []
    for e in map(int, want):
        g = df[df["episode_index"] == e]
        if g.empty or e not in ids:
            problems.append(f"episode {e}: not in the dataset or not in {a.episodes.name}")
            continue
        folder = a.export / ids[e]
        who = next((n for n in a.annotator if (folder / f"frame_states.{n}.jsonl").exists()), None)
        if who is None:
            problems.append(f"episode {e} ({ids[e]}): no export by {', '.join(a.annotator)}")
            continue
        rec, objects, width = U.read_episode(folder, who)
        j, gap = U.nearest_frames(g["timestamp"].to_numpy(), np.array([r["t_ns"] for r in rec], dtype=np.int64))
        if gap > MAX_GAP_MS:
            problems.append(f"episode {e} ({ids[e]}): {gap:.0f} ms between a dataset frame and its ultrasound frame")
            continue
        try:
            states, sources = U.final_states(rec, width)
        except ValueError as err:
            problems.append(f"episode {e} ({ids[e]}, {who}): {err}")
            continue
        here = f"episode {e} ({ids[e]}, {who})"
        if "boxes" in sources:
            todo = U.unreviewed_changes(states, U.reviewed_frames(rec, objects))
            if todo:
                problems.append(f"{here}: no vein 2, and the boxes were not checked near US_ANN frames {todo}")
        if left := U.unchecked(sources):
            problems.append(f"{here}: vein 2 state not checked in US_ANN frames {left}")
        if bad := U.contradictions(rec, states, sources, width):
            problems.append(f"{here}: the state does not fit the boxes in US_ANN frames {bad}")
        s, src = np.array(states, dtype=object)[j], np.array(sources, dtype=object)[j]
        parts.append(U.segments(e, g["frame_index"].to_numpy(), s, U.branch_visible(s), src))
        n = pd.Series(s).value_counts()
        print(f"episode {e:3d} {ids[e]:32s} {who:12s} " + "  ".join(f"{k} {int(n.get(k, 0))}" for k in U.VIEW_STATES)
              + f"  | corrected {np.mean(src == 'corrected'):.0%}")
    for p in problems:
        print("PROBLEM", p)
    if (problems and not a.draft) or not parts:
        print("nothing written")
        return 1
    out = a.out.with_suffix(".draft.csv") if a.draft else a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out, index=False)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
