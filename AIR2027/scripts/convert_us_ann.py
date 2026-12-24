#!/usr/bin/env python
"""US_ANN export -> reviewed branch labels, the CSV that scripts/build_labels.py --branch-labels reads.

    python scripts/convert_us_ann.py --export <us_ann exports/NAME> --dataset <LeRobot export> --episodes <map> \
        --annotator <name> --split-as {1,0,-1} --out data/v2/labels/branch_segments.csv

--episodes: JSON {"0": "<session>/<ep>", ...} or the meta/episodes.jsonl of US_ANN's language export.
--split-as: label of the frames where the two branches are still joining (docs/LABEL_RULE.md, section 4).
--annotator: several names are tried in order for each episode, e.g. the lead first, then the annotators.

Every change of state must have been looked at by a person within ten frames. If not, the frames are listed and nothing is
written. With --draft the file is written all the same, as <out>.draft.csv: for looking at, not for training.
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
    ap.add_argument("--split-as", type=int, choices=[1, 0, -1], required=True)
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
        states = [U.view_state(r, width) for r in rec]
        todo = U.unreviewed_changes(states, U.reviewed_frames(rec, objects))
        if todo:
            problems.append(f"episode {e} ({ids[e]}, {who}): not reviewed near US_ANN frames {todo}")
        s = np.array(states, dtype=object)[j]
        parts.append(U.segments(e, g["frame_index"].to_numpy(), s, U.branch_visible(s, a.split_as)))
        n = pd.Series(s).value_counts()
        print(f"episode {e:3d} {ids[e]:32s} {who:12s} " + "  ".join(f"{k} {int(n.get(k, 0))}" for k in U.VIEW_STATES))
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
