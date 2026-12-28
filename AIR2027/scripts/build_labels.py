#!/usr/bin/env python
"""Labelled dataset -> data/labels/frames.parquet (+ frames_s1/s2.parquet) and data/labels/episodes.json.

    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" python scripts/build_labels.py

Sessions come from data/labels/episode_sessions.json (the source paper's force-trace matching of each labelled
episode to its recording). Prints the counts to check against the source paper.

Any other run needs the image label `branch_visible` (RERUN_V2.md section 1), as a dataset column or as a file of
reviewed segments, and data/<run>/splits/blocks.json:
    BIFDET_RUN=v2 python scripts/build_labels.py --dataset <export> --branch-labels <segments.csv>
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json

from bifdet.data import labels as L
from bifdet.data.dataset import dataset_fps, load_frames_table
import argparse
from pathlib import Path

import pandas as pd

from bifdet.data.splits import SESSIONS, blocks
from bifdet.utils.io import IS_PILOT, LABELS, dataset_root, read_json, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None, help="labelled LeRobot dataset (default: paths.yaml)")
    ap.add_argument("--episode-sessions", type=Path, default=LABELS / "episode_sessions.json",
                    help="JSON with episode_to_session {episode_index: session}")
    ap.add_argument("--branch-labels", type=Path, default=None,
                    help="CSV: episode,start_frame,end_frame,view_state,branch_visible (both ends inclusive, every frame covered)")
    a = ap.parse_args()
    root = dataset_root(a.dataset)
    bl = blocks()                            # fails here, before any work, if a new run has no blocks.json
    fps = dataset_fps(root)
    df = load_frames_table(root)
    sess = {int(k): v for k, v in read_json(a.episode_sessions)["episode_to_session"].items()}
    if a.branch_labels is not None:
        if L.BRANCH_VISIBLE in df.columns:
            raise SystemExit("the dataset already has an image-label column; drop it or drop --branch-labels")
        seg = pd.read_csv(a.branch_labels)
        if L.VIEW_STATE not in seg.columns:
            raise SystemExit("the branch-label file has no view_state column; the replay needs it (docs/LABEL_RULE.md)")
        if "label_source" in seg.columns and (seg["label_source"] == "automated").any():
            raise SystemExit("the branch-label file holds automatic states that nobody checked; it is a draft, not a label file")
        df[L.BRANCH_VISIBLE] = L.branch_visible_from_segments(df, seg)
        df[L.VIEW_STATE] = L.view_state_from_segments(df, seg)
    if not IS_PILOT:
        if L.BRANCH_VISIBLE not in df.columns:
            raise SystemExit("this run needs image labels: a `branch_visible` column in the dataset, or --branch-labels")
        old = sorted(set(sess.values()) & set(SESSIONS.values()))
        if old:
            raise SystemExit(f"pilot sessions in the new run: {old}")
        if L.VIEW_STATE not in df.columns:
            print("WARNING: no view_state, so the replay cannot tell joining branches from other unscored frames")
    lab = L.frame_labels(df, sess, fps)
    LABELS.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(LABELS / "frames.parquet", index=False)
    for tag, ss in bl.items():
        lab[lab["session"].isin(ss)].to_parquet(LABELS / f"frames_{tag.lower()}.parquet", index=False)
    win = L.view_windows(lab)
    eps = {}
    for e, g in lab.groupby("episode"):
        eps[int(e)] = {"session": g["session"].iloc[0], "n_frames": int(len(g)), "duration_s": float(g["t"].max()),
                       "view_windows_s": win[int(e)], "target": bool(win[int(e)]),
                       "phases": g["phase"].value_counts().to_dict(),
                       "n_branch_task": int(g["branch_task"].sum()), "n_branch_pos": int(g["both_branches_visible"].sum()),
                       "n_vein_task": int(g["vein_task"].sum()), "n_vein_pos": int(g["on_bifurcated_vein"].sum())}
    write_json(LABELS / "episodes.json", {"dataset": str(root.name), "fps": fps, "episodes": eps})
    summary = {}
    for task in L.TASKS:
        t = L.task_frames(lab, task)
        summary[task] = {s: {"frames": int((t["session"] == s).sum()), "pos": int(t.loc[t["session"] == s, "label"].sum()),
                             "episodes": sorted(int(e) for e in t.loc[t["session"] == s, "episode"].unique())}
                         for s in sorted(lab["session"].unique())}
    print(json.dumps({"fps": fps, "frames": len(lab), "episodes": len(eps), "tasks": summary}, indent=1))
    if L.BRANCH_VISIBLE in df.columns:       # where the image label and the step description disagree: worth a look
        said = lab["description"].str.lower().str.contains("branches of", regex=False)
        seen = lab["both_branches_visible"]
        for what, w in (("description says both branches, image label does not", said & ~seen),
                        ("image label says both branches, description does not", seen & ~said)):
            print(f"{what}: {int(w.sum())} frames, episodes {sorted(int(e) for e in lab.loc[w, 'episode'].unique())}")
    if L.VIEW_STATE in df.columns:
        w = lab["branch_task"] & ~lab["on_bifurcated_vein"]
        print(f"trunk seen in the image, description names no bifurcated vein (scored as negative): {int(w.sum())} frames, "
              f"episodes {sorted(int(e) for e in lab.loc[w, 'episode'].unique())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
