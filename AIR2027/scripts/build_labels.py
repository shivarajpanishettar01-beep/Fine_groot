#!/usr/bin/env python
"""Labelled dataset -> data/labels/frames.parquet (+ frames_s1/s2.parquet) and data/labels/episodes.json.

    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" python scripts/build_labels.py

Sessions come from data/labels/episode_sessions.json (the source paper's force-trace matching of each labelled
episode to its recording). Prints the counts to check against the source paper.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json

from bifdet.data import labels as L
from bifdet.data.dataset import dataset_fps, load_frames_table
import argparse
from pathlib import Path

from bifdet.data.splits import blocks
from bifdet.utils.io import LABELS, paths_config, read_json, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None, help="labelled LeRobot dataset (default: paths.yaml)")
    ap.add_argument("--episode-sessions", type=Path, default=LABELS / "episode_sessions.json",
                    help="JSON with episode_to_session {episode_index: session}")
    a = ap.parse_args()
    root = a.dataset or paths_config()["labelled_dataset"]
    fps = dataset_fps(root)
    df = load_frames_table(root)
    sess = {int(k): v for k, v in read_json(a.episode_sessions)["episode_to_session"].items()}
    lab = L.frame_labels(df, sess, fps)
    lab.to_parquet(LABELS / "frames.parquet", index=False)
    for tag, ss in blocks().items():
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
