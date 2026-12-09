#!/usr/bin/env python
"""Fig 5: detection timelines from real replayed episodes: a clean TP, a wrong-vein FP and a miss.
Picks the first episode of each kind from results/robot/<stem>__episodes.parquet for --method, and replots its
scores over the whole episode (score of every frame, threshold, refractory events, human view window).
Raises if an episode of a kind does not exist for that method (no stand-in episodes)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bifdet import methods as M
from bifdet.data.labels import task_frames, view_windows
from bifdet.data.splits import named_split
from bifdet.detection.calibrate import load_threshold
from bifdet.utils.io import FIGURES, LABELS, RESULTS, MissingResult, require, score_name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="groot_lora")
    ap.add_argument("--task", default="branch_view")
    ap.add_argument("--split", default="s1_to_s2")
    a = ap.parse_args()
    stem = score_name(a.method, a.task, a.split)
    per = pd.read_parquet(require(RESULTS / "robot" / f"{stem}__episodes.parquet", "replay (evaluate_robot.py)"))
    kinds = {"Clean true detection": per[per["target"] & (per["n_tp"] > 0) & (per["n_fp"] == 0)],
             "Wrong-vein false detection": per[~per["target"] & (per["n_fp"] > 0)],
             "Miss": per[per["target"] & (per["n_tp"] == 0)]}
    lab = pd.read_parquet(LABELS / "frames.parquet")
    m = M.get(a.method)
    x = M.load(m, lab, a.task, a.split)
    split = named_split(lab, a.split)
    rows = task_frames(lab, a.task)
    tr = rows[split.is_train(rows["session"])]
    head = M.head_with_seed(m, 0)()
    head.fit(x[tr.index.to_numpy()], tr["label"].to_numpy())
    theta = load_threshold(stem)["theta"]
    wins = view_windows(lab)
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=False)
    for ax, (title, sel) in zip(axes, kinds.items()):
        if sel.empty:
            raise MissingResult(f"{a.method}: no '{title}' episode in this split")
        e = int(sel["episode"].iloc[0])
        r = sel.iloc[0]
        g = lab[lab["episode"] == e]
        s = head.predict_proba(x[g.index.to_numpy()])[:, 1]
        ax.plot(g["t"], s, lw=1, color="C0")
        ax.axhline(theta, color="k", ls="--", lw=0.8)
        for on, off in wins.get(e, []):
            ax.axvspan(on, off, color="C2", alpha=0.2)
        for t in r["event_times"]:
            ax.axvline(t, color="C3", lw=1)
        ax.set(title=f"{title} (episode {e})", ylabel="score", ylim=(0, 1))
    axes[-1].set_xlabel("time in episode (s)")
    fig.tight_layout()
    out = FIGURES / "fig_timelines.pdf"
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
