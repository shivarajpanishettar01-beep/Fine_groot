#!/usr/bin/env python
"""Hard negatives for LoRA (branch view), from REAL baseline scores. Analysis env.

For each split: the shared logistic head is fit on the training session's task frames using the frozen B-mode
GR00T features (results/features/groot_frozen_bmode.npz), then scores that session's OUT-OF-TASK frames. The top-k
frames in the four hard categories (one branch visible / pre-onset / wrong vein / probe lifted) are kept, k = the
number of task negatives in the training session. Test-session frames are never touched.
-> results/hard_negatives/<task>__<split>.parquet
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np
import pandas as pd

from bifdet.backbones.base import CachedEncoder
from bifdet.data.hard_negatives import mine_hard_negatives
from bifdet.data.labels import task_frames, view_windows
from bifdet.data.splits import named_split
from bifdet.heads import logistic
from bifdet.utils.io import FEATURES, LABELS, RESULTS, require


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="branch_view")
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    a = ap.parse_args()
    lab = pd.read_parquet(LABELS / "frames.parquet")
    x = CachedEncoder(require(FEATURES / "groot_frozen_bmode.npz", "frozen B-mode features")).aligned(lab)
    out = RESULTS / "hard_negatives"
    out.mkdir(parents=True, exist_ok=True)
    for sp in a.splits:
        split = named_split(lab, sp)
        rows = task_frames(lab, a.task)
        tr = rows[split.is_train(rows["session"])]
        head = logistic.make_head()
        head.fit(x[tr.index.to_numpy()], tr["label"].to_numpy())
        sess = lab[(split.is_train(lab["session"])) & ~lab["branch_task"]]
        s = head.predict_proba(x[sess.index.to_numpy()])[:, 1]
        k = int((tr["label"] == 0).sum())
        hn = mine_hard_negatives(sess, s, view_windows(lab), k, split.train_sessions)
        hn = hn.assign(row=hn.index)
        hn.to_parquet(out / f"{a.task}__{sp}.parquet", index=False)
        print(sp, f"k={k}", hn["category"].value_counts().to_dict(), f"score range {hn['score'].min():.2f}-{hn['score'].max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
