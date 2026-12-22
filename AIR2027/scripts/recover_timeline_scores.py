#!/usr/bin/env python
"""Recover the full-episode LoRA scores of fig_timelines from its original vector PDF.

    python scripts/recover_timeline_scores.py ORIGINAL_FIG_TIMELINES.pdf
-> paper/figures/source/timelines_lora.csv

The full-episode scores need the GR00T-H features (results/features), which are not in git. The PDF drawn on the lab
machine holds the plotted curves as vector paths, so this reads them back instead of inventing anything. matplotlib
drops near-collinear points, so the curve is exact to about 0.002 in score; do not use it for metrics. Points on
task frames are checked against results/scores. The original PDF: git show 091f1c4:paper/figures/fig_timelines.pdf
"""
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EPISODES = (6, 1, 0)          # top to bottom in the original figure
RED = "0.8392156863 0.1529411765 0.1568627451 RG"

raw = Path(sys.argv[1]).read_bytes()
for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
    try:
        s = zlib.decompress(m.group(1)).decode("latin1")
    except zlib.error:
        continue
    if RED in s:
        break
else:
    raise SystemExit("no score curve found in this PDF")

scores = pd.read_parquet(REPO / "results/scores/groot_lora__branch_view__s1_to_s2__seed0.parquet")
labels = pd.read_parquet(REPO / "data/labels/frames.parquet")
out = []
blocks = s.split(RED)[1:]
if len(blocks) != 3:
    raise SystemExit(f"expected 3 curves, found {len(blocks)}")
for ep, before, block in zip(EPISODES, s.split(RED), blocks):
    x0, y0, w, h = map(float, re.findall(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n", before)[-1])
    path = block.split("\nS")[0]
    p = np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.-]+) ([\d.-]+) [ml]\n", path)])
    tmax = labels[labels.episode == ep].t.max()
    t = (p[:, 0] - p[0, 0]) / (p[-1, 0] - p[0, 0]) * tmax          # every curve spans the whole episode
    y = np.clip((p[:, 1] - y0) / h * 1.02, 0, 1)                   # original y limits: 0 to 1.02
    ref = scores[scores.episode == ep]
    err = np.abs(np.interp(ref.t, t, y) - ref.score)
    print(f"episode {ep}: {len(p)} points, task frames: median error {err.median():.4f}, 95% {err.quantile(.95):.4f}, max {err.max():.3f}")
    if err.quantile(0.95) > 0.03:
        raise SystemExit("recovered curve does not match results/scores")
    out.append(pd.DataFrame({"episode": ep, "t": t.round(4), "score": y.round(4)}))
pd.concat(out).to_csv(REPO / "paper/figures/source/timelines_lora.csv", index=False)
