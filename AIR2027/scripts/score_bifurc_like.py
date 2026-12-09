#!/usr/bin/env python
"""BIFURC-like score for every cached B-mode frame -> results/features/bifurc_like.npz (1-d feature: the score,
plus the two terms). Needs results/frames/ultrasound_256.npz (scripts/cache_frames.py)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bifdet.backbones.base import write_features
from bifdet.baselines import bifurc_like as B
from bifdet.utils.io import RESULTS, require


def _one(f: np.ndarray) -> tuple[float, float, float]:
    r = B.score_frame(f)
    return r["score"], r["two_lumens"], r["junction"]


def main() -> int:
    z = np.load(require(RESULTS / "frames" / "ultrasound_256.npz", "frame cache (scripts/cache_frames.py)"))
    with ProcessPoolExecutor(16) as ex:
        res = np.array(list(ex.map(_one, z["frames"], chunksize=64)))
    settings = {k: getattr(B, k) for k in ("WORK_SIZE", "MEDIAN_SIZE", "DEPTH_BAND", "MORPH_RADIUS", "MIN_AREA",
                                           "ROI", "W_TWO", "W_JUNCTION")}
    p = write_features("bifurc_like", z["episode"], z["frame_index"], res[:, :1], settings)
    print(p, json.dumps({"mean_score": float(res[:, 0].mean()), "two_lumens_rate": float(res[:, 1].mean()),
                         "junction_rate": float(res[:, 2].mean())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
