#!/usr/bin/env python
"""Freeze one trained detector for the live test (analysis environment: needs scikit-learn).

    BIFDET_RUN=v2 python scripts/export_live_detector.py --dataset <export> --method groot_lora --split s1_to_s2 --seed 0

Writes results/<run>/live_detectors/<name>/: the logistic head fitted exactly as in the offline test, its threshold from
results/calibration, the same two for the time-only baseline, and a copy of the LoRA adapters. The threshold is read, never
chosen here. An existing folder is not overwritten.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from bifdet import methods as M
from bifdet.data.labels import task_frames
from bifdet.data.splits import named_split
from bifdet.detection.calibrate import load_threshold
from bifdet.live import LinearHead, save_detector
from bifdet.utils.io import (CONFIGS, IS_PILOT, LABELS, RESULTS, RUN, dataset_root, feature_name, load_yaml, require,
                             score_name)

TASK = "branch_view"
VIDEO_KEY = "observation.images.ultrasound"
TIME = "time_only_elapsed"


def video_shape(root: Path) -> tuple[int, int]:
    """(height, width) of the training videos, from meta/info.json."""
    ft = json.loads((root / "meta/info.json").read_text())["features"][VIDEO_KEY]
    shape, names = list(ft["shape"]), [str(n) for n in ft.get("names") or []]
    if "height" in names and "width" in names:
        return int(shape[names.index("height")]), int(shape[names.index("width")])
    if len(shape) == 3 and shape[0] in (1, 3):
        return int(shape[1]), int(shape[2])
    return int(shape[0]), int(shape[1])


def fitted_head(name: str, lab: pd.DataFrame, split_name: str, seed: int) -> tuple[LinearHead, dict]:
    m, split = M.get(name), named_split(lab, split_name)
    seed = M.score_seed(name, seed)
    x = M.load(m, lab, TASK, split_name, seed)
    rows = task_frames(lab, TASK)
    tr = rows[split.is_train(rows["session"])]
    pipe = M.head_with_seed(m, seed)()
    pipe.fit(x[tr.index.to_numpy()], tr["label"].to_numpy())
    return LinearHead.from_pipeline(pipe), load_threshold(score_name(name, TASK, split_name, seed))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=None, help="the labelled dataset the detector was trained on")
    ap.add_argument("--method", choices=["groot_lora", "groot_frozen_bmode"], default="groot_lora")
    ap.add_argument("--split", default="s1_to_s2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lab = pd.read_parquet(LABELS / "frames.parquet")
    head, cal = fitted_head(a.method, lab, a.split, a.seed)
    time_head, time_cal = fitted_head(TIME, lab, a.split, a.seed)
    cfg = load_yaml(CONFIGS / "backbone" / ("groot_lora.yaml" if IS_PILOT else "groot_lora_v2.yaml"))
    split, det = named_split(lab, a.split), load_yaml(CONFIGS / "base.yaml")["detection"]

    adapters = None
    if a.method == "groot_lora":
        stem = feature_name(a.method, a.seed, TASK, a.split)
        adapters = RESULTS / "adapters" / stem
        if IS_PILOT and a.seed == 0 and not adapters.exists():      # the pilot's folders have no seed in the name
            adapters = RESULTS / "adapters" / f"{a.method}__{TASK}__{a.split}"
        require(adapters / "adapter_config.json", "LoRA adapters (scripts/train_groot.py lora)")
    name = score_name(a.method, TASK, a.split, a.seed)
    out = RESULTS / "live_detectors" / name
    save_detector(out, head, time_head, {
        "name": name, "run": RUN, "method": a.method, "split": a.split, "seed": a.seed,
        "theta": cal["theta"], "theta_source": cal["theta_source"], "time_theta": time_cal["theta"],
        "refractory_s": det["refractory_s"], "match_tol_s": det["match_tol_s"],
        "train_sessions": list(split.train_sessions), "dataset_sessions": sorted(map(str, lab["session"].unique())),
        "video_shape": list(video_shape(dataset_root(a.dataset))),
        "pipeline_profile": cfg.get("pipeline_profile", "prelim_bif_B1_s42"), "adapters": "adapters" if adapters else None})
    if adapters:
        shutil.copytree(adapters, out / "adapters")
    if cal["theta_source"] == "in_sample":
        print("WARNING: the threshold was set on the frames used for training. Use this detector only to check the pipeline.")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
