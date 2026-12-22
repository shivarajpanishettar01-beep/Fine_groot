#!/usr/bin/env python
"""Train a trainable encoder for each (task, split) and export its features.

    conda run -n sonata-groot python scripts/train.py --config configs/backbone/raw_cnn.yaml \
        --tasks branch_view vein_identity --splits s1_to_s2 s2_to_s1

Writes results/features/<backbone>__<task>__<split>__seed<k>.npz. Then score it with the shared head in the analysis env:
    python scripts/evaluate_frame.py --methods raw_cnn
groot_lora / groot_full are not implemented yet (migration step 6, after the faithfulness check).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np
import pandas as pd

from bifdet.backbones.base import write_features
from bifdet.data.splits import named_split
from bifdet.train.train_frame import TrainConfig, train_raw_cnn
from bifdet.utils.io import LABELS, RESULTS, feature_name, load_yaml, require


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", nargs="+", default=["branch_view", "vein_identity"])
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    name = cfg["name"]
    if name != "raw_cnn":
        raise NotImplementedError(f"{name}: training not implemented (see configs/backbone/{name}.yaml)")
    lab = pd.read_parquet(LABELS / "frames.parquet")
    z = np.load(require(RESULTS / "frames" / "ultrasound_256.npz", "frame cache (scripts/cache_frames.py)"))
    key = pd.MultiIndex.from_frame(lab[["episode", "frame_idx"]])
    rows = pd.Series(np.arange(len(lab)), index=key).reindex(
        pd.MultiIndex.from_arrays([z["episode"], z["frame_index"]])).to_numpy().astype(int)
    tc = TrainConfig(**{k: v for k, v in cfg.get("train", {}).items()}, seed=a.seed)
    for task in a.tasks:
        for sp in a.splits:
            feats, info = train_raw_cnn(z["frames"], rows, lab, task, named_split(lab, sp), tc)
            p = write_features(feature_name(name, a.seed, task, sp), z["episode"], z["frame_index"], feats, {"backbone": name,
                               "task": task, "split": sp, **info})
            print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
