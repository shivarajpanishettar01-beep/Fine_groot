#!/usr/bin/env python
"""GR00T-H on the B-mode frame only: frozen export and LoRA training (GPU env, sonata-groot).

    # 1. frozen base backbone, B-mode only, every frame -> results/features/groot_frozen_bmode.npz
    conda run -n sonata-groot python scripts/train_groot.py frozen
    # 2. LoRA per (task, split, seed) -> results/features/groot_lora__<task>__<split>__seed<k>.npz (+ adapters, log)
    conda run -n sonata-groot python scripts/train_groot.py lora --tasks branch_view vein_identity \
        --splits s1_to_s2 s2_to_s1

Between 1 and 2, in the analysis env: `python scripts/mine_hard_negatives.py` (hard negatives from the REAL
scores of the frozen-B-mode features). After 2: `python scripts/evaluate_frame.py --methods groot_frozen_bmode
groot_lora`.
Needs results/frames/ultrasound_256.npz (scripts/cache_frames.py).

Choosing the number of steps: on development splits only (data/splits.py), which never contain a test session, e.g.
    ... train_groot.py lora --tasks branch_view --splits s1_dev_<session> --steps 1200
    python scripts/evaluate_frame.py --methods groot_lora --tasks branch_view --splits s1_dev_<session>__steps1200
then write the choice for each direction into the config.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bifdet.backbones.base import write_features
from bifdet.data.splits import base_split_name, is_cross, is_dev, named_split
from bifdet.utils.io import IS_PILOT, LABELS, REPO, RESULTS, feature_name, load_yaml, require
from bifdet.utils.logging import get_logger

log = get_logger("train_groot")


def _ssd_ckpt(profile: str) -> Path:
    from bifdet.utils.io import ssd_root

    return ssd_root() / "sonata-groot-runs" / profile / "checkpoint-10000"


def _base_snapshot() -> Path:
    snaps = sorted(Path.home().glob(".cache/huggingface/hub/models--nvidia--GR00T-H-N1.7/snapshots/*/"))
    if not snaps:
        raise FileNotFoundError("GR00T-H-N1.7 snapshot not in the Hugging Face cache")
    return snaps[0]


def _encoder(cfg: dict):  # type: ignore[no-untyped-def]
    from bifdet.backbones.groot_torch import GrootTorchEncoder

    prof = cfg.get("pipeline_profile", "prelim_bif_B1_s42")
    return GrootTorchEncoder(REPO.parent / "sonata-groot", _ssd_ckpt(prof), prof, _base_snapshot())


def _frames(lab: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(require(RESULTS / "frames" / "ultrasound_256.npz", "frame cache (scripts/cache_frames.py)"))
    key = pd.MultiIndex.from_arrays([z["episode"], z["frame_index"]])
    pos = pd.Series(np.arange(len(key)), index=key)
    row_to_frame = pos.reindex(pd.MultiIndex.from_frame(lab[["episode", "frame_idx"]])).to_numpy()
    if np.isnan(row_to_frame).any():
        raise ValueError("labelled frames missing from the frame cache")
    return z["frames"], row_to_frame.astype(int), z["episode"], z["frame_index"]


def frozen(a: argparse.Namespace) -> None:
    lab = pd.read_parquet(LABELS / "frames.parquet")
    frames, _, ep, fi = _frames(lab)
    enc = _encoder({})
    t = time.time()
    x = enc.encode_all(frames)
    p = write_features("groot_frozen_bmode", ep, fi, x, {
        "backbone": "GR00T-H N1.7 base backbone (frozen) in the B1 pipeline", "input": "B-mode only (wrist slot black)",
        "pooling": "mean over the 64 ultrasound image tokens of backbone_features (layer 16)",
        "base_info": enc.base_info, "seconds": time.time() - t})
    log.info("wrote %s (%s)", p, x.shape)


def _hard_negatives(task: str, split_name: str) -> pd.DataFrame | None:
    """Mined in the analysis env by scripts/mine_hard_negatives.py (sklearn is not in the GPU env)."""
    if not task.startswith("branch_view"):
        return None
    return pd.read_parquet(require(RESULTS / "hard_negatives" / f"{task}__{base_split_name(split_name)}.parquet",
                                   "hard negatives (scripts/mine_hard_negatives.py)")).set_index("row")


def _steps(setting: int | dict | None, split_name: str, override: int | None) -> int:
    """Steps for one split. The config gives one number, or one per split; --steps is for development splits and for the
    same-block / other-block comparison (scripts/compare_blocks.py) only."""
    if override is not None:
        if not (is_dev(split_name) or is_cross(split_name)):
            raise SystemExit("--steps is only for s1_dev_<session> and s1_cross_<session> splits; final steps go in the config")
        return override
    steps = setting.get(split_name) if isinstance(setting, dict) else setting
    if not steps:
        raise SystemExit(f"no number of steps for {split_name} in the config: choose it on development splits first")
    return int(steps)


def lora(a: argparse.Namespace) -> None:
    import torch

    from bifdet.train.train_lora import LoraTrainConfig, train_lora

    cfg = load_yaml(a.config)
    train = dict(cfg.get("train", {}))
    setting = train.pop("steps", LoraTrainConfig.steps)
    steps = {sp: _steps(setting, sp, a.steps) for sp in a.splits}      # checked before any training starts
    lab = pd.read_parquet(LABELS / "frames.parquet")
    frames, row_to_frame, ep, fi = _frames(lab)
    for task in a.tasks:
        for sp in a.splits:
            tc = LoraTrainConfig(**train, steps=steps[sp], seed=a.seed)
            if a.steps is not None:
                sp = f"{sp}__steps{a.steps}"
            split = named_split(lab, sp)
            hn = _hard_negatives(task, sp)
            enc = _encoder(cfg)          # fresh base weights for every run
            t = time.time()
            info = train_lora(enc, frames, row_to_frame, lab, task, split, hn, tc)
            x = enc.encode_all(frames)
            name = feature_name(cfg["name"], a.seed, task, sp)
            info.update(seconds=time.time() - t, hard_negative_categories=(
                hn["category"].value_counts().to_dict() if hn is not None else {}))
            write_features(name, ep, fi, x, {"backbone": "GR00T-H N1.7 base + " + ("full fine-tune" if tc.full else "LoRA")
                                             + " (detection objective)",
                                             "input": "B-mode only (wrist slot black)", "task": task, "split": sp,
                                             **info})
            ad = RESULTS / "adapters" / name
            ad.mkdir(parents=True, exist_ok=True)
            if not tc.full:                      # full fine-tune weights (~6 GB) are not kept; features are
                enc.backbone.model.save_pretrained(str(ad))
            (ad / "train_info.json").write_text(json.dumps(info, indent=2, default=str))
            log.info("%s done in %.0f s: %s", name, info["seconds"], json.dumps(info["hard_negative_categories"]))
            del enc
            torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["frozen", "lora", "full"])
    ap.add_argument("--config", default=None, help="default: groot_lora.yaml (pilot), groot_lora_v2.yaml (other runs), "
                    "groot_full.yaml (mode full)")
    ap.add_argument("--tasks", nargs="+", default=["branch_view", "vein_identity"])
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="development and cross splits only")
    a = ap.parse_args()
    if a.config is None:
        a.config = str(REPO / "configs/backbone" / ("groot_full.yaml" if a.mode == "full" else
                                                    "groot_lora.yaml" if IS_PILOT else "groot_lora_v2.yaml"))
    frozen(a) if a.mode == "frozen" else lora(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
