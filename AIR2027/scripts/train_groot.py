#!/usr/bin/env python
"""GR00T-H on the B-mode frame only: frozen export and LoRA training (GPU env, sonata-groot).

    # 1. frozen base backbone, B-mode only, every frame -> results/features/groot_frozen_bmode.npz
    conda run -n sonata-groot python scripts/train_groot.py frozen
    # 2. LoRA per (task, split) -> results/features/groot_lora__<task>__<split>.npz (+ adapters, train log)
    conda run -n sonata-groot python scripts/train_groot.py lora --tasks branch_view vein_identity \
        --splits s1_to_s2 s2_to_s1

Between 1 and 2, in the analysis env: `python scripts/mine_hard_negatives.py` (hard negatives from the REAL
scores of the frozen-B-mode features). After 2: `python scripts/evaluate_frame.py --methods groot_frozen_bmode
groot_lora`.
Needs results/frames/ultrasound_256.npz (scripts/cache_frames.py).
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
from bifdet.data.splits import named_split
from bifdet.utils.io import LABELS, REPO, RESULTS, load_yaml, require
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
    return pd.read_parquet(require(RESULTS / "hard_negatives" / f"{task}__{split_name}.parquet",
                                   "hard negatives (scripts/mine_hard_negatives.py)")).set_index("row")


def lora(a: argparse.Namespace) -> None:
    import torch

    from bifdet.train.train_lora import LoraTrainConfig, train_lora

    cfg = load_yaml(a.config)
    tc = LoraTrainConfig(**cfg.get("train", {}), seed=a.seed)
    lab = pd.read_parquet(LABELS / "frames.parquet")
    frames, row_to_frame, ep, fi = _frames(lab)
    for task in a.tasks:
        for sp in a.splits:
            split = named_split(lab, sp)
            hn = _hard_negatives(task, sp)
            enc = _encoder(cfg)          # fresh base weights for every run
            t = time.time()
            info = train_lora(enc, frames, row_to_frame, lab, task, split, hn, tc)
            x = enc.encode_all(frames)
            name = f"{cfg['name']}__{task}__{sp}"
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
    ap.add_argument("--config", default=str(REPO / "configs/backbone/groot_lora.yaml"))
    ap.add_argument("--tasks", nargs="+", default=["branch_view", "vein_identity"])
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "full" and a.config.endswith("groot_lora.yaml"):
        a.config = str(REPO / "configs/backbone/groot_full.yaml")
    frozen(a) if a.mode == "frozen" else lora(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
