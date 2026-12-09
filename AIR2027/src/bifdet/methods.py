"""Method registry: Table 1 row name -> (features aligned to the frame-label table, head factory, description).

Every row goes through eval/protocol.py with these features and heads. A row whose inputs do not exist yet raises
MissingResult (never a placeholder value).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from bifdet.backbones.base import CachedEncoder
from bifdet.baselines import pixels as PX
from bifdet.baselines.time_only import time_features
from bifdet.heads import logistic, mlp
from bifdet.utils.io import FEATURES, RESULTS, MissingResult, paths_config, require


@dataclass(frozen=True)
class Method:
    name: str
    load: Callable[..., np.ndarray]          # load(labels, task=None, split=None) -> (n, d) aligned to labels
    head: Callable[[], Any]
    description: str


def _run4(file: str, key: str) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda lab: CachedEncoder(paths_config()["run4_features"] / file, key=key).aligned(lab)


def _cache(name: str, key: str = "features") -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda lab: CachedEncoder(FEATURES / f"{name}.npz", key=key).aligned(lab)


def _pixels(lab: pd.DataFrame) -> np.ndarray:
    d = paths_config()["run4_pixel_frames"]
    frames = np.concatenate([np.load(d / f"us_ep{e:02d}.npy") for e in sorted(lab["episode"].unique())])
    if len(frames) != len(lab):
        raise ValueError("pixel cache and labels differ in length")
    return PX.image_features(frames)


def _bifurc_like(lab: pd.DataFrame) -> np.ndarray:
    p = require(RESULTS / "features" / "bifurc_like.npz", "BIFURC-like scores (scripts/score_bifurc_like.py)")
    return CachedEncoder(p).aligned(lab)


def _chance(lab: pd.DataFrame) -> np.ndarray:
    # A constant feature: the head can only output the training prevalence, so AUROC = 0.5 exactly.
    return np.zeros((len(lab), 1))


CAM = {"all": "emb_all", "us": "emb_cam1", "wrist": "emb_cam0"}

METHODS: dict[str, Method] = {
    "chance": Method("chance", _chance, logistic.make_head, "constant input"),
    "time_only_frac": Method("time_only_frac", lambda lab: time_features(lab, "frac"), logistic.make_head,
                             "position in episode (0-1), source paper's control; not causal"),
    "time_only_elapsed": Method("time_only_elapsed", lambda lab: time_features(lab, "elapsed"), logistic.make_head,
                                "seconds since episode start; causal"),
    "pixels": Method("pixels", _pixels, logistic.make_head, "48x64 grey grid, shared logistic head"),
    "bifurc_like": Method("bifurc_like", _bifurc_like, logistic.make_head,
                          "lumen segmentation + skeleton branch points, score into the shared head"),
}
for cam, key in CAM.items():
    METHODS[f"groot_frozen_{cam}"] = Method(f"groot_frozen_{cam}", _run4("base.npz", key), logistic.make_head,
                                            f"GR00T-H N1.7 base backbone, frozen, mean over {cam} image tokens")
    for s in (42, 43, 44):
        n = f"groot_action_ft_s{s}_{cam}"
        METHODS[n] = Method(n, _run4(f"bif_B1_s{s}.npz", key), logistic.make_head,
                            f"RUN3 B1 action-fine-tuned (seed {s}), frozen, mean over {cam} image tokens; "
                            "NEGATIVE CONTROL")
METHODS["groot_frozen_bmode"] = Method(
    "groot_frozen_bmode", _cache("groot_frozen_bmode"), logistic.make_head,
    "GR00T-H N1.7 base backbone, frozen, B-mode only (wrist slot black), mean over ultrasound tokens; every frame")
# MLP-head variants (Table 3)
for base in ("groot_frozen_us", "groot_frozen_all"):
    METHODS[f"{base}_mlp"] = Method(f"{base}_mlp", METHODS[base].load, mlp.make_head, METHODS[base].description + ", MLP head")

# Rows that need training or encoders not built yet. Listed so tables name them, and loading them raises.
PENDING = {
    "raw_cnn": "train with scripts/train.py --config configs/backbone/raw_cnn.yaml, then export features",
    "groot_lora": "train with scripts/train_groot.py lora (GPU env)",
    "groot_full": "train with scripts/train_groot.py full (GPU env)",
    "act_encoder": "train with scripts/train_policy.py act (GPU env)",
    "diffusion_encoder": "train with scripts/train_policy.py diffusion (GPU env)",
}
for name, why in PENDING.items():
    def _missing(lab: pd.DataFrame, task: str | None = None, split: str | None = None, _n: str = name,
                 _w: str = why) -> np.ndarray:
        # Trained encoders depend on the training session (and task): results/features/<name>__<task>__<split>.npz
        for p in (FEATURES / f"{_n}__{task}__{split}.npz", FEATURES / f"{_n}.npz"):
            if p.exists():
                return CachedEncoder(p).aligned(lab)
        raise MissingResult(f"{_n} ({task}, {split}): {_w}")
    METHODS[name] = Method(name, _missing, logistic.make_head, why)


def load(m: Method, lab: pd.DataFrame, task: str, split: str) -> np.ndarray:
    """Features of method `m` for (task, split). Fixed encoders ignore task/split."""
    try:
        return m.load(lab, task=task, split=split)
    except TypeError:
        return m.load(lab)


def get(name: str) -> Method:
    if name not in METHODS:
        raise KeyError(f"unknown method {name}; known: {sorted(METHODS)}")
    return METHODS[name]


def head_with_seed(m: Method, seed: int) -> Callable[[], Any]:
    try:
        return partial(m.head, seed=seed)
    except TypeError:
        return m.head
