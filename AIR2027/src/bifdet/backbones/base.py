"""The one interface every backbone implements, so the SAME head is attached to all of them.

    encode(frames, instructions) -> pooled features (B, D), float32 numpy

Backbones run in the GPU env (sonata-groot: torch + GR00T-H). Each one is run once over every labelled frame and
its features are written to results/features/<name>.npz (`write_features`). Heads, calibration and evaluation
then read the cache in the CPU analysis env. `CachedEncoder` is that reader; it implements the same interface by
looking frames up by (episode, frame_idx).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bifdet.utils.io import FEATURES, require


class BaseEncoder(ABC):
    name: str = "base"

    @abstractmethod
    def encode(self, frames: np.ndarray, instructions: list[str] | None = None) -> np.ndarray:
        """frames: (B, H, W) uint8 grey B-mode or (B, H, W, 3) RGB. Returns (B, D) float32."""

    def describe(self) -> dict[str, Any]:
        """What was pooled from where; stored in the feature cache and in the table captions."""
        return {"name": self.name}


def write_features(name: str, episode: np.ndarray, frame_idx: np.ndarray, feats: np.ndarray,
                   settings: dict[str, Any]) -> Path:
    import json

    FEATURES.mkdir(parents=True, exist_ok=True)
    p = FEATURES / f"{name}.npz"
    np.savez(p, episode=episode, frame_index=frame_idx, features=feats.astype(np.float32),
             settings=json.dumps(settings))
    return p


class CachedEncoder(BaseEncoder):
    """Features precomputed by a backbone. `encode` is not used on frames; use `aligned` to get rows matching a
    frame-label table (NaN rows for frames without a feature)."""

    def __init__(self, path: str | Path, key: str = "features", name: str | None = None) -> None:
        z = np.load(require(path, "feature cache"))
        self.path = Path(path)
        self.name = name or self.path.stem
        self.episode = z["episode"].astype(int)
        self.frame_index = z["frame_index"].astype(int)
        self.features = z[key].astype(np.float32)
        self.settings = str(z["settings"]) if "settings" in z.files else ""

    @classmethod
    def from_arrays(cls, name: str, episode: np.ndarray, frame_index: np.ndarray, features: np.ndarray) -> CachedEncoder:
        """The same reader for features computed on the fly."""
        self = cls.__new__(cls)
        self.path, self.name, self.settings = Path(name), name, ""
        self.episode, self.frame_index = episode.astype(int), frame_index.astype(int)
        self.features = features.astype(np.float32)
        return self

    def encode(self, frames: np.ndarray, instructions: list[str] | None = None) -> np.ndarray:
        raise NotImplementedError("CachedEncoder holds precomputed features; use aligned(labels)")

    def aligned(self, labels: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([self.episode, self.frame_index])
        if idx.has_duplicates:
            raise ValueError(f"{self.path}: duplicate (episode, frame) rows")
        pos = pd.Series(np.arange(len(idx)), index=idx)
        want = pd.MultiIndex.from_arrays([labels["episode"].to_numpy(), labels["frame_idx"].to_numpy()])
        hit = pos.reindex(want).to_numpy()
        out = np.full((len(labels), self.features.shape[1]), np.nan, np.float32)
        ok = ~np.isnan(hit)
        out[ok] = self.features[hit[ok].astype(int)]
        return out

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "path": str(self.path), "dim": int(self.features.shape[1]),
                "n_frames": int(len(self.features)), "settings": self.settings}
