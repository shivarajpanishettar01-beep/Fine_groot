"""Readers for the labelled LeRobot dataset (v3.0, one parquet per episode in data/chunk-000).

- `load_frames_table`: the per-frame columns the labels and controls need (no images).
- `FrameDataset`, `WindowDataset`, `EpisodeReplayDataset`: index views over a frame-label table plus a feature
  matrix (rows aligned to the table). Images are not decoded here: every backbone writes its features once
  (results/features/<backbone>.npz) and heads read them, so the same head sees every backbone.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bifdet.data.labels import BRANCH_VISIBLE, BRANCH_VISIBLE_COLUMNS, DESCRIPTION_COLUMN

COLUMNS = ["episode_index", "frame_index", "timestamp", DESCRIPTION_COLUMN]
OPTIONAL_COLUMNS = ["observation.meta.force_torque"]


def dataset_fps(root: Path) -> float:
    return float(json.loads((Path(root) / "meta/info.json").read_text())["fps"])


def load_frames_table(root: Path) -> pd.DataFrame:
    """Every episode's frames, all chunks. An image label, if the dataset has one, is returned as `branch_visible`."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(Path(root) / "data/chunk-*/*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet under {root}/data/chunk-*")
    have = set(pq.read_schema(files[0]).names)
    label = [c for c in BRANCH_VISIBLE_COLUMNS if c in have]
    if len(label) > 1:
        raise ValueError(f"the dataset has two image-label columns: {label}")
    cols = COLUMNS + [c for c in OPTIONAL_COLUMNS if c in have] + label
    df = pd.concat(pd.read_parquet(f, columns=cols) for f in files)
    if label:
        df = df.rename(columns={label[0]: BRANCH_VISIBLE})
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


@dataclass
class FrameDataset:
    """Single frames: (features[i], instruction, label[i], meta row)."""

    labels: pd.DataFrame          # task rows, with `label`
    features: np.ndarray          # (n, d), aligned to `labels`
    instruction: str | None = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
        return self.features[i], self.instruction, int(self.labels["label"].iloc[i]), self.labels.iloc[i]


@dataclass
class WindowDataset:
    """Causal windows of T frames ending at each frame of the same episode (padded by repeating the first frame)."""

    labels: pd.DataFrame
    features: np.ndarray
    window: int = 8
    instruction: str | None = None

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")
        self._idx = causal_window_index(self.labels["episode"].to_numpy(), self.labels["frame_idx"].to_numpy(),
                                        self.window)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
        return self.features[self._idx[i]], self.instruction, int(self.labels["label"].iloc[i]), self.labels.iloc[i]

    def stacked(self) -> np.ndarray:
        """(n, T, d)."""
        return self.features[self._idx]


def causal_window_index(episode: np.ndarray, frame_idx: np.ndarray, window: int) -> np.ndarray:
    """For each row, the row indices of the `window` frames ending at it within its episode (earliest first).

    Rows must be sorted by (episode, frame_idx). Missing history repeats the episode's first row.
    """
    order_ok = np.all((np.diff(episode) > 0) | ((np.diff(episode) == 0) & (np.diff(frame_idx) > 0)))
    if not order_ok:
        raise ValueError("rows must be sorted by (episode, frame_idx)")
    n = len(episode)
    out = np.empty((n, window), dtype=np.int64)
    start = 0
    for i in range(n):
        if i > 0 and episode[i] != episode[i - 1]:
            start = i
        for k in range(window):
            out[i, k] = max(start, i - (window - 1 - k))
    return out


@dataclass
class EpisodeReplayDataset:
    """Whole episodes in frame order, for robot-level replay: (episode, rows, view windows)."""

    labels: pd.DataFrame
    windows: dict[int, list[tuple[float, float]]]

    def episodes(self) -> list[int]:
        return sorted(int(e) for e in self.labels["episode"].unique())

    def __iter__(self):  # type: ignore[no-untyped-def]
        for e in self.episodes():
            yield e, self.labels[self.labels["episode"] == e].sort_values("frame_idx"), self.windows.get(e, [])
