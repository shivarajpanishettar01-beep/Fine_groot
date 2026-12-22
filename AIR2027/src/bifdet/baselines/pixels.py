"""The source paper's pixel baseline (reproduction row): the B-mode frame block-averaged to a 48 x 64 grey grid,
divided by its own mean, then StandardScaler + PCA(30) + L2 logistic regression (C = 0.1). Copied from rss27
usintent/leakage/visibility.py so the faithfulness check can reproduce its numbers. It is a fixed-feature baseline,
separate from the trained raw CNN (backbones/raw_cnn.py)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = (48, 64)
N_PCA = 30
C_IMAGE = 0.1


def make_head(seed: int = 0) -> Pipeline:
    return make_pipeline(StandardScaler(), PCA(N_PCA, random_state=0), LogisticRegression(C=C_IMAGE, max_iter=2000))


def downsample_gray(frame: np.ndarray, grid: tuple[int, int] = GRID) -> np.ndarray:
    g = np.asarray(frame, dtype=np.float64)
    r, c = grid
    h, w = g.shape
    bh, bw = h // r, w // c
    g = g[: bh * r, : bw * c]
    return g.reshape(r, bh, c, bw).mean(axis=(1, 3)).astype(np.float32)


def grid_mean(frames: np.ndarray, grid: tuple[int, int] = GRID, batch: int = 1024) -> np.ndarray:
    """(n, H, W) -> (n, rows, cols) block means over the whole frame. H and W need not be multiples of the grid (blocks
    then differ by one pixel), unlike `downsample_gray`, which crops."""
    n, h, w = frames.shape
    re_, ce = (np.linspace(0, size, k + 1).astype(int) for size, k in zip((h, w), grid))
    area = np.diff(re_)[:, None] * np.diff(ce)[None, :]
    out = np.empty((n, *grid), np.float32)
    for i in range(0, n, batch):
        f = frames[i:i + batch].astype(np.float32)
        out[i:i + batch] = np.add.reduceat(np.add.reduceat(f, re_[:-1], axis=1), ce[:-1], axis=2) / area
    return out


def image_features(frames: np.ndarray) -> np.ndarray:
    """(n, rows, cols) -> (n, rows*cols), each frame divided by its own mean intensity."""
    x = np.asarray(frames, dtype=np.float64).reshape(len(frames), -1)
    return x / (x.mean(axis=1, keepdims=True) + 1e-6)
