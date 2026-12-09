"""Ultrasound-realistic augmentation for grey B-mode frames (H, W) float32 in [0, 1]. Real data only.

Included: multiplicative speckle, gain / brightness / contrast jitter, TGC jitter (smooth gain curve over depth),
depth attenuation, small elastic deformation, temporal jitter (index offset, applied by the dataset), and a
horizontal flip that is OFF unless the config enables it (phantom only: on a phantom the left/right layout is not
anatomical, but a flip changes which side branch A is on, so it is never used for the branch-A/B commands).
Not included, on purpose: colour jitter, Mixup, rotation (rotating the image without the probe pose is label noise
for a probe-mounted imaging plane; see sonata-groot ULTRASOUND_FIRST notes).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AugmentConfig:
    speckle_sigma: float = 0.15        # std of log-normal multiplicative noise
    gain_range: float = 0.15           # x (1 +/- gain_range)
    brightness_range: float = 0.05     # + offset
    contrast_range: float = 0.15       # gamma in [1 - r, 1 + r]
    tgc_points: int = 5
    tgc_range: float = 0.15            # per-point gain +/- range, interpolated over depth
    attenuation_max: float = 0.3       # up to 30% darker at the bottom
    elastic_alpha: float = 4.0         # px displacement scale
    elastic_sigma: float = 12.0        # px smoothing
    temporal_jitter: int = 1           # frames (used by the dataset, not here)
    hflip: bool = False


def augment(img: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    from scipy.ndimage import gaussian_filter, map_coordinates

    x = np.asarray(img, dtype=np.float32)
    h, w = x.shape
    x = x * rng.lognormal(0.0, cfg.speckle_sigma, size=x.shape).astype(np.float32)
    x = x * (1 + rng.uniform(-cfg.gain_range, cfg.gain_range)) + rng.uniform(-cfg.brightness_range, cfg.brightness_range)
    pts = 1 + rng.uniform(-cfg.tgc_range, cfg.tgc_range, cfg.tgc_points)
    x = x * np.interp(np.linspace(0, 1, h), np.linspace(0, 1, cfg.tgc_points), pts)[:, None].astype(np.float32)
    x = x * (1 - rng.uniform(0, cfg.attenuation_max) * np.linspace(0, 1, h))[:, None].astype(np.float32)
    x = np.clip(x, 0, 1) ** rng.uniform(1 - cfg.contrast_range, 1 + cfg.contrast_range)
    if cfg.elastic_alpha > 0:
        dx = gaussian_filter(rng.uniform(-1, 1, (h, w)), cfg.elastic_sigma) * cfg.elastic_alpha * cfg.elastic_sigma
        dy = gaussian_filter(rng.uniform(-1, 1, (h, w)), cfg.elastic_sigma) * cfg.elastic_alpha * cfg.elastic_sigma
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        x = map_coordinates(x, [yy + dy, xx + dx], order=1, mode="reflect")
    if cfg.hflip and rng.random() < 0.5:
        x = x[:, ::-1]
    return np.clip(x, 0, 1).astype(np.float32)
