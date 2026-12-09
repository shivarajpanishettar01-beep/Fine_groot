"""BIFURC-like classical detector, reimplemented on our B-mode frames (the external-method row).

Pipeline, one grey frame (uint8, H x W) in, one score out. Every parameter is a module constant and is listed in
the README; none was tuned on a test session.

1. Speckle reduction: median filter, `MEDIAN_SIZE` px, on the frame resized to `WORK_SIZE`.
2. Normalise: percentile stretch to [0, 1] (1st..99th percentile).
3. Segment the anechoic lumen: pixels darker than the Otsu threshold of the frame, inside the depth band
   `DEPTH_BAND` (fractions of the image height; skips the near-field ring-down and the far field).
4. Morphological clean-up: opening then closing with a disk of radius `MORPH_RADIUS`, then drop components
   smaller than `MIN_AREA` px.
5. Skeletonise the lumen mask (skimage.morphology.skeletonize).
6. Branch points: skeleton pixels with >= 3 skeleton neighbours (8-connectivity), clustered by connected
   components.
7. Score, in [0, 1]: two terms, both read from the mask, not learned:
   - `two_lumens`: 1 if >= 2 lumen components of area >= `MIN_AREA` have their centroid in the central ROI (`ROI`,
     fractions of the width), else 0;
   - `junction`: 1 if a branch point lies in the central ROI, else 0.
   score = 0.7 * two_lumens + 0.3 * junction. In a transverse view the two branches appear as two separate dark
   ellipses, so the two-lumen term carries most of the weight; the junction term catches the frames where the
   lumens touch at the split.

The score is a fixed function, so on a session split only the threshold is fit (on the training session, as for
every method). For Table 1 the score is also used as a 1-d feature into the shared logistic head (so the
calibration and detection rule are identical to the other rows).
"""
from __future__ import annotations

import numpy as np

WORK_SIZE = (256, 256)
MEDIAN_SIZE = 5
DEPTH_BAND = (0.10, 0.90)
MORPH_RADIUS = 3
MIN_AREA = 120
ROI = (0.25, 0.75)
W_TWO, W_JUNCTION = 0.7, 0.3


def _resize(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    from skimage.transform import resize

    return resize(img, hw, order=1, preserve_range=True, anti_aliasing=True)


def lumen_mask(frame: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_closing, binary_opening, median_filter
    from skimage.filters import threshold_otsu
    from skimage.morphology import disk, remove_small_objects

    g = _resize(np.asarray(frame, dtype=np.float64), WORK_SIZE)
    g = median_filter(g, size=MEDIAN_SIZE)
    lo, hi = np.percentile(g, [1, 99])
    g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    h = g.shape[0]
    band = np.zeros_like(g, dtype=bool)
    band[int(DEPTH_BAND[0] * h): int(DEPTH_BAND[1] * h)] = True
    vals = g[band]
    if vals.max() - vals.min() < 1e-6:
        return np.zeros_like(band)
    m = (g < threshold_otsu(vals)) & band
    m = binary_closing(binary_opening(m, structure=disk(MORPH_RADIUS)), structure=disk(MORPH_RADIUS))
    return remove_small_objects(m, max_size=MIN_AREA - 1)


def branch_points(skel: np.ndarray) -> np.ndarray:
    from scipy.ndimage import convolve

    k = np.ones((3, 3), int)
    k[1, 1] = 0
    nb = convolve(skel.astype(int), k, mode="constant")
    return skel & (nb >= 3)


def score_frame(frame: np.ndarray) -> dict[str, float]:
    from skimage.measure import label, regionprops
    from skimage.morphology import skeletonize

    m = lumen_mask(frame)
    w = m.shape[1]
    x0, x1 = int(ROI[0] * w), int(ROI[1] * w)
    regs = [r for r in regionprops(label(m)) if r.area >= MIN_AREA and x0 <= r.centroid[1] <= x1]
    areas = sorted((r.area for r in regs), reverse=True)
    two = 1.0 if len(areas) >= 2 else 0.0
    bp = branch_points(skeletonize(m))
    junction = 1.0 if bp[:, x0:x1].any() else 0.0
    return {"score": W_TWO * two + W_JUNCTION * junction, "two_lumens": two, "junction": junction,
            "n_lumens_roi": float(len(areas))}


def score_frames(frames: np.ndarray) -> np.ndarray:
    """(n, H, W) grey frames -> (n,) scores."""
    return np.array([score_frame(f)["score"] for f in frames], dtype=float)
