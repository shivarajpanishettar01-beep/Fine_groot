"""The one way a B-mode frame is brought to the size the model reads. Used for training (scripts/cache_frames.py) and live
(scripts/run_live.py), so that both see the same image."""
from __future__ import annotations

import numpy as np

SIZE = (256, 256)


def to_model_size(grey: np.ndarray) -> np.ndarray:
    """(H, W) uint8 -> 256 x 256 uint8, bilinear with anti-aliasing."""
    from skimage.transform import resize

    return resize(grey, SIZE, order=1, preserve_range=True, anti_aliasing=True).round().clip(0, 255).astype(np.uint8)


def match_training_shape(grey: np.ndarray, target_hw: tuple[int, int], fit: str = "exact") -> np.ndarray:
    """Bring a live frame to the frame shape (height, width) of the training videos, before `to_model_size`.

    exact    the shapes must agree. One missing black column or row is added at the right or bottom, as the video
             converter does for odd sizes (sonata-groot us_teleop.py). Anything else is refused.
    stretch  resize to the training shape, aspect ratio not kept.
    pad      resize with the aspect ratio kept, centred on black.
    Use stretch or pad only if the training videos were made that way.
    """
    h, w = grey.shape
    H, W = target_hw
    if (h, w) == (H, W):
        return grey
    if fit == "exact":
        if (h + h % 2, w + w % 2) == (H, W):
            return np.pad(grey, ((0, h % 2), (0, w % 2)))
        raise ValueError(f"live frames are {h} x {w} but the training videos are {H} x {W} (height x width). Find out how "
                         "the training videos were made, then pass --fit stretch or --fit pad")
    from skimage.transform import resize

    def scaled(hh: int, ww: int) -> np.ndarray:
        return resize(grey, (hh, ww), order=1, preserve_range=True, anti_aliasing=True).round().clip(0, 255).astype(np.uint8)

    if fit == "stretch":
        return scaled(H, W)
    if fit == "pad":
        k = min(H / h, W / w)
        s = scaled(min(H, round(h * k)), min(W, round(w * k)))
        out = np.zeros((H, W), np.uint8)
        y, x = (H - s.shape[0]) // 2, (W - s.shape[1]) // 2
        out[y:y + s.shape[0], x:x + s.shape[1]] = s
        return out
    raise ValueError(f"fit must be exact, stretch or pad, not {fit!r}")
