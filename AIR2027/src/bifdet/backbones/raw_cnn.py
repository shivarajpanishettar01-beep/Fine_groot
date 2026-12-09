"""Raw-pixel CNN: the non-VLA image baseline. 4 conv blocks on the grey B-mode frame, global average pooling ->
(B, 128) features, the same `encode()` interface as every backbone.

It has no pretrained weights, so unlike the frozen backbones it must be trained: a linear classifier on top is
trained end to end on the TRAINING session only (train/train_frame.py), then the pooled features are exported and
the shared head is fit on them like any other backbone. Torch is imported lazily.
"""
from __future__ import annotations

import numpy as np

from bifdet.backbones.base import BaseEncoder

INPUT_SIZE = (128, 128)


def build_cnn(width: int = 32):  # type: ignore[no-untyped-def]
    from torch import nn

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))

    return nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width),
                         block(4 * width, 4 * width), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class RawCNNEncoder(BaseEncoder):
    name = "raw_cnn"

    def __init__(self, net, device: str = "cpu") -> None:  # type: ignore[no-untyped-def]
        self.net, self.device = net.eval().to(device), device

    def encode(self, frames: np.ndarray, instructions: list[str] | None = None) -> np.ndarray:
        import torch

        x = torch.from_numpy(preprocess(frames)).to(self.device)
        with torch.no_grad():
            return self.net(x).cpu().numpy().astype(np.float32)


def preprocess(frames: np.ndarray) -> np.ndarray:
    """(B, H, W) uint8 -> (B, 1, *INPUT_SIZE) float32 in [0, 1]."""
    from skimage.transform import resize

    f = np.asarray(frames)
    if f.ndim == 4:
        f = f.mean(axis=-1)
    out = np.stack([resize(x.astype(np.float32) / 255.0, INPUT_SIZE, order=1, anti_aliasing=True) for x in f])
    return out[:, None].astype(np.float32)
