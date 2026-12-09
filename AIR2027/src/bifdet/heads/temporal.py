"""Temporal heads over a causal window of T pooled feature vectors (B, T, D) -> logits (B,).

- `WindowMeanHead` (sklearn, CPU): mean over the window, then the logistic head. Used on cached features.
- `GRUHead` (torch): GRU over the window, last hidden state -> linear. Used inside LoRA training
  (train/train_lora.py). Torch is imported lazily so the CPU analysis env does not need it.
"""
from __future__ import annotations

import numpy as np

from bifdet.heads import logistic


class WindowMeanHead:
    def __init__(self, C: float = logistic.C, seed: int = 0) -> None:  # noqa: N803
        self.model = logistic.make_head(C=C, seed=seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "WindowMeanHead":
        self.model.fit(np.asarray(x).mean(axis=1), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(x).mean(axis=1))


def gru_head(dim: int, hidden: int = 128, n_phases: int = 0):  # type: ignore[no-untyped-def]
    import torch
    from torch import nn

    class GRUHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.gru = nn.GRU(dim, hidden, batch_first=True)
            self.branch = nn.Linear(hidden, 1)
            self.phase = nn.Linear(hidden, n_phases) if n_phases else None

        def forward(self, x: torch.Tensor):  # (B, T, D)
            h = self.gru(self.norm(x))[1][-1]
            return self.branch(h).squeeze(-1), (self.phase(h) if self.phase is not None else None)

    return GRUHead()
