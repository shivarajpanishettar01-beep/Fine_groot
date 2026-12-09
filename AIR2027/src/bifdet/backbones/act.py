"""act_encoder: the image encoder of a LeRobot act policy trained by behaviour cloning on our teleop data, with the
shared head on its pooled feature (policy-encoder comparison row). Training and the pooling definition:
backbones/policy_encoders.py; run scripts/train_policy.py act."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from bifdet.backbones.base import BaseEncoder


class ACTEncoder(BaseEncoder):
    name = "act_encoder"

    def __init__(self, checkpoint: str | Path, device: str = "cuda") -> None:
        import torch

        from bifdet.backbones.policy_encoders import build

        self.model, _ = build("act")
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.to(device).eval()
        self.device = device

    def encode(self, frames: np.ndarray, instructions: list[str] | None = None) -> np.ndarray:
        """(B, 224, 224) uint8 grey B-mode -> pooled features (the policy never sees language)."""
        from bifdet.backbones.policy_encoders import encode

        return encode(self.model, "act", frames, self.device)
