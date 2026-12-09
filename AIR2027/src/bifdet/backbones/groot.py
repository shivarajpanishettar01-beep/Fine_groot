"""GR00T-H vision-language encoder, four variants behind one class (selected by config `mode`).

| mode | weights | trainable | role |
|---|---|---|---|
| `frozen` | base GR00T-H N1.7 backbone (no fine-tuning), loaded into the B1 pipeline | nothing | VLA floor |
| `action_ft` | RUN3 `prelim_bif_B1_s{42,43,44}/checkpoint-10000` (behaviour cloning on actions), then frozen | nothing | NEGATIVE CONTROL: the source paper's route |
| `lora` | base backbone + LoRA adapters (rank 8-16) on the vision and language transformers | adapters + head | OURS |
| `full` | base backbone | all VLM weights + head | upper bound, expected to overfit |

Feature definition (identical to the source paper, so the frozen/action_ft rows are bit-identical): the Qwen3
backbone output (`backbone_features`, its last kept hidden layer) averaged over the image tokens (`image_mask`),
captured by a forward hook that ends the forward pass before the action head. Implemented once, in sonata-groot
`scripts/export_view_features.py`; `extract()` calls that script rather than re-implementing it.

Cameras: the B1 pipeline feeds 2 cameras, wrist + ultrasound, 64 image tokens each (128 total). The cache keeps
the mean over all tokens (`emb_all`, what the source paper scored) and per camera (`emb_cam0` = wrist,
`emb_cam1` = ultrasound). The spec's input is the B-mode frame, so the main rows use `ultrasound` (emb_cam1); the
faithfulness check uses `all`. The wrist camera sees the phantom from outside, so it can carry the probe position
(and so vein identity) without any anatomy: an ablation, not the main input.

`lora` and `full` need a differentiable path through the backbone with a detection loss. They are step 6 of the
migration and are not implemented until the faithfulness check passes (AGENT_CONTEXT.md).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from bifdet.backbones.base import BaseEncoder, CachedEncoder

MODES = ("frozen", "action_ft", "lora", "full")
CAMERA_KEY = {"all": "emb_all", "wrist": "emb_cam0", "ultrasound": "emb_cam1"}


class GrootEncoder(BaseEncoder):
    def __init__(self, mode: str, camera: str = "ultrasound", cache: str | Path | None = None,
                 seed: int | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if camera not in CAMERA_KEY:
            raise ValueError(f"camera must be one of {sorted(CAMERA_KEY)}")
        self.mode, self.camera, self.seed = mode, camera, seed
        self.name = f"groot_{mode}" + (f"_s{seed}" if seed is not None else "") + f"_{camera}"
        self._cache = CachedEncoder(cache, key=CAMERA_KEY[camera], name=self.name) if cache else None

    def encode(self, frames: np.ndarray, instructions: list[str] | None = None) -> np.ndarray:
        if self.mode in ("lora", "full"):
            raise NotImplementedError(
                f"groot_{self.mode}: not implemented yet. Migration step 6: run it only after "
                "scripts/check_faithfulness.py passes (AGENT_CONTEXT.md).")
        raise NotImplementedError("frozen/action_ft features are extracted in batch with extract(); "
                                  "read them back with aligned()")

    def aligned(self, labels):  # type: ignore[no-untyped-def]
        if self._cache is None:
            raise RuntimeError(f"{self.name}: no feature cache given")
        return self._cache.aligned(labels)

    def describe(self) -> dict[str, Any]:
        d = {"name": self.name, "mode": self.mode, "camera": self.camera, "pooling": "mean over image tokens",
             "layer": "Qwen3Backbone output (backbone_features)"}
        if self._cache:
            d["cache"] = self._cache.describe()
        return d


def extract(mode: str, sonata_groot: Path, labelled: Path, frame_list: Path, out: Path, seed: int = 42,
            base_snapshot: Path | None = None, dry_run: bool = False) -> list[str]:
    """Run sonata-groot's export_view_features.py for `frozen` (base backbone) or `action_ft` (RUN3 B1, `seed`).

    Must run in the `sonata-groot` conda env (torch + GR00T-H). Returns the command.
    """
    if mode not in ("frozen", "action_ft"):
        raise ValueError("extract() handles frozen and action_ft only")
    prof = f"prelim_bif_B1_s{seed}"
    cmd = [sys.executable, str(sonata_groot / "scripts/export_view_features.py"),
           "--config-dir", str(sonata_groot / "configs/profiles" / prof),
           "--model", str(sonata_groot / "runs" / prof / "checkpoint-10000"),
           "--labelled", str(labelled), "--frames", str(frame_list), "--out", str(out)]
    if mode == "frozen":
        if base_snapshot is None:
            raise ValueError("frozen needs base_snapshot (the GR00T-H-N1.7 snapshot directory)")
        cmd += ["--base-backbone", str(base_snapshot)]
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=sonata_groot)
    return cmd
