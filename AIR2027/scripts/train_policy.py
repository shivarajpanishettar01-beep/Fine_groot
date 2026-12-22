#!/usr/bin/env python
"""Train the ACT / Diffusion Policy baselines by behaviour cloning, then export their image encoders' pooled
features for every labelled frame (-> results/features/act_encoder__seed<k>.npz, diffusion_encoder__seed<k>.npz). GPU env.

    conda run -n sonata-groot python scripts/train_policy.py act
    conda run -n sonata-groot python scripts/train_policy.py diffusion
Needs results/bc/us_teleop_bif_train_224.npz (scripts/prepare_bc_data.py) and results/frames/ultrasound_256.npz.

The encoder is trained once on the BC data (no detection labels, no test frames), exactly like the action-
fine-tuned GR00T-H negative control, so one feature file serves every task and split. The shared head is then fit
per split by evaluate_frame.py.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json

import numpy as np
from skimage.transform import resize

from bifdet.backbones.base import write_features
from bifdet.backbones.policy_encoders import PolicyTrainConfig, encode, train
from bifdet.utils.io import RESULTS, feature_name, require


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["act", "diffusion"])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch

    z = np.load(require(RESULTS / "bc" / "us_teleop_bif_train_224.npz", "BC data (scripts/prepare_bc_data.py)"))
    z = {k: z[k] for k in ("frames", "state", "motion", "episode")}
    cfg = PolicyTrainConfig(kind=a.kind, steps=a.steps, seed=a.seed, batch=a.batch or (32 if a.kind == "act" else 64),
                            lr=1e-4 if a.kind == "diffusion" else 1e-4)
    model, info = train(z, cfg)
    lab = np.load(require(RESULTS / "frames" / "ultrasound_256.npz", "frame cache (scripts/cache_frames.py)"))
    f224 = np.stack([resize(f, (224, 224), order=1, preserve_range=True, anti_aliasing=True).round().astype(np.uint8)
                     for f in lab["frames"]])
    feats = encode(model, a.kind, f224)
    name = f"{a.kind}_encoder" if a.kind == "act" else "diffusion_encoder"
    p = write_features(feature_name(name, a.seed), lab["episode"], lab["frame_index"], feats, {
        "backbone": f"LeRobot 0.6.0 {a.kind} (vendored), trained by behaviour cloning on us_teleop_bif train split",
        "input": "B-mode only, 224x224", "pooling": "ResNet18 layer4 spatial mean (512-d)" if a.kind == "act"
        else "DiffusionRgbEncoder output (spatial-softmax keypoints -> linear, 64-d)", **info})
    ck = RESULTS / "policies" / feature_name(a.kind, a.seed)
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck / "model.pt")
    (ck / "train_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(p, feats.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
