#!/usr/bin/env python
"""Behaviour-cloning data for the ACT and diffusion-policy encoder rows (policy-encoder comparison).

The two policies learn the SAME task as the action-fine-tuned GR00T-H negative control: behaviour cloning on the
RUN3 training split of us_teleop_bif (episodes with split == "train": vein_1 1123/1124, vein_2 1124, vein_3
1125/1126; vein_2/session_20261125 is NOT in it). Input = the B-mode frame only (grey, 224 x 224) plus the
low-dimensional state; the wrist camera is not used (same B-mode-only rule as groot_lora / groot_frozen_bmode).

state  (12) = observation.state_delta (per-step probe motion: dxyz m, axis-angle rad) + force/torque (N, N m)
action (6)  = the probe's per-step motion, i.e. state_delta of the NEXT step (chunks are built at training time)

    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" conda run -n sonata-groot python scripts/prepare_bc_data.py
-> results/bc/us_teleop_bif_train_224.npz   (needs PyAV: sonata-groot env)
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json
from concurrent.futures import ProcessPoolExecutor

import av
import numpy as np
import pandas as pd
from skimage.transform import resize

from bifdet.utils.io import RESULTS, ssd_root

SIZE = (224, 224)


def _episode(args: tuple[str, int]) -> dict:
    root, e = args
    df = pd.read_parquet(f"{root}/data/chunk-000/episode_{e:06d}.parquet")
    frames = []
    with av.open(f"{root}/videos/episode_{e:06d}/observation.images.ultrasound.mp4") as c:
        for f in c.decode(video=0):
            frames.append(resize(f.to_ndarray(format="gray"), SIZE, order=1, preserve_range=True,
                                 anti_aliasing=True).round().clip(0, 255).astype(np.uint8))
    n = min(len(frames), len(df))
    if abs(len(frames) - len(df)) > 1:
        raise RuntimeError(f"episode {e}: {len(frames)} video frames vs {len(df)} rows")
    sd = np.stack(df["observation.state_delta"].to_numpy())[:n].astype(np.float32)
    ft = np.stack(df["observation.meta.force_torque"].to_numpy())[:n].astype(np.float32)
    return {"e": e, "frames": np.stack(frames[:n]), "state": np.c_[sd, ft], "motion": sd}


def main() -> int:
    root = ssd_root() / "lerobot" / "us_teleop_bif"
    eps = [json.loads(l) for l in open(root / "meta" / "episodes.jsonl")]
    train = [m["episode_index"] for m in eps if m["split"] == "train"]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(_episode, [(str(root), e) for e in train]))
    frames = np.concatenate([r["frames"] for r in res])
    state = np.concatenate([r["state"] for r in res])
    motion = np.concatenate([r["motion"] for r in res])
    episode = np.concatenate([np.full(len(r["frames"]), r["e"]) for r in res])
    out = RESULTS / "bc" / "us_teleop_bif_train_224.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, frames=frames, state=state, motion=motion, episode=episode,
             sessions=json.dumps(sorted({f"{m['vein']}/{m['session']}" for m in eps if m['split'] == 'train'})))
    print(out, frames.shape, f"{len(train)} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
