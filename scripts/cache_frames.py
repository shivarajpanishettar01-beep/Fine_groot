#!/usr/bin/env python
"""Decode the labelled dataset's B-mode videos once to grey uint8 frames at 256 x 256 (bilinear) ->
results/frames/ultrasound_256.npz (frames, episode, frame_index). Rows follow data/labels/frames.parquet.

Needs PyAV: run in the `sonata-groot` env.
    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" conda run -n sonata-groot python scripts/cache_frames.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import av
import numpy as np
import pandas as pd
from skimage.transform import resize

from bifdet.utils.io import LABELS, RESULTS, paths_config

SIZE = (256, 256)


def main() -> int:
    root = paths_config()["labelled_dataset"]
    lab = pd.read_parquet(LABELS / "frames.parquet")
    out, ep_all, fi_all = [], [], []
    for e in sorted(lab["episode"].unique()):
        want = lab.loc[lab["episode"] == e, "frame_idx"].to_numpy()
        frames = []
        with av.open(str(root / "videos/observation.images.ultrasound/chunk-000" / f"file-{e:03d}.mp4")) as c:
            for f in c.decode(video=0):
                frames.append((resize(f.to_ndarray(format="gray"), SIZE, order=1, preserve_range=True,
                                      anti_aliasing=True)).round().clip(0, 255).astype(np.uint8))
        if len(frames) < want.max() + 1:
            raise SystemExit(f"episode {e}: video has {len(frames)} frames, labels need {want.max() + 1}")
        out.append(np.stack([frames[i] for i in want]))
        ep_all.append(np.full(len(want), e))
        fi_all.append(want)
        print(f"episode {e}: {len(want)} frames", flush=True)
    p = RESULTS / "frames" / "ultrasound_256.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, frames=np.concatenate(out), episode=np.concatenate(ep_all), frame_index=np.concatenate(fi_all))
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
