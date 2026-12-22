#!/usr/bin/env python
"""Decode the labelled dataset's B-mode videos once to grey uint8 frames at 256 x 256 (bilinear) ->
results/frames/ultrasound_256.npz (frames, episode, frame_index). Rows follow data/labels/frames.parquet.

Needs PyAV: run in the `sonata-groot` env.
    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" conda run -n sonata-groot python scripts/cache_frames.py
    BIFDET_RUN=v2 conda run -n sonata-groot python scripts/cache_frames.py --dataset <export>

LeRobot v3 may store several episodes in one video file. meta/episodes gives each episode's file and start time; a
dataset without that table is read as one file per episode (chunk-000/file-<episode>.mp4).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from skimage.transform import resize

from bifdet.data.dataset import dataset_fps
from bifdet.utils.io import LABELS, RESULTS, dataset_root

SIZE = (256, 256)
KEY = "observation.images.ultrasound"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def video_index(root: Path, episodes: list[int]) -> dict[int, tuple[Path, int]]:
    """episode -> (video file, index of the episode's first frame in that file)."""
    template = json.loads((root / "meta/info.json").read_text()).get("video_path") or VIDEO_PATH
    path = lambda chunk, file: root / template.format(video_key=KEY, chunk_index=chunk, file_index=file)  # noqa: E731
    meta = sorted(glob.glob(str(root / "meta/episodes/**/*.parquet"), recursive=True))
    if not meta:
        return {e: (path(0, e), 0) for e in episodes}
    cols = [f"videos/{KEY}/{c}" for c in ("chunk_index", "file_index", "from_timestamp")]
    table = pd.concat(pd.read_parquet(f, columns=["episode_index", *cols]) for f in meta).set_index("episode_index")
    absent = sorted(set(episodes) - set(table.index))
    if absent:
        raise SystemExit(f"episodes missing from meta/episodes: {absent}")
    fps = dataset_fps(root)
    out = {}
    for e in episodes:
        chunk, file, start = table.loc[e, cols]
        out[e] = (path(int(chunk), int(file)), int(round(float(start) * fps)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=None, help="labelled LeRobot dataset (default: paths.yaml, pilot)")
    a = ap.parse_args()
    root = dataset_root(a.dataset)
    lab = pd.read_parquet(LABELS / "frames.parquet")
    episode, frame_idx = lab["episode"].to_numpy(dtype=int), lab["frame_idx"].to_numpy(dtype=int)
    where = video_index(root, sorted(int(e) for e in np.unique(episode)))
    rows_of: dict[Path, dict[int, int]] = {}             # file -> {frame number in the file: output row}
    for e, (p, start) in where.items():
        d = rows_of.setdefault(p, {})
        for r in np.flatnonzero(episode == e):
            k = start + int(frame_idx[r])
            if k in d:
                raise SystemExit(f"{p}: frame {k} belongs to two episodes ({episode[d[k]]} and {e})")
            d[k] = int(r)
    out = np.empty((len(lab), *SIZE), np.uint8)          # filled in place, so the frames are held in memory once
    for p, d in rows_of.items():
        last, found = max(d), 0
        with av.open(str(p)) as c:
            for k, f in enumerate(c.decode(video=0)):
                if k in d:
                    out[d[k]] = resize(f.to_ndarray(format="gray"), SIZE, order=1, preserve_range=True,
                                       anti_aliasing=True).round().clip(0, 255).astype(np.uint8)
                    found += 1
                if k >= last:
                    break
        eps = sorted({int(episode[r]) for r in d.values()})
        if found != len(d):
            raise SystemExit(f"{p} (episodes {eps}): {found} of the {len(d)} labelled frames are in the video")
        print(f"{p.name}: episodes {eps}, {found} frames", flush=True)
    p = RESULTS / "frames" / "ultrasound_256.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, frames=out, episode=episode, frame_index=frame_idx)
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
