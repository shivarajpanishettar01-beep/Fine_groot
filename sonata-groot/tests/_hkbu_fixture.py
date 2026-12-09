"""`_write_case`: a minimal HKBU-shaped LeRobot case on disk, for tests/test_derived_state.py.

Copied verbatim from archive/tests/test_hkbu.py when the HKBU tests were archived (2026-12-07);
the HKBU test itself depends on archived configs, but this fixture does not.
"""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sonata_groot import hkbu as H


def _write_case(root, case, n_eps, rng, *, with_offset=False):
    """A minimal HKBU-shaped per-case dataset under root/case."""
    d = root / case
    (d / "meta").mkdir(parents=True)
    (d / "data" / "chunk-000").mkdir(parents=True)
    eps = []
    for e in range(n_eps):
        n = 40 + e
        # Absolute pose trajectory in mm, quat identity-ish.
        xyz = 100.0 + np.cumsum(rng.normal(0, 2.0, (n, 3)), axis=0)  # mm
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
        state = np.concatenate([xyz, quat], axis=1)
        action = np.roll(state, -1, axis=0)          # action[t] = state[t+1]
        tab = pa.table({
            "episode_index": pa.array([e] * n, pa.int32()),
            "frame_index": pa.array(list(range(n)), pa.int32()),
            "timestamp": pa.array([i / 20.0 for i in range(n)], pa.float64()),
            "task_index": pa.array([0] * n, pa.int32()),
            "observation.state": pa.array([r.tolist() for r in state]),
            "action": pa.array([r.tolist() for r in action]),
        })
        pq.write_table(tab, d / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        vdir = d / "videos" / f"episode_{e:06d}"
        vdir.mkdir(parents=True)
        (vdir / f"{H.VIDEO_KEY}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")  # dummy
        instr = "Navigate from P1 to P2"
        if with_offset and e % 2:
            instr += " (offset 0)"
        eps.append({"episode_index": e, "tasks": [instr], "length": n,
                    "segment": 1, "is_offset": bool(with_offset and e % 2)})
    (d / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eps) + "\n")
    (d / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "Liver standard plane scanning"}) + "\n")
    info = {"codebase_version": "v2.1", "fps": 20, "total_episodes": n_eps,
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
            "features": {
                "action": {"dtype": "float32", "shape": [7],
                           "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
                "observation.state": {"dtype": "float32", "shape": [7],
                    "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
                "observation.images.ultrasound": {"dtype": "video",
                    "shape": [512, 512, 3], "names": ["height", "width", "channels"]},
            }}
    (d / "meta" / "info.json").write_text(json.dumps(info))
