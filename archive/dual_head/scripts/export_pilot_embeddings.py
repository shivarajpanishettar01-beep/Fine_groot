#!/usr/bin/env python3
"""D3 (rss27): the policy's own visual embedding at given pilot-hold times.

    python scripts/export_pilot_embeddings.py --config-dir configs/profiles/prelim_B1_s42 \
        --model runs/prelim_B1_s42/checkpoint-10000 --times RSS27/results/d3/sample_times.npz \
        --bag-root "/media/user/Extreme SSD/us_teleop/vein_2" --out RSS27/results/d3/embeddings_B1_s42.npz

Embedding = mean over IMAGE tokens of the GR00T-H backbone output (`Qwen3Backbone.forward` ->
backbone_features, its last kept hidden layer; image_mask selects the B-mode and wrist-camera tokens),
captured with a forward hook during an ordinary `get_action` on the recorded observation.

Time alignment: the LeRobot grid of each episode starts at the latest first header stamp over its streams
(pose, wrench, B-mode, wrist, TPV), as in sonata_groot.us_teleop.resample_episode; frame = round((t - start)*fps).
The per-sample alignment error is saved (|grid time - requested time|) and must stay under half a frame.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from sonata_groot import evaluate as E
from sonata_groot import runconfig as R
from sonata_groot import us_teleop as U
from sonata_groot.dataset import EvalSample, SonataDataset


def grid_start(bag_dir: Path, n_per_topic: int = 40) -> float:
    """Latest first header stamp over the five streams (min over each stream's first messages)."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    topics = [U.POSE_TOPIC, U.WRENCH_TOPIC, *U.STREAM_TOPICS.values()]
    first: dict[str, list[float]] = {t: [] for t in topics}
    with AnyReader([bag_dir], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        cons = [c for c in r.connections if c.topic in topics]
        for c, _, raw in r.messages(connections=cons):
            if len(first[c.topic]) >= n_per_topic:
                if all(len(v) >= n_per_topic for v in first.values()):
                    break
                continue
            first[c.topic].append(U.stamp_s(r.deserialize(raw, c.msgtype).header))
    return max(min(v) for v in first.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--times", type=Path, required=True)
    ap.add_argument("--bag-root", type=Path, required=True, help="folder holding session_* of the pilot vein")
    ap.add_argument("--vein", default="vein_2")
    ap.add_argument("--max-gpu-frac", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N samples only (smoke test)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.max_gpu_frac:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_frac, 0)

    z = np.load(args.times)
    configs = R.load_all_configs(args.config_dir)
    ds = SonataDataset(configs["dataset"])
    fps = float(ds.info["fps"])
    meta = {m["source_bag"]: m for m in
            (json.loads(line) for line in open(ds.subset_root / "meta" / "episodes.jsonl"))}

    lim = len(z["t_abs"]) if args.limit is None else args.limit
    keys = sorted({(str(s), int(e)) for s, e in zip(z["session"][:lim], z["episode"][:lim])})
    start, ep_index, length = {}, {}, {}
    for s, e in keys:
        m = meta[f"{args.vein}/{s}/episode_{e:03d}"]
        ep_index[(s, e)], length[(s, e)] = int(m["episode_index"]), int(m["length"])
        start[(s, e)] = grid_start(args.bag_root / s / f"episode_{e:03d}")
    print(f"{len(keys)} episodes; grid starts read", flush=True)

    pred = E.GrootPredictor(ds, args.model, configs["embodiment"], device="cuda:0", name="policy", seed=0)
    captured: list[np.ndarray] = []

    def hook(_mod, _inp, out):  # type: ignore[no-untyped-def]
        f, m = out["backbone_features"][0].float(), out["image_mask"][0]
        captured.append(f[m].mean(dim=0).detach().cpu().numpy())

    handle = pred.policy.model.backbone.register_forward_hook(hook)
    n = len(z["t_abs"]) if args.limit is None else min(args.limit, len(z["t_abs"]))
    emb, align = [], np.zeros(n)
    horizon = int(configs["dataset"].horizon)
    for i in range(n):
        k = (str(z["session"][i]), int(z["episode"][i]))
        t = int(np.clip(round((float(z["t_abs"][i]) - start[k]) * fps), 0, length[k] - 1))
        align[i] = abs(start[k] + t / fps - float(z["t_abs"][i]))
        sample = EvalSample(episode_index=ep_index[k], t=t, target=np.zeros((horizon, 9)),
                            reference_pose=np.zeros(6), history_poses=np.zeros((2, 6)), force_magnitude=0.0,
                            speed_mm_s=0.0, phase="", split="", sub_task="")
        before = len(captured)
        pred(sample)
        assert len(captured) == before + 1, "expected exactly one backbone call per get_action"
        emb.append(captured[-1])
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}  max align err {align[: i + 1].max() * 1000:.1f} ms", flush=True)
    handle.remove()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, emb=np.asarray(emb, np.float32), align_err_s=align, model=np.array(args.model),
             layer=np.array("Qwen3Backbone output (last kept hidden layer), mean over image tokens"))
    print(json.dumps({"out": str(args.out), "n": n, "dim": int(np.asarray(emb).shape[1]),
                      "max_align_err_ms": float(align.max() * 1000)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
