#!/usr/bin/env python3
"""Export K independently-seeded action-chunk draws per held-out chunk, for the rss27 Part C / D1 analyses.

    python scripts/export_k_draws.py --config-dir configs/profiles/prelim_B1_s42 \
        --model runs/prelim_B1_s42/checkpoint-10000 --splits test failure --session vein_3/session_20261126 \
        --k 8 --stride 5 --out runs/export/prelim_B1_s42.npz

Draw k uses sampler seed k (seed_sampler keyed by (episode, t) and the seed), so draws 0 and 1 ARE the two
"sampler seeds" of the pilot schema, with the same chunks in the same order by construction. Every draw goes
through GrootPredictor's own decode, exactly as in run_eval.

Writes one .npz:
    target      (N, H, 9)    recorded chunk, reference-relative (metres, base frame; rot6d)
    draws       (N, K, H, 9) the K policy draws, same layout
    episode_index, t (N,) ; source_bag (N,) str ; force_n, speed_mm_s (N,) ; phase (N,) str
--max-gpu-frac caps this process's GPU memory (useful next to a training run).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import time

import numpy as np

from sonata_groot import evaluate as E
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--session", default=None, help="keep only episodes whose source_bag starts with this")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-gpu-frac", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.max_gpu_frac:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_frac, 0)

    configs = R.load_all_configs(args.config_dir)
    ds = SonataDataset(configs["dataset"])
    meta = {m["episode_index"]: m for m in
            (json.loads(line) for line in open(ds.subset_root / "meta" / "episodes.jsonl"))}
    samples = []
    for split in args.splits:
        for s in ds.iter_samples(split, stride=args.stride, max_episodes=args.max_episodes):
            src = meta[s.episode_index].get("source_bag", "")
            if args.session and not src.startswith(args.session):
                continue
            samples.append((s, src))
    assert samples, "no samples selected"
    print(f"{len(samples)} chunks over {len({s.episode_index for s, _ in samples})} episodes, K={args.k}",
          flush=True)

    pred = E.GrootPredictor(ds, args.model, configs["embodiment"], device=args.device,
                            name="policy", seed=0)
    n, h = len(samples), samples[0][0].target.shape[0]
    draws = np.zeros((n, args.k, h, samples[0][0].target.shape[1]), np.float32)
    t0 = time.time()
    for i, (s, _) in enumerate(samples):
        for k in range(args.k):
            pred.seed = k
            draws[i, k] = pred(s)
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} chunks  {time.time() - t0:.0f}s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, target=np.stack([s.target for s, _ in samples]).astype(np.float32), draws=draws,
             episode_index=np.array([s.episode_index for s, _ in samples]),
             t=np.array([s.t for s, _ in samples]),
             source_bag=np.array([b for _, b in samples]),
             force_n=np.array([s.force_magnitude for s, _ in samples], np.float32),
             speed_mm_s=np.array([s.speed_mm_s for s, _ in samples], np.float32),
             phase=np.array([s.phase for s, _ in samples]),
             model=np.array(args.model), k=np.array(args.k), stride=np.array(args.stride))
    print(json.dumps({"out": str(out), "chunks": n, "k": args.k,
                      "latency_ms_median": pred.latency_summary().get("median_ms")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
