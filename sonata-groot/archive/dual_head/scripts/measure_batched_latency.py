#!/usr/bin/env python3
"""Batched K-draw latency for GR00T-H: K independent action chunks from ONE get_action call (batch of K).

    python scripts/measure_batched_latency.py --config-dir configs/profiles/prelim_B1_s42 \
        --model runs/prelim_B1_s42/checkpoint-10000 --k 8 --n 40 --out runs/export/batched_latency_B1_s42.json

The observation the policy receives for a held-out chunk is captured once (by wrapping policy.get_action during an
ordinary GrootPredictor call), tiled K times along the batch axis, and timed against K = 1. The diffusion noise
is drawn per batch element, so the K rows are independent draws; the script checks they differ. CUDA is
synchronised around every timed call. Reports median / p90 milliseconds per call for K = 1 and batched K.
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


def tile(obs, k: int):
    out = {}
    for mod, d in obs.items():
        if mod == "language":
            out[mod] = {key: [v[0]] * k for key, v in d.items()}
        else:
            out[mod] = {key: np.repeat(np.asarray(v), k, axis=0) for key, v in d.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=40, help="held-out chunks to time")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch

    configs = R.load_all_configs(args.config_dir)
    ds = SonataDataset(configs["dataset"])
    pred = E.GrootPredictor(ds, args.model, configs["embodiment"], device="cuda:0", name="policy", seed=0)
    captured = []
    real = pred.policy.get_action

    def grab(observation, *a, **kw):
        captured.append(observation)
        return real(observation, *a, **kw)

    pred.policy.get_action = grab
    samples = list(ds.iter_samples("test", stride=40))[: args.n]
    for s in samples:
        pred(s)
    pred.policy.get_action = real

    def timed(obs) -> tuple[float, object]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = real(obs)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, out

    for obs in captured[:3]:                       # warm-up
        timed(obs)
        timed(tile(obs, args.k))
    t1, tk, distinct = [], [], []
    for obs in captured:
        ms, _ = timed(obs)
        t1.append(ms)
        ms, out = timed(tile(obs, args.k))
        tk.append(ms)
        act = np.asarray(next(iter(out[0].values())) if isinstance(out, tuple) else next(iter(out.values())))
        distinct.append(bool(act.shape[0] == args.k and not np.allclose(act[0], act[1])))
    res = {"model": args.model, "k": args.k, "n_chunks": len(captured),
           "k1_ms_median": float(np.median(t1)), "k1_ms_p90": float(np.percentile(t1, 90)),
           "batched_k_ms_median": float(np.median(tk)), "batched_k_ms_p90": float(np.percentile(tk, 90)),
           "sequential_k_ms_estimate": float(args.k * np.median(t1)),
           "draws_independent_share": float(np.mean(distinct)),
           "gpu": torch.cuda.get_device_name(0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
