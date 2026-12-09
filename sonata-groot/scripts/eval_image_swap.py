#!/usr/bin/env python3
"""Image-swap ablation: how much do the images drive the policy? See sonata_groot.image_swap.

    python scripts/eval_image_swap.py --config-dir configs/profiles/usv12_B_s42 \
        --model runs/usv12_B_s42/checkpoint-10000 --split test --stride 25 \
        --out runs/eval/usv12_B_s42-imageswap

Modes: `all` swaps every stream at once, plus one mode per stream the arm uses.
Cost: (1 + number of modes) forward passes per sample.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from collections import defaultdict
import json
from pathlib import Path

from sonata_groot import evaluate as E
from sonata_groot import image_swap as S
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--max-samples", type=int, default=600)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    configs = R.load_all_configs(args.config_dir)
    dataset = SonataDataset(configs["dataset"])
    emb = configs["embodiment"]
    streams = list(emb.streams)
    modes = ["all"] + (streams if len(streams) > 1 else [])

    samples = list(dataset.iter_samples(args.split, stride=args.stride))[: args.max_samples]
    assert samples, f"no samples in split {args.split!r}"
    meta = [json.loads(line) for line in
            open(dataset.subset_root / "meta" / "episodes.jsonl")]
    group = {m["episode_index"]: m.get("vein", "all") for m in meta}
    ts = defaultdict(list)
    for s in samples:
        ts[s.episode_index].append(s.t)
    by_group = defaultdict(list)
    for e in ts:
        by_group[group[e]].append(e)
    partner = S.partner_map(by_group)

    predictor = E.GrootPredictor(dataset, args.model, emb, device=args.device,
                                 name="policy", seed=args.seed)
    rows = []
    for i, s in enumerate(samples):
        predictor.image_swap = None
        base = predictor(s)
        e2 = partner[s.episode_index]
        t2 = S.nearest_t(ts[e2], s.t)
        for mode in modes:
            predictor.image_swap = lambda _s, e2=e2, t2=t2: (e2, t2)
            predictor.image_swap_streams = None if mode == "all" else {mode}
            sw = predictor(s)
            rows.append({"mode": mode, "phase": s.phase, "episode": s.episode_index,
                         "t": s.t, "partner": e2, "t_partner": t2,
                         "change_mm": S.chunk_mm(sw, base),
                         "err_base_mm": S.chunk_mm(base, s.target),
                         "err_swap_mm": S.chunk_mm(sw, s.target)})
        predictor.image_swap = None
        if (i + 1) % 25 == 0 or i + 1 == len(samples):
            print(f"  {i + 1}/{len(samples)} samples", flush=True)

    summary = {"model": args.model, "split": args.split, "streams": streams,
               "modes": modes, "n_samples": len(samples), "stride": args.stride,
               "results": S.summarise(rows, seed=args.seed)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "image_swap.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "image_swap_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for mode in modes:
        a = summary["results"][mode]["all"]
        print(f"{mode:13s} change {a['change_mm_median']:.3f} mm (median)  "
              f"err {a['err_base_mm']:.3f} -> {a['err_swap_mm']:.3f} mm  "
              f"increase {a['err_increase_mm_per_episode']:+.3f} {a['ci95']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
