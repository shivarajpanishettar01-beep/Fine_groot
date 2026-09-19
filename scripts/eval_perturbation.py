#!/usr/bin/env python3
"""Perturbation-recovery: if the arm had drifted, would the policy come back?

    python scripts/eval_perturbation.py \
        --config-dir configs/profiles/v1_visual_last4 \
        --model runs/V1-visual-last4/checkpoint-18000 \
        --split val --max-episodes 6 --stride 40 \
        --out runs/eval/V1-perturbation

Shows the policy the real observation but a pose offset by delta, and measures
whether the commanded path cancels the offset or shifts bodily with it. See
`sonata_groot.perturbation` for what this does and does not establish -- in
particular it is NOT closed-loop control, because the observation still comes
from the demonstrated path.

Cost: 1 + len(offsets) forward passes per sample, so the default six offsets
make it 7x an ordinary eval per chunk. Keep --stride coarse.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
from pathlib import Path
import sys

from sonata_groot import evaluate as E
from sonata_groot import perturbation as P
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", default="policy")
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=40,
                    help="chunk starts per episode; coarse by default because "
                         "each sample costs 7 forward passes")
    ap.add_argument("--max-episodes", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=120)
    ap.add_argument("--offset-mm", type=float, default=5.0,
                    help="magnitude of the +/- offset on each axis")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    configs = R.load_all_configs(args.config_dir)
    dataset = SonataDataset(configs["dataset"])
    embodiment_cfg = configs["embodiment"]

    m = float(args.offset_mm)
    offsets = ((m, 0, 0), (0, m, 0), (0, 0, m),
               (-m, 0, 0), (0, -m, 0), (0, 0, -m))

    state_visible = float(embodiment_cfg.state_dropout_prob) < 1.0
    print(f"state_dropout_prob = {embodiment_cfg.state_dropout_prob} -> "
          f"state {'VISIBLE' if state_visible else 'MASKED (recovery must be ~0)'}")

    predictor = E.GrootPredictor(
        dataset, args.model, embodiment_cfg,
        device=args.device, name=args.model_name, seed=args.seed,
    )

    samples = []
    for s in dataset.iter_samples(args.split, stride=args.stride,
                                  max_episodes=args.max_episodes):
        samples.append(s)
        if len(samples) >= args.max_samples:
            break
    assert samples, f"no samples for split {args.split!r}"
    print(f"{len(samples)} samples x {len(offsets)} offsets = "
          f"{len(samples) * (len(offsets) + 1)} forward passes")

    def progress(i: int, n: int) -> None:
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} samples", flush=True)

    results = P.evaluate_samples(predictor, samples, offsets_mm=offsets,
                                 progress=progress)
    summary = P.summarise(results, state_visible=state_visible)
    summary["model"] = args.model
    summary["split"] = args.split
    summary["offset_mm_magnitude"] = m

    print("\n=== recovery (1 = offset fully cancelled, 0 = ignored) ===")
    for k in ("recovery_step1", "recovery_mean_over_horizon", "recovery_final_step",
              "direction_cosine"):
        s = summary[k]
        print(f"  {k:28s} median {s['median']:+.3f}  mean {s['mean']:+.3f}  "
              f"p10 {s['p10']:+.3f}  p90 {s['p90']:+.3f}")
    print("\n  by offset axis (first step):")
    for ax, s in summary["recovery_step1_by_offset_axis"].items():
        print(f"    {ax:10s} median {s['median']:+.3f}")
    print("\n  by phase (first step):")
    for ph, s in summary["recovery_step1_by_phase"].items():
        print(f"    {ph:14s} n={s['n']:<5d} median {s['median']:+.3f}")
    print(f"\n  READING: {summary['reading']}")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "pairs.json").write_text(
            json.dumps([r.to_dict() for r in results], indent=2) + "\n"
        )
        R.snapshot_environment(out)
        print(f"\nwrote {out}/summary.json and pairs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
