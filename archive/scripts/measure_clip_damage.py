#!/usr/bin/env python3
"""Is the ±5σ clip truncating REAL probe motion, or tracking artefacts?

    python scripts/measure_clip_damage.py --config-dir configs/profiles/v2_visual_last8 \
        --checkpoint runs/V2-visual-last8/checkpoint-18000 --split train

`gr00t.data.utils.normalize_values_meanstd` ends `np.clip(normalized, -5, 5)`.
It is unconditional, it lands on the TRAINING TARGET, and on 400 validation
chunks it removes up to 39.56 mm of travel from 3.5% of them
(docs/EVAL_PITFALLS.md §7). Whether that matters depends entirely on what is
being truncated, and nothing has measured it:

  * If the clipped chunks are genuine fast sweeps, the model is being taught
    that the probe cannot move that fast. Raising the limit is then a real fix
    and the 13% systematic under-travel has an identified cause.

  * If they are tracking glitches -- a dropped pose, a re-registration jump,
    a single-frame teleport -- the clip is doing useful work, raising it would
    teach the model to reproduce artefacts, and the under-travel needs another
    explanation entirely.

The discriminator is SMOOTHNESS. Real probe motion at 30 Hz is continuous: a
fast sweep is many consecutive large steps. An artefact is one enormous step
between two ordinary ones. So for every clipped chunk we ask how much of its
excess is concentrated in a single frame.

Reports on the TRAIN split by default, because that is the split whose targets
the clip actually damages.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from sonata_groot import actions as A
from sonata_groot import decode_roundtrip as RT
from sonata_groot import embodiment as E

M_TO_MM = 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", type=Path, default=Path("configs"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-chunks", type=int, default=4000)
    ap.add_argument("--spike-ratio", type=float, default=0.5,
                    help="a chunk is ARTEFACT-LIKE when this fraction or more "
                         "of its single largest per-step jump exceeds the rest")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    from sonata_groot.dataset import SonataDataset, load_dataset_config

    emb = E.load_embodiment_config(args.config_dir / "embodiment.yaml")
    tag = E.resolve_tag(emb.tag).value
    stats = json.loads((args.checkpoint / "statistics.json").read_text())[tag]

    ds = SonataDataset(load_dataset_config(args.config_dir / "dataset.yaml"))
    targets, refs, phases, eps = [], [], [], []
    for s in ds.iter_samples(split=args.split):
        targets.append(s.target); refs.append(s.reference_pose)
        phases.append(s.phase); eps.append(s.episode_index)
        if len(targets) >= args.max_chunks:
            break
    T = np.stack(targets)
    print(f"{T.shape[0]} chunks from the {args.split} split, horizon {T.shape[1]}\n")

    z = RT.normalised_targets(T, stats)               # (N, H, 3), UNCLIPPED
    report = RT.clipping_report(T, stats)
    hit = np.abs(z) > RT.CLIP_LIMIT                   # (N, H, 3)
    clipped = hit.any(axis=(1, 2))
    n_clip = int(clipped.sum())

    print(f"CLIP INCIDENCE  (limit ±{RT.CLIP_LIMIT:.0f}σ, applied to the TARGET)")
    print(f"  chunks with a clipped step  {n_clip} / {T.shape[0]} "
          f"({100 * n_clip / T.shape[0]:.2f}%)")
    print(f"  max |z| reached             {report['max_abs_z']:.2f}")
    print(f"  travel removed, worst       {report['cost_mm']['max']:.2f} mm")
    if not n_clip:
        print("\nnothing clipped on this split; nothing to diagnose.")
        return 0

    # Per-step translation of each chunk: a reference-relative chunk
    # accumulates from the chunk start, so consecutive differences are the
    # per-frame motion.
    xyz = T[..., 0:3]
    per_step = np.diff(np.concatenate([np.zeros_like(xyz[:, :1]), xyz], axis=1),
                       axis=1)
    step_mm = np.linalg.norm(per_step, axis=2) * M_TO_MM     # (N, H)

    idx = np.flatnonzero(clipped)
    largest = step_mm[idx].max(axis=1)
    total = step_mm[idx].sum(axis=1)
    share = largest / np.maximum(total, 1e-9)
    median_step = np.median(step_mm[idx], axis=1)
    ratio_to_median = largest / np.maximum(median_step, 1e-9)

    artefact = share >= args.spike_ratio
    n_art = int(artefact.sum())

    print(f"\nWHAT IS BEING CLIPPED  ({n_clip} chunks)")
    print(f"  {'':34}{'median':>10}{'p90':>10}{'max':>10}")
    for nm, v in (("largest single-frame step (mm)", largest),
                  ("that step / chunk's median step", ratio_to_median),
                  ("that step's share of chunk travel", share),
                  ("total chunk travel (mm)", total)):
        print(f"  {nm:<34}{np.median(v):>10.2f}{np.percentile(v, 90):>10.2f}"
              f"{v.max():>10.2f}")

    print(f"\nVERDICT")
    print(f"  artefact-like (one frame carries >={args.spike_ratio:.0%} of travel)"
          f"   {n_art:>5} / {n_clip}  ({100 * n_art / n_clip:.1f}%)")
    print(f"  smooth fast motion                                  "
          f"{n_clip - n_art:>5} / {n_clip}  "
          f"({100 * (n_clip - n_art) / n_clip:.1f}%)")

    # A whole-dataset sanity bound: how fast is a plausible probe?
    allstep = step_mm.reshape(-1)
    print(f"\n  for scale, per-frame motion over ALL {T.shape[0]} chunks:")
    for q in (50, 99, 99.9):
        print(f"    p{q:<5} {np.percentile(allstep, q):7.3f} mm/frame "
              f"({np.percentile(allstep, q) * 30:7.1f} mm/s)")
    print(f"    max    {allstep.max():7.3f} mm/frame "
          f"({allstep.max() * 30:7.1f} mm/s)")

    by_phase: dict[str, int] = {}
    for i in idx:
        by_phase[phases[i]] = by_phase.get(phases[i], 0) + 1
    print(f"\n  clipped chunks by phase: " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_phase.items())))
    ep_counts: dict[int, int] = {}
    for i in idx:
        ep_counts[eps[i]] = ep_counts.get(eps[i], 0) + 1
    top = sorted(ep_counts.items(), key=lambda kv: -kv[1])[:5]
    print(f"  most-affected episodes: " +
          ", ".join(f"ep{k}({v})" for k, v in top) +
          f"   [{len(ep_counts)} distinct episodes]")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "split": args.split, "n_chunks": int(T.shape[0]),
            "incidence": report, "n_clipped": n_clip,
            "n_artefact_like": n_art,
            "artefact_fraction": float(n_art / n_clip),
            "spike_ratio_threshold": args.spike_ratio,
            "largest_step_mm_median": float(np.median(largest)),
            "per_frame_mm_p99_9": float(np.percentile(allstep, 99.9)),
            "per_frame_mm_max": float(allstep.max()),
            "by_phase": by_phase,
            "n_distinct_episodes": len(ep_counts),
        }, indent=2))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
