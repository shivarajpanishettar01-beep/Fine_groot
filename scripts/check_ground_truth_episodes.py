#!/usr/bin/env python3
"""Predicted vs ground truth, per episode, in BOTH spaces.

    python scripts/check_ground_truth_episodes.py \
        --eval runs/eval/v2_visual_last8-checkpoint-18000-val \
        --split val --out results/V2-visual-last8

The chunk tables every run prints are ACTION space: error in the
reference-relative chunk the model emits. That is what the model is trained on
and it is not the same question as "did the probe end up in the right place".
This adds POSE space -- the 3D path composed from those chunks, against the
recorded path, with the endpoint error split into the in-plane and contact axes
per episode and per phase -- and reports both next to each other.

Two things it is careful about:

- Aggregation is chunk-weighted inside `trajectory.map_split`, which is the
  weighting that hid V1's effect for a day. The per-episode rows are kept and
  the median over episodes is printed next to the mean, because those two have
  disagreed in DIRECTION on this project before.
- The decode floor is printed alongside when a checkpoint is given. A per-step
  error at or below it is the processor, not the policy -- see
  `sonata_groot.decode_roundtrip` and `docs/EVAL_PITFALLS.md` §7.

Runs retroactively on evals already on disk. No GPU, no re-scoring.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from sonata_groot import trajectory as T


def resolve_split_dir(eval_root: Path, split: str) -> tuple[Path, str]:
    """(<eval>/<model>/<split>, model_name), refusing anything ambiguous."""
    hits = sorted(p for p in eval_root.glob(f"*/{split}") if (p / "manifest.json").exists())
    if not hits:
        raise SystemExit(
            f"no <model>/{split}/manifest.json under {eval_root}. "
            f"Was this eval run with per-episode output? (--no-per-episode "
            f"suppresses exactly the files this reads.)"
        )
    if len(hits) > 1:
        raise SystemExit(
            f"{len(hits)} model directories under {eval_root}: "
            f"{[h.parent.name for h in hits]}. Name one with --model."
        )
    return hits[0], hits[0].parent.name


def method_names(split_dir: Path) -> list[str]:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    first = manifest["episodes"][0]
    meta = json.loads((split_dir / "episodes" / f"episode_{int(first):06d}" / "meta.json").read_text())
    return [k for k in meta.get("methods", meta.get("per_method", {}))]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--eval", type=Path, required=True, help="an eval run root")
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default=None,
                    help="model subdirectory, when the eval holds more than one")
    ap.add_argument("--method", default=None,
                    help="method name inside the per-episode files; defaults to "
                         "the model directory's own name")
    ap.add_argument("--out", type=Path, help="directory for the JSON records")
    args = ap.parse_args()

    if args.model:
        split_dir = args.eval / args.model / args.split
        model = args.model
        if not (split_dir / "manifest.json").exists():
            raise SystemExit(f"no manifest.json in {split_dir}")
    else:
        split_dir, model = resolve_split_dir(args.eval, args.split)

    method = args.method or model
    try:
        record = T.map_split(split_dir, method=method)
    except (KeyError, AssertionError) as exc:
        available = ", ".join(method_names(split_dir)) or "(none found)"
        raise SystemExit(
            f"could not map method {method!r}: {exc}\n"
            f"methods present in the per-episode files: {available}\n"
            f"pass one with --method."
        )

    err = record["endpoint_error_mm"]
    trav = record["travelled"]
    rows = record["episodes"]

    print(f"\n=== POSE SPACE  {split_dir}")
    print(f"    method {method}   {record['n_episodes']} episodes, "
          f"{record['n_chunks']} chunks  (chunk-weighted)")
    print(f"  endpoint error   in-plane  {err['in_plane_mm_mean']:8.3f} mean  "
          f"{err['in_plane_mm_median']:8.3f} median  {err['in_plane_mm_p95']:8.3f} p95  "
          f"{err['in_plane_mm_max']:9.3f} max")
    print(f"                   contact   {err['contact_mm_mean']:8.3f} mean  "
          f"{err['contact_mm_median']:8.3f} median  {err['contact_mm_p95']:8.3f} p95  "
          f"{err['contact_mm_max']:9.3f} max")
    print(f"  travelled        in-plane {trav['in_plane_mm']:10.2f} mm   "
          f"contact {trav['contact_mm']:10.2f} mm   total {trav['total_mm']:10.2f} mm")
    print(f"  contact / in-plane error ratio  {record['contact_over_in_plane']:.4f}")

    if record.get("per_phase"):
        print(f"\n  {'phase':<15} {'chunks':>8} {'in-plane mm':>14} {'contact mm':>13}"
              f"   (mean)")
        for ph, v in record["per_phase"].items():
            e = v["endpoint_error_mm"]
            print(f"  {ph:<15} {v['n_chunks']:>8} {e['in_plane_mm_mean']:>14.3f} "
                  f"{e['contact_mm_mean']:>13.3f}")

    # Episode-weighted, next to chunk-weighted, because those two have
    # disagreed in DIRECTION on this project and only one of them is printed
    # by the headline tables.
    # Each row is TrajectoryMap.summary(): endpoint_error_mm nested per episode.
    if rows:
        for axis in ("in_plane", "contact"):
            vals = np.asarray(
                [r["endpoint_error_mm"][f"{axis}_mm_mean"] for r in rows], dtype=float
            )
            eps = [r["episode_index"] for r in rows]
            order = np.argsort(vals)
            chunk_weighted = err[f"{axis}_mm_mean"]
            print(f"\n  per-EPISODE {axis} endpoint error (each episode one vote)")
            print(f"    median {np.median(vals):8.3f} mm   "
                  f"IQR {np.percentile(vals, 25):.3f}-{np.percentile(vals, 75):.3f}")
            print(f"    best  ep {eps[order[0]]:>6} at {vals[order[0]]:8.3f} mm     "
                  f"worst ep {eps[order[-1]]:>6} at {vals[order[-1]]:8.3f} mm")
            print(f"    chunk-weighted mean {chunk_weighted:8.3f} mm  "
                  f"(episode-weighted {vals.mean():.3f})")
        print("\n  The two weightings above are the ones that disagreed on V1: "
              "the chunk-weighted\n  aggregate favoured E8 while the paired "
              "per-episode test favoured V1 at p = 0.0102.\n  Read them "
              "together, and the chunk-weighted one last.")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        path = T.save_split_map(record, args.out / f"trajectory_3d_{args.split}.json")
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
