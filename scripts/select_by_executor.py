#!/usr/bin/env python3
"""Rank checkpoints by what the CONTROLLER executes, not by open-loop chunk MAE.

    python scripts/select_by_executor.py --pattern 'v2_visual_last8-checkpoint-*-val' \
        --split val --out results/V2-visual-last8

Why selection should not use the chunk metric
---------------------------------------------
The headline number is the mean error of a 50-step chunk measured from a fresh
anchor. A receding-horizon controller never consumes a chunk that way: at
stride 5 it plays the first five steps and then replans. Those are exactly the
steps where this policy is weakest -- it loses to `copy_last` on translation
until step 14 and to `zero_delta` on rotation until step 7 -- so the chunk mean
is dominated by a part of the prediction the robot never executes.

The gap is not academic. On the test split the chunk metric separates the
frozen-vision control from the depth-8 arm by 0.377 mm at p = 4.4e-09, and the
executor separates them by 0.007 mm. Two arms of this project have now been
selected and reported on a metric that disagrees with the controller.

This replays every scored checkpoint through `RecedingHorizonExecutor` -- the
same object the rig loop uses, fed from disk instead of from a GPU -- and ranks
by executed error against the recorded path. It needs no GPU and no
re-inference: the per-episode `arrays.npz` written by `run_eval` already holds
the predicted chunks.

What it cannot do
-----------------
Replay is not closed-loop. The chunks were conditioned on observations taken
along the demonstrated path, so once the executed path diverges the correct
next observation is one nobody recorded. This measures executor MECHANICS --
ensembling, deadband, envelope, staleness -- against ground truth, which is
strictly more than the chunk metric measures and strictly less than the robot.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
from pathlib import Path
import re
import sys

import numpy as np

from sonata_groot import safety as S
from eval_trajectory import replay_episode

BASELINES = ("zero_delta", "copy_last", "constant_velocity", "oracle")


def discover(pattern: str, split: str) -> list[tuple[int, Path, str]]:
    """(step, split_dir, method) for every checkpoint eval matching `pattern`."""
    out = []
    for root in sorted(glob.glob(f"runs/eval/{pattern}")):
        m = re.search(r"checkpoint-(\d+)", root)
        if not m:
            continue
        for sd in sorted(Path(root).glob(f"*/{split}")):
            if not (sd / "manifest.json").exists():
                continue
            method = sd.parent.name
            out.append((int(m.group(1)), sd, method))
            break
    return sorted(out)


def executed_error(
    split_dir: Path, method: str, *, stride: int, fps: float
) -> dict[str, float]:
    """Mean executed error over every episode in the split."""
    episodes = json.loads((split_dir / "manifest.json").read_text())["episodes"]
    limits = S.EnvelopeLimits()
    tot, ip, cz = [], [], []
    for e in episodes:
        try:
            _, s = replay_episode(
                split_dir, int(e), method=method, stride=stride, dt_s=1.0 / fps,
                limits=limits, deadband_mm_s=0.0, ensemble_weight=0.5, use_mode=True,
            )
        except (AssertionError, FileNotFoundError, KeyError):
            continue
        tot.append(s["executed_error_mm"]["mean"])
        ip.append(s["executed_inplane_mm"]["mean"])
        cz.append(s["executed_contact_mm"]["mean"])
    if not tot:
        raise SystemExit(f"no episodes replayed for {method} in {split_dir}")
    return {
        "executed_mm": float(np.mean(tot)),
        "inplane_mm": float(np.mean(ip)),
        "contact_mm": float(np.mean(cz)),
        "n_episodes": len(tot),
    }


def open_loop(split_dir: Path, method: str, split: str) -> float | None:
    """The chunk MAE this checkpoint was selected by, for the comparison."""
    f = split_dir.parent / f"{split}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())["methods"]
    return float(m[method]["overall"]["trans_mae_mm"]) if method in m else None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", required=True,
                    help="glob under runs/eval/, e.g. 'v2_*-checkpoint-*-val'")
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=5,
                    help="controller replan interval in frames (5 = 167 ms at 30 Hz)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    found = discover(args.pattern, args.split)
    if not found:
        raise SystemExit(f"nothing matched runs/eval/{args.pattern} with a {args.split}/")
    print(f"{len(found)} checkpoints, stride {args.stride} "
          f"({args.stride / args.fps * 1000:.0f} ms replan)\n")

    rows = []
    for step, sd, method in found:
        r = executed_error(sd, method, stride=args.stride, fps=args.fps)
        r["step"], r["method"] = step, method
        r["open_loop_mm"] = open_loop(sd, method, args.split)
        rows.append(r)
        print(f"  checkpoint-{step:<6} executed {r['executed_mm']:7.3f} mm  "
              f"(in-plane {r['inplane_mm']:6.3f}, contact {r['contact_mm']:5.3f})")

    by_exec = sorted(rows, key=lambda r: r["executed_mm"])
    scored = [r for r in rows if r["open_loop_mm"] is not None]
    by_open = sorted(scored, key=lambda r: r["open_loop_mm"]) if scored else []

    print(f"\n{'rank':>5}  {'by EXECUTED':<34}{'by open-loop chunk MAE':<34}")
    for i in range(len(rows)):
        a = by_exec[i]
        left = f"checkpoint-{a['step']:<6} {a['executed_mm']:7.3f} mm"
        right = ""
        if i < len(by_open):
            b = by_open[i]
            right = f"checkpoint-{b['step']:<6} {b['open_loop_mm']:7.3f} mm"
        print(f"{i + 1:>5}  {left:<34}{right:<34}")

    best_e, best_o = by_exec[0], (by_open[0] if by_open else None)
    print()
    if best_o and best_e["step"] != best_o["step"]:
        print(f"SELECTION DIFFERS: executor picks checkpoint-{best_e['step']}, "
              f"the chunk metric picks checkpoint-{best_o['step']}.")
        alt = next(r for r in rows if r["step"] == best_o["step"])
        print(f"  executed:  {best_e['executed_mm']:.3f} vs "
              f"{alt['executed_mm']:.3f} mm "
              f"({alt['executed_mm'] - best_e['executed_mm']:+.3f})")
    elif best_o:
        print(f"Both metrics select checkpoint-{best_e['step']}.")
    spread = by_exec[-1]["executed_mm"] - by_exec[0]["executed_mm"]
    print(f"  executed spread across checkpoints: {spread:.3f} mm "
          f"({100 * spread / by_exec[0]['executed_mm']:.1f}% of the best)")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        p = args.out / f"executor_selection_{args.split}.json"
        p.write_text(json.dumps({
            "stride": args.stride, "fps": args.fps, "split": args.split,
            "selected_by_executor": best_e["step"],
            "selected_by_open_loop": best_o["step"] if best_o else None,
            "checkpoints": rows,
        }, indent=2))
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
