#!/usr/bin/env python3
"""Rank checkpoints by what the CONTROLLER executes on the CONTACT axis.

    python scripts/select_by_executor.py --pattern 'v2_visual_last8-checkpoint-*-val' \
        --split val --out results/V2-visual-last8

Why contact, and not the 3D executed error
-------------------------------------------
Executed error is a Euclidean norm over three axes, and on this task it is
dominated by in-plane magnitude -- roughly 17.6 mm against the contact axis's
2.9. That makes it a poor selector here, because in-plane is not what training
moves. Over the ten checkpoints of a run the in-plane component improves 2.3%
(V1) and 2.6% (V2) while the contact component improves 23.5% and 30.5%. The
total therefore dilutes, by a factor of roughly six, the only axis that is
actually learning.

Contact is also the axis that matters. It is probe pressure -- how hard the
transducer is pushed into tissue -- which governs acoustic coupling, image
quality and patient safety, and it is the axis a momentum extrapolator cannot
model, because contact force is not a smooth continuation of recent motion.
Executed, the policy sits ~42% below `copy_last` and ~60% below `zero_delta`
there, and that margin is the one result in this project that survives every
reframing of the metric.

All three rankings are always computed and printed. Only `--rank-by` decides.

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
from eval_trajectory import _limits, replay_episode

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
    split_dir: Path, method: str, *, stride: int, fps: float,
    envelope: str = "tum",
) -> dict[str, float]:
    """Mean executed error over every episode in the split.

    `envelope` is load-bearing. Under the class defaults -- which are the
    measured RIG limits -- the in-plane cap binds on 81% of TUM chunks and the
    force stop halts 15%, and ground truth itself scores 22.2 mm of "executed
    error". Selecting on that ranks checkpoints by how they interact with a
    safety envelope calibrated for another robot. Under `tum` the same ground
    truth scores 0.214 mm.
    """
    episodes = json.loads((split_dir / "manifest.json").read_text())["episodes"]
    limits = _limits(envelope)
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
    ap.add_argument("--envelope", choices=("tum", "rig", "none"), default="tum",
                    help="safety envelope to replay under. Default tum; the "
                         "rig defaults clamp 81%% of TUM chunks.")
    ap.add_argument("--rank-by", choices=("contact", "executed", "inplane"),
                    default="contact",
                    help="which executed component selects. Default contact: "
                         "the 3D total is dominated by in-plane magnitude and "
                         "dilutes the axis training actually moves.")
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
        r = executed_error(sd, method, stride=args.stride, fps=args.fps,
                           envelope=args.envelope)
        r["step"], r["method"] = step, method
        r["open_loop_mm"] = open_loop(sd, method, args.split)
        rows.append(r)
        print(f"  checkpoint-{step:<6} executed {r['executed_mm']:7.3f} mm  "
              f"(in-plane {r['inplane_mm']:6.3f}, contact {r['contact_mm']:5.3f})")

    FIELD = {"contact": "contact_mm", "executed": "executed_mm",
             "inplane": "inplane_mm"}
    key = FIELD[args.rank_by]

    ranks = {n: sorted(rows, key=lambda r: r[f]) for n, f in FIELD.items()}
    scored = [r for r in rows if r["open_loop_mm"] is not None]
    ranks["open-loop"] = sorted(scored, key=lambda r: r["open_loop_mm"])

    order = ("contact", "executed", "inplane", "open-loop")
    print(f"\n{'rank':>5}  " + "".join(
        f"{('by ' + n.upper() + (' *' if n == args.rank_by else '')):<26}"
        for n in order))
    for i in range(len(rows)):
        cells = []
        for n in order:
            lst = ranks[n]
            if i >= len(lst):
                cells.append(" " * 26); continue
            r = lst[i]
            f = "open_loop_mm" if n == "open-loop" else FIELD[n]
            cells.append(f"{r['step']:<7}{r[f]:8.3f}".ljust(26))
        print(f"{i + 1:>5}  " + "".join(cells))
    print("\n  * = the axis that selects")

    best = ranks[args.rank_by][0]
    print(f"\nSELECTED: checkpoint-{best['step']} "
          f"({args.rank_by} {best[key]:.3f} mm)")
    for n in order:
        alt = ranks[n][0] if ranks[n] else None
        if alt is None or n == args.rank_by:
            continue
        mark = "same" if alt["step"] == best["step"] else "DIFFERS"
        print(f"  {n:<10} would pick checkpoint-{alt['step']:<7} {mark}")

    # The spread is what says how much a metric discriminates at all.
    for n in order:
        lst = ranks[n]
        if not lst:
            continue
        f = "open_loop_mm" if n == "open-loop" else FIELD[n]
        sp = lst[-1][f] - lst[0][f]
        print(f"  spread by {n:<10} {sp:7.3f} mm "
              f"({100 * sp / lst[0][f]:5.1f}% of its best)")
    best_e, best_o = best, (ranks["open-loop"][0] if ranks["open-loop"] else None)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        p = args.out / f"executor_selection_{args.split}.json"
        p.write_text(json.dumps({
            "stride": args.stride, "fps": args.fps, "split": args.split,
            "envelope": args.envelope,
            "rank_by": args.rank_by,
            "selected": best_e["step"],
            # Kept under the old name so anything already reading this file
            # keeps working; it is now whatever --rank-by chose.
            "selected_by_executor": best_e["step"],
            "selected_by_open_loop": best_o["step"] if best_o else None,
            "selected_by": {n: (lst[0]["step"] if lst else None)
                            for n, lst in ranks.items()},
            "checkpoints": rows,
        }, indent=2))
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
