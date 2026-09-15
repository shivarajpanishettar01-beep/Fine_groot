#!/usr/bin/env python
"""Render offline figures from a saved evaluation run.

Everything is read from the run directory an evaluation already wrote -- the
per-episode arrays and the aggregate summary -- so this needs no dataset, no
GPU and no GR00T-H. It regenerates the figures on any laptop from a few
megabytes of result artifacts.

    # the standard set for a finished run (per-step, per-phase, per-episode
    # scatter, plus best/median/worst episode timelines and trajectories):
    python scripts/run_viz.py --run runs/eval/checkpoint-17000-all --split test

    # specific episodes:
    python scripts/run_viz.py --run runs/eval/checkpoint-17000-all \
        --split test --episodes 1922 2042

    # a single named figure:
    python scripts/run_viz.py --run runs/eval/checkpoint-17000-all \
        --split test --only per_step

Figures land in <run>/figures/<split>/ unless --out is given.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sonata_groot import visualization as V  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True,
                    help="run directory holding <split>.json and <split>/")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="output dir (default <run>/figures/<split>)")
    ap.add_argument("--method", default="groot_h", help="learned method to feature")
    ap.add_argument("--reference", default="copy_last", help="baseline to compare against")
    ap.add_argument("--episodes", type=int, nargs="*", default=None,
                    help="episode indices for per-episode figures (default: best/median/worst)")
    ap.add_argument("--only", default=None,
                    choices=["per_step", "phase_bars", "episode_scatter"],
                    help="render just one aggregate figure and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    run = Path(args.run)
    if not (run / f"{args.split}.json").exists():
        print(f"error: {run / (args.split + '.json')} not found. Pass the run "
              f"directory (the one with report.txt), not the split subdir.",
              file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else run / "figures" / args.split
    out.mkdir(parents=True, exist_ok=True)

    if args.only == "per_step":
        paths = [V.plot_per_step(run, args.split, out / "per_step.png")]
    elif args.only == "phase_bars":
        paths = [V.plot_phase_bars(run, args.split, out / "phase_bars.png")]
    elif args.only == "episode_scatter":
        paths = [V.plot_episode_scatter(run, args.split, out / "episode_scatter.png",
                                        method=args.method, reference=args.reference)]
    else:
        paths = V.render_run(
            run, args.split, out_dir=out,
            method=args.method, reference=args.reference, episodes=args.episodes,
        )

    print(f"wrote {len(paths)} figure(s) to {out}:")
    for p in paths:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
