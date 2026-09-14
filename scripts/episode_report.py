#!/usr/bin/env python
"""Per-episode report: the distribution the chunk-weighted aggregate hides.

Why this exists
---------------
Every headline number in this project is a chunk-weighted mean, and twice now
that summary has concealed the thing that mattered:

  * On the rig, a 0.797 mm validation aggregate hid a failed episode and a 4.6%
    rate of 20-30 mm commanded motions on the contact axis.
  * On TUM, an aggregate reading "0.974x copy_last -- parity" described a policy
    that actually beats copy_last on 73% of episodes and loses a few large ones.

The data to see this has always been written (`<eval>/<model>/val/episodes.csv`);
nothing surfaced it. This script surfaces it, and runs **retroactively** on
evals that already exist, so no re-scoring is needed.

What it reports, beyond the mean
--------------------------------
``win rate``        fraction of episodes beating `zero_delta`, the equal-footing
                    bar. `copy_last` reads pose history the policy never sees.
``median, IQR``     the mean is dragged by the tail; the median is what a
                    typical episode looks like.
``worst episode``   named, not just a number -- so it can be watched.
``displacement``    episodes split by how far the probe actually travelled.
  ``partition``     `zero_delta`'s own per-episode error IS that episode's mean
                    displacement (it predicts no motion), so it labels motion
                    without needing phase segmentation. This is the partition
                    that found the low-motion flaw.
``weighting``       chunk-weighted vs unweighted per-episode mean. On TUM these
                    disagree by 52%, because half the episodes carry an eighth
                    of the chunks.

Usage
-----
    python scripts/episode_report.py --eval runs/eval/<dir>            # one
    python scripts/episode_report.py --profile tum_wrist_us            # a sweep
    python scripts/episode_report.py --profile tum_wrist_us \
        --against tum_usonly_state                                     # A/B
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

BASELINES = ("zero_delta", "copy_last", "constant_velocity", "oracle")


def _load(eval_dir: str, split: str = "val") -> tuple[pd.DataFrame, str] | None:
    """(pivot of trans_mae_mm by episode x method, model name) or None.

    `split` selects which of the eval's split directories to read. Test evals
    write `<model>/test/episodes.csv`; a hardcoded "val" silently reports
    nothing rather than failing, which is worse than an error.
    """
    hits = glob.glob(os.path.join(eval_dir, "*", split, "episodes.csv"))
    if not hits:
        return None
    d = pd.read_csv(hits[0])
    models = [m for m in d.method.unique() if m not in BASELINES]
    if not models:
        return None
    model = models[-1]
    piv = d.pivot(index="episode_index", columns="method", values="trans_mae_mm")
    meta = d[d.method == model].set_index("episode_index")[["n_chunks", "sub_task"]]
    return piv.join(meta), model


def summarise(piv: pd.DataFrame, model: str) -> dict:
    """Everything the aggregate does not tell you."""
    err, zd, n = piv[model], piv["zero_delta"], piv["n_chunks"]
    out = {
        "episodes": int(len(piv)),
        "mean_unweighted_mm": float(err.mean()),
        "mean_chunk_weighted_mm": float((err * n).sum() / n.sum()),
        "median_mm": float(err.median()),
        "iqr_mm": (float(err.quantile(0.25)), float(err.quantile(0.75))),
        "worst_episode": int(err.idxmax()),
        "worst_mm": float(err.max()),
        "best_episode": int(err.idxmin()),
        "best_mm": float(err.min()),
        "win_rate_zero_delta": float((err < zd).mean()),
        "losses_zero_delta": int((err >= zd).sum()),
    }
    if "copy_last" in piv:
        out["win_rate_copy_last"] = float((err < piv["copy_last"]).mean())

    # The displacement partition. zero_delta's error IS the episode's motion.
    ratio = err / zd
    lo, hi = zd < zd.median(), zd >= zd.median()
    out.update({
        "corr_ratio_vs_displacement": float(pd.Series(ratio).corr(zd)),
        "low_motion_median_displacement_mm": float(zd[lo].median()),
        "high_motion_median_displacement_mm": float(zd[hi].median()),
        "low_motion_losses": f"{int((err >= zd)[lo].sum())}/{int(lo.sum())}",
        "high_motion_losses": f"{int((err >= zd)[hi].sum())}/{int(hi.sum())}",
        "low_motion_median_ratio": float(ratio[lo].median()),
        "high_motion_median_ratio": float(ratio[hi].median()),
    })
    # What separates the episodes it loses from the ones it wins.
    lost = err >= zd
    if lost.any() and (~lost).any():
        out["lost_median_displacement_mm"] = float(zd[lost].median())
        out["won_median_displacement_mm"] = float(zd[~lost].median())
    return out


def render(tag: str, s: dict) -> None:
    print(f"\n=== {tag}  ({s['episodes']} episodes)")
    print(f"  mean  chunk-weighted {s['mean_chunk_weighted_mm']:8.3f} mm   "
          f"unweighted {s['mean_unweighted_mm']:8.3f} mm   "
          f"({abs(s['mean_unweighted_mm']/s['mean_chunk_weighted_mm']-1):.0%} apart)")
    print(f"  median {s['median_mm']:7.3f} mm   IQR {s['iqr_mm'][0]:.3f}-{s['iqr_mm'][1]:.3f}")
    print(f"  worst  ep {s['worst_episode']} at {s['worst_mm']:.3f} mm    "
          f"best ep {s['best_episode']} at {s['best_mm']:.3f} mm")
    wr = f"  win rate  vs zero_delta {s['win_rate_zero_delta']:.1%}"
    if "win_rate_copy_last" in s:
        wr += f"   vs copy_last {s['win_rate_copy_last']:.1%}"
    print(wr + f"   ({s['losses_zero_delta']} losses)")
    print(f"  displacement partition  corr(ratio, motion) {s['corr_ratio_vs_displacement']:+.3f}")
    print(f"    low-motion  (median {s['low_motion_median_displacement_mm']:6.2f} mm): "
          f"losses {s['low_motion_losses']:>7s}  median ratio {s['low_motion_median_ratio']:.3f}")
    print(f"    high-motion (median {s['high_motion_median_displacement_mm']:6.2f} mm): "
          f"losses {s['high_motion_losses']:>7s}  median ratio {s['high_motion_median_ratio']:.3f}")
    if "lost_median_displacement_mm" in s:
        print(f"    episodes LOST moved {s['lost_median_displacement_mm']:.2f} mm vs "
              f"{s['won_median_displacement_mm']:.2f} mm for those WON")


def sweep(profile: str) -> list[tuple[int, str, dict]]:
    rows = []
    for d in sorted(glob.glob(f"runs/eval/{profile}-checkpoint-*-val")):
        got = _load(d)
        if not got:
            continue
        piv, model = got
        step = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((step, model, summarise(piv, model)))
    rows.sort()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", help="a single runs/eval/<dir>")
    ap.add_argument("--profile", help="score every checkpoint of this profile")
    ap.add_argument("--against", help="a second profile, for an A/B")
    ap.add_argument("--split", default="val", help="which split directory to read")
    ap.add_argument("--json-out", help="write the full summary here")
    args = ap.parse_args()

    payload: dict = {}

    if args.eval:
        got = _load(args.eval, args.split)
        if not got:
            print(f"no per-episode data under {args.eval}", file=sys.stderr)
            return 2
        piv, model = got
        s = summarise(piv, model)
        render(args.eval, s)
        payload[args.eval] = s

    for prof in [p for p in (args.profile, args.against) if p]:
        rows = sweep(prof)
        if not rows:
            print(f"no scored checkpoints for {prof}", file=sys.stderr)
            continue
        print(f"\n{'='*78}\n{prof}: checkpoint curve, per-episode\n{'='*78}")
        print(f"{'step':>7s} {'chunkwt':>9s} {'median':>8s} {'win/zd':>7s} "
              f"{'win/cl':>7s} {'lo-loss':>8s} {'hi-loss':>8s} {'corr':>7s}")
        for step, _, s in rows:
            print(f"{step:7d} {s['mean_chunk_weighted_mm']:9.3f} {s['median_mm']:8.3f} "
                  f"{s['win_rate_zero_delta']:6.1%} {s.get('win_rate_copy_last', float('nan')):6.1%} "
                  f"{s['low_motion_losses']:>8s} {s['high_motion_losses']:>8s} "
                  f"{s['corr_ratio_vs_displacement']:+7.3f}")
        best = min(rows, key=lambda r: r[2]["mean_chunk_weighted_mm"])
        print(f"\n  best by chunk-weighted mean: checkpoint-{best[0]}")
        render(f"{prof} / checkpoint-{best[0]}", best[2])
        payload[prof] = {str(st): s for st, _, s in rows}

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
