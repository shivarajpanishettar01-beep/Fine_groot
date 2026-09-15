#!/usr/bin/env python
"""Per-chunk audit of a finished evaluation. Run this after EVERY eval.

An aggregate MAE hid, on this project: a total failure on one held-out episode
of four, a 4.6% rate of 20-30 mm commanded motions while the probe was still,
and the fact that every one of them was on the contact axis. See
`sonata_groot.chunk_audit` for the full account.

    python scripts/audit_chunks.py --run runs/eval/<name> --split test
    python scripts/audit_chunks.py --run runs/eval/<name> --split test \
        --compare-seed runs/eval/<name>-seed1        # deterministic or sampler?

Needs per-episode arrays, so the evaluation must NOT have been run with
--no-arrays / --no-per-episode.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import sys

from sonata_groot import chunk_audit as CA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="an eval output dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--compare-seed", default=None,
                    help="a second eval of the SAME checkpoint at another "
                         "--seed. Recurring failures are observation-driven and "
                         "sample averaging will not fix them; non-recurring "
                         "ones are diffusion sampling variance and it will.")
    ap.add_argument("--pred-mm", type=float, default=CA.BLOWUP_PRED_MM)
    ap.add_argument("--actual-mm", type=float, default=CA.BLOWUP_ACTUAL_MM)
    ap.add_argument("--json", default=None, help="also write the full audit here")
    args = ap.parse_args()

    ax = CA.axis_profile(args.run, args.split)
    print(f"=== actual probe displacement over the horizon, by phase and axis (mm)")
    print(f"{'phase':<16}{'n':>5} | {'x med':>7}{'x max':>8} | {'y med':>7}"
          f"{'y max':>8} | {'z med':>7}{'z p95':>8}{'z max':>9}")
    for ph, v in sorted(ax.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{ph:<16}{v['n']:>5} | {v['x']['median']:>7.2f}{v['x']['max']:>8.2f} | "
              f"{v['y']['median']:>7.2f}{v['y']['max']:>8.2f} | "
              f"{v['z']['median']:>7.2f}{v['z']['p95']:>8.2f}{v['z']['max']:>9.2f}")
    mx = {a: max(v[a]["max"] for v in ax.values()) for a in "xyz"}
    worst, best = max(mx, key=mx.get), min(mx, key=mx.get)
    if mx[worst] > 5 * max(mx[best], 1e-9):
        print(f"\n  NOTE: axis {worst} spans {mx[worst]/max(mx[best],1e-9):.0f}x "
              f"more than {best}. Per-axis errors are not comparable; read them "
              f"separately.")

    b = CA.blowups(args.run, args.split, pred_mm=args.pred_mm,
                   actual_mm=args.actual_mm)
    print(f"\n=== blow-ups: policy commands >{args.pred_mm} mm while the probe "
          f"moves <{args.actual_mm} mm")
    print(f"{'ep':>4}{'n':>7}{'blow':>6}{'rate':>8}{'% of err':>10}{'axis':>6}"
          f"{'MAE':>9}{'MAE w/o':>10}")
    for ep, v in sorted(b["per_episode"].items()):
        print(f"{ep:>4}{v['n_chunks']:>7}{v['n_blowups']:>6}{v['rate']*100:>7.1f}%"
              f"{v['share_of_error']*100:>9.1f}%{str(v['dominant_axis']):>6}"
              f"{v['mae_mm']:>9.3f}{v['mae_excluding_blowups_mm']:>10.3f}")
    print(f"  overall {b['n_blowups']}/{b['n_chunks']} = {b['rate']*100:.1f}%")
    if b["rate"] > 0.01:
        print(f"\n  WARNING: {b['rate']*100:.1f}% of chunks command a large motion "
              f"the probe does not make.\n"
              f"  This is a SAFETY property, not an accuracy one. Any hardware "
              f"use needs an external\n  envelope (force limit, workspace box, "
              f"per-chunk displacement cap) regardless of MAE.")

    if args.compare_seed:
        s = CA.seed_stability(args.run, args.compare_seed, args.split,
                              pred_mm=args.pred_mm, actual_mm=args.actual_mm)
        print(f"\n=== seed stability vs {args.compare_seed}")
        for ep, v in sorted(s["per_episode"].items()):
            print(f"  ep{ep}: seed_a {v['a']:>3}  seed_b {v['b']:>3}  both "
                  f"{v['both']:>3}  max per-chunk diff {v['max_pred_diff_mm']:.2f} mm")
        print(f"  {s['n_recurring']}/{s['n_a']} recur = {s['recurrence']*100:.0f}%")
        print("  >50% recurring: observation-driven; sample averaging will NOT help."
              if s["recurrence"] > 0.5 else
              "  mostly non-recurring: sampling variance; try --action-samples >1.")

    ex = CA.example_chunks(args.run, args.split)
    print(f"\n=== example chunks (displacement over the horizon, mm)")
    print(f"{'ep':>4}{'t':>7} {'phase':<15}{'':<6}{'actual xyz':>24}{'policy xyz':>24}{'miss':>8}{'cl':>7}")
    for r in ex:
        a, p = r["actual_mm"], r["policy_mm"]
        print(f"{r['episode']:>4}{r['t']:>7} {r['phase']:<15}{r['label']:<6}"
              f"{a[0]:>8.2f}{a[1]:>8.2f}{a[2]:>8.2f}"
              f"{p[0]:>8.2f}{p[1]:>8.2f}{p[2]:>8.2f}"
              f"{r['miss_mm']:>8.2f}{r['copy_last_miss_mm']:>7.2f}")

    if args.json:
        doc = CA.audit(args.run, args.split)
        if args.compare_seed:
            doc["seed_stability"] = CA.seed_stability(
                args.run, args.compare_seed, args.split)
        with open(args.json, "w") as fh:
            json.dump(doc, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
