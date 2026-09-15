#!/usr/bin/env python
"""Aggregate LOEO folds and apply the section 5a decision rule.

    python scripts/aggregate_loeo.py --arm loeo-usonly
    python scripts/aggregate_loeo.py --arm loeo-usonly --against loeo-state

Reads `runs/eval/<arm>-fold<N>-test/*/test.json` and reports mean +- spread,
each fold's ratio to its OWN copy_last, and -- with `--against` -- the paired
comparison. Never reports a winner unless both clauses of the rule are met.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
import re
import sys

from sonata_groot import foldstats as F


def collect(arm: str, metric: str) -> tuple[dict[str, float], dict[str, float]]:
    """Returns (model score per fold, copy_last per fold), keyed by fold id."""
    model, base = {}, {}
    for f in sorted(glob.glob(f"runs/eval/{arm}-fold*-test/*/test.json")):
        m = re.search(r"-fold(\d+)-test", f)
        if not m:
            continue
        fold = f"fold{m.group(1)}"
        j = json.load(open(f))
        meth = j["methods"]
        base[fold] = meth["copy_last"]["overall"][metric]
        for k, v in meth.items():
            if k not in ("zero_delta", "copy_last", "constant_velocity", "oracle"):
                model[fold] = v["overall"][metric]
    return model, base


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="e.g. loeo-usonly")
    ap.add_argument("--against", default=None, help="a second arm, for the paired test")
    ap.add_argument("--metric", default="trans_mae_mm")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    a, base = collect(args.arm, args.metric)
    if not a:
        print(f"no folds found for {args.arm}. Expected "
              f"runs/eval/{args.arm}-fold<N>-test/*/test.json", file=sys.stderr)
        return 2

    folds = sorted(a)
    vals = [a[f] for f in folds]
    mean = sum(vals) / len(vals)
    print(f"=== {args.arm}: {len(folds)} fold(s), {args.metric}")
    print(f"{'fold':<8}{'copy_last':>11}{'policy':>11}{'ratio':>9}")
    for f in folds:
        print(f"{f:<8}{base[f]:>11.4f}{a[f]:>11.4f}{a[f]/base[f]:>9.3f}")
    print(f"{'mean':<8}{sum(base[f] for f in folds)/len(folds):>11.4f}"
          f"{mean:>11.4f}{mean/(sum(base[f] for f in folds)/len(folds)):>9.3f}")
    print(f"{'spread':<8}{'':>11}{F.spread(vals):>11.4f}")
    if len(folds) < 6:
        print(f"\n  NOTE: only {len(folds)} of 6 folds present. The decision rule "
              f"is defined at n=6; treat this as incomplete.")

    doc = {"arm": args.arm, "metric": args.metric, "folds": folds,
           "scores": a, "copy_last": base, "mean": mean,
           "spread": F.spread(vals)}

    if args.against:
        b, base_b = collect(args.against, args.metric)
        if not b:
            print(f"\nno folds found for {args.against}", file=sys.stderr)
            return 2
        c = F.compare_arms(a, b, a_name=args.arm, b_name=args.against,
                           metric=args.metric)
        print()
        print(F.format_table(c, baseline=base))
        doc["comparison"] = c.to_dict()

    if args.json:
        json.dump(doc, open(args.json, "w"), indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
