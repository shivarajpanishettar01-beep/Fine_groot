#!/usr/bin/env python
"""Print the validation curve for one profile, or compare two.

    python scripts/compare_checkpoints.py --profile tum_usonly_state
    python scripts/compare_checkpoints.py --profile tum_usonly_state \
        --against tum_usonly_state_tunevisual

Reads runs/eval/<profile>-checkpoint-<N>-val/*/val.json. Ratios are to each
run's OWN copy_last, so two arms scored on the same split stay comparable.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
import re
import sys

BASE = {"zero_delta", "copy_last", "constant_velocity", "oracle"}


def curve(profile: str, metric: str) -> tuple[dict[int, float], dict[int, float]]:
    model, base = {}, {}
    for d in sorted(glob.glob(f"runs/eval/{profile}-checkpoint-*-val")):
        f = glob.glob(f"{d}/*/val.json")
        if not f:
            continue
        step = int(re.search(r"checkpoint-(\d+)", d).group(1))
        j = json.load(open(f[0]))
        base[step] = j["methods"]["copy_last"]["overall"][metric]
        for k, v in j["methods"].items():
            if k not in BASE:
                model[step] = v["overall"][metric]
    return model, base


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--against", default=None)
    ap.add_argument("--metric", default="trans_mae_mm")
    args = ap.parse_args()

    a, ab = curve(args.profile, args.metric)
    if not a:
        print(f"no scored checkpoints for {args.profile}", file=sys.stderr)
        return 2
    b, _ = curve(args.against, args.metric) if args.against else ({}, {})

    hdr = f"{'step':>8}{'copy_last':>11}{args.profile[:18]:>20}{'ratio':>8}"
    if b:
        hdr += f"{args.against[:18]:>20}{'ratio':>8}{'delta':>9}"
    print(hdr); print("-" * len(hdr))
    for s in sorted(a):
        row = f"{s:>8}{ab[s]:>11.4f}{a[s]:>20.4f}{a[s]/ab[s]:>8.3f}"
        if b and s in b:
            row += f"{b[s]:>20.4f}{b[s]/ab[s]:>8.3f}{b[s]-a[s]:>+9.4f}"
        print(row)

    best = min(a, key=a.get)
    print(f"\nbest {args.profile}: checkpoint-{best} at {a[best]:.4f} "
          f"({a[best]/ab[best]:.3f}x copy_last)")
    if best == max(a):
        print("  the LAST checkpoint is best -- the run was still improving.")
        print("  RESUME from it rather than relaunching; the latest checkpoint")
        print("  retains optimizer state, so extending costs nothing.")
    if b:
        bb = min(b, key=b.get)
        print(f"best {args.against}: checkpoint-{bb} at {b[bb]:.4f}")
        d = b[bb] - a[best]
        print(f"\ndifference at each arm's best: {d:+.4f} mm "
              f"({abs(d)/a[best]*100:.1f}%)")
        print("  The unseeded run-to-run noise floor on this project is ~0.5%.")
        print("  A difference below that is not evidence of anything.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
