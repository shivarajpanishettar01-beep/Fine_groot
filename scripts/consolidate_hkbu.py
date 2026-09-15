#!/usr/bin/env python
"""Consolidate the 51 per-case HKBU datasets into one LeRobot dataset.

    # preview the split and counts without writing:
    python scripts/consolidate_hkbu.py --src <.../hkbu/ultravision_lab> --dry-run

    # build it (videos hardlinked, parquet re-indexed):
    python scripts/consolidate_hkbu.py \
        --src ../data/openh/Ultrasound/hkbu/ultravision_lab \
        --out ../data/openh/Ultrasound/hkbu_all

Split is by CT case (no anatomy in two splits). HKBU stays native mm+quat on
disk; this repo's reader converts mm->m and quat->Euler at read time.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

from sonata_groot import hkbu as H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="ultravision_lab dir (the case folders)")
    ap.add_argument("--out", default=None, help="output dataset root")
    ap.add_argument("--ratios", default="0.70,0.15,0.15", help="train,val,test by case")
    ap.add_argument("--copy-videos", action="store_true",
                    help="copy videos instead of hardlinking (use across filesystems)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    assert len(ratios) == 3, "ratios must be train,val,test"
    if not args.dry_run and not args.out:
        print("error: --out required unless --dry-run", file=sys.stderr)
        return 2

    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = H.consolidate(
        args.src, args.out or "/tmp/_hkbu_dryrun",
        ratios=ratios, link_videos=not args.copy_videos, dry_run=args.dry_run,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if not args.dry_run:
        print(f"\nwrote consolidated dataset to {args.out}")
        print("next: point configs/dataset.yaml at it (pose_source_column: "
              "observation.state, pose_unit_scale: 0.001, streams: [ultrasound])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
