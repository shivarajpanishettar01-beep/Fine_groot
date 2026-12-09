#!/usr/bin/env python
"""Training-data quality report (Phase 5). Reads pose columns only -- no GPU.

    python scripts/analyze_data_quality.py --phantom all
    python scripts/analyze_data_quality.py --out runs/data_quality

Produces a report of split integrity, short/mislabelled episodes, temporal
discontinuities, action outliers and near-duplicate episodes. It NEVER deletes
anything -- filtering is a separate controlled experiment (see the report's
recommended predicates and configs/experiments/).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
from pathlib import Path
import sys

from sonata_groot import data_quality as DQ
from sonata_groot import runconfig as R
from sonata_groot.dataset import PHANTOM_PRESETS, SonataDataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--phantom", default=None, choices=sorted(PHANTOM_PRESETS))
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--out", default="runs/data_quality")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = R.load_all_configs()["dataset"]
    if args.root:
        cfg.root = args.root
    if args.phantom:
        cfg.phantom_values = list(PHANTOM_PRESETS[args.phantom])

    dataset = SonataDataset(cfg)
    report = DQ.analyse(dataset, max_episodes=args.max_episodes)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_quality.json").write_text(json.dumps(report.to_dict(), indent=2))
    (out / "data_quality.md").write_text(report.summary_md())
    print(report.summary_md())
    print(f"wrote {out}/data_quality.[json,md]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
