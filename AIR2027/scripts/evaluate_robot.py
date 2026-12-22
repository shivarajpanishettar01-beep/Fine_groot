#!/usr/bin/env python
"""Robot-level metrics from offline replay (Table 2). Needs the frame-level run first (it reads theta).

    python scripts/evaluate_robot.py --methods time_only_elapsed bifurc_like --task branch_view --splits s1_to_s2
Writes results/robot/<stem>.json and results/robot/<stem>__episodes.parquet.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from bifdet import methods as M
from bifdet.data.splits import named_split
from bifdet.eval.replay import replay
from bifdet.utils.io import LABELS, RESULTS, MissingResult, score_name, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--task", default="branch_view")
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lab = pd.read_parquet(LABELS / "frames.parquet")
    for name in a.methods:
        m = M.get(name)
        for sp in a.splits:
            try:
                x = M.load(m, lab, a.task, sp, a.seed)
                per, agg = replay(name, a.task, named_split(lab, sp), lab, x, M.head_with_seed(m, a.seed), a.seed)
            except MissingResult as e:
                print(f"SKIP {name} {sp}: {e}")
                continue
            stem = score_name(name, a.task, sp, a.seed)
            (RESULTS / "robot").mkdir(parents=True, exist_ok=True)
            per.to_parquet(RESULTS / "robot" / f"{stem}__episodes.parquet", index=False)
            write_json(RESULTS / "robot" / f"{stem}.json", {**agg, "method": name, "task": a.task, "split": sp})
            print(f"{name:22s} {sp}: success {agg['detection_success']:.2f} ({agg['n_target_episodes']} target ep), "
                  f"wrong-vein FP {agg['wrong_vein_fp_rate']:.2f} ({agg['n_nontarget_episodes']} ep), "
                  f"FP/min {agg['fp_per_min']:.2f}, TTD {agg['time_to_detection_mean']:.2f} s, "
                  f"stability {agg['detection_stability']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
