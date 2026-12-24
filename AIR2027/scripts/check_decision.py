#!/usr/bin/env python
"""Apply the paper's decision rule (configs/decision_v2.yaml) to the stored v2 results. Trains and scores nothing.

    BIFDET_RUN=v2 python scripts/check_decision.py [--seeds 0 1 2]

Needs, for every seed and both directions: scripts/run_exact_tests.py and scripts/evaluate_robot.py --methods groot_lora.
The rule holds only if every seed meets every condition. Writes results/decision.json.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from bifdet.eval.decision import decide
from bifdet.utils.io import CONFIGS, IS_PILOT, RESULTS, load_yaml, read_json, require, score_name, write_json

SPLITS = ("s1_to_s2", "s2_to_s1")


def replay_counts(seed: int) -> tuple[tuple[int, int], tuple[int, int]]:
    ep = pd.concat(pd.read_parquet(require(
        RESULTS / "robot" / f"{score_name('groot_lora', 'branch_view', sp, seed)}__episodes.parquet",
        "replay (scripts/evaluate_robot.py)")) for sp in SPLITS)
    target = ep["target"].astype(bool)
    return ((int((ep.loc[target, "n_tp"] > 0).sum()), int(target.sum())),
            (int((ep.loc[~target, "n_fp"] > 0).sum()), int((~target).sum())))


def main() -> int:
    if IS_PILOT:
        raise SystemExit("the decision rule is for the new benchmark: set BIFDET_RUN, for example BIFDET_RUN=v2")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    rule = load_yaml(CONFIGS / "decision_v2.yaml")
    out = {}
    for s in a.seeds:
        tests = {sp: read_json(RESULTS / f"exact_tests__{sp}__seed{s}.json")["lora_vs"] for sp in SPLITS}
        out[str(s)] = r = decide(tests, *replay_counts(s), rule)
        print(f"seed {s}: {'met' if r['passed'] else 'NOT met'}")
        for k, v in r["conditions"].items():
            print(f"   {'yes' if v else 'NO '}  {k}")
    met = all(r["passed"] for r in out.values())
    print("decision rule:", "met for every seed" if met else "not met")
    print(write_json(RESULTS / "decision.json", {"rule": rule, "seeds": out, "passed": met}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
