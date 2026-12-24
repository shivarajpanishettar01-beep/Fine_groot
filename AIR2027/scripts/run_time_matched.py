#!/usr/bin/env python
"""Time-matched AUROC: can a detector tell branch view from no branch view at the SAME moment of two episodes?

    BIFDET_RUN=v2 python scripts/run_time_matched.py --split s1_to_s2 --seed 0

Reads the stored scores (results/scores); trains nothing. Pairs a positive frame of one episode with a negative frame of
another, and keeps the pair only if both lie at the same position (within 0.05 of the episode length) or, as a second
reading, at the same elapsed time (within 1 s). Both widths are fixed here, before any v2 score is seen. The time-only
rows show how much timing is left after matching: they should be close to 0.5.
Writes results/time_matched__<split>__seed<k>.json.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from bifdet import methods as M
from bifdet.eval.stats import time_matched_auroc
from bifdet.utils.io import RESULTS, SCORES, require, score_name, write_json

METHODS = ["time_only_frac", "time_only_elapsed", "pixels", "raw_cnn", "bifurc_like", "groot_frozen_bmode", "groot_lora"]
MATCH = {"position": ("t_frac", 0.05), "elapsed": ("t", 1.0)}       # name -> (column, half-width)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="s1_to_s2")
    ap.add_argument("--seed", type=int, default=0, help="seed of the trained methods")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()
    out = {}
    for m in a.methods:
        stem = score_name(m, "branch_view", a.split, M.score_seed(m, a.seed))
        d = pd.read_parquet(require(SCORES / f"{stem}.parquet"))
        out[m] = {k: time_matched_auroc(d["score"], d["label"], d[c], d["episode"], w) for k, (c, w) in MATCH.items()}
        print(f"{m:20s} " + "   ".join(f"{k}: {r['auroc']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] ({r['n_pairs']} pairs, "
                                       f"{r['n_episodes']} ep)" for k, r in out[m].items()))
    print(write_json(RESULTS / f"time_matched__{a.split}__seed{a.seed}.json", {"split": a.split, "seed": a.seed, **out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
