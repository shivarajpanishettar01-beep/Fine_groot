#!/usr/bin/env python
"""Paired permutation tests (by episode) and Delta-AUROC / Delta-AUPRC with episode-bootstrap CIs, ours vs each
comparison row, on the same test frames. Writes results/stats/<ours>__vs__<other>__<task>__<split>.json
(+ __seed<k> for seeds other than 0; a fixed row is always compared with its one scoring, seed 0).

    python scripts/run_stats.py --ours groot_lora [--task branch_view --split s1_to_s2 --seed 0]
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from bifdet import methods as M
from bifdet.eval.stats import auroc, permutation_test
from bifdet.utils.io import RESULTS, SCORES, MissingResult, require, score_name, write_json

OTHERS = ["time_only_frac", "groot_frozen_bmode", "pixels", "bifurc_like", "act_encoder"]


def _scores(m: str, task: str, split: str, seed: int) -> pd.DataFrame:
    seed = M.score_seed(m, seed)
    return pd.read_parquet(require(SCORES / f"{score_name(m, task, split, seed)}.parquet", f"scores of {m}, seed {seed}"))


def _boot_delta(fn, y, a, b, e, n=2000, seed=0):  # type: ignore[no-untyped-def]
    ids = np.unique(e)
    mem = [np.flatnonzero(e == k) for k in ids]
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        w = np.concatenate([mem[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[w].min() != y[w].max():
            v.append(fn(y[w], a[w]) - fn(y[w], b[w]))
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) >= 10 else [np.nan, np.nan]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="groot_lora")
    ap.add_argument("--others", nargs="+", default=OTHERS)
    ap.add_argument("--task", default="branch_view")
    ap.add_argument("--split", default="s1_to_s2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=5000)
    a = ap.parse_args()
    ours = _scores(a.ours, a.task, a.split, a.seed)
    ap_fn = lambda y, s: float(average_precision_score(y, s))  # noqa: E731
    tag = f"__seed{a.seed}" if a.seed else ""
    for o in a.others:
        try:
            other = _scores(o, a.task, a.split, a.seed)
        except MissingResult as e:
            print(f"SKIP {o}: {e}")
            continue
        m = ours.merge(other[["row", "score"]], on="row", suffixes=("", "_b"), validate="one_to_one")
        if len(m) != len(ours):
            raise ValueError(f"{o}: scored frames differ from {a.ours}")
        y, s1, s2, e = m["label"].to_numpy(), m["score"].to_numpy(), m["score_b"].to_numpy(), m["episode"].to_numpy()
        r = permutation_test(s1, s2, y, e, n=a.n_perm)
        out = {"ours": a.ours, "other": o, "task": a.task, "split": a.split, "seed": a.seed, "delta_auroc": r["delta"], "p": r["p"],
               "delta_auroc_ci": _boot_delta(auroc, y, s1, s2, e), "delta_auprc": ap_fn(y, s1) - ap_fn(y, s2),
               "delta_auprc_ci": _boot_delta(ap_fn, y, s1, s2, e), "n_episodes": r["n_episodes"],
               "min_p_possible": r["min_p_possible"]}
        write_json(RESULTS / "stats" / f"{a.ours}__vs__{o}__{a.task}__{a.split}{tag}.json", out)
        print(f"{a.ours} vs {o}: dAUROC {r['delta']:+.3f} {out['delta_auroc_ci']} p={r['p']:.4f} "
              f"(min possible p {r['min_p_possible']:.4f}, {r['n_episodes']} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
