#!/usr/bin/env python
"""Score methods on session-held-out splits and compute frame-level metrics with episode-bootstrap CIs.

    python scripts/evaluate_frame.py --methods time_only_frac groot_frozen_us --tasks branch_view vein_identity \
        --splits s1_to_s2 s2_to_s1 [--seed 0]

Per (method, task, split): results/scores/<stem>.parquet (test-session scores), results/calibration/<stem>.json
(theta, chosen on the training session), results/metrics/<stem>.json (metrics at that theta + 95% CIs).
A method whose inputs are missing is skipped with its reason; it never gets a number.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from bifdet import methods as M
from bifdet.data.splits import named_split
from bifdet.detection.calibrate import load_threshold
from bifdet.eval import protocol
from bifdet.eval.frame_metrics import frame_metrics
from bifdet.eval.stats import auroc, bootstrap_by_episode
from bifdet.utils.io import LABELS, RESULTS, MissingResult, score_name, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=["branch_view", "vein_identity"])
    ap.add_argument("--splits", nargs="+", default=["s1_to_s2", "s2_to_s1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-spec", type=float, default=0.90)
    a = ap.parse_args()
    lab = pd.read_parquet(LABELS / "frames.parquet")
    from sklearn.metrics import average_precision_score
    for name in a.methods:
        m = M.get(name)
        for task in a.tasks:
            for sp in a.splits:
                try:
                    x = M.load(m, lab, task, sp, a.seed)
                except MissingResult as e:
                    print(f"SKIP {name} {task} {sp}: {e}")
                    continue
                split = named_split(lab, sp)
                out = protocol.run(name, task, split, lab, x, M.head_with_seed(m, a.seed), seed=a.seed,
                                   target_spec=a.target_spec, extra={"description": m.description})
                stem = score_name(name, task, sp, a.seed)
                cal = load_threshold(stem)
                y, s, e = out["label"].to_numpy(), out["score"].to_numpy(), out["episode"].to_numpy()
                met = frame_metrics(s, y, theta=cal["theta"])
                ci_auc = bootstrap_by_episode(auroc, s, y, e, seed=a.seed)
                ci_ap = bootstrap_by_episode(lambda yy, ss: float(average_precision_score(yy, ss)), s, y, e, seed=a.seed)
                write_json(RESULTS / "metrics" / f"{stem}.json", {
                    **met, "auroc_ci": [ci_auc.lo, ci_auc.hi], "auprc_ci": [ci_ap.lo, ci_ap.hi],
                    "n_test_episodes": int(len(set(e))), "test_episodes": sorted(set(int(v) for v in e)),
                    "theta": cal["theta"], "theta_source": cal["theta_source"],
                    "n_train_episodes": cal["n_train_episodes"], "method": name, "task": task, "split": sp,
                    "seed": a.seed, "description": m.description})
                print(f"{name:28s} {task:14s} {sp}: AUROC {met['auroc']:.3f} [{ci_auc.lo:.2f}, {ci_auc.hi:.2f}] "
                      f"AUPRC {met['auprc']:.3f} theta from {cal['theta_source']} "
                      f"({cal['n_train_episodes']} train ep, {len(set(e))} test ep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
