#!/usr/bin/env python
"""Exact paired tests by episode, Holm correction and per-episode AUROC for branch view, S1->S2.

    python scripts/run_exact_tests.py      # reads results/scores, writes results/exact_tests.json

Same statistic as eval/stats.permutation_test (difference of pooled AUROC after swapping two methods' scores inside
episodes), but all 2^n swaps are enumerated instead of sampled. Swapping every episode only flips the sign, so the
smallest two-sided p is 2 / 2^n. Two families are corrected separately: LoRA against each other row (tab_stats) and the
time-only control against each image-based detector.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bifdet.utils.io import RESULTS, SCORES, require, score_name, write_json

IMAGE = ["pixels", "raw_cnn", "bifurc_like", "act_encoder", "diffusion_encoder", "groot_frozen_bmode", "groot_lora",
         "groot_full"]
LORA_OTHERS = ["time_only_frac", "groot_frozen_bmode", "pixels", "bifurc_like", "act_encoder", "diffusion_encoder",
               "groot_full"]


def scores(m: str) -> pd.DataFrame:
    p = SCORES / f"{score_name(m, 'branch_view', 's1_to_s2')}.parquet"
    return pd.read_parquet(require(p)).sort_values(["episode", "frame_idx"]).reset_index(drop=True)


def exact(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    if not (a[["episode", "frame_idx", "label"]].equals(b[["episode", "frame_idx", "label"]])):
        raise ValueError("score files are not aligned")
    y, sa, sb = a.label.to_numpy(), a.score.to_numpy(), b.score.to_numpy()
    ids, inv = np.unique(a.episode.to_numpy(), return_inverse=True)
    obs = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    hits = 0
    for s in product((False, True), repeat=len(ids)):
        k = np.array(s)[inv]
        d = roc_auc_score(y, np.where(k, sb, sa)) - roc_auc_score(y, np.where(k, sa, sb))
        hits += abs(d) >= abs(obs) - 1e-12
    return {"delta": float(obs), "p": hits / 2 ** len(ids), "min_p": 2 / 2 ** len(ids), "n_episodes": len(ids)}


def holm(p: dict[str, float]) -> dict[str, float]:
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.__getitem__)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def main() -> int:
    s = {m: scores(m) for m in {*IMAGE, *LORA_OTHERS}}
    fam = {"lora_vs": {o: exact(s["groot_lora"], s[o]) for o in LORA_OTHERS},
           "time_only_vs": {o: exact(s["time_only_frac"], s[o]) for o in IMAGE}}
    for f in fam.values():
        for k, v in holm({k: r["p"] for k, r in f.items()}).items():
            f[k]["p_holm"] = v
    within = {}
    for m, d in s.items():
        e = {str(int(k)): float(roc_auc_score(g.label, g.score)) for k, g in d.groupby("episode") if g.label.nunique() > 1}
        within[m] = {"per_episode": e, "mean": float(np.mean(list(e.values())))}
    write_json(RESULTS / "exact_tests.json", {"task": "branch_view", "split": "s1_to_s2", **fam, "within_episode": within})
    for n, f in fam.items():
        for k, r in f.items():
            print(f"{n:13s} {k:20s} {r['delta']:+.2f} p={r['p']:.4f} holm={r['p_holm']:.4f}")
    print({m: round(w["mean"], 2) for m, w in within.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
