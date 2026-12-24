#!/usr/bin/env python
"""Paired tests by episode, Holm correction and per-episode AUROC for branch view.

    python scripts/run_exact_tests.py      # pilot, S1->S2: reads results/scores, writes results/exact_tests.json
    BIFDET_RUN=v2 python scripts/run_exact_tests.py --split s2_to_s1 --seed 1     # -> exact_tests__<split>__seed<k>.json

Same statistic as eval/stats.permutation_test (difference of pooled AUROC after swapping two methods' scores inside
episodes), but all 2^n swaps are enumerated instead of sampled. Swapping every episode only flips the sign, so the
smallest two-sided p is 2 / 2^n. Two families are corrected separately: LoRA against each other row (tab_stats) and the
time-only control against each image-based detector.

Ranks. A swap mixes the scores of two methods, whose probabilities can have very different ranges. On every run but the
pilot the scores of each method are therefore turned into ranks over the test frames first; the AUROC of a method does not
change. The pilot's published p-values use the raw scores; `--ranks` repeats them on ranks, in a file of its own.

All swaps are enumerated up to 15 test episodes. Beyond that 2^n is out of reach, so 100,000 random swaps are drawn
(eval/stats.sampled_swap_test) and p = (1 + hits) / (1 + swaps). Each seed of a trained method is tested on its own; a
fixed method has one scoring (seed 0). The result file says which test was used.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bifdet import methods as M
from bifdet.eval.stats import sampled_swap_test, to_ranks
from bifdet.utils.io import IS_PILOT, RESULTS, SCORES, require, score_name, write_json

MAX_EXACT = 15          # episodes; 2^15 = 32,768 swaps
N_SWAPS = 100_000

IMAGE = ["pixels", "raw_cnn", "bifurc_like", "act_encoder", "diffusion_encoder", "groot_frozen_bmode", "groot_lora",
         "groot_full"]
LORA_OTHERS = ["time_only_frac", "groot_frozen_bmode", "pixels", "bifurc_like", "act_encoder", "diffusion_encoder",
               "groot_full"]
if not IS_PILOT:        # the rows of the v2 benchmark (RERUN_V2.md section 3), fixed before any score is seen
    IMAGE = ["pixels", "raw_cnn", "bifurc_like", "groot_frozen_bmode", "groot_lora"]
    LORA_OTHERS = ["time_only_frac", "groot_frozen_bmode", "pixels", "bifurc_like", "raw_cnn"]


def scores(m: str, split: str, seed: int) -> pd.DataFrame:
    p = SCORES / f"{score_name(m, 'branch_view', split, M.score_seed(m, seed))}.parquet"
    return pd.read_parquet(require(p)).sort_values(["episode", "frame_idx"]).reset_index(drop=True)


def exact(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    if not (a[["episode", "frame_idx", "label"]].equals(b[["episode", "frame_idx", "label"]])):
        raise ValueError("score files are not aligned")
    y, sa, sb = a.label.to_numpy(), a.score.to_numpy(), b.score.to_numpy()
    ids, inv = np.unique(a.episode.to_numpy(), return_inverse=True)
    if len(ids) > MAX_EXACT:
        return {**sampled_swap_test(sa, sb, y, a.episode.to_numpy(), n=N_SWAPS), "test": "sampled"}
    obs = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    hits = 0
    for s in product((False, True), repeat=len(ids)):
        k = np.array(s)[inv]
        d = roc_auc_score(y, np.where(k, sb, sa)) - roc_auc_score(y, np.where(k, sa, sb))
        hits += abs(d) >= abs(obs) - 1e-12
    return {"delta": float(obs), "p": hits / 2 ** len(ids), "min_p": 2 / 2 ** len(ids), "n_episodes": len(ids),
            "test": "exact"}


def holm(p: dict[str, float]) -> dict[str, float]:
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.__getitem__)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="s1_to_s2")
    ap.add_argument("--seed", type=int, default=0, help="seed of the trained methods")
    ap.add_argument("--ranks", action="store_true", default=not IS_PILOT, help="swap ranks, not raw scores")
    a = ap.parse_args()
    s = {m: scores(m, a.split, a.seed) for m in {*IMAGE, *LORA_OTHERS}}
    if a.ranks:
        s = {m: d.assign(score=to_ranks(d["score"].to_numpy())) for m, d in s.items()}
    fam = {"lora_vs": {o: exact(s["groot_lora"], s[o]) for o in LORA_OTHERS},
           "time_only_vs": {o: exact(s["time_only_frac"], s[o]) for o in IMAGE}}
    for f in fam.values():
        for k, v in holm({k: r["p"] for k, r in f.items()}).items():
            f[k]["p_holm"] = v
    within = {}
    for m, d in s.items():
        e = {str(int(k)): float(roc_auc_score(g.label, g.score)) for k, g in d.groupby("episode") if g.label.nunique() > 1}
        within[m] = {"per_episode": e, "mean": float(np.mean(list(e.values()))) if e else None, "n": len(e)}
    first = IS_PILOT and a.split == "s1_to_s2" and a.seed == 0 and not a.ranks
    name = "exact_tests" if first else f"exact_tests__{a.split}__seed{a.seed}" + ("__ranks" if IS_PILOT and a.ranks else "")
    write_json(RESULTS / f"{name}.json", {"task": "branch_view", "split": a.split, "seed": a.seed, "ranks": a.ranks, **fam,
                                          "within_episode": within})
    for n, f in fam.items():
        for k, r in f.items():
            print(f"{n:13s} {k:20s} {r['delta']:+.2f} p={r['p']:.4f} holm={r['p_holm']:.4f}")
    print({m: round(w["mean"], 2) for m, w in within.items() if w["n"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
