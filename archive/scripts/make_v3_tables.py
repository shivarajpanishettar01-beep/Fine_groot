#!/usr/bin/env python3
"""Depth-series tables including V3, built from the evals on disk.

Replaces the hand-maintained `depth_series.tex`, which predates V3 and quoted
whichever checkpoint the chunk metric preferred. Every arm here is its
SELECTED checkpoint -- the one `after_training_visual.sh` chose on the executed
contact axis and then read test on -- so the rows are comparable.

Differences are paired per episode with a bootstrap interval. Two arms on this
dataset have per-episode spreads wide enough that unpaired means cannot
separate them at any effect size the depth axis has produced.

    python scripts/make_v3_tables.py --print
    python scripts/make_v3_tables.py            # writes paper/tables/
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from sonata_groot.results import bootstrap_paired_ci

ARMS = [
    ("E8", 0,  "frozen vision",
     "runs/eval/TEST-e8-wrist-us-ckpt20000/*/test", "e8"),
    ("V1", 4,  "blocks 20--23",
     "runs/eval/v1_visual_last4-checkpoint-18000-TEST/*/test", "v1"),
    ("V2", 8,  "blocks 16--23",
     "runs/eval/v2_visual_last8-checkpoint-18000-TEST/*/test", "v2"),
    ("V3", 12, "blocks 12--23",
     "runs/eval/v3_visual_last12-checkpoint-18000-TEST/*/test", "v3"),
]


def episodes(pat: str, key: str, field: str = "trans_mae_mm") -> dict[int, float]:
    f = glob.glob(f"{pat}/episodes.csv")
    if not f:
        return {}
    return {int(r["episode_index"]): float(r[field])
            for r in csv.DictReader(Path(f[0]).open())
            if key in r["method"].lower()}


def overall(pat: str, key: str) -> dict:
    f = glob.glob(f"{pat}.json") or glob.glob(f"{Path(pat).parent}/test.json")
    if not f:
        return {}
    m = json.load(Path(f[0]).open())["methods"]
    k = [x for x in m if key in x.lower()]
    return m[k[0]]["overall"] if k else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="show", action="store_true")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()

    data = {t: episodes(p, k) for t, _, _, p, k in ARMS}
    cl = episodes(ARMS[0][3], "copy_last")
    zd = episodes(ARMS[0][3], "zero_delta")
    shared = sorted(set.intersection(*[set(v) for v in data.values()], set(cl)))
    assert shared, "no episodes common to all arms"
    cm = float(np.mean([cl[e] for e in shared]))
    zm = float(np.mean([zd[e] for e in shared])) if zd else float("nan")

    rows = [rf"\quad \texttt{{zero\_delta}} & --- & {zm:.3f} & {zm / cm:.3f}$\times$ & --- \\",
            rf"\quad \texttt{{copy\_last}} & --- & {cm:.3f} & 1.000$\times$ & --- \\",
            r"\midrule"]
    for tag, depth, what, pat, key in ARMS:
        m = float(np.mean([data[tag][e] for e in shared]))
        o = overall(pat, key)
        dc = o.get("direction_cosine", float("nan"))
        rows.append(rf"\quad {tag} --- depth {depth}, {what} & {depth} & "
                    rf"{m:.3f} & {m / cm:.3f}$\times$ & {dc:.3f} \\")
    levels = "\n".join(rows).rstrip().removesuffix(r"\\").rstrip()

    plines = []
    for a, b, what in [("V1", "E8", "adapting at all"),
                       ("V2", "V1", "depth 4 $\\to$ 8"),
                       ("V3", "V2", "depth 8 $\\to$ 12"),
                       ("V3", "E8", "the whole series")]:
        x = np.array([data[a][e] for e in shared])
        y = np.array([data[b][e] for e in shared])
        ci = bootstrap_paired_ci(x, y)
        _, p = wilcoxon(x, y)
        w = int((x < y).sum())
        sig = "" if ci["excludes_zero"] else r"\;\textbf{ns}"
        plines.append(rf"\quad {a} vs {b} --- {what} & {ci['mean_diff']:+.3f} & "
                      rf"[{ci['lo']:+.3f}, {ci['hi']:+.3f}] & "
                      rf"{w}\,/\,{len(shared) - w} & {p:.2g}{sig} \\")
    pairs = "\n".join(plines).rstrip().removesuffix(r"\\").rstrip()

    meta = (rf"Test split, arm phantom, {len(shared)} episodes, "
            rf"episode-weighted translation MAE in mm. Every arm is its "
            rf"\emph{{selected}} checkpoint --- chosen on the executed contact "
            rf"axis and read on test once. Differences are paired per episode "
            rf"with a 95\% bootstrap interval over episodes; \textbf{{ns}} marks "
            rf"an interval containing zero.")

    out = Path(args.out)
    if args.show:
        print(levels, "\n\n", pairs, "\n\n", meta)
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "depth_series_v3.tex").write_text(levels + "\n")
        (out / "depth_series_v3_pairs.tex").write_text(pairs + "\n")
        (out / "depth_series_v3_meta.tex").write_text(meta + "\n")
        print(f"wrote 3 tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
