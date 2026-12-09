#!/usr/bin/env python3
"""Full-phantom arm comparison tables, built from episodes.csv on disk.

Every arm in the depth chapter was published on the ARM-ONLY split: 84 test
episodes of one phantom, against training that applies no phantom filter at
all (1,629 episodes, all phantoms). The numbers were therefore an arm-phantom
view of a multi-phantom model, and nothing said so.

This regenerates the comparison on the training distribution (444 test
episodes) and adds E7 -- the ultrasound-only arm, which had never been scored
there, and which is the control for what the wrist camera is worth.

Episode-weighted and PAIRED. The chunk-weighted aggregate has produced a false
conclusion three times on this project (E9, V1, V2) and a few long episodes
carry it; the paired per-episode difference is what separates two arms.

    python scripts/make_full_phantom_tables.py            # write paper/tables/
    python scripts/make_full_phantom_tables.py --print    # stdout only
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
from pathlib import Path

import numpy as np

from sonata_groot.results import bootstrap_paired_ci, bootstrap_ci

ARMS = [
    ("E7", "ultrasound only",            "runs/eval/FULLTEST-e7-ckpt20000/e7_fulltest-all/test/episodes.csv", "e7_fulltest"),
    ("E8", "+ wrist camera, frozen",     "runs/eval/FULLTEST-e8-ckpt20000/e8_fulltest-all/test/episodes.csv", "e8_fulltest"),
    ("V1", "+ depth 4 (blocks 20--23)",  "runs/eval/FULLTEST-v1-ckpt18000/v1_fulltest-all/test/episodes.csv", "v1_fulltest"),
    ("V2", "+ depth 8 (blocks 16--23)",  "runs/eval/FULLTEST-v2-ckpt18000/v2_fulltest-all/test/episodes.csv", "v2_fulltest"),
    ("V3", "+ depth 12 (blocks 12--23)", "runs/eval/FULLTEST-v3-ckpt18000/v3_fulltest-all/test/episodes.csv", "v3_fulltest"),
]


def episodes(path: str, method: str) -> dict[int, float]:
    return {int(r["episode_index"]): float(r["trans_mae_mm"])
            for r in csv.DictReader(Path(path).open())
            if r["method"] == method}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="show", action="store_true")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()

    data = {tag: episodes(p, m) for tag, _, p, m in ARMS}
    ref = episodes(ARMS[0][2], "copy_last")
    zd = episodes(ARMS[0][2], "zero_delta")
    shared = sorted(set.intersection(*[set(v) for v in data.values()], set(ref)))
    assert shared, "no episodes common to all arms"
    cl_mean = float(np.mean([ref[e] for e in shared]))
    zd_mean = float(np.mean([zd[e] for e in shared]))

    rows = []
    for tag, label, _, _ in ARMS:
        v = data[tag]
        ci = bootstrap_ci([v[e] for e in shared])
        rows.append((tag, label, ci["mean"], ci["lo"], ci["hi"],
                     ci["mean"] / cl_mean, ci["mean"] / zd_mean))

    levels = [
        r"\quad \texttt{zero\_delta} (no motion) & "
        rf"{zd_mean:.3f} & --- & --- & {zd_mean / cl_mean:.3f}$\times$ \\",
        r"\quad \texttt{copy\_last} (momentum) & "
        rf"{cl_mean:.3f} & --- & --- & 1.000$\times$ \\",
        r"\midrule",
    ]
    for tag, label, m, lo, hi, rcl, _ in rows:
        bold = tag in ("E8",)
        name = rf"\quad {tag} --- {label}"
        cells = rf"{m:.3f} & {lo:.3f} & {hi:.3f} & {rcl:.3f}$\times$"
        levels.append((rf"\quad \textbf{{{tag} --- {label}}} & \textbf{{{m:.3f}}} & "
                       rf"{lo:.3f} & {hi:.3f} & \textbf{{{rcl:.3f}$\times$}} \\")
                      if bold else rf"{name} & {cells} \\")
    levels_tex = "\n".join(levels)

    pairs = [("E8", "E7", "the wrist camera"),
             ("V1", "E8", "depth 0 $\\to$ 4"),
             ("V2", "V1", "depth 4 $\\to$ 8"),
             ("V3", "V2", "depth 8 $\\to$ 12")]
    plines = []
    for a, b, what in pairs:
        x = np.array([data[a][e] for e in shared])
        y = np.array([data[b][e] for e in shared])
        ci = bootstrap_paired_ci(x, y)
        better = int((x < y).sum())
        bold = a == "E8"
        cell = (rf"{ci['mean_diff']:+.3f} & [{ci['lo']:+.3f}, {ci['hi']:+.3f}] & "
                rf"{better}\,/\,{len(shared) - better}")
        plines.append((rf"\quad \textbf{{{a} vs {b} --- {what}}} & \textbf{{{ci['mean_diff']:+.3f}}} & "
                       rf"[{ci['lo']:+.3f}, {ci['hi']:+.3f}] & \textbf{{{better}\,/\,{len(shared) - better}}} \\")
                      if bold else rf"\quad {a} vs {b} --- {what} & {cell} \\")
    pairs_tex = "\n".join(plines)

    meta = (rf"Test split, \textbf{{all phantoms}} ({len(shared)} episodes) --- the distribution "
            rf"training actually uses. Episode-weighted translation MAE in mm, with 95\% "
            rf"percentile-bootstrap intervals over episodes. Every previously published "
            rf"number in this chapter used the arm-phantom subset (84 episodes), which "
            rf"\emph{{understates}} the wrist-camera effect: the E7$\to$E8 gap is "
            rf"0.316 there against 0.343 here. Differences are paired per episode.")

    # The last row must NOT carry a trailing \\ -- `\bottomrule` expands to
    # \noalign and LaTeX rejects it after a row terminator. This matches the
    # existing convention: depth_series.tex ends without one and the template
    # supplies it. Getting this wrong halts the XeTeX run.
    levels_tex = levels_tex.rstrip().removesuffix(r"\\").rstrip()
    pairs_tex = pairs_tex.rstrip().removesuffix(r"\\").rstrip()

    out = Path(args.out)
    if args.show:
        print(levels_tex); print(); print(pairs_tex); print(); print(meta)
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "full_phantom_levels.tex").write_text(levels_tex + "\n")
        (out / "full_phantom_pairs.tex").write_text(pairs_tex + "\n")
        (out / "full_phantom_meta.tex").write_text(meta + "\n")
        print(f"wrote 3 tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
