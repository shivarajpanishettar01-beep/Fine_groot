#!/usr/bin/env python3
"""The noise floor: two runs of one configuration, seeds 42 and 43.

This is the measurement every depth claim in this report was conditional on
and none of them had. It is not an experiment -- it is the ruler. Without it,
"depth 8 beats depth 4 by 0.065 mm" is a number with no units of confidence,
and this project published such a number four times with four different
verdicts.

Matched-step, paired per episode. Matched-step matters: comparing each run's
SELECTED checkpoint compares two winners and understates the spread, because
selection already picked the favourable draw on each side.

    python scripts/make_seed_tables.py --print
    python scripts/make_seed_tables.py           # writes paper/tables/
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from sonata_groot.results import bootstrap_paired_ci

STEPS = [10000, 12000, 14000, 16000, 18000, 20000]
SEED42 = "runs/eval/v1_visual_last4-checkpoint-{s}-val/*/val/episodes.csv"
SEED43 = "runs/eval/v1_visual_last4_seed43-checkpoint-{s}-val/*/val/episodes.csv"


def episodes(pat: str, key: str) -> dict[int, float]:
    f = glob.glob(pat)
    if not f:
        return {}
    return {int(r["episode_index"]): float(r["trans_mae_mm"])
            for r in csv.DictReader(Path(f[0]).open())
            if key in r["method"].lower()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="show", action="store_true")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()

    rows, gaps = [], []
    for s in STEPS:
        a = episodes(SEED43.format(s=s), "seed43")
        b = episodes(SEED42.format(s=s), "v1")
        shared = sorted(set(a) & set(b))
        if len(shared) < 5:
            continue
        x = np.array([a[e] for e in shared])
        y = np.array([b[e] for e in shared])
        ci = bootstrap_paired_ci(x, y)
        _, p = wilcoxon(x, y)
        gaps.append(abs(ci["mean_diff"]))
        sel = r"\;\textbf{sel}" if s == 18000 else ""
        rows.append(rf"\quad {s:,}{sel} & {ci['mean_diff']:+.3f} & "
                    rf"[{ci['lo']:+.3f}, {ci['hi']:+.3f}] & {p:.2g} \\"
                    .replace("{:,}".format(s), f"{s:,}".replace(",", "{,}")))
    tex = "\n".join(rows).rstrip().removesuffix(r"\\").rstrip()

    floor = float(np.mean(gaps))
    ratio = [("the wrist camera (E7\\,$\\to$\\,E8)", 17.635),
             ("adapting the tower (E8\\,$\\to$\\,V1)", 0.708),
             ("the whole depth series (E8\\,$\\to$\\,V3)", 0.740),
             ("depth 4\\,$\\to$\\,8", 0.065),
             ("depth 8\\,$\\to$\\,12", 0.034)]
    cmp_rows = [rf"\quad {lab} & {v:.3f} & {v / floor:.1f}$\times$ \\"
                for lab, v in ratio]
    cmp_tex = "\n".join(cmp_rows).rstrip().removesuffix(r"\\").rstrip()

    meta = (rf"Two runs of \texttt{{v1\_visual\_last4}}, seeds 42 and 43, "
            rf"byte-identical but for the seed. Validation, 44 episodes, "
            rf"paired per episode at MATCHED steps with 95\% bootstrap "
            rf"intervals; \textbf{{sel}} marks the checkpoint both runs "
            rf"selected. Mean $|$gap$|$ over {len(gaps)} steps: "
            rf"\textbf{{{floor:.3f}\,mm}}. This is one seed difference measured "
            rf"at six steps, not six independent samples: it bounds the floor, "
            rf"it does not estimate its distribution.")

    out = Path(args.out)
    if args.show:
        print(tex, "\n\n", cmp_tex, "\n\n", meta)
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "seed_gap.tex").write_text(tex + "\n")
        (out / "seed_gap_compare.tex").write_text(cmp_tex + "\n")
        (out / "seed_gap_meta.tex").write_text(meta + "\n")
        print(f"wrote 3 tables to {out}; noise floor {floor:.3f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
