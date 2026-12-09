#!/usr/bin/env python
"""Table 4: paired permutation tests, ours vs comparison rows. results/stats/*.json -> table4.tex."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from bifdet.eval.report import booktabs, fmt, tbd_macro_note
from bifdet.utils.io import RESULTS, MissingResult, read_json

PAIRS = [("time-only control", "time_only_frac"), ("frozen GR00T-H", "groot_frozen_bmode"), ("raw pixels", "pixels"),
         ("BIFURC-like", "bifurc_like"), ("ACT encoder", "act_encoder")]
CAPTION = ("Paired permutation tests by episode (5000 permutations), ours vs each row, branch view, S1$\\to$S2, "
           "same test frames. $\\Delta$ = ours minus row; 95\\% episode-bootstrap intervals. With 7 test episodes "
           "the smallest attainable two-sided $p$ is $1/2^7 \\approx 0.008$.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--ours", default="groot_lora")
    a = ap.parse_args()
    rows, missing = [], []
    for lab, o in PAIRS:
        stem = f"{a.ours}__vs__{o}__branch_view__s1_to_s2"
        try:
            r = read_json(RESULTS / "stats" / f"{stem}.json")
        except MissingResult:
            if not a.draft:
                raise
            missing.append(stem)
            t = f"\\TBD{{{stem.replace('_', '-')}}}"
            rows.append([f"vs {lab}", t, t, t, t])
            continue
        rows.append([f"vs {lab}", fmt([r["delta_auroc"]], [r["delta_auroc_ci"]], 3), fmt([r["delta_auprc"]], [], 3),
                     f"{r['p']:.4f}", f"[{r['delta_auroc_ci'][0]:.3f}, {r['delta_auroc_ci'][1]:.3f}]"])
    p = booktabs("table4", ["Comparison", "$\\Delta$AUROC", "$\\Delta$AUPRC", "$p$", "95\\% CI ($\\Delta$AUROC)"],
                 rows, CAPTION, "tab:stats")
    p.write_text(p.read_text() + tbd_macro_note(missing) + "\n")
    print(p, f"({len(missing)} pending cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
