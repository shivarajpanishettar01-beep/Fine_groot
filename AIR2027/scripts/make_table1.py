#!/usr/bin/env python
"""Table 1: frame-level cross-session detection. Reads results/metrics/*.json -> results/tables/table1.tex.
    python scripts/make_table1.py [--draft]   (--draft writes \\TBD{...} for missing cells instead of failing)"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from bifdet.eval.report import ROWS_T1, Cells, booktabs, tbd_macro_note

CAPTION = ("Frame-level cross-session detection. Session-held-out only (S1 = session\\_20261124, S2 = "
           "session\\_20261125). AUROC with 95\\% episode-bootstrap intervals. Sens. = test sensitivity at the "
           "threshold chosen on the training session at specificity 0.90 (never re-chosen on the test session). "
           "Every AUROC must be read against the time-only control in the same table. Vein identity may reflect "
           "tube depth (secondary task). Rows marked -- or \\TBD{} have not been run.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    c = Cells(a.draft)
    rows = []
    for label, ms in ROWS_T1:
        rows.append([label,
                     c.metric("metrics", ms, "branch_view", "s1_to_s2", "auroc", "auroc_ci"),
                     c.metric("metrics", ms, "branch_view", "s1_to_s2", "auprc"),
                     c.metric("metrics", ms, "branch_view", "s1_to_s2", "sens_at_theta"),
                     c.metric("metrics", ms, "branch_view", "s2_to_s1", "auroc", "auroc_ci"),
                     c.metric("metrics", ms, "vein_identity", "s1_to_s2", "auroc", "auroc_ci")])
    p = booktabs("table1", ["Method", "Branch AUROC S1$\\to$S2", "AUPRC", "Sens.", "Branch AUROC S2$\\to$S1",
                            "Vein-id AUROC S1$\\to$S2"], rows, CAPTION, "tab:frame")
    p.write_text(p.read_text() + tbd_macro_note(c.missing) + "\n")
    print(p, f"({len(set(c.missing))} pending cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
