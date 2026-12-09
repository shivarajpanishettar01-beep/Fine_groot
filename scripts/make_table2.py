#!/usr/bin/env python
"""Table 2: robot-level detection from offline replay (branch view). results/robot/*.json -> table2.tex."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from bifdet.eval.report import ROWS_T1, Cells, booktabs, tbd_macro_note

CAPTION = ("Robot-level detection from offline replay of recorded episodes, branch view, S1$\\to$S2. Detection "
           "success = episodes with $\\ge$1 true detection / episodes with a human view onset. Wrong-vein FP rate = "
           "episodes with $\\ge$1 false detection / episodes with no view onset. FP/min = false detections per "
           "minute of search time (time outside the human view windows). TTD = first true detection minus human "
           "onset (s). Stability = share of frames inside the view windows scored above threshold. Threshold from "
           "the training session; detection = upward crossing, 1 s refractory, match within $\\pm$1 s.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--split", default="s1_to_s2")
    a = ap.parse_args()
    c = Cells(a.draft)
    rows = []
    for label, ms in ROWS_T1:
        if ms == ["chance"]:
            continue
        rows.append([label] + [c.metric("robot", ms, "branch_view", a.split, k) for k in
                               ("detection_success", "wrong_vein_fp_rate", "fp_per_min", "time_to_detection_mean",
                                "detection_stability")])
    p = booktabs("table2", ["Method", "Success", "Wrong-vein FP", "FP/min", "TTD (s)", "Stability"], rows, CAPTION,
                 "tab:robot")
    p.write_text(p.read_text() + tbd_macro_note(c.missing) + "\n")
    print(p, f"({len(set(c.missing))} pending cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
