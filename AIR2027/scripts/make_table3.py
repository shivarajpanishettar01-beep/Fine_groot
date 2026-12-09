#!/usr/bin/env python
"""Table 3: ablations (branch-view AUROC unless stated). results/metrics/*.json -> table3.tex."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from bifdet.eval.report import SEEDS_ACTION_FT, Cells, booktabs, tbd_macro_note

AFT_US = [f"groot_action_ft_s{s}_us" for s in SEEDS_ACTION_FT]
AFT_ALL = [f"groot_action_ft_s{s}_all" for s in SEEDS_ACTION_FT]
ROWS = [
    ("Raw pixels", ["pixels"], "branch_view"),
    ("Frozen GR00T-H, B-mode only (same pipeline as LoRA)", ["groot_frozen_bmode"], "branch_view"),
    ("Frozen GR00T-H, ultrasound tokens, real wrist image in context", ["groot_frozen_us"], "branch_view"),
    ("Frozen GR00T-H (wrist + ultrasound tokens)", ["groot_frozen_all"], "branch_view"),
    ("Frozen GR00T-H (wrist tokens only)", ["groot_frozen_wrist"], "branch_view"),
    ("Frozen GR00T-H, MLP head", ["groot_frozen_us_mlp"], "branch_view"),
    ("LoRA GR00T-H (ours)", ["groot_lora"], "branch_view"),
    ("Full fine-tune GR00T-H", ["groot_full"], "branch_view"),
    ("Action-fine-tuned GR00T-H (negative control)", AFT_US, "branch_view"),
    ("Action-fine-tuned, wrist + ultrasound (source paper's features)", AFT_ALL, "branch_view"),
    ("Strict label: \\emph{both branches} phrase only (frozen)", ["groot_frozen_us"], "branch_view_strict"),
    ("Vein-identity task (frozen, B-mode only)", ["groot_frozen_bmode"], "vein_identity"),
    ("Vein-identity task (LoRA)", ["groot_lora"], "vein_identity"),
]
CAPTION = ("Ablations, cross-session AUROC with 95\\% episode-bootstrap intervals, both directions. The "
           "action-fine-tuned rows reproduce the source paper's route (behaviour cloning on actions, then "
           "freeze) and are the negative control. Language on/off is not an ablation here: every row pools image tokens, which precede the text under causal attention, so the "
           "prompt cannot change them (measured: cosine 1.0), with or without LoRA. S1$\\to$S2 trains on a single episode.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    c = Cells(a.draft)
    rows = [[lab, c.metric("metrics", ms, task, "s1_to_s2", "auroc", "auroc_ci"),
             c.metric("metrics", ms, task, "s2_to_s1", "auroc", "auroc_ci")] for lab, ms, task in ROWS]
    p = booktabs("table3", ["Variant", "AUROC S1$\\to$S2", "AUROC S2$\\to$S1"], rows, CAPTION, "tab:ablation")
    p.write_text(p.read_text() + tbd_macro_note(c.missing) + "\n")
    print(p, f"({len(set(c.missing))} pending cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
