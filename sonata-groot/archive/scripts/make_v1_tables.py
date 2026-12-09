#!/usr/bin/env python3
"""Emit the V1 (visual-adaptation-depth) LaTeX tables into paper/tables/.

    python scripts/make_v1_tables.py

Reads `results/V1-visual-last4/` -- the archive written by
`v1_collect_results.py` before pruning -- rather than the run directory, so it
keeps working after eight of the ten checkpoints have been deleted. That is the
whole reason the archive exists.

Emits, following the conventions in make_paper_tables.py (body rows only; the
tabular environment and header live in main.tex):

    v1_checkpoints.tex   every checkpoint's val score
    v1_headline.tex      V1 against the frozen-vision control, val and test
    v1_headline_meta.tex the episode/chunk counts, as a caption fragment
    v1_params.tex        what trains and what does not
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import json
import os
from pathlib import Path
import sys

RESULTS = Path(os.environ.get('V1_RESULTS','results/V1-visual-last4'))
TABLES = Path("paper/tables")

E8_VAL = {"mm": 9.361, "x_cl": 0.623, "x_zd": 0.494}
E8_TEST = {"mm": 9.699, "x_cl": 0.645, "x_zd": 0.521}


def w(name: str, body: str) -> None:
    """Write a table fragment, WITHOUT a trailing row separator.

    main.tex supplies the final `\\\\` after `\\inputtable{...}`; a second one
    here opens an empty row and LaTeX then reports `Misplaced \\noalign` on the
    following `\\bottomrule`. Every existing fragment in paper/tables/ follows
    the same convention.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    body = body.rstrip()
    if body.endswith("\\\\"):
        body = body[:-2].rstrip()
    (TABLES / f"{name}.tex").write_text(body + "\n")
    print(f"  wrote tables/{name}.tex")


def num(x: float) -> str:
    """Thousands separator the way the other tables write it."""
    return f"{x:,}".replace(",", "{,}")


def main() -> int:
    if not (RESULTS / "checkpoints_val.json").exists():
        print(f"no archive at {RESULTS} -- run scripts/v1_collect_results.py first",
              file=sys.stderr)
        return 1

    rows = json.loads((RESULTS / "checkpoints_val.json").read_text())
    by_mm = sorted(rows, key=lambda r: r["trans_mae_mm"])
    best, second = by_mm[0], (by_mm[1] if len(by_mm) > 1 else None)
    keep = {best["step"]} | ({second["step"]} if second else set())

    # ---- every checkpoint --------------------------------------------------
    lines = []
    for r in sorted(rows, key=lambda r: r["step"]):
        step = num(r["step"])
        mm, xcl, xzd = r["trans_mae_mm"], r["x_copy_last"], r["x_zero_delta"]
        if r["step"] == best["step"]:
            lines.append(f"\\textbf{{{step}}} & \\textbf{{{mm:.3f}}} & "
                         f"\\textbf{{{xcl:.3f}$\\times$}} & {xzd:.3f}$\\times$ & "
                         f"{r['sign_agreement']:.3f} \\\\")
        elif second and r["step"] == second["step"]:
            lines.append(f"\\underline{{{step}}} & \\underline{{{mm:.3f}}} & "
                         f"{xcl:.3f}$\\times$ & {xzd:.3f}$\\times$ & "
                         f"{r['sign_agreement']:.3f} \\\\")
        else:
            lines.append(f"{step} & {mm:.3f} & {xcl:.3f}$\\times$ & "
                         f"{xzd:.3f}$\\times$ & {r['sign_agreement']:.3f} \\\\")
    w("v1_checkpoints", "\n".join(lines))

    # ---- headline: V1 vs the frozen-vision control -------------------------
    body = [
        f"E8 frozen vision (val) & {E8_VAL['mm']:.3f} & "
        f"{E8_VAL['x_cl']:.3f}$\\times$ & {E8_VAL['x_zd']:.3f}$\\times$ \\\\",
        f"\\textbf{{V1 blocks 20--23 (val)}} & \\textbf{{{best['trans_mae_mm']:.3f}}} & "
        f"\\textbf{{{best['x_copy_last']:.3f}$\\times$}} & "
        f"{best['x_zero_delta']:.3f}$\\times$ \\\\",
    ]
    test_path = RESULTS / "test_selected.json"
    if test_path.exists():
        t = json.loads(test_path.read_text())
        body += [
            "\\midrule",
            f"E8 frozen vision (test) & {E8_TEST['mm']:.3f} & "
            f"{E8_TEST['x_cl']:.3f}$\\times$ & {E8_TEST['x_zd']:.3f}$\\times$ \\\\",
            f"\\textbf{{V1 blocks 20--23 (test)}} & \\textbf{{{t['trans_mae_mm']:.3f}}} & "
            f"\\textbf{{{t['x_copy_last']:.3f}$\\times$}} & "
            f"{t['x_zero_delta']:.3f}$\\times$ \\\\",
        ]
    w("v1_headline", "\n".join(body))

    # ---- caption fragment: what was actually scored ------------------------
    meta = (f"Validation: {best['n_episodes']} episodes, "
            f"{num(best['n_chunks'])} chunks, seed 0.")
    if test_path.exists():
        t = json.loads(test_path.read_text())
        meta += (f" Test: {t['n_episodes']} episodes, {num(t['n_chunks'])} chunks, "
                 f"read once, on the validation-selected checkpoint only.")
    kept_txt = ", ".join("\\texttt{checkpoint-" + num(s) + "}" for s in sorted(keep))
    meta += (f" Selected: \\texttt{{checkpoint-{num(best['step'])}}};"
             f" retained: {kept_txt}.")
    w("v1_headline_meta", meta)

    # ---- what trains -------------------------------------------------------
    diag = RESULTS / "diagnostics" / "trainable_parameter_report.json"
    if diag.exists():
        d = json.loads(diag.read_text())
        vf = d.get("visual_freeze", {})
        tower = vf.get("tower_trainable_params", 0) + vf.get("tower_frozen_params", 0)
        w("v1_params", "\n".join([
            f"Vision blocks 0--19 & frozen & "
            f"{vf.get('tower_frozen_params', 0) / 1e6:.1f} \\\\",
            f"\\textbf{{Vision blocks 20--23}} & \\textbf{{trained}} & "
            f"\\textbf{{{vf.get('tower_trainable_params', 0) / 1e6:.1f}}} \\\\",
            f"Vision merger, patch/pos embed, deepstack & frozen & "
            f"{(tower - 24 * 12.6e6) / 1e6:.1f} \\\\",
            "Language model & frozen & 1{,}200.0 \\\\",
            f"Projector and action expert & trained & "
            f"{num(round((d['trainable_params'] - vf.get('tower_trainable_params', 0)) / 1e6, 1))} \\\\",
        ]))

    print(f"\nselected checkpoint-{best['step']} at {best['trans_mae_mm']:.3f} mm "
          f"({best['trans_mae_mm'] - E8_VAL['mm']:+.3f} mm vs the frozen-vision control)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
