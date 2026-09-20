#!/usr/bin/env python3
"""Emit the visual-adaptation-DEPTH-SERIES LaTeX tables into paper/tables/.

    python scripts/make_v2_tables.py

`make_v1_tables.py` writes V1 against its frozen control, which is the right
table for a two-arm comparison and is left exactly as it is. This adds the
tables that only exist once there is a THIRD depth:

    depth_series.tex        frozen / last-4 / last-8, val and test
    depth_series_meta.tex   what was scored, as a caption fragment
    depth_fidelity.tex      the reproduction diagnostics across the series
    v2_checkpoints.tex      every V2 checkpoint's val score

`depth_fidelity` is the one worth having. Translation MAE is a distance and it
is dominated by the far end of a 50-step chunk; it cannot say whether the
policy reproduces the SHAPE of a motion. Three columns that can:

    rot MAE            rotation is never normalised by the processor, so it is
                       the channel with no per-step protection (Sec. 8.1)
    magnitude_ratio    1.000 is correct travel; below it is under-travel, and
                       E8 sits at 0.868
    direction_cosine   agreement with the true direction of motion, where
                       `copy_last` reaches 0.808 without seeing an image at all

A depth that improves the distance while leaving these three unmoved has bought
a better extrapolator, not a better reproduction of the demonstrated action.
Reading that off the headline number alone is not possible, which is why this
table exists.

Reads the ARCHIVES (`results/<run>/`) written before pruning, never the run
directories, so it keeps working after eight of ten checkpoints are deleted.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

TABLES = Path("paper/tables")

# The frozen-vision control. Read from its own eval on disk rather than
# transcribed, because a transcribed baseline is how a table drifts from the
# run it claims to describe.
E8_VAL_EVAL = Path("runs/eval/tum_wrist_us-checkpoint-20000-val")
E8_TEST_EVAL = Path("runs/eval/TEST-e8-wrist-us-ckpt20000")
E8_METHOD_HINT = ("e8", "tum_wrist_us")


def w(name: str, body: str) -> None:
    """Write a table fragment WITHOUT a trailing row separator.

    main.tex supplies the final `\\\\` after `\\inputtable{...}`; a second one
    here opens an empty row and LaTeX reports `Misplaced \\noalign` on the
    following `\\bottomrule`. Every fragment in paper/tables/ follows this.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    body = body.rstrip()
    if body.endswith("\\\\"):
        body = body[:-2].rstrip()
    (TABLES / f"{name}.tex").write_text(body + "\n")
    print(f"  wrote tables/{name}.tex")


def num(x: float) -> str:
    return f"{x:,}".replace(",", "{,}")


def load_eval(root: Path, split: str) -> dict | None:
    """The model row of an eval, plus its baselines, or None if absent."""
    hits = sorted(root.glob(f"*/{split}.json"))
    if not hits:
        return None
    doc = json.loads(hits[0].read_text())
    methods = doc["methods"]
    model = next(
        (k for k in methods
         if not k.startswith(("zero_delta", "copy_last", "constant_velocity", "oracle"))),
        None,
    )
    if model is None:
        return None
    out = dict(methods[model]["overall"])
    out["method"] = model
    out["n_episodes"] = doc.get("n_episodes")
    out["n_chunks"] = doc.get("n_samples")
    for b in ("zero_delta", "copy_last"):
        if b in methods:
            out[f"x_{b}"] = out["trans_mae_mm"] / methods[b]["overall"]["trans_mae_mm"]
    return out


def arm_from_archive(results: Path) -> tuple[dict, dict | None]:
    """(selected val row, test row or None) from an archive directory."""
    rows = json.loads((results / "checkpoints_val.json").read_text())
    best = min(rows, key=lambda r: r["trans_mae_mm"])
    test_path = results / "test_selected.json"
    test = json.loads(test_path.read_text()) if test_path.exists() else None
    return best, test


GROUP_COLS_SERIES = 3
GROUP_COLS_FIDELITY = 4
"""Empty cells after a group label.

The grouping rows are `\\emph{label} & & & \\\\`, following arms.tex, NOT
`\\multicolumn`. A fragment reaching the tabular through `\\input` cannot begin a
row with `\\multicolumn`: the alignment scanner has already opened the cell by
then and TeX reports `Misplaced \\omit`. The first draft of this file did, and
the build failed on line 1 of depth_series.tex.
"""


def group(label: str, cols: int) -> str:
    return f"\\emph{{{label}}} " + "& " * cols + "\\\\"


def fmt_row(label: str, r: dict | None, bold: bool = False) -> str:
    if r is None:
        return f"\\quad {label} & --- & --- & --- \\\\"
    mm = r["trans_mae_mm"]
    xcl = r.get("x_copy_last", float("nan"))
    xzd = r.get("x_zero_delta", r.get("x_zero_delta", float("nan")))
    cells = [f"{mm:.3f}", f"{xcl:.3f}$\\times$", f"{xzd:.3f}$\\times$"]
    if bold:
        label = f"\\textbf{{{label}}}"
        cells = [f"\\textbf{{{c}}}" for c in cells]
    return f"\\quad {label} & " + " & ".join(cells) + " \\\\"


def fidelity_row(label: str, r: dict | None, bold: bool = False) -> str:
    if r is None:
        return f"\\quad {label} & --- & --- & --- & --- \\\\"
    cells = [
        f"{r['trans_mae_mm']:.3f}",
        f"{r['rot_mae_deg']:.3f}",
        f"{r['magnitude_ratio']:.3f}",
        f"{r['direction_cosine']:.3f}",
    ]
    if bold:
        label = f"\\textbf{{{label}}}"
        cells = [f"\\textbf{{{c}}}" for c in cells]
    return f"\\quad {label} & " + " & ".join(cells) + " \\\\"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, default=Path("results/V1-visual-last4"))
    ap.add_argument("--v2", type=Path, default=Path("results/V2-visual-last8"))
    args = ap.parse_args()

    if not (args.v2 / "checkpoints_val.json").exists():
        print(f"no V2 archive at {args.v2} -- run v1_collect_results.py first",
              file=sys.stderr)
        return 1

    e8_val, e8_test = load_eval(E8_VAL_EVAL, "val"), load_eval(E8_TEST_EVAL, "test")
    v1_val, v1_test = arm_from_archive(args.v1)
    v2_val, v2_test = arm_from_archive(args.v2)

    # ---- the depth series, val and test ----------------------------------
    body = [
        group("validation", GROUP_COLS_SERIES),
        fmt_row("depth 0 --- frozen vision (E8)", e8_val),
        fmt_row("depth 4 --- blocks 20--23 (V1)", v1_val),
        fmt_row("depth 8 --- blocks 16--23 (V2)", v2_val, bold=True),
        "\\midrule",
        group("test, read once, on the validation-selected checkpoint",
              GROUP_COLS_SERIES),
        fmt_row("depth 0 --- frozen vision (E8)", e8_test),
        fmt_row("depth 4 --- blocks 20--23 (V1)", v1_test),
        fmt_row("depth 8 --- blocks 16--23 (V2)", v2_test, bold=True),
    ]
    w("depth_series", "\n".join(body))

    # ---- reproduction fidelity across the series -------------------------
    body = [
        group("validation", GROUP_COLS_FIDELITY),
        fidelity_row("depth 0 (E8)", e8_val),
        fidelity_row("depth 4 (V1)", v1_val),
        fidelity_row("depth 8 (V2)", v2_val, bold=True),
        "\\midrule",
        group("test", GROUP_COLS_FIDELITY),
        fidelity_row("depth 0 (E8)", e8_test),
        fidelity_row("depth 4 (V1)", v1_test),
        fidelity_row("depth 8 (V2)", v2_test, bold=True),
        "\\midrule",

    ]
    # copy_last's own fidelity row, as the bar that sees pose history
    cl = None
    hits = sorted(E8_TEST_EVAL.glob("*/test.json"))
    if hits:
        m = json.loads(hits[0].read_text())["methods"]
        if "copy_last" in m:
            cl = m["copy_last"]["overall"]
    body = [b for b in body if b]
    if cl:
        body.append(fidelity_row("\\texttt{copy\\_last}, test (privileged)", cl))
    w("depth_fidelity", "\n".join(body))

    # ---- every V2 checkpoint ---------------------------------------------
    rows = json.loads((args.v2 / "checkpoints_val.json").read_text())
    by_mm = sorted(rows, key=lambda r: r["trans_mae_mm"])
    best, second = by_mm[0], (by_mm[1] if len(by_mm) > 1 else None)
    lines = []
    for r in sorted(rows, key=lambda r: r["step"]):
        step, mm = num(r["step"]), r["trans_mae_mm"]
        xcl, xzd, sa = r["x_copy_last"], r["x_zero_delta"], r["sign_agreement"]
        if r["step"] == best["step"]:
            lines.append(f"\\textbf{{{step}}} & \\textbf{{{mm:.3f}}} & "
                         f"\\textbf{{{xcl:.3f}$\\times$}} & {xzd:.3f}$\\times$ & {sa:.3f} \\\\")
        elif second and r["step"] == second["step"]:
            lines.append(f"\\underline{{{step}}} & \\underline{{{mm:.3f}}} & "
                         f"{xcl:.3f}$\\times$ & {xzd:.3f}$\\times$ & {sa:.3f} \\\\")
        else:
            lines.append(f"{step} & {mm:.3f} & {xcl:.3f}$\\times$ & "
                         f"{xzd:.3f}$\\times$ & {sa:.3f} \\\\")
    w("v2_checkpoints", "\n".join(lines))

    # ---- caption fragment -------------------------------------------------
    keep = sorted({best["step"]} | ({second["step"]} if second else set()))
    meta = (f"Validation: {v2_val['n_episodes']} episodes, "
            f"{num(v2_val['n_chunks'])} chunks, seed 0.")
    if v2_test:
        meta += (f" Test: {v2_test['n_episodes']} episodes, "
                 f"{num(v2_test['n_chunks'])} chunks, read once, on the "
                 f"validation-selected checkpoint only.")
    meta += (f" V2 selected: \\texttt{{checkpoint-{num(best['step'])}}}; retained: "
             + ", ".join("\\texttt{checkpoint-" + num(s) + "}" for s in keep) + ".")
    w("depth_series_meta", meta)

    # ---- what the CONTROLLER executes -------------------------------------
    # The metric that now selects. Read from the trajectory replays rather
    # than recomputed, so the table cannot drift from the runs it names.
    def traj(pat: str) -> dict | None:
        import glob as _g
        hits = [h for h in _g.glob(pat) if "blended" not in h]
        return json.loads(Path(hits[0]).read_text()) if hits else None

    TRAJ = {
        "\\texttt{oracle} --- ground truth (floor)":
            "runs/eval/v2_visual_last8-checkpoint-20000-TEST/*/test/trajectory_tum/*oracle*.json",
        "\\texttt{zero\\_delta} (no motion)":
            "runs/eval/v2_visual_last8-checkpoint-20000-TEST/*/test/trajectory_tum/*zero_delta*.json",
        "\\texttt{copy\\_last} (momentum)":
            "runs/eval/v2_visual_last8-checkpoint-20000-TEST/*/test/trajectory_tum/*copy_last*.json",
        "depth 0 --- frozen vision (E8)":
            "runs/eval/TEST-e8-wrist-us-ckpt20000/*/test/trajectory_tum/*e8*.json",
        "depth 4 --- blocks 20--23 (V1)":
            "runs/eval/v1_visual_last4-checkpoint-18000-TEST/*/test/trajectory_tum/*v1*.json",
        "depth 8 --- blocks 16--23 (V2)":
            "runs/eval/v2_visual_last8-checkpoint-18000-TEST/*/test/trajectory_tum/*v2*.json",
    }
    lines = []
    for label, pat in TRAJ.items():
        d = traj(pat)
        if d is None:
            lines.append(f"{label} & --- & --- & --- \\\\")
            continue
        lines.append(
            f"{label} & {d['executed_error_mm_mean']:.3f} & "
            f"{d['executed_inplane_mm_mean']:.3f} & "
            f"{d['executed_contact_mm_mean']:.3f} \\\\")
    w("depth_executor", "\n".join(lines))

    # ---- which checkpoint each axis selects, and how much each one
    # ---- discriminates at all --------------------------------------------
    AXES = (("contact", "contact_mm", "Contact"),
            ("executed", "executed_mm", "Executed (3D)"),
            ("inplane", "inplane_mm", "In-plane"),
            ("open-loop", "open_loop_mm", "Chunk MAE"))

    sel_rows, spread = [], {}
    for label, arch in (("depth 4 (V1)", args.v1), ("depth 8 (V2)", args.v2)):
        f = arch / "executor_selection_val.json"
        if not f.exists():
            sel_rows.append(f"{label} & --- & --- & --- & --- \\\\")
            continue
        d = json.loads(f.read_text())
        picks = d.get("selected_by") or {}
        cells = []
        for name, _, _ in AXES:
            step = picks.get(name)
            txt = f"\\texttt{{{num(step)}}}" if step else "---"
            # Bold the SELECTING axis, not every axis that happens to agree
            # with it -- on V1 three of four agree and bolding all three would
            # read as though three metrics were deciding.
            if name == "contact":
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        sel_rows.append(f"{label} & " + " & ".join(cells) + " \\\\")

        ck = d["checkpoints"]
        for name, field, _ in AXES:
            vals = [r[field] for r in ck if r.get(field) is not None]
            if vals:
                lo = min(vals)
                spread.setdefault(name, {})[label] = (max(vals) - lo,
                                                      100 * (max(vals) - lo) / lo)
    w("executor_selection", "\n".join(sel_rows))

    lines = []
    for name, _, pretty in AXES:
        v1 = spread.get(name, {}).get("depth 4 (V1)")
        v2 = spread.get(name, {}).get("depth 8 (V2)")
        bold = name == "contact"
        lab = f"\\textbf{{{pretty}}}" if bold else pretty
        def cell(x):
            if x is None:
                return "---"
            t = f"{x[0]:.3f} ({x[1]:.1f}\\%)"
            return f"\\textbf{{{t}}}" if bold else t
        lines.append(f"{lab} & {cell(v1)} & {cell(v2)} \\\\")
    w("selection_spread", "\n".join(lines))

    # ---- trainable parameters across the series ---------------------------
    def trainable(results: Path) -> str:
        """Trainable parameters IN THE VISION TOWER, not in the whole model.

        The report's top-level `trainable_params` is 1{,}469.5\,M for every arm
        in this series -- it counts the action head, which trains in all of
        them -- so quoting it would make the depths look identical. The number
        this table is about lives under `by_module`, keyed on the vision
        module path.
        """
        d = results / "diagnostics" / "trainable_parameter_report.json"
        if not d.exists():
            return "---"
        rep = json.loads(d.read_text())
        total = sum(v["trainable"] for k, v in (rep.get("by_module") or {}).items()
                    if "visual" in k)
        return f"{total / 1e6:.1f}\\,M" if total else "---"

    w("depth_params", "\n".join([
        "depth 0 --- frozen vision (E8) & 0 & 0\\,M \\\\",
        f"depth 4 --- blocks 20--23 (V1) & 4 & {trainable(args.v1)} \\\\",
        f"\\textbf{{depth 8 --- blocks 16--23 (V2)}} & \\textbf{{8}} & "
        f"\\textbf{{{trainable(args.v2)}}} \\\\",
    ]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
