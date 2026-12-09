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
    """(selected val row, test row or None) from an archive directory.

    THE SELECTED CHECKPOINT IS THE CHAIN'S, not the minimum of chunk MAE.
    `after_training_visual.sh` selects -- and reads test on -- the executed
    contact axis, recorded in `executor_selection_val.json`. Taking the chunk
    MAE minimum here put V2's and V3's VAL rows on checkpoint-20,000 while
    their TEST rows came from `test_selected.json`, i.e. checkpoint-18,000:
    one table, two different checkpoints per arm, on adjacent lines.
    """
    rows = json.loads((results / "checkpoints_val.json").read_text())
    best = min(rows, key=lambda r: r["trans_mae_mm"])

    sel_file = results / "executor_selection_val.json"
    if sel_file.exists():
        sel = json.loads(sel_file.read_text()).get("selected")
        if sel is not None:
            match = [r for r in rows if int(r["step"]) == int(sel)]
            if match:
                best = match[0]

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
    ap.add_argument("--v3", type=Path, default=Path("results/V3-visual-last12"))
    args = ap.parse_args()

    if not (args.v2 / "checkpoints_val.json").exists():
        print(f"no V2 archive at {args.v2} -- run v1_collect_results.py first",
              file=sys.stderr)
        return 1

    e8_val, e8_test = load_eval(E8_VAL_EVAL, "val"), load_eval(E8_TEST_EVAL, "test")
    v1_val, v1_test = arm_from_archive(args.v1)
    v2_val, v2_test = arm_from_archive(args.v2)
    # V3 may not exist yet on an older tree; every table degrades to the
    # three-arm form rather than failing.
    v3_val = v3_test = None
    if (args.v3 / "checkpoints_val.json").exists():
        v3_val, v3_test = arm_from_archive(args.v3)

    # ---- the depth series, val and test ----------------------------------
    body = [
        group("validation", GROUP_COLS_SERIES),
        fmt_row("depth 0 --- frozen vision (E8)", e8_val),
        fmt_row("depth 4 --- blocks 20--23 (V1)", v1_val),
        fmt_row("depth 8 --- blocks 16--23 (V2)", v2_val),
        *([fmt_row("depth 12 --- blocks 12--23 (V3)", v3_val)] if v3_val else []),
        "\\midrule",
        group("test, read once, on the validation-selected checkpoint",
              GROUP_COLS_SERIES),
        fmt_row("depth 0 --- frozen vision (E8)", e8_test),
        fmt_row("depth 4 --- blocks 20--23 (V1)", v1_test),
        fmt_row("depth 8 --- blocks 16--23 (V2)", v2_test),
        *([fmt_row("depth 12 --- blocks 12--23 (V3)", v3_test)] if v3_test else []),
    ]
    # NOTHING IS BOLD HERE ANY MORE. V2 was bolded as the winner; with V3
    # scored, every paired increment after depth 4 has an interval containing
    # zero (depth 4->8 -0.065 [-0.245,+0.120]; 8->12 +0.034 [-0.155,+0.235]).
    # Bolding one of three indistinguishable arms asserts a result the data
    # does not support.
    w("depth_series", "\n".join(body))

    # ---- reproduction fidelity across the series -------------------------
    body = [
        group("validation", GROUP_COLS_FIDELITY),
        fidelity_row("depth 0 (E8)", e8_val),
        fidelity_row("depth 4 (V1)", v1_val),
        fidelity_row("depth 8 (V2)", v2_val),
        *([fidelity_row("depth 12 (V3)", v3_val)] if v3_val else []),
        "\\midrule",
        group("test", GROUP_COLS_FIDELITY),
        fidelity_row("depth 0 (E8)", e8_test),
        fidelity_row("depth 4 (V1)", v1_test),
        fidelity_row("depth 8 (V2)", v2_test),
        *([fidelity_row("depth 12 (V3)", v3_test)] if v3_test else []),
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
    # Bold the SELECTED checkpoint, not chunk MAE's winner. They differ on V2
    # (18,000 selected vs 20,000 by chunk MAE), and bolding the latter marks a
    # row that was never carried to test as though it were the result.
    v2_sel_file = args.v2 / "executor_selection_val.json"
    if v2_sel_file.exists():
        v2_sel = json.loads(v2_sel_file.read_text()).get("selected")
        if v2_sel is not None:
            hit = [r for r in rows if int(r["step"]) == int(v2_sel)]
            if hit:
                best = hit[0]
                rest = [r for r in by_mm if int(r["step"]) != int(v2_sel)]
                second = rest[0] if rest else None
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
    # The SELECTED checkpoint is the chain's -- executed contact axis --
    # written to executor_selection_val.json. `best` here is chunk MAE's
    # winner, and on V3 the two disagree (20,000 vs 18,000). Quoting the wrong
    # one attributes a held-out score to a checkpoint that never produced it.
    def chain_sel(arm: Path) -> str | None:
        f = arm / "executor_selection_val.json"
        if not f.exists():
            return None
        return str(json.loads(f.read_text()).get("selected") or "") or None

    sels = []
    for tag, arm in (("V1", args.v1), ("V2", args.v2), ("V3", args.v3)):
        c = chain_sel(arm)
        if c:
            sels.append(f"{tag} \\texttt{{checkpoint-{num(int(c))}}}")
    if sels:
        meta += (" Selected on the executed contact axis: " + ", ".join(sels)
                 + ". Retained per arm: the top two by validation.")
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
        "depth 12 --- blocks 12--23 (V3)":
            "runs/eval/v3_visual_last12-checkpoint-18000-TEST/*/test/trajectory_tum/*v3*.json",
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
    arms_sel = [("depth 4 (V1)", args.v1), ("depth 8 (V2)", args.v2)]
    if v3_val:
        arms_sel.append(("depth 12 (V3)", args.v3))
    for label, arch in arms_sel:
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
        bold = name == "contact"
        lab = f"\\textbf{{{pretty}}}" if bold else pretty
        def cell(x):
            if x is None:
                return "---"
            t = f"{x[0]:.3f} ({x[1]:.1f}\\%)"
            return f"\\textbf{{{t}}}" if bold else t
        cells = [cell(spread.get(name, {}).get(lbl)) for lbl, _ in arms_sel]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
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

    param_rows = [
        "depth 0 --- frozen vision (E8) & 0 & 0\\,M \\\\",
        f"depth 4 --- blocks 20--23 (V1) & 4 & {trainable(args.v1)} \\\\",
        f"depth 8 --- blocks 16--23 (V2) & 8 & {trainable(args.v2)} \\\\",
    ]
    if v3_val:
        param_rows.append(
            f"depth 12 --- blocks 12--23 (V3) & 12 & {trainable(args.v3)} \\\\")
    w("depth_params", "\n".join(param_rows).rstrip().removesuffix("\\\\").rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
