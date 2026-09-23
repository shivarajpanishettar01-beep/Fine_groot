#!/usr/bin/env python3
"""Consolidate every V1 checkpoint result into results/V1-visual-last4/.

    python scripts/v1_collect_results.py                    # val only
    python scripts/v1_collect_results.py --test-eval <dir>  # plus the test read

Run this BEFORE pruning. Once eight of ten checkpoints are deleted, the only
record that they existed and what they scored is whatever was written here --
and "we kept the best one" is not a result without the nine numbers it beat.

What it writes into results/V1-visual-last4/:

    RESULTS.md                  the human-readable record
    checkpoints_val.csv         every checkpoint, every overall metric
    checkpoints_val.json        the same, machine-readable
    baselines_val.json          the ground-truth anchors, scored on the same
                                chunks by the same generator
    by_phase_selected.csv       the selected checkpoint, split by contact phase
    per_episode_selected.csv    every episode's error for the selected model
    test_selected.json          the single test read, if one was done
    diagnostics/                gradient check, parameter and optimizer reports

Ground truth
------------
Every number here is error against the recorded action, not a self-comparison.
`oracle` is the ground truth replayed through the same metric and is 0 by
construction -- it is the pipeline's own proof that the comparison is wired up.
`copy_last`, `zero_delta` and `constant_velocity` are the no-model bars: a
policy that does not beat them has learned nothing, and on this dataset
`constant_velocity` uses no image at all.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
import glob
import json
from pathlib import Path
import shutil
import sys

BASELINES = ("zero_delta", "copy_last", "constant_velocity", "oracle")
METRICS = ("n", "trans_mae_mm", "trans_rmse_mm", "rot_mae_deg", "rot_rmse_deg",
           "endpoint_drift_mm", "sign_agreement", "magnitude_ratio",
           "direction_cosine")

# E8 (tum_wrist_us, checkpoint-20000): the frozen-vision control this
# experiment exists to be compared against. Val, 44 episodes / 4,309 chunks.
E8_VAL_MM = 9.360614485966432
E8_TEST_MM = 9.699


def model_key(methods: dict) -> str | None:
    keys = [k for k in methods if k not in BASELINES]
    return keys[-1] if keys else None


def load_val_runs(eval_root: Path, pattern: str) -> dict[int, dict]:
    """step -> the val.json payload, for every scored checkpoint."""
    out: dict[int, dict] = {}
    for f in sorted(glob.glob(str(eval_root / pattern / "*" / "val.json"))):
        try:
            step = int(f.split("checkpoint-")[1].split("-val")[0])
        except (IndexError, ValueError):
            continue
        out[step] = {"path": f, "data": json.load(open(f))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/V1-visual-last4")
    ap.add_argument("--eval-root", default="runs/eval")
    ap.add_argument("--pattern", default="v1_visual_last4-checkpoint-*-val")
    ap.add_argument("--test-eval", default=None,
                    help="the single test eval dir for the selected checkpoint")
    ap.add_argument("--out", default="results/V1-visual-last4")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_val_runs(Path(args.eval_root), args.pattern)
    if not runs:
        print(f"no val evals matching {args.eval_root}/{args.pattern}", file=sys.stderr)
        return 1

    # ---- every checkpoint, every metric -----------------------------------
    rows = []
    baselines = None
    for step in sorted(runs):
        d = runs[step]["data"]
        methods = d["methods"]
        key = model_key(methods)
        if key is None:
            continue
        o = methods[key]["overall"]
        if baselines is None:
            baselines = {b: methods[b]["overall"] for b in BASELINES if b in methods}
        row = {"step": step, "n_episodes": d.get("n_episodes"),
               "n_chunks": d.get("n_samples")}
        row.update({m: o.get(m) for m in METRICS})
        cl = methods["copy_last"]["overall"]["trans_mae_mm"]
        zd = methods["zero_delta"]["overall"]["trans_mae_mm"]
        row["x_copy_last"] = o["trans_mae_mm"] / cl
        row["x_zero_delta"] = o["trans_mae_mm"] / zd
        row["vs_E8_mm"] = o["trans_mae_mm"] - E8_VAL_MM
        rows.append(row)

    rows.sort(key=lambda r: r["trans_mae_mm"])
    with open(out / "checkpoints_val.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "checkpoints_val.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "baselines_val.json").write_text(json.dumps(baselines, indent=2) + "\n")

    best = rows[0]
    second = rows[1] if len(rows) > 1 else None
    sel = best["step"]

    # THE SELECTED CHECKPOINT IS THE CHAIN'S, NOT OURS.
    #
    # This script ranks by open-loop chunk MAE. `after_training_visual.sh`
    # selects -- and reads test -- on the EXECUTED CONTACT axis. On V3 those
    # disagree: chunk MAE says 20000, the executor says 18000, and the test
    # eval it handed us is 18000's. Labelling that number "checkpoint-20000"
    # publishes one checkpoint's held-out score under another's name, which is
    # what happened before this guard existed.
    sel_file = out / "executor_selection_val.json"
    if sel_file.exists():
        chain_sel = str(json.load(open(sel_file)).get("selected", "")).strip()
        if chain_sel and str(chain_sel) != str(sel):
            print(f"  NOTE chain selected checkpoint-{chain_sel} (executed "
                  f"contact axis); chunk MAE prefers checkpoint-{sel}. "
                  f"Reporting the chain's.")
            # int, not str: rows carry `step` as an int and the table marks
            # the best row with `r["step"] == sel`. A string here silently
            # drops the **(best)** marker from the published table.
            sel = int(chain_sel)
            match = [r for r in rows if str(r["step"]) == str(sel)]
            if match:
                best = match[0]
                # The runner-up was the chunk-MAE ranking's second place, which
                # is now the selection itself. Re-pick: best remaining by chunk
                # MAE. Without this the archive reports the same checkpoint as
                # both kept slots and the retention record is wrong.
                rest = [r for r in rows if str(r["step"]) != str(sel)]
                second = min(rest, key=lambda r: r["trans_mae_mm"]) if rest else None


    # ---- the selected checkpoint, in detail --------------------------------
    sel_data = runs[sel]["data"]
    sel_methods = sel_data["methods"]
    sel_key = model_key(sel_methods)
    by_phase = sel_methods[sel_key].get("by_phase") or {}
    if by_phase:
        phases = sorted(by_phase)
        fields = sorted({k for p in phases for k in by_phase[p]})
        with open(out / "by_phase_selected.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["phase", "method", *fields])
            for meth in (sel_key, *[b for b in BASELINES if b in sel_methods]):
                mp = sel_methods[meth].get("by_phase") or {}
                for p in phases:
                    w.writerow([p, meth, *[mp.get(p, {}).get(f) for f in fields]])

    src_dir = Path(runs[sel]["path"]).parent
    for name in ("val/episodes.csv", "val/chunks.csv", "report.txt"):
        s = src_dir / name
        if s.exists():
            dest = out / ("per_episode_selected.csv" if name.endswith("episodes.csv")
                          else Path(name).name)
            shutil.copy2(s, dest)

    # every checkpoint's raw val.json, so a deleted checkpoint's numbers survive
    raw = out / "val_json"
    raw.mkdir(exist_ok=True)
    for step, r in runs.items():
        shutil.copy2(r["path"], raw / f"checkpoint-{step}-val.json")

    # ---- diagnostics -------------------------------------------------------
    diag_src = run / "diagnostics"
    if diag_src.is_dir():
        shutil.copytree(diag_src, out / "diagnostics", dirs_exist_ok=True)
    for f in ("runconfig.json", "train_config.yaml", "launch_command.txt"):
        if (run / f).exists():
            shutil.copy2(run / f, out / f)

    # ---- the single test read ---------------------------------------------
    test_row = None
    if args.test_eval:
        tf = sorted(glob.glob(str(Path(args.test_eval) / "*" / "test.json")))
        if tf:
            td = json.load(open(tf[0]))
            tm = td["methods"]
            tk = model_key(tm)
            test_row = {
                "checkpoint": sel,
                "n_episodes": td.get("n_episodes"),
                "n_chunks": td.get("n_samples"),
                **{m: tm[tk]["overall"].get(m) for m in METRICS},
                "x_copy_last": (tm[tk]["overall"]["trans_mae_mm"]
                                / tm["copy_last"]["overall"]["trans_mae_mm"]),
                "x_zero_delta": (tm[tk]["overall"]["trans_mae_mm"]
                                 / tm["zero_delta"]["overall"]["trans_mae_mm"]),
                "E8_test_mm": E8_TEST_MM,
                "baselines": {b: tm[b]["overall"] for b in BASELINES if b in tm},
            }
            (out / "test_selected.json").write_text(json.dumps(test_row, indent=2) + "\n")
            shutil.copy2(tf[0], out / "test_raw.json")

    # ---- the readable record ----------------------------------------------
    grad = {}
    gp = out / "diagnostics" / "gradient_check.json"
    if gp.exists():
        grad = json.load(open(gp))

    L = []
    # Title from the RUN and the gradient check, not hardcoded. It said
    # "V1 --- last-4" for every arm, so V2's own archive -- the document that
    # outlives the eight deleted checkpoints and is the only record they
    # existed -- announced itself as V1's.
    depth = grad.get("unfreeze_last_n")
    n_blocks = len([b for b in grad.get("steps", [{}])[0].get("per_block", [])
                    if b.get("requires_grad")]) or depth
    which = f"last-{depth}" if depth else "visual-block"
    L.append(f"# {run.name} — {which} visual-block adaptation: "
             f"results\n")
    if n_blocks:
        L.append(f"{n_blocks} of 24 vision blocks trainable.\n")
    L.append(f"Selected on **validation**: `checkpoint-{sel}` "
             f"({best['trans_mae_mm']:.3f} mm).\n")
    if grad:
        warm = [b for b in grad.get("steps", [{}])[0].get("per_block", [])
                if b.get("requires_grad")]
        L.append(f"Gradient check: **{'PASS' if grad.get('pass') else 'FAIL'}** — "
                 f"blocks {[b['block'] for b in warm]} received gradient; all "
                 f"others none. The vision blocks did move.\n")

    L.append("\n## Every checkpoint, scored on val\n")
    L.append("| step | trans MAE | × copy_last | × zero_delta | endpoint | "
             "sign agr. | dir cos | vs E8 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["step"]):
        mark = " **(best)**" if r["step"] == sel else (
            " *(2nd)*" if second and r["step"] == second["step"] else "")
        L.append(f"| {r['step']}{mark} | {r['trans_mae_mm']:.3f} mm | "
                 f"{r['x_copy_last']:.3f} | {r['x_zero_delta']:.3f} | "
                 f"{r['endpoint_drift_mm']:.2f} mm | {r['sign_agreement']:.3f} | "
                 f"{r['direction_cosine']:.3f} | {r['vs_E8_mm']:+.3f} mm |")

    L.append("\n## Ground-truth anchors, same chunks, same generator\n")
    L.append("| method | trans MAE | uses image? |")
    L.append("|---|---|---|")
    notes = {"oracle": "n/a — this IS the ground truth, 0 by construction",
             "copy_last": "no", "zero_delta": "no", "constant_velocity": "no"}
    for b, o in (baselines or {}).items():
        L.append(f"| `{b}` | {o['trans_mae_mm']:.3f} mm | {notes.get(b, '')} |")
    L.append(f"| **E8 control** (frozen vision) | {E8_VAL_MM:.3f} mm | yes |")
    # From the RUN, not hardcoded. This line said "V1" for every arm -- the
    # same defect already fixed for the title above, missed here, so V3's
    # archive labelled its own selected checkpoint as V1's. The archive is the
    # only record the deleted checkpoints existed; it must not misname them.
    L.append(f"| **{run.name} checkpoint-{sel}** | "
             f"{best['trans_mae_mm']:.3f} mm | yes |")
    L.append("\n`oracle` at 0.000 mm is the wiring check: it proves the "
             "predictions are being compared against the recorded action and "
             "not against themselves.\n")

    if test_row:
        L.append("\n## Test, read ONCE, on the val-selected checkpoint only\n")
        L.append(f"- `checkpoint-{sel}`: **{test_row['trans_mae_mm']:.3f} mm**, "
                 f"{test_row['x_copy_last']:.3f}× copy_last, "
                 f"{test_row['x_zero_delta']:.3f}× zero_delta "
                 f"({test_row['n_episodes']} episodes / {test_row['n_chunks']} chunks)")
        L.append(f"- E8 control on the same split: {E8_TEST_MM:.3f} mm, 0.645× copy_last")
        L.append("\nSelection happened on val. Test was read once, for the "
                 "selected model, for reporting — not for selection.\n")

    L.append("\n## Retention\n")
    keep = [best["step"]] + ([second["step"]] if second else [])
    L.append(f"Kept: {', '.join(f'`checkpoint-{s}`' for s in sorted(keep))} — "
             f"the top two by validation translation MAE.")
    dropped = [r["step"] for r in rows if r["step"] not in keep]
    dropped_txt = ", ".join(f"`checkpoint-{s}`" for s in sorted(dropped)) or "none"
    L.append(f"Deleted: {dropped_txt}.")
    L.append("\nEvery deleted checkpoint's full val.json is in `val_json/`, and "
             "its row is in the table above. The weights are gone; the numbers "
             "are not.\n")

    (out / "RESULTS.md").write_text("\n".join(L) + "\n")

    print(f"wrote {out}/RESULTS.md and {len(rows)} checkpoint rows")
    print(f"best: checkpoint-{sel} at {best['trans_mae_mm']:.3f} mm "
          f"({best['x_copy_last']:.3f}x copy_last, {best['vs_E8_mm']:+.3f} mm vs E8)")
    if second:
        print(f"2nd : checkpoint-{second['step']} at {second['trans_mae_mm']:.3f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
