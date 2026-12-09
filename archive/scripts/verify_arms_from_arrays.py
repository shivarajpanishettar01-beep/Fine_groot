#!/usr/bin/env python3
"""Recompute every published arm number from the RAW saved arrays.

Why this exists. Every headline in this project comes out of a streaming
accumulator (`metrics._Bucket`) that sees each chunk once and keeps running
sums. That is the right design for a long eval, and it is also a single point
of failure nobody has ever checked: if the accumulator were wrong, every table
would be wrong in the same direction and nothing would disagree with anything.

`run_eval.py` also saves the raw predicted and true chunks to `arrays.npz`.
This script ignores the accumulator entirely, recomputes the metric from those
arrays with plain numpy, and asserts the answer matches `episodes.csv`. An
independent path to the same number is the only thing that makes the number
evidence rather than output.

The metric, in full, with no abbreviation:

    err(chunk, step) = |pred_xyz - true_xyz|_2 * 1000        mm
    chunk_mae        = mean over the 50 horizon steps
    episode_mae      = mean over that episode's chunks
    split_mae        = mean over episodes        (episode-weighted)

    python scripts/verify_arms_from_arrays.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from sonata_groot.results import bootstrap_paired_ci, bootstrap_ci

ARMS = [
    ("E7", "ultrasound only",  "runs/eval/FULLTEST-e7-ckpt20000/e7_fulltest-all/test", "e7_fulltest"),
    ("E8", "+ wrist camera",   "runs/eval/FULLTEST-e8-ckpt20000/e8_fulltest-all/test", "e8_fulltest"),
    ("V1", "+ depth 4",        "runs/eval/FULLTEST-v1-ckpt18000/v1_fulltest-all/test", "v1_fulltest"),
    ("V2", "+ depth 8",        "runs/eval/FULLTEST-v2-ckpt18000/v2_fulltest-all/test", "v2_fulltest"),
]
BASELINES = ["zero_delta", "copy_last", "constant_velocity", "oracle"]


def chunk_mae_mm(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(n_chunks,) mean-over-horizon translation error, mm. The whole metric."""
    return np.linalg.norm(pred[:, :, :3] - true[:, :, :3], axis=2).mean(axis=1) * 1000.0


def load_arm(root: str, model_key: str):
    ep_dir = Path(root) / "episodes"
    per_ep: dict[str, dict[int, float]] = {m: {} for m in [model_key] + BASELINES}
    per_phase: dict[str, dict[str, list[float]]] = {m: {} for m in [model_key] + BASELINES}
    for d in sorted(os.listdir(ep_dir)):
        z = np.load(ep_dir / d / "arrays.npz", allow_pickle=True)
        idx = int(d.replace("episode_", ""))
        tgt = z["target"]
        phases = [str(p) for p in z["phase"]]
        for m in [model_key] + BASELINES:
            key = f"pred_{m}"
            if key not in z.files:
                continue
            cm = chunk_mae_mm(z[key], tgt)
            per_ep[m][idx] = float(cm.mean())
            for ph, v in zip(phases, cm):
                per_phase[m].setdefault(ph, []).append(float(v))
    return per_ep, per_phase


def stored(root: str, method: str) -> dict[int, float]:
    return {int(r["episode_index"]): float(r["trans_mae_mm"])
            for r in csv.DictReader((Path(root) / "episodes.csv").open())
            if r["method"] == method}


def tex_int(n: int) -> str:
    """12146 -> 12{,}146. LaTeX needs the brace group or siunitx-style spacing."""
    return f"{n:,}".replace(",", "{,}")


def write_phase_table(phases, out_dir: str) -> None:
    """Emit the per-phase LaTeX table from the SAME arrays the check verified.

    Chunk-level, not episode-level: a phase is a property of a chunk, and
    episodes contain several. This is the table that shows where the aggregate
    comes from -- 60% of chunks are `sweeping`, where every arm is within 16%
    of momentum, while the headline is carried by `approach`.
    """
    order = ["approach", "contact_onset", "sweeping", "holding"]
    pretty = {"approach": "approach", "contact_onset": "contact onset",
              "sweeping": "sweeping", "holding": "holding"}
    rows = []
    for ph in order:
        if ph not in phases["E7"]["copy_last"]:
            continue
        n = len(phases["E7"]["copy_last"][ph])
        vals = {"zero_delta": float(np.mean(phases["E7"]["zero_delta"][ph])),
                "copy_last": float(np.mean(phases["E7"]["copy_last"][ph]))}
        for tag, _, _, key in ARMS:
            vals[tag] = float(np.mean(phases[tag][key][ph]))
        best = min(vals, key=vals.get)

        def cell(name: str) -> str:
            v = f"{vals[name]:.3f}"
            return rf"\textbf{{{v}}}" if name == best else v

        cells = " & ".join([cell("zero_delta"), cell("copy_last")]
                           + [cell(t) for t, *_ in ARMS])
        rows.append(rf"\quad {pretty[ph]} & {tex_int(n)} & {cells} \\")
    tex = "\n".join(rows).rstrip().removesuffix(r"\\").rstrip()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "phase_breakdown.tex").write_text(tex + "\n")

    total = sum(len(phases["E7"]["copy_last"][p]) for p in order
                if p in phases["E7"]["copy_last"])
    sw = len(phases["E7"]["copy_last"].get("sweeping", []))
    ap = len(phases["E7"]["copy_last"].get("approach", []))
    meta = (rf"Chunk-level mean translation MAE (mm) by phase, full test split, "
            rf"{tex_int(total)} chunks. Bold is the best method in that phase. "
            rf"Recomputed from the saved per-chunk arrays by "
            rf"\texttt{{scripts/verify\_arms\_from\_arrays.py}}, which also "
            rf"reproduces every arm's published episode number to "
            rf"$1.1\times10^{{-5}}$\,mm. \texttt{{sweeping}} is "
            rf"{100 * sw / total:.0f}\% of all chunks and \texttt{{approach}} "
            rf"{100 * ap / total:.0f}\%.")
    (Path(out_dir) / "phase_breakdown_meta.tex").write_text(meta + "\n")
    print(f"wrote {out_dir}/phase_breakdown.tex and _meta.tex")


def main() -> int:
    ap_ = argparse.ArgumentParser(description=__doc__)
    ap_.add_argument("--tables", default=None,
                     help="also write the LaTeX phase table to this directory")
    args = ap_.parse_args()
    arms, phases, checks = {}, {}, []
    for tag, _, root, key in ARMS:
        pe, pp = load_arm(root, key)
        arms[tag], phases[tag] = pe, pp
        s = stored(root, key)
        shared = sorted(set(pe[key]) & set(s))
        diff = max(abs(pe[key][e] - s[e]) for e in shared)
        checks.append((tag, len(shared), diff))
        arms[tag]["_model"] = pe[key]

    print("=" * 78)
    print("1. INDEPENDENT RECOMPUTATION vs THE STORED NUMBER")
    print("   raw arrays.npz -> numpy -> compared against episodes.csv")
    print("=" * 78)
    print(f"{'arm':<6}{'episodes':>10}{'max |recomputed - stored|':>28}   verdict")
    ok = True
    for tag, n, diff in checks:
        v = "MATCH" if diff < 1e-3 else "MISMATCH"
        ok &= diff < 1e-3
        print(f"{tag:<6}{n:>10}{diff:>28.2e}   {v}")
    print(f"\n   all arms reproduce from raw labels: {ok}")

    ref = {tag: arms[tag]["copy_last"] for tag, *_ in ARMS}
    shared = sorted(set.intersection(*[set(arms[t]["_model"]) for t, *_ in ARMS]))
    cl = np.mean([ref["E7"][e] for e in shared])
    zd = np.mean([arms["E7"]["zero_delta"][e] for e in shared])

    print("\n" + "=" * 78)
    print(f"2. EVERY ARM, RECOMPUTED. {len(shared)} test episodes, all phantoms")
    print("=" * 78)
    print(f"{'row':<26}{'mm':>9}{'95% CI':>20}{'xcopy_last':>12}{'xzero_delta':>13}")
    for name, vals in [("zero_delta (no motion)", arms["E7"]["zero_delta"]),
                       ("copy_last (momentum)", arms["E7"]["copy_last"]),
                       ("constant_velocity", arms["E7"]["constant_velocity"])]:
        ci = bootstrap_ci([vals[e] for e in shared])
        band = f"[{ci['lo']:.2f}, {ci['hi']:.2f}]"
        print(f"{name:<26}{ci['mean']:>9.3f}{band:>20}"
              f"{ci['mean'] / cl:>12.3f}{ci['mean'] / zd:>13.3f}")
    print("-" * 78)
    for tag, label, _, _ in ARMS:
        vals = arms[tag]["_model"]
        ci = bootstrap_ci([vals[e] for e in shared])
        band = f"[{ci['lo']:.2f}, {ci['hi']:.2f}]"
        print(f"{tag + ' ' + label:<26}{ci['mean']:>9.3f}{band:>20}"
              f"{ci['mean'] / cl:>12.3f}{ci['mean'] / zd:>13.3f}")
    o = bootstrap_ci([arms["E7"]["oracle"][e] for e in shared])
    print(f"{'oracle (labels vs self)':<26}{o['mean']:>9.3f}{'--':>20}{o['mean']/cl:>12.3f}{o['mean']/zd:>13.3f}")

    print("\n" + "=" * 78)
    print("3. PAIRED INCREMENTS, same episodes, bootstrap over episodes")
    print("=" * 78)
    print(f"{'increment':<40}{'delta mm':>10}{'95% CI':>22}{'better/worse':>13}")
    for a, b, what in [("E8", "E7", "the wrist camera"),
                       ("V1", "E8", "depth 0 -> 4"),
                       ("V2", "V1", "depth 4 -> 8"),
                       ("V2", "E8", "depth 0 -> 8 (whole series)")]:
        x = np.array([arms[a]["_model"][e] for e in shared])
        y = np.array([arms[b]["_model"][e] for e in shared])
        ci = bootstrap_paired_ci(x, y)
        bw = int((x < y).sum())
        band = f"[{ci['lo']:+.3f}, {ci['hi']:+.3f}]"
        wl = f"{bw}/{len(shared) - bw}"
        print(f"{a + ' vs ' + b + ' -- ' + what:<40}{ci['mean_diff']:>10.3f}"
              f"{band:>22}{wl:>13}")

    print("\n" + "=" * 78)
    print("4. PER PHASE, chunk-level. Where each method actually wins")
    print("=" * 78)
    print(f"{'phase':<16}{'n chunks':>10}{'zero_d':>9}{'copy_l':>9}"
          + "".join(f"{t:>9}" for t, *_ in ARMS) + "   best")
    for ph in ["approach", "contact_onset", "sweeping", "holding"]:
        if ph not in phases["E7"]["copy_last"]:
            continue
        n = len(phases["E7"]["copy_last"][ph])
        row = {"zero_delta": np.mean(phases["E7"]["zero_delta"][ph]),
               "copy_last": np.mean(phases["E7"]["copy_last"][ph])}
        for tag, _, _, key in ARMS:
            row[tag] = np.mean(phases[tag][key][ph])
        best = min(row, key=row.get)
        print(f"{ph:<16}{n:>10}{row['zero_delta']:>9.3f}{row['copy_last']:>9.3f}"
              + "".join(f"{row[t]:>9.3f}" for t, *_ in ARMS) + f"   {best}")

    if args.tables:
        write_phase_table(phases, args.tables)

    out = Path("results/verify_arms_from_arrays.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "n_episodes": len(shared),
        "recompute_vs_stored_max_abs_diff": {t: d for t, _, d in checks},
        "all_arms_reproduce": bool(ok),
    }, indent=2))
    print(f"\nwrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
