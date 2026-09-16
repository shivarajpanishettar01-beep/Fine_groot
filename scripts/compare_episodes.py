#!/usr/bin/env python3
"""Paired per-episode comparison of two scored runs, with a per-axis split.

    python scripts/compare_episodes.py \
        --a runs/eval/e9_wrist_us_stagenorm-checkpoint-20000-val --a-name E9 \
        --b runs/eval/tum_wrist_us-checkpoint-20000-val          --b-name E8 \
        --split val --out results/e9_vs_e8

Why paired and not aggregate
----------------------------
An aggregate mean is one number over a set of episodes that differ enormously
in difficulty: on TUM the chunk-weighted and unweighted means differ by 52%, so
an aggregate can move because the hard episodes got longer rather than because
the policy got better. Pairing over the SAME episode index removes that, and
the sign test that follows is then about the policy rather than the mix.

Per-axis is recomputed from arrays.npz rather than read from episodes.csv,
because runs scored before `results.py` grew those columns do not have them --
E8 is one such run. Recomputing keeps the two arms comparable, which is the
whole point of a control.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sonata_groot import trajectory as T   # noqa: E402


def _split_dir(run_dir: Path, split: str) -> Path:
    """Runs nest one level under a model-name directory."""
    direct = run_dir / split
    if (direct / "episodes.csv").exists():
        return direct
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and (child / split / "episodes.csv").exists():
            return child / split
    raise SystemExit(f"no {split}/episodes.csv under {run_dir}")


def _model_method(split_dir: Path) -> str:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    baselines = {"zero_delta", "copy_last", "constant_velocity", "oracle"}
    learned = [m for m in manifest["methods"] if m not in baselines]
    assert len(learned) == 1, f"expected one learned method, got {learned}"
    return learned[0]


def load(run_dir: Path, split: str) -> dict:
    sd = _split_dir(Path(run_dir), split)
    method = _model_method(sd)
    rows = {}
    with (sd / "episodes.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["method"] != method:
                continue
            rows[int(r["episode_index"])] = {
                "trans_mae_mm": float(r["trans_mae_mm"]),
                "n_chunks": int(r["n_chunks"]),
                "sub_task": r.get("sub_task", ""),
            }
    # baselines, for the ratio each arm is measured against
    base = {}
    with (sd / "episodes.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "copy_last":
                base[int(r["episode_index"])] = float(r["trans_mae_mm"])

    # per-axis, recomputed so both arms have it
    for ep in list(rows):
        try:
            tm = T.map_episode(sd, ep, method=method)
            e = T.endpoint_errors(tm.truth_mm, tm.pred_mm)
            rows[ep]["inplane_mm"] = float(np.mean(e["in_plane_mm"]))
            rows[ep]["contact_mm"] = float(np.mean(e["contact_mm"]))
            rows[ep]["contact_signed_mm"] = float(np.mean(e["contact_signed_mm"]))
        except Exception:
            rows[ep]["inplane_mm"] = rows[ep]["contact_mm"] = float("nan")
            rows[ep]["contact_signed_mm"] = float("nan")
    return {"split_dir": str(sd), "method": method, "episodes": rows,
            "copy_last": base}


def wilcoxon(d: np.ndarray) -> dict:
    """Signed-rank, exact-ish via normal approximation. No scipy dependency."""
    d = d[d != 0]
    n = d.size
    if n < 6:
        return {"n": int(n), "p": float("nan"), "note": "too few non-ties"}
    order = np.argsort(np.abs(d))
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    # average ranks over ties in |d|
    a = np.abs(d)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    w_plus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_plus - mu) / sigma if sigma else 0.0
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2.0))
    return {"n": int(n), "W_plus": float(w_plus), "z": float(z), "p": float(p)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path, help="the new arm")
    ap.add_argument("--b", required=True, type=Path, help="the control")
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    A_, B_ = load(args.a, args.split), load(args.b, args.split)
    shared = sorted(set(A_["episodes"]) & set(B_["episodes"]))
    assert shared, "the two runs share no episodes -- are they the same split?"

    a = np.array([A_["episodes"][e]["trans_mae_mm"] for e in shared])
    b = np.array([B_["episodes"][e]["trans_mae_mm"] for e in shared])
    w = np.array([A_["episodes"][e]["n_chunks"] for e in shared], dtype=float)
    cl = np.array([A_["copy_last"].get(e, np.nan) for e in shared])
    diff = b - a                                  # positive = A better

    rows = []
    for i, e in enumerate(shared):
        rows.append({
            "episode_index": e,
            "sub_task": A_["episodes"][e]["sub_task"],
            "n_chunks": int(w[i]),
            f"{args.a_name}_mm": round(float(a[i]), 4),
            f"{args.b_name}_mm": round(float(b[i]), 4),
            "delta_mm": round(float(diff[i]), 4),
            "copy_last_mm": round(float(cl[i]), 4) if np.isfinite(cl[i]) else None,
            f"{args.a_name}_inplane_mm": round(A_["episodes"][e]["inplane_mm"], 4),
            f"{args.a_name}_contact_mm": round(A_["episodes"][e]["contact_mm"], 4),
            f"{args.b_name}_inplane_mm": round(B_["episodes"][e]["inplane_mm"], 4),
            f"{args.b_name}_contact_mm": round(B_["episodes"][e]["contact_mm"], 4),
        })
    rows.sort(key=lambda r: r["delta_mm"])

    ai = np.array([A_["episodes"][e]["inplane_mm"] for e in shared])
    ac = np.array([A_["episodes"][e]["contact_mm"] for e in shared])
    bi = np.array([B_["episodes"][e]["inplane_mm"] for e in shared])
    bc = np.array([B_["episodes"][e]["contact_mm"] for e in shared])

    record = {
        "a_name": args.a_name, "b_name": args.b_name, "split": args.split,
        "a_dir": A_["split_dir"], "b_dir": B_["split_dir"],
        "n_episodes": len(shared),
        "n_chunks": int(w.sum()),
        f"{args.a_name}_mean_mm": float(a.mean()),
        f"{args.b_name}_mean_mm": float(b.mean()),
        f"{args.a_name}_chunkweighted_mm": float((a * w).sum() / w.sum()),
        f"{args.b_name}_chunkweighted_mm": float((b * w).sum() / w.sum()),
        f"{args.a_name}_median_mm": float(np.median(a)),
        f"{args.b_name}_median_mm": float(np.median(b)),
        f"{args.a_name}_x_copy_last": float(np.nanmean(a / cl)),
        f"{args.b_name}_x_copy_last": float(np.nanmean(b / cl)),
        "wins_for_a": int((diff > 0).sum()),
        "losses_for_a": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "median_delta_mm": float(np.median(diff)),
        "wilcoxon": wilcoxon(diff),
        "per_axis": {
            args.a_name: {"inplane_mm": float(np.nanmean(ai)),
                          "contact_mm": float(np.nanmean(ac)),
                          "contact_over_inplane": float(np.nanmean(ac) / np.nanmean(ai))},
            args.b_name: {"inplane_mm": float(np.nanmean(bi)),
                          "contact_mm": float(np.nanmean(bc)),
                          "contact_over_inplane": float(np.nanmean(bc) / np.nanmean(bi))},
        },
        "worst_episode_for_a": rows[0] if rows else None,
        "best_episode_for_a": rows[-1] if rows else None,
        "episodes": rows,
    }

    out = args.out or Path("results") / f"{args.a_name}_vs_{args.b_name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "episode_comparison.json").write_text(json.dumps(record, indent=2))
    with (out / "episode_comparison.csv").open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)

    n = args.a_name
    m = args.b_name
    print(f"{len(shared)} paired episodes, {int(w.sum())} chunks, split={args.split}")
    print(f"  {n:>6} {a.mean():8.3f} mm   {m:>6} {b.mean():8.3f} mm   "
          f"(chunk-weighted {record[n+'_chunkweighted_mm']:.3f} vs "
          f"{record[m+'_chunkweighted_mm']:.3f})")
    print(f"  x copy_last: {n} {record[n+'_x_copy_last']:.3f}   "
          f"{m} {record[m+'_x_copy_last']:.3f}")
    print(f"  {n} better on {record['wins_for_a']}, worse on {record['losses_for_a']}"
          f"   median delta {record['median_delta_mm']:+.3f} mm"
          f"   Wilcoxon p={record['wilcoxon'].get('p', float('nan')):.3g}")
    pa, pb = record["per_axis"][n], record["per_axis"][m]
    print(f"  per-axis  {n}: in-plane {pa['inplane_mm']:.3f} contact {pa['contact_mm']:.3f} "
          f"({pa['contact_over_inplane']:.2f}x)")
    print(f"            {m}: in-plane {pb['inplane_mm']:.3f} contact {pb['contact_mm']:.3f} "
          f"({pb['contact_over_inplane']:.2f}x)")
    print(f"\nwrote {out}/episode_comparison.{{json,csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
