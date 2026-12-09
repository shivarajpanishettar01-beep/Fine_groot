#!/usr/bin/env python3
"""Does refusing the model's near field help? Splice a baseline into it and score.

    python scripts/eval_near_field_blend.py \
        --eval runs/eval/v2_visual_last8-checkpoint-20000-TEST --split test

The measured near-field deficit (docs/EVAL_PITFALLS.md §7) is that the policy
loses to `copy_last` on translation until step 14 and to `zero_delta` on
ROTATION until step 7 -- worse, on rotation, than assuming the probe does not
turn at all. Both are properties of the output representation rather than of
the visual features, so no training run removes them. This asks the cheap
question instead: what does it cost to simply not consume those steps?

The splice
----------
For a cut at step N, steps 1..N come from a baseline and N+1..50 from the
model. Translation and rotation are cut independently, because the deficits
have different depths and different fallbacks -- momentum is the right stand-in
for translation and is WRONG for rotation, where holding still beats it.

Two joins, and the difference between them is the point:

`hard`        take the baseline's first N rows and the model's last 50-N as
              they are. A reference-relative chunk is expressed against the
              chunk start, so both halves are already in the same frame -- but
              nothing makes row N+1 continue from row N, and the path jumps.

`continuous`  rigidly move the model's tail so it starts where the baseline's
              row N ended: translations shifted by the offset at the join,
              rotations composed through `R_fb[N] @ R_model[N]^-1`. This is
              what a controller splicing two plans would do, and it preserves
              the model's SHAPE, which is the part worth keeping.

Scoring is against the same ground truth, over the same chunks, with the same
metrics as every other table in this project. Reads the saved arrays only: no
GPU, no model, no re-inference.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

from sonata_groot import actions as A
from sonata_groot import metrics as M

BASELINES = ("zero_delta", "copy_last", "constant_velocity", "oracle")


def load_chunks(eval_root: Path, split: str) -> tuple[dict[str, np.ndarray], str]:
    """Stack every episode's chunks into (N, 50, 9) arrays, keyed by method."""
    files = sorted(glob.glob(str(eval_root / "*" / split / "episodes" / "*" / "arrays.npz")))
    if not files:
        raise SystemExit(
            f"no arrays.npz under {eval_root}/*/{split}/episodes/. The eval must "
            f"have been run without --no-arrays."
        )
    acc: dict[str, list[np.ndarray]] = {}
    for f in files:
        a = np.load(f)
        for k in a.files:
            if k.startswith("pred_") or k == "target":
                acc.setdefault(k, []).append(np.asarray(a[k], dtype=np.float64))
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    model = next(k for k in out
                 if k.startswith("pred_") and k[5:] not in BASELINES)
    return out, model


def splice(
    model: np.ndarray,
    fallback: np.ndarray,
    n_trans: int,
    n_rot: int,
    *,
    continuous: bool,
    rot_fallback: np.ndarray | None = None,
) -> np.ndarray:
    """(N, H, 9) blended chunk. Steps 1..n come from the fallback.

    `n_trans` and `n_rot` are independent: the translation deficit runs to a
    different depth than the rotation one, and they want different stand-ins.
    """
    out = model.copy()
    rot_fb = fallback if rot_fallback is None else rot_fallback

    if n_trans > 0:
        out[:, :n_trans, 0:3] = fallback[:, :n_trans, 0:3]
        if continuous:
            # Rigidly shift the model's tail to continue from the join, which
            # keeps the model's shape and only moves where it starts.
            offset = fallback[:, n_trans - 1, 0:3] - model[:, n_trans - 1, 0:3]
            out[:, n_trans:, 0:3] = model[:, n_trans:, 0:3] + offset[:, None, :]

    if n_rot > 0:
        out[:, :n_rot, 3:9] = rot_fb[:, :n_rot, 3:9]
        if continuous:
            r_fb = A.rot6d_to_matrix(rot_fb[:, n_rot - 1, 3:9])
            r_md = A.rot6d_to_matrix(model[:, n_rot - 1, 3:9])
            # R_join = R_fb[n] @ R_model[n]^-1, applied to every later step.
            r_join = np.einsum("nij,nkj->nik", r_fb, r_md)
            r_tail = A.rot6d_to_matrix(
                model[:, n_rot:, 3:9].reshape(-1, 6)
            ).reshape(model.shape[0], -1, 3, 3)
            out[:, n_rot:, 3:9] = A.matrix_to_rot6d(
                np.einsum("nij,nhjk->nhik", r_join, r_tail).reshape(-1, 3, 3)
            ).reshape(model.shape[0], -1, 6)
    return out


def score(pred: np.ndarray, target: np.ndarray) -> dict:
    """Chunk-weighted MAE, and the per-step curves, exactly as run_eval does."""
    t = np.stack([M.translation_error_mm(p, g) for p, g in zip(pred, target)])
    r = np.stack([M.rotation_error_deg(p, g) for p, g in zip(pred, target)])
    return {
        "trans_mae_mm": float(t.mean()),
        "rot_mae_deg": float(r.mean()),
        "endpoint_mm": float(t[:, -1].mean()),
        "trans_per_step": t.mean(axis=0).tolist(),
        "rot_per_step": r.mean(axis=0).tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--trans-cuts", type=int, nargs="*",
                    default=[0, 2, 5, 8, 10, 14, 20])
    ap.add_argument("--rot-cuts", type=int, nargs="*",
                    default=[0, 2, 5, 7, 10, 15, 20])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    arrays, model_key = load_chunks(args.eval, args.split)
    target = arrays["target"]
    model = arrays[model_key]
    cl = arrays["pred_copy_last"]
    zd = arrays["pred_zero_delta"]
    n = target.shape[0]
    print(f"{n} chunks, horizon {target.shape[1]}, model {model_key[5:]}\n")

    base = score(model, target)
    print(f"{'BASELINES':<34}{'trans mm':>10}{'rot deg':>10}")
    for nm, arr in (("model, unmodified", model),
                    ("copy_last", cl), ("zero_delta", zd)):
        s = score(arr, target)
        print(f"  {nm:<32}{s['trans_mae_mm']:>10.3f}{s['rot_mae_deg']:>10.3f}")

    report = {"n_chunks": int(n), "model": model_key[5:], "unmodified": base,
              "trans_sweep": {}, "rot_sweep": {}, "combined": {}}

    # ---- translation only, momentum in the near field ---------------------
    print(f"\nTRANSLATION: copy_last for steps 1..N, model after"
          f"   (unmodified {base['trans_mae_mm']:.3f} mm)")
    print(f"{'N':>4}{'ahead':>8}{'hard':>12}{'continuous':>14}{'best delta':>13}")
    for N in args.trans_cuts:
        if N == 0:
            continue
        h = score(splice(model, cl, N, 0, continuous=False), target)
        c = score(splice(model, cl, N, 0, continuous=True), target)
        b = min(h["trans_mae_mm"], c["trans_mae_mm"])
        print(f"{N:>4}{N/30:>7.2f}s{h['trans_mae_mm']:>12.3f}"
              f"{c['trans_mae_mm']:>14.3f}{b - base['trans_mae_mm']:>+13.3f}")
        report["trans_sweep"][N] = {"hard": h, "continuous": c}

    # ---- rotation only, hold orientation in the near field ----------------
    print(f"\nROTATION: zero_delta (hold orientation) for steps 1..N, model after"
          f"   (unmodified {base['rot_mae_deg']:.3f} deg)")
    print(f"{'N':>4}{'ahead':>8}{'hard':>12}{'continuous':>14}{'best delta':>13}")
    for N in args.rot_cuts:
        if N == 0:
            continue
        h = score(splice(model, zd, 0, N, continuous=False), target)
        c = score(splice(model, zd, 0, N, continuous=True), target)
        b = min(h["rot_mae_deg"], c["rot_mae_deg"])
        print(f"{N:>4}{N/30:>7.2f}s{h['rot_mae_deg']:>12.3f}"
              f"{c['rot_mae_deg']:>14.3f}{b - base['rot_mae_deg']:>+13.3f}")
        report["rot_sweep"][N] = {"hard": h, "continuous": c}

    # ---- both, at the measured crossovers ---------------------------------
    print(f"\nBOTH, at the measured crossovers (trans 14, rot 7)")
    print(f"{'join':<14}{'trans mm':>10}{'rot deg':>10}{'endpoint mm':>13}")
    print(f"  {'unmodified':<12}{base['trans_mae_mm']:>10.3f}"
          f"{base['rot_mae_deg']:>10.3f}{base['endpoint_mm']:>13.3f}")
    for cont in (False, True):
        s = score(splice(model, cl, 14, 7, continuous=cont, rot_fallback=zd), target)
        nm = "continuous" if cont else "hard"
        print(f"  {nm:<12}{s['trans_mae_mm']:>10.3f}{s['rot_mae_deg']:>10.3f}"
              f"{s['endpoint_mm']:>13.3f}")
        report["combined"][nm] = s

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
