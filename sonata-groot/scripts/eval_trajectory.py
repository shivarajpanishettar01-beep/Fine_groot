#!/usr/bin/env python3
"""Replay a recorded evaluation through the real controller.

    python scripts/eval_trajectory.py --split-dir runs/eval/<run>/<name>/test \
        --method e8_wrist_us_ckpt20000 --stride 5 --out runs/eval/<run>/trajectory

What this scores, and what it cannot
------------------------------------
It scores **executor mechanics**: temporal ensembling, the deadband, the
envelope, the mode/force interlock, and chunk staleness -- against the recorded
ground-truth path. Every one of those is invisible to open-loop chunk scoring,
which reads one chunk at a time and never asks what the arm would actually have
executed. That is the gap this closes.

It does **not** score loop closure, and no amount of logged data can. Replay
feeds the policy's recorded predictions, which were conditioned on observations
taken along the demonstrated path. Once the executor's output diverges from that
path the correct next observation is one nobody recorded, and there is no way to
obtain it from a file. Recovery behaviour needs a world model or hardware. Do
not read a good number here as evidence the policy recovers.

The controller is `runtime.RecedingHorizonExecutor` -- the same object the rig
loop uses. This script supplies chunks from disk instead of from a GPU, and
that is the only difference. If it were a second implementation, the number it
produced would describe a program nobody runs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sonata_groot import actions as A          # noqa: E402
from sonata_groot import results as R          # noqa: E402
from sonata_groot import safety as S           # noqa: E402
from sonata_groot.runtime import RecedingHorizonExecutor  # noqa: E402


def _limits(which: str):
    """The envelope to replay under. NOT a cosmetic choice.

    `rig` is the class default: limits measured on the UR7e and a vascular
    phantom. Replaying TUM under them clamps the demonstrations themselves --
    the in-plane cap binds on 81% of TUM chunks and the force stop halts 15%
    -- so the number produced describes the envelope, not the policy. Ground
    truth under `rig` scores 22.2 mm of executed error; under `tum` it scores
    0.000. Use `tum` for TUM, `rig` for the rig.

    `none` releases every cap and is a diagnostic only: it makes the executor
    a pure replay with no safety semantics at all.
    """
    if which == "tum":
        return S.EnvelopeLimits.for_tum()
    if which == "none":
        BIG = 1e6
        return S.EnvelopeLimits(inplane_chunk_mm=BIG, z_chunk_mm=BIG,
                                z_step_mm=BIG, z_step_free_mm=BIG,
                                force_stop_n=BIG, contact_release_n=BIG / 2)
    return S.EnvelopeLimits()


def replay_episode(
    split_dir: Path,
    episode_index: int,
    *,
    method: str,
    stride: int,
    dt_s: float,
    limits: S.EnvelopeLimits,
    deadband_mm_s: float,
    ensemble_weight: float,
    use_mode: bool,
) -> tuple[RecedingHorizonExecutor, dict]:
    """Drive the executor over one episode's recorded chunks."""
    ep = R.load_episode(split_dir, episode_index)
    arrays = ep.get("arrays")
    assert arrays is not None, (
        f"episode {episode_index} has no arrays.npz -- rerun the evaluation "
        f"with array recording on, or the chunks cannot be replayed"
    )
    key = f"pred_{method}"
    assert key in arrays, (
        f"no {key!r}; available: "
        f"{sorted(k[5:] for k in arrays if k.startswith('pred_'))}"
    )

    pred = np.asarray(arrays[key], dtype=np.float64)
    target = np.asarray(arrays["target"], dtype=np.float64)
    ref = np.asarray(arrays["reference_pose"], dtype=np.float64)
    force = np.asarray(arrays["force_n"], dtype=np.float64)
    phase = np.asarray(arrays["phase"]).astype("U16")
    t_index = np.asarray(arrays["t"], dtype=int)

    ex = RecedingHorizonExecutor(
        dt_s=dt_s, stride=stride, limits=limits,
        deadband_mm_s=deadband_mm_s, ensemble_weight=ensemble_weight,
    )

    # Ground truth in the same frame the executor emits: absolute base-frame mm.
    truth: dict[int, np.ndarray] = {}
    for i, t0 in enumerate(t_index):
        abs_mm = A.from_relative_chunk(target[i], ref[i])[:, 0:3] * S.M_TO_MM
        for j in range(abs_mm.shape[0]):
            truth.setdefault(int(t0) + 1 + j, abs_mm[j])

    # Replay: submit a chunk every `stride` steps, step every step. This is the
    # receding horizon -- most predictions are never played to their end, which
    # is the point and the reason open-loop chunk error overstates the problem.
    submitted = 0
    for i, t0 in enumerate(t_index):
        if i % stride:
            continue
        stage = phase[i] if use_mode else None
        rec = ex.submit(pred[i], ref[i], reference_step=int(t0),
                        current_step=int(t0), force_n=float(force[i]),
                        predicted_stage=stage)
        submitted += int(bool(rec.get("registered")))
        for t in range(int(t0) + 1, int(t0) + 1 + stride):
            ex.step(t, force_n=float(force[i]),
                    predicted_stage=stage)

    # Executed error, per step, against the recorded path.
    errs_total, errs_inplane, errs_contact, phases = [], [], [], []
    by_step = {e.t: e for e in ex._trace}
    for t, gt in truth.items():
        em = by_step.get(t)
        if em is None:
            continue
        d = em.pose_mm - gt
        errs_total.append(float(np.linalg.norm(d)))
        errs_inplane.append(float(np.linalg.norm(d[:2])))
        errs_contact.append(float(abs(d[2])))
    summary = {
        "episode_index": int(episode_index),
        "n_steps_scored": len(errs_total),
        "chunks_submitted": submitted,
        "executed_error_mm": _stats(errs_total),
        "executed_inplane_mm": _stats(errs_inplane),
        "executed_contact_mm": _stats(errs_contact),
        "executor": ex.stats,
    }
    return ex, summary


def _stats(v: list[float]) -> dict[str, float]:
    if not v:
        return {}
    a = np.asarray(v)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True, type=Path,
                    help="a recorded split directory (holds manifest.json)")
    ap.add_argument("--method", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--envelope", choices=("tum", "rig", "none"), default="tum",

                      help="which safety envelope to replay under. Default tum: the rig defaults clamp 81%% of TUM chunks and halt 15%%.")
    ap.add_argument("--stride", type=int, default=5,
                    help="steps between replans; 5 is the measured sweet spot")
    ap.add_argument("--fps", type=float, default=18.0)
    ap.add_argument("--deadband-mm-s", type=float, default=2.7)
    ap.add_argument("--ensemble-weight", type=float, default=0.5)
    ap.add_argument("--no-mode", action="store_true",
                    help="drive the interlock with force alone, no stage input")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trace-episodes", type=int, nargs="*", default=None,
                    help="write a full per-step trace for these episodes")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    manifest = json.loads((args.split_dir / "manifest.json").read_text())
    episodes = args.episodes or [int(e) for e in manifest["episodes"]]
    limits = _limits(args.envelope)
    out_dir = args.out or (args.split_dir / "trajectory")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, all_err, all_ip, all_cz = [], [], [], []
    for e in episodes:
        ex, summary = replay_episode(
            args.split_dir, e, method=args.method, stride=args.stride,
            dt_s=1.0 / args.fps, limits=limits,
            deadband_mm_s=args.deadband_mm_s,
            ensemble_weight=args.ensemble_weight, use_mode=not args.no_mode,
        )
        rows.append(summary)
        if summary["executed_error_mm"]:
            all_err.append(summary["executed_error_mm"]["mean"])
            all_ip.append(summary["executed_inplane_mm"]["mean"])
            all_cz.append(summary["executed_contact_mm"]["mean"])
        if args.trace_episodes and e in args.trace_episodes:
            ex.save_trace(out_dir / f"trace_ep{e:06d}.json")

    record = {
        "split_dir": str(args.split_dir),
        "method": args.method,
        "stride": args.stride,
        "fps": args.fps,
        "deadband_mm_s": args.deadband_mm_s,
        "ensemble_weight": args.ensemble_weight,
        "mode_driven_interlock": not args.no_mode,
        "n_episodes": len(rows),
        "executed_error_mm_mean": float(np.mean(all_err)) if all_err else float("nan"),
        "executed_inplane_mm_mean": float(np.mean(all_ip)) if all_ip else float("nan"),
        "executed_contact_mm_mean": float(np.mean(all_cz)) if all_cz else float("nan"),
        "episodes": rows,
        "caveat": (
            "Executor mechanics only. Replay cannot score loop closure: once "
            "the executed path leaves the demonstrated one, the observation "
            "the policy would see was never recorded."
        ),
    }
    path = out_dir / f"trajectory_eval_{args.method}.json"
    path.write_text(json.dumps(record, indent=2))

    print(f"episodes {record['n_episodes']}  stride {args.stride}  "
          f"mode-driven interlock: {not args.no_mode}")
    print(f"  executed error   {record['executed_error_mm_mean']:8.3f} mm")
    print(f"    in-plane       {record['executed_inplane_mm_mean']:8.3f} mm")
    print(f"    contact (z)    {record['executed_contact_mm_mean']:8.3f} mm")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
