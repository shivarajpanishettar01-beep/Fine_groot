#!/usr/bin/env python3
"""Decode round-trip for QUATERNION datasets (the rig / us_teleop). CPU, no model weights.

check_decode_roundtrip.py assumes xyz+Euler absolute poses (TUM) and crashes on a
quaternion embodiment. This runs the same check along the exact path GrootPredictor
uses for a quaternion checkpoint:

    target (rel, H x 9) -> absolute xyz+Euler -> xyz+quat (xyzw)
      -> processor.apply_action (REL_XYZ_ROT6D + normalisation)       [encode]
      -> processor.unapply_action -> xyz+quat -> xyz+Euler            [decode]
      -> relative_to(reference)  vs  target

Then the noise-sensitivity tier: add N(0, sigma) to the normalised output (as an
imperfect model would) and report the error that alone produces, separately for the
normalised translation block and the RAW rot6d block.

    python scripts/check_decode_roundtrip_quat.py --checkpoint runs/usv12_A_s42/checkpoint-10000 \
        --config-dir configs/profiles/usv12_A_s42 --split test --chunks 200
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from sonata_groot import actions as A
from sonata_groot import decode_roundtrip as RT
from sonata_groot import embodiment as E
from sonata_groot import metrics as M
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--chunks", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    emb = E.load_embodiment_config(args.config_dir / "embodiment.yaml")
    assert emb.rotation_format == "quat", "this check is for quaternion embodiments"
    modality = E.build_modality_config(emb)
    tag = E.resolve_tag(emb.tag).value
    stats = json.loads((args.checkpoint / "statistics.json").read_text())[tag]
    proc = RT.build_state_action_processor(stats, modality, tag, clip_outliers=True)
    key = "eef_pose"

    ds = SonataDataset(R.load_all_configs(str(args.config_dir))["dataset"])
    samples = []
    stride = 7
    for s in ds.iter_samples(args.split, stride=stride):
        samples.append(s)
        if len(samples) >= args.chunks:
            break

    def encode(s):
        ab = A.euler_pose_to_quat_pose(A.from_relative_chunk(s.target, s.reference_pose))
        ref = A.euler_pose_to_quat_pose(s.reference_pose[None])[0]
        out = proc.apply_action({key: ab.astype(np.float32)}, tag,
                                state={key: ref[None].astype(np.float32)})
        return np.asarray(out[key], np.float64), ref

    def decode(norm, ref, s):
        out = proc.unapply_action({key: norm.astype(np.float32)}, tag,
                                  state={key: ref[None].astype(np.float32)})
        ab = np.asarray(out[key], np.float64)
        assert ab.shape[-1] == A.POSE_DIM_QUAT, ab.shape
        return A.relative_to(s.reference_pose, A.quat_pose_to_euler_pose(ab))

    rng = np.random.default_rng(0)
    rows = {"lossless": ([], [])}
    sigmas = (0.01, 0.03, 0.1)
    for sg in sigmas:
        rows[f"trans_noise_{sg}"] = ([], [])
        rows[f"rot6d_noise_{sg}"] = ([], [])
    n_dims = None
    for s in samples:
        norm, ref = encode(s)
        n_dims = norm.shape[-1]
        rec = decode(norm, ref, s)
        rows["lossless"][0].append(M.translation_error_mm(rec, s.target).mean())
        rows["lossless"][1].append(M.rotation_error_deg(rec, s.target).mean())
        for sg in sigmas:
            for block, sl in (("trans", slice(0, 3)), ("rot6d", slice(3, 9))):
                noisy = norm.copy()
                noisy[:, sl] += rng.normal(0, sg, noisy[:, sl].shape)
                r2 = decode(noisy, ref, s)
                rows[f"{block}_noise_{sg}"][0].append(M.translation_error_mm(r2, s.target).mean())
                rows[f"{block}_noise_{sg}"][1].append(M.rotation_error_deg(r2, s.target).mean())

    report = {"checkpoint": str(args.checkpoint), "split": args.split, "n_chunks": len(samples),
              "normalised_width": n_dims,
              "action_stats_width": list(np.asarray(stats["action"][key]["std"]).shape)}
    print(f"{len(samples)} {args.split} chunks; normalised action width {n_dims}; "
          f"action stats shape {report['action_stats_width']} (rot6d not normalised if last dim is 3)")
    for name, (t, r) in rows.items():
        report[name] = {"trans_mm": round(float(np.mean(t)), 5), "rot_deg": round(float(np.mean(r)), 5)}
        print(f"  {name:20s} trans {np.mean(t):9.5f} mm   rot {np.mean(r):8.5f} deg")
    ok = report["lossless"]["trans_mm"] < 0.01 and report["lossless"]["rot_deg"] < 0.01
    print("LOSSLESS DECODE:", "PASS" if ok else "FAIL")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "roundtrip_quat.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
