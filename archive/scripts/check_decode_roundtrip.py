#!/usr/bin/env python3
"""Does ground truth survive the decode path? CPU, seconds, no model weights.

    python scripts/check_decode_roundtrip.py \
        --checkpoint runs/tum-wrist-us/checkpoint-20000 \
        --config-dir configs/profiles/v2_visual_last8 \
        --out runs/diagnostics/decode_roundtrip

    python scripts/check_decode_roundtrip.py --synthetic    # no dataset needed

`baselines.OracleChunk` returns `sample.target` unchanged, so scoring it at
0.000 mm proves alignment and NOTHING about the transformation the model's
output passes through. This runs ground truth through that transformation --
GR00T-H's own `apply_action` / `unapply_action` with the checkpoint's own
statistics -- and reports what comes back.

Read it as a floor. Any per-step error in an eval table at or below the number
printed here is the decode, not the policy, and no training run moves it.

Exit status is 0 on PASS and 1 on FAIL, so it can gate a launch.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from sonata_groot import actions as A
from sonata_groot import decode_roundtrip as RT
from sonata_groot import embodiment as E


def synthetic_chunks(
    n: int, horizon: int, *, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Plausible probe trajectories: a smooth sweep with a slow tilt.

    Built from absolute poses and then chunked, so the chunks are guaranteed to
    be reachable ones rather than arbitrary (H, 9) arrays that no trajectory
    produces. Deterministic.
    """
    rng = np.random.default_rng(seed)
    targets, references = [], []
    for _ in range(n):
        steps = horizon + 1
        start = np.concatenate(
            [rng.uniform(-0.6, 0.6, size=3), rng.uniform(-np.pi, np.pi, size=3)]
        )
        # ~0.35 mm/step of translation and ~0.05 deg/step of rotation: the
        # median motion measured on TUM, not a number invented here.
        drift = rng.normal(0.0, 3.5e-4, size=(steps, 3)).cumsum(axis=0)
        tilt = rng.normal(0.0, np.radians(0.05), size=(steps, 3)).cumsum(axis=0)
        poses = np.empty((steps, A.POSE_DIM))
        poses[:, 0:3] = start[0:3] + drift
        r0 = A.euler_to_matrix(start[3:6])
        r_rel = A.euler_to_matrix(tilt)
        poses[:, 3:6] = A.matrix_to_euler(np.einsum("ij,hjk->hik", r0, r_rel))
        targets.append(A.to_relative_chunk(poses, 0, horizon))
        references.append(poses[0])
    return np.stack(targets), np.stack(references)


def dataset_chunks(
    config_dir: Path, split: str, n: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Real chunks from the configured dataset, in the order the reader emits."""
    from sonata_groot.dataset import SonataDataset, load_dataset_config

    cfg = load_dataset_config(config_dir / "dataset.yaml")
    dataset = SonataDataset(cfg)
    targets, references = [], []
    for sample in dataset.iter_samples(split=split):
        targets.append(sample.target)
        references.append(sample.reference_pose)
        if len(targets) >= n:
            break
    if not targets:
        raise SystemExit(f"no evaluation samples on split {split!r}")
    assert targets[0].shape[0] == horizon, (
        f"dataset horizon {targets[0].shape[0]} != checkpoint horizon {horizon}"
    )
    return np.stack(targets), np.stack(references)


def run_tier(fn, targets: np.ndarray, references: np.ndarray) -> dict:
    trans, rot = [], []
    for target, reference in zip(targets, references):
        errs = RT.roundtrip_errors(fn(target, reference), target)
        trans.append(errs["trans_mm"])
        rot.append(errs["rot_deg"])
    return RT.summarise(np.stack(trans), np.stack(rot))


def print_per_step(title: str, summary: dict, steps=(1, 2, 3, 5, 10, 20, 50)) -> None:
    trans = summary["trans_mm"]["per_step_mean"]
    rot = summary["rot_deg"]["per_step_mean"]
    print(f"\n{title}  (mean over {summary['n_chunks']} chunks)")
    print(f"  {'step':>5} {'trans mm':>14} {'rot deg':>14}")
    for s in steps:
        if s <= len(trans):
            print(f"  {s:>5} {trans[s - 1]:>14.3e} {rot[s - 1]:>14.3e}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path,
                   help="checkpoint dir holding statistics.json. Omit to run "
                        "the repo tier only.")
    p.add_argument("--config-dir", type=Path, default=Path("configs"),
                   help="profile dir with embodiment.yaml (and dataset.yaml)")
    p.add_argument("--split", default="val")
    p.add_argument("--chunks", type=int, default=64)
    p.add_argument("--synthetic", action="store_true",
                   help="generate chunks instead of reading the dataset")
    p.add_argument("--sigma", type=float, default=0.01,
                   help="normalised-space perturbation for the sensitivity probe")
    p.add_argument("--no-clip", action="store_true",
                   help="build the processor with clip_outliers=False. The "
                        "[-5,5] clip in normalize_values_meanstd is hardcoded "
                        "and this flag does NOT disable it -- run it to see "
                        "that the numbers do not move.")
    p.add_argument("--out", type=Path, help="directory for roundtrip.json")
    args = p.parse_args()

    emb_cfg = E.load_embodiment_config(args.config_dir / "embodiment.yaml")
    horizon = int(emb_cfg.action_horizon)
    modality = E.build_modality_config(emb_cfg)
    tag = E.resolve_tag(emb_cfg.tag).value

    if args.synthetic or args.checkpoint is None:
        targets, references = synthetic_chunks(args.chunks, horizon)
        source = f"synthetic ({args.chunks} chunks, horizon {horizon})"
    else:
        targets, references = dataset_chunks(
            args.config_dir, args.split, args.chunks, horizon
        )
        source = f"{args.split} split ({len(targets)} chunks, horizon {horizon})"

    print(f"chunks:     {source}")
    print(f"embodiment: {emb_cfg.tag} -> {tag}")

    report: dict = {"source": source, "embodiment_tag": tag, "horizon": horizon}

    # ---- Tier 1: this repo's own conversions -----------------------------
    repo = run_tier(RT.repo_roundtrip, targets, references)
    repo_verdict = RT.verdict(
        repo, tolerance_mm=RT.REPO_TOLERANCE_MM, tolerance_deg=RT.REPO_TOLERANCE_DEG
    )
    report["repo"] = {"summary": repo, "verdict": repo_verdict}
    print_per_step("TIER 1  repo conversions (from_relative_chunk -> relative_to)", repo)
    print(f"  worst: {repo_verdict['worst_trans_mm']:.3e} mm / "
          f"{repo_verdict['worst_rot_deg']:.3e} deg  "
          f"-> {'PASS' if repo_verdict['pass'] else 'FAIL'}")

    # ---- Tier 2: GR00T-H's real processor --------------------------------
    if args.checkpoint is not None:
        stats_path = args.checkpoint / "statistics.json"
        if not stats_path.exists():
            raise SystemExit(f"no statistics.json in {args.checkpoint}")
        all_stats = json.loads(stats_path.read_text())
        if tag not in all_stats:
            raise SystemExit(
                f"{stats_path} has no statistics for {tag!r}. Present: "
                f"{sorted(all_stats)[:5]}..."
            )
        processor = RT.build_state_action_processor(
            all_stats[tag], modality, tag, clip_outliers=not args.no_clip
        )

        shape = np.asarray(all_stats[tag]["action"]["eef_pose"]["std"]).shape
        print(f"\naction statistics shape: {shape}  "
              f"({'per-timestep' if len(shape) == 2 else 'marginal'}, "
              f"{shape[-1]} of {A.RELATIVE_DIM} action dims normalised)")
        if shape[-1] < A.RELATIVE_DIM:
            print("  -> the rot6d block is NOT normalised: it is emitted and "
                  "consumed raw,\n     at one fixed scale for every step of "
                  "the chunk. See the sensitivity\n     table below for what "
                  "that costs.")

        proc = run_tier(
            lambda t, r: RT.processor_roundtrip(t, r, processor, tag), targets, references
        )
        proc_verdict = RT.verdict(
            proc,
            tolerance_mm=RT.PROCESSOR_TOLERANCE_MM,
            tolerance_deg=RT.PROCESSOR_TOLERANCE_DEG,
        )
        report["processor"] = {
            "summary": proc,
            "verdict": proc_verdict,
            "checkpoint": str(args.checkpoint),
            "statistics_shape": list(shape),
        }
        print_per_step("TIER 2  GR00T-H apply_action -> unapply_action", proc)
        print(f"  worst: {proc_verdict['worst_trans_mm']:.3e} mm / "
              f"{proc_verdict['worst_rot_deg']:.3e} deg  "
              f"-> {'PASS' if proc_verdict['pass'] else 'FAIL'}")
        print(f"  {proc_verdict['reason']}")

        # ---- What the clip removes from the TARGETS ----------------------
        clip = RT.clipping_report(targets, all_stats[tag])
        report["clipping"] = clip
        print(f"\nCLIP  normalize_values_meanstd truncates at "
              f"+-{clip['limit_sigma']:.0f} sigma, unconditionally")
        print(f"  max |z| in these chunks:   {clip['max_abs_z']:.2f}")
        print(f"  chunks with a clipped step: {clip['n_chunks_clipped']}"
              f"/{clip['n_chunks']}  ({clip['fraction_chunks_clipped'] * 100:.2f}%)")
        print(f"  translation removed:        "
              f"{clip['cost_mm']['max']:.2f} mm worst, "
              f"{clip['cost_mm']['mean_over_clipped_chunks']:.3f} mm mean over "
              f"clipped chunks")
        if clip["n_chunks_clipped"]:
            print("  -> these are TRAINING TARGETS. The model is taught the "
                  "truncated chunk and\n     scored against the untruncated "
                  "one, so this is a floor on those chunks\n     that no "
                  "training recipe moves.")

        # ---- What the model's output precision buys, per step ------------
        sens = RT.normalised_sensitivity(
            targets[0], references[0], processor, tag, sigma=args.sigma
        )
        report["sensitivity"] = sens
        xyz = sens["translation_block"]["trans_mm_per_step"]
        rot = sens["rotation_block"]["rot_deg_per_step"]
        print(f"\nSENSITIVITY  what {args.sigma} of normalised-space error is worth")
        print(f"  {'step':>5} {'xyz block -> mm':>18} {'rot block -> deg':>18}")
        for s in (1, 2, 3, 5, 10, 20, 50):
            if s <= len(xyz):
                print(f"  {s:>5} {xyz[s - 1]:>18.4f} {rot[s - 1]:>18.4f}")
        if xyz[0] > 0:
            print(f"  translation grows {xyz[-1] / xyz[0]:.1f}x across the chunk; "
                  f"rotation {rot[-1] / rot[0]:.1f}x.")
            print("  A flat rotation profile means the same model output error "
                  "costs the same\n  angle at step 1 as at step 50 -- the near "
                  "field gets no protection the\n  translation channel's "
                  "per-timestep std gives it for free.")
    else:
        print("\nTIER 2 skipped: no --checkpoint given, so the real decode "
              "was not exercised.")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "decode_roundtrip.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {path}")

    failed = [k for k in ("repo", "processor")
              if k in report and not report[k]["verdict"]["pass"]]
    if failed:
        print(f"\nFAIL: {', '.join(failed)}")
        return 1
    print("\nPASS: ground truth survives every tier checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
