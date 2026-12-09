#!/usr/bin/env python3
"""Fit per-contact-stage action statistics on a dataset's TRAIN split.

    python scripts/fit_stage_stats.py --config-dir configs/profiles/tum_wrist_us
    python scripts/fit_stage_stats.py --config-dir configs/profiles/rig18v2-usonly

Writes `meta/temporal_stats_per_stage.json` beside the dataset's own
`temporal_stats.json`, then prints what the split bought per stage and per axis.

Goes through `SonataDataset` rather than reading parquet directly, because the
two corpora are not shaped alike and a hand-rolled reader gets one of them
wrong. On the rig, `observation.state` is a 7-D quaternion pose and the split
is a field in `episodes.jsonl`; on TUM, `observation.state` is joint angles,
the end-effector pose lives in the `action` column as 6-D Euler, and the split
comes from ranges in `info.json`. `absolute_pose`, `force_torque` and
`episode_indices` already resolve all of that, including `pose_unit_scale`.

**Train split only, and not optionally.** Statistics carry the distribution of
whatever they were fitted on; fitting on val or test leaks it into every
normalised target for the whole run.

The threshold defaults to `normalize.CONTACT_FORCE_N` (3.0 N, measured on the
rig). TUM's force distribution is different -- bimodal with 23% below 1 N
against a 7.3 N median, and a flat plateau from 1.5 to 3 N where the choice
barely matters -- so the default lands inside its gap too. `--report-only`
prints the split without writing, which is the way to check a new corpus.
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
from sonata_groot import normalize as NZ       # noqa: E402
from sonata_groot import runconfig as R        # noqa: E402
from sonata_groot.dataset import SonataDataset  # noqa: E402


def collect(dataset: SonataDataset, horizon: int, split: str = "train"):
    """Chunks, and the force magnitude at each chunk's REFERENCE step."""
    indices = dataset.episode_indices(split)
    assert indices.size, f"no episodes in split {split!r}"
    assert dataset.has_force(), (
        "this dataset records no force channel, so contact stage cannot be "
        "derived and per-stage normalisation has nothing to select on"
    )
    chunks, forces, skipped = [], [], 0
    for ep in indices:
        pose = np.asarray(dataset.absolute_pose(int(ep)), dtype=np.float64)
        wrench = np.asarray(dataset.force_torque(int(ep)), dtype=np.float64)
        if pose.shape[0] < horizon + 2 or wrench.shape[0] < pose.shape[0]:
            skipped += 1
            continue
        fmag = np.linalg.norm(wrench[:, :3], axis=1)
        for t in range(pose.shape[0] - horizon - 1):
            chunks.append(A.to_relative_chunk(pose, t, horizon=horizon))
            forces.append(fmag[t])
    assert chunks, "no chunks collected -- is the horizon longer than the episodes?"
    if skipped:
        logging.warning("%d episodes were too short for horizon %d and were skipped",
                        skipped, horizon)
    return np.stack(chunks), np.asarray(forces), indices


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default=None,
                    help="profile directory holding dataset.yaml (default: configs/)")
    ap.add_argument("--root", default=None, help="override the dataset root")
    ap.add_argument("--horizon", type=int, default=None,
                    help="default: the horizon in dataset.yaml")
    ap.add_argument("--contact-force-n", type=float, default=NZ.CONTACT_FORCE_N)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report-only", action="store_true",
                    help="print the split and write nothing")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    configs = R.load_all_configs(args.config_dir)
    dataset_cfg = configs["dataset"]
    if args.root:
        dataset_cfg.root = args.root
    dataset = SonataDataset(dataset_cfg)
    horizon = int(args.horizon or dataset_cfg.horizon)

    chunks, forces, indices = collect(dataset, horizon)
    print(f"{len(indices)} train episodes, {len(chunks)} chunks, horizon {horizon}")
    print(f"|F| percentiles (N): " + "  ".join(
        f"p{q}={np.percentile(forces, q):.2f}" for q in (5, 25, 50, 75, 95)))

    staged = NZ.fit_per_stage(
        chunks, forces, horizon=horizon, n_dims=A.RELATIVE_DIM,
        contact_force_n=args.contact_force_n,
        fitted_on=f"{dataset.subset_root.name} train",
    )
    print(json.dumps(staged.report(), indent=2))

    labels = NZ.stage_labels(forces, staged.contact_force_n)
    print(f"\n{'fit':>10} {'stage':>12} {'chunks':>7} {'std z':>8} "
          f"{'clip% x':>8} {'clip% y':>8} {'clip% z':>8}")
    for tag, pick in (("marginal", lambda s: staged.marginal),
                      ("per-stage", lambda s: staged.per_stage[s])):
        for stage in NZ.STAGES:
            m = labels == stage
            if not m.any():
                continue
            st = pick(stage)
            z = (chunks[m] - st.mean) / np.maximum(st.std, NZ.STD_FLOOR)
            clip = 100 * (np.abs(z) > NZ.CLIP).mean(axis=(0, 1))
            print(f"{tag:>10} {stage:>12} {int(m.sum()):>7} {z[:, :, 2].std():8.4f} "
                  f"{clip[0]:7.3f}% {clip[1]:7.3f}% {clip[2]:7.3f}%")

    if staged.fallbacks:
        print(f"\nWARNING: fell back to the marginal for {list(staged.fallbacks)} "
              f"-- too few chunks. The split is NOT active for those stages.")
    if args.report_only:
        print("\n--report-only: nothing written")
        return 0
    out = args.out or (dataset.subset_root / "meta" / "temporal_stats_per_stage.json")
    staged.save(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
