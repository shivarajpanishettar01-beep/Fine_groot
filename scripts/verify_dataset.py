#!/usr/bin/env python3
"""Integrity assertions over the downloaded SonATA subset. Run this first.

Everything here either passes or raises. There is no "warning: 0 episodes
matched, continuing" path, because a pipeline that completes successfully with
no data is the failure mode this project has already hit once.

    python scripts/verify_dataset.py
    python scripts/verify_dataset.py --episodes 50 --videos
    python scripts/verify_dataset.py --checkpoint nvidia/GR00T-H-N1.7

Exit code 0 means every check passed.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import sys

import numpy as np

from sonata_groot import actions as A
from sonata_groot import metrics as M
from sonata_groot import modality as Mo
from sonata_groot.dataset import SonataDataset, load_dataset_config, video_info


def _fix_splits(dataset) -> str:
    """Rewrite info.json split ranges into GR00T-H's inclusive form.

    `"1915:2397"` becomes `"1915:2396"` -- the same episodes, written the way
    GR00T-H's parser reads them. The episode sets are unchanged; only the
    notation is. The original is backed up once.

    This edits the downloaded dataset, which is why it is opt-in. Without it,
    every training run that passes --include-splits gets two episodes of
    train/eval contamination.
    """
    info_path = dataset.subset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    ranges = dataset.split_ranges()

    if dataset.split_convention != "exclusive":
        return "already in inclusive form; nothing to do"

    backup = info_path.with_suffix(".json.orig")
    if not backup.exists():
        backup.write_text(info_path.read_text())

    rewritten = {}
    for name, idx in ranges.items():
        original = [k for k in info["splits"] if k.lower() == name]
        key = original[0] if original else name
        rewritten[key] = f"{int(idx.min())}:{int(idx.max())}"
    info["splits"] = rewritten
    info_path.write_text(json.dumps(info, indent=4) + "\n")

    # Re-read and confirm both conventions now agree on the episode sets.
    dataset.info = json.loads(info_path.read_text())
    dataset._split_convention_logged = None
    after = dataset.split_ranges()
    for name in ranges:
        assert set(after[name].tolist()) == set(ranges[name].tolist()), (
            f"rewriting changed the {name} split -- this should be notation only"
        )
    return (
        f"rewrote {info_path} splits to {rewritten} "
        f"(original at {backup.name}); episode sets unchanged"
    )


def heading(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="override configs/dataset.yaml:root")
    parser.add_argument("--config-dir", default=None,
                        help="config profile directory (default: configs/)")
    parser.add_argument("--phantom", default=None,
                        help="anatomy preset: arm, thyroid, abdomen, "
                             "abdomen_linear, all")
    parser.add_argument("--episodes", type=int, default=25,
                        help="how many episodes to inspect in depth (0 = all)")
    parser.add_argument("--videos", action="store_true",
                        help="probe every video's frame count (slow: one ffprobe per file)")
    parser.add_argument("--checkpoint", default=None,
                        help="also report what this checkpoint knows about the embodiment")
    parser.add_argument("--json", default=None, help="write the report here")
    parser.add_argument("--fix-splits", action="store_true",
                        help="rewrite meta/info.json split ranges into the "
                             "inclusive form GR00T-H's parser expects "
                             "(backs up the original first)")
    parser.add_argument("--dedup", action="store_true",
                        help="find byte-identical duplicate episodes and rewrite "
                             "info.json splits to drop the redundant copies, so "
                             "no trajectory crosses train/val/test (reversible)")
    parser.add_argument("--dedup-dry-run", action="store_true",
                        help="report the dedup plan without writing anything")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_dataset_config(
        (Path(args.config_dir) / 'dataset.yaml') if args.config_dir else None)
    if args.root:
        cfg.root = args.root
    if args.phantom:
        from sonata_groot.dataset import PHANTOM_PRESETS

        assert args.phantom in PHANTOM_PRESETS, (
            f"unknown phantom {args.phantom!r}; choose from "
            f"{sorted(PHANTOM_PRESETS)}"
        )
        cfg.phantom_values = list(PHANTOM_PRESETS[args.phantom])
    dataset = SonataDataset(cfg)
    report: dict = {"subset_root": str(dataset.subset_root)}

    heading("layout")
    info = dataset.info
    print(f"root        {dataset.subset_root}")
    print(f"version     {info.get('codebase_version')}   fps {info.get('fps')}")
    print(f"episodes    {info.get('total_episodes')}   frames {info.get('total_frames')}")
    print("streams     " + ", ".join(f"{k} -> {v}" for k, v in dataset.video_keys.items()))
    # The rate comes from the dataset's own info.json rather than a hardcoded
    # 30: this script takes --config-dir and so runs over HKBU (20 Hz) and the
    # rig (~18 Hz) too, and a fixed 30 rejected every profile but TUM before it
    # could reach --fix-splits. What is still asserted is that the field exists
    # and is a sane positive rate; the per-episode timestamp grid below is
    # checked against this same value, which is the check that actually bites.
    fps = float(info["fps"])
    assert fps > 0, f"info.json declares a non-positive fps: {info['fps']!r}"
    report["info"] = {k: info.get(k) for k in
                      ("codebase_version", "fps", "total_episodes", "total_frames", "splits")}

    heading("filters")
    load_report = dataset.load_report()
    for key, value in load_report.items():
        print(f"{key:>32}: {value}")
    assert load_report["episodes_kept"] > 0
    report["load_report"] = load_report

    heading("split range convention")
    ranges = dataset.split_ranges()
    print(f"detected: {dataset.split_convention} end")
    print(f"raw spec: {info.get('splits')}")
    for name, idx in sorted(ranges.items()):
        print(f"  {name:>6}: {len(idx):>5} episodes  [{idx.min()}..{idx.max()}]")
    report["split_convention"] = dataset.split_convention

    if dataset.split_convention == "exclusive":
        print(
            "\n  SonATA writes these with a Python slice's EXCLUSIVE end.\n"
            "  GR00T-H's split_utils.parse_split_ranges documents an INCLUSIVE\n"
            "  end and builds range(start, end + 1). Read the GR00T-H way,\n"
            "  episode 1677 lands in both train and val, 1915 in both val and\n"
            "  test, and episode 2397 is requested but does not exist.\n"
            "\n"
            "  Our reader detects the convention, so everything in THIS repo is\n"
            "  correct. But training goes through GR00T-H's loader with\n"
            "  --include-splits train, and that will use its own parser.\n"
            "  Run with --fix-splits before training."
        )
        if args.fix_splits:
            result = _fix_splits(dataset)
            print(f"\n  {result}")
            report["split_fix"] = result

    if args.dedup or args.dedup_dry_run:
        from sonata_groot import dedup as D

        heading("duplicate episodes (byte-identical trajectories)")
        result = D.apply_dedup(dataset, dry_run=args.dedup_dry_run)
        print(f"  duplicate groups:      {result['n_duplicate_groups']}")
        print(f"  cross-split groups:    {result['n_cross_split_groups']}")
        print(f"  episodes to drop:      {result['n_episodes_dropped']}")
        print(f"  split sizes before:    {result['split_sizes_before']}")
        print(f"  split sizes after:     {result['split_sizes_after']}")
        if args.dedup_dry_run:
            print("  (dry run -- nothing written; re-run with --dedup to apply)")
        elif result.get("wrote_splits"):
            print(f"  wrote deduped splits; original at meta/"
                  f"{result['info_backup']}, provenance at {result['dedup_meta']}")
        report["dedup"] = result

    heading("splits (after filtering -- reported, not re-split)")
    split_report = dataset.split_report()
    print(f"{'split':>12} {'episodes':>9} {'share':>7} {'frames':>9} {'sub-tasks':>10} {'unseen':>7}")
    for name, block in sorted(split_report["splits"].items()):
        print(
            f"{name:>12} {block['episodes']:>9} {block['fraction']:>6.1%} "
            f"{block['frames']:>9} {block['n_distinct_sub_tasks']:>10} "
            f"{block.get('episodes_with_unseen_sub_task', '-'):>7}"
        )
    report["split_report"] = split_report

    held = dataset.held_out_instruction_episodes()
    print(f"\nheld-out-instruction split: {len(held)} episodes "
          f"(test episodes whose {cfg.held_out_instructions.key!r} never occurs in train)")
    if len(held) == 0:
        print("  NOTE: empty. The second evaluation split is unavailable for this "
              "filter; say so rather than reporting the same numbers twice.")
    report["held_out_episodes"] = held.tolist()

    episodes = dataset.episode_indices()
    subset = episodes if args.episodes == 0 else episodes[: args.episodes]

    heading(f"structure ({len(subset)} episodes)")
    n_wrap_episodes = 0
    n_wrap_transitions = 0
    n_transitions = 0
    step_mm: list[np.ndarray] = []
    force_mag: list[np.ndarray] = []
    phase_counts: Counter = Counter()

    for ep in subset:
        ep = int(ep)
        poses = dataset.absolute_pose(ep)
        assert poses.shape[1] == 6, f"episode {ep}: action is {poses.shape}"

        df = dataset.frame_table(ep, columns=["timestamp"])
        t = np.asarray(df["timestamp"], dtype=np.float64).ravel()
        assert len(t) == len(poses), (
            f"episode {ep}: {len(t)} timestamps vs {len(poses)} poses"
        )
        dt = np.diff(t)
        assert np.allclose(dt, 1.0 / fps, atol=1e-4), (
            f"episode {ep}: timestamps are not a uniform {fps:g} Hz grid "
            f"(dt mean {dt.mean():.6f}, std {dt.std():.2e})"
        )

        raw_rotation_steps = np.abs(np.diff(poses[:, 3:6], axis=0))
        wraps = int((raw_rotation_steps > np.pi).sum())
        n_wrap_transitions += wraps
        n_transitions += raw_rotation_steps.shape[0] * 3
        n_wrap_episodes += int(wraps > 0)

        relative = A.to_relative_eef(poses)
        mats = A.rot6d_to_matrix(relative[:, 3:9])
        angles = np.arccos(
            np.clip((np.trace(mats, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        )
        assert angles.max() < 1.0, (
            f"episode {ep}: a per-step rotation of {angles.max():.3f} rad "
            f"survived -- an unhandled wraparound?"
        )
        np.testing.assert_allclose(A.to_absolute(poses[0], relative), poses, atol=1e-9)

        step_mm.append(np.linalg.norm(relative[:, 0:3], axis=1) * 1000.0)
        f_mag, speed = dataset.phase_signals(ep)
        force_mag.append(f_mag)
        phase_counts.update(M.classify_phases(f_mag, speed).tolist())

        # Probe acquisition parameters exist only on TUM (the ACUSON metadata
        # column). HKBU is a simulation and the rig records none, and this
        # script takes --config-dir, so it runs over both. Skip, don't crash.
        if dataset.has_acquisition_params():
            params = dataset.acquisition_params(ep)
            assert params["center_freq_mhz"] >= cfg.min_centre_freq_mhz, (
                f"episode {ep} passed the filter with "
                f"{params['center_freq_mhz']} MHz centre frequency"
            )

    all_steps = np.concatenate(step_mm)
    all_force = np.concatenate(force_mag)
    structure = {
        "episodes_checked": len(subset),
        "euler_wrap_transitions_pct": 100.0 * n_wrap_transitions / max(1, n_transitions),
        "episodes_with_a_wrap_pct": 100.0 * n_wrap_episodes / max(1, len(subset)),
        "step_median_mm": float(np.median(all_steps)),
        "step_p99_mm": float(np.percentile(all_steps, 99)),
        "force_median_n": float(np.median(all_force)),
        "force_p99_n": float(np.percentile(all_force, 99)),
        "phases": dict(phase_counts),
    }
    print(f"delta/absolute round trip      exact to 1e-9 on all {len(subset)} episodes")
    print(f"Euler wraps                    {structure['euler_wrap_transitions_pct']:.3f}% of "
          f"transitions, {structure['episodes_with_a_wrap_pct']:.0f}% of episodes")
    print(f"probe motion                   median {structure['step_median_mm']:.4f} mm/step "
          f"({structure['step_median_mm'] * 30:.2f} mm/s), p99 {structure['step_p99_mm']:.4f} mm")
    print(f"contact force |F|              median {structure['force_median_n']:.2f} N, "
          f"p99 {structure['force_p99_n']:.2f} N")
    total_frames = sum(phase_counts.values())
    print("phase distribution             " + ", ".join(
        f"{k} {v / total_frames:.1%}" for k, v in phase_counts.most_common()
    ))
    report["structure"] = structure

    heading("frame counts")
    if args.videos:
        for ep in subset:
            counts = dataset.assert_frame_counts(int(ep))
            assert len(set(counts.values())) == 1, f"episode {ep}: {counts}"
        print(f"parquet rows == video frames in all three streams, "
              f"{len(subset)} episodes")
    else:
        ep = int(subset[0])
        counts = dataset.assert_frame_counts(ep)
        print(f"episode {ep}: {counts}")
        first = video_info(dataset.video_path(ep, dataset.cfg.streams[0]))
        print(f"codec {first['codec']}  {first['height']}x{first['width']}")
        # AV1 is what the TUM download ships; the rig converter writes H.264 and
        # HKBU is whatever its source used. The decode path is ffmpeg either way,
        # so the codec is reported, and only an EMPTY codec is an error.
        assert first["codec"], f"ffprobe returned no codec for episode {ep}"
        if first["codec"] != "av1":
            print(f"note: codec is {first['codec']}, not AV1 (fine; TUM is AV1)")
        print("pass --videos to check every episode (slow)")

    heading("dataset README -- how this data was collected")
    readme = dataset.readme_fields()
    report["readme"] = readme
    if not readme.get("found"):
        print(f"  NOT FOUND. {readme.get('note', '')}")
    else:
        print(f"  {readme['path']}\n")
        labels = {
            "collection_method": "collection method",
            "operator_skill_level": "operator skill level",
            "synchronisation": "synchronisation",
            "kinematic_representation": "kinematic representation",
        }
        for key, label in labels.items():
            value = readme.get(key)
            print(f"  {label:>26}: {value if value else '-- not stated --'}")
        if readme.get("missing"):
            print(
                f"\n  {len(readme['missing'])} field(s) not matched: "
                f"{', '.join(readme['missing'])}"
            )
            print("  Labels the README does actually carry:")
            for label in readme.get("unmatched_labels", [])[:20]:
                print(f"    - {label}")
            print(
                "\n  Read the file yourself and copy the four fields into "
                "docs/NOTES.md. Operator skill level in particular bears on\n"
                "  demonstration quality, and an imitation-learning result is "
                "not interpretable without it."
            )

    heading("modality.json")
    if (dataset.subset_root / "meta" / "modality.json").exists():
        resolved = Mo.verify_modality_json(dataset.subset_root)["resolved"]
        for key, value in sorted(resolved.items()):
            print(f"  {key:>24} -> {value}")
        modality = dataset.modality_meta()
        if modality.get("state", {}).get("eef_pose", {}).get("original_key") == "action":
            print(
                "\n  NOTE: state.eef_pose is read from the `action` column, so the\n"
                "  state handed to the model contains the target it is being asked\n"
                "  to predict. This is why this study runs vision-only. It is a\n"
                "  pass-through key that is never embedded, but the ablation would\n"
                "  be meaningless with state enabled."
            )
    else:
        print("  not present yet -- run open_h/prepare_datasets.sh, or\n"
              "  python -c \"from sonata_groot.modality import write_modality_json; "
              "write_modality_json(ROOT)\"")

    if args.checkpoint:
        heading("checkpoint")
        from sonata_groot.embodiment import checkpoint_report

        ckpt = checkpoint_report(args.checkpoint)
        for key, value in ckpt.items():
            print(f"{key:>28}: {value}")
        report["checkpoint"] = ckpt

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nwrote {args.json}")

    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
