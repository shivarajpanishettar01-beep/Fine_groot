#!/usr/bin/env python
"""Convert the UR rig's ROS 2 bags into a LeRobot v2.1 dataset.

    python scripts/convert_rig_bags.py --src ../data/DATA-US-POS --dry-run
    python scripts/convert_rig_bags.py --src .../DATA-US-POS \
        --out ../data/openh/Ultrasound/rig_all

One bag becomes one episode; the split is by bag. Ultrasound frames are
PNG-compressed inside `sensor_msgs/Image` (a rig quirk) and are decoded before
encoding to H.264. Pose is SLERP-interpolated and the wrench linearly
interpolated onto a uniform grid (default 20 Hz, matching HKBU).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
import sys

from sonata_groot import rig



def _cameras(specs: list[str]) -> dict[str, str]:
    """`TOPIC=NAME` pairs -> {topic: stream}. Empty when none were given."""
    out: dict[str, str] = {}
    for spec in specs:
        assert "=" in spec, f"--camera expects TOPIC=NAME, got {spec!r}"
        topic, name = spec.split("=", 1)
        assert topic and name, f"--camera got an empty half: {spec!r}"
        out[topic] = name
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory of rosbag2 folders")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=rig.DEFAULT_FPS)
    ap.add_argument("--ratios", default="0.5,0.25,0.25", help="train,val,test by bag")
    ap.add_argument("--require-wrench", action="store_true",
                    help="skip bags with no tcp_wrench (3 legacy bags). Use this "
                         "whenever force is an input or a phase signal -- their "
                         "zero-filled force otherwise reads as 'no contact'.")
    ap.add_argument("--no-fill-gaps", dest="fill_gaps", action="store_false",
                    help="DROP grid points with no real frame within half an "
                         "interval instead of reusing the nearest one. This was "
                         "the original behaviour and it is off by default now: "
                         "it leaves a non-uniform timeline (6.8%% of steps gapped "
                         "on the 6 force bags at 18 Hz) that GR00T-H, chunking by "
                         "index, cannot see -- chunks spanned 0.89-1.22 s instead "
                         "of a fixed 0.89 s and the fine-tuned model was 23%% worse "
                         "for it. The default's cost (a few duplicated frames) is "
                         "visible in the report as frames_filled; this flag's cost "
                         "is silent. Measured 2026-09-11, docs/PROJECT_REVIEW.md 2.7.")
    ap.add_argument("--camera", action="append", default=[], metavar="TOPIC=NAME",
                    help="extra image topic to ingest, e.g. "
                         "--camera /wrist_cam/image_raw=wrist_camera . Repeatable. "
                         "The stream becomes observation.images.<NAME> and must "
                         "appear in the embodiment's `streams:` list. Bags "
                         "recorded before the camera existed must be converted "
                         "into a SEPARATE dataset -- every episode in one build "
                         "has to carry the same views.")
    ap.set_defaults(fill_gaps=True)
    ap.add_argument("--split", default=None, metavar="SPEC",
                    help="place bags explicitly instead of by ratio, as "
                         "'train:bagA,bagB;val:bagC;test:bagD'. Every kept bag "
                         "must appear. Without this, --ratios are applied "
                         "within each imaging group (rig.BAG_GROUPS), never "
                         "across the sorted bag list -- sorting alone put all "
                         "6 clp bags in train and all 4 reboa bags in val/test.")
    ap.add_argument("--only-groups", default=None, metavar="G1,G2",
                    help="keep only bags in these imaging groups "
                         "(rig.GROUP_TASKS: vascular_phantom, reboa, "
                         "legacy_planar). Stage-1 domain adaptation is "
                         "'reboa,legacy_planar'; the LOEO target set is "
                         "'vascular_phantom'.")
    ap.add_argument("--loeo", default=None, metavar="GROUP",
                    help="emit one dataset PER EPISODE of GROUP: train on the "
                         "rest, test on the held-out one. Writes <out>_fold<N>. "
                         "Implies --only-groups GROUP. No val split -- selecting "
                         "per fold on the held-out episode is selecting on test; "
                         "fix the step budget a priori instead. "
                         "See docs/EXPERIMENT_PLAN.md sections 2 and 5a.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    if not args.dry_run and not args.out:
        print("error: --out required unless --dry-run", file=sys.stderr)
        return 2
    ratios = tuple(float(x) for x in args.ratios.split(","))

    split_map = None
    if args.split:
        split_map = {}
        for part in args.split.split(";"):
            part = part.strip()
            if not part:
                continue
            split, _, names = part.partition(":")
            for name in names.split(","):
                if name.strip():
                    split_map[name.strip()] = split.strip()

    only = args.only_groups.split(",") if args.only_groups else None

    if args.loeo:
        only = [args.loeo]
        assert not split_map, "--loeo generates its own splits; drop --split"
        from pathlib import Path as _P
        names = sorted(
            d.name for d in _P(args.src).iterdir()
            if d.is_dir() and (d / "metadata.yaml").exists()
            and rig.group_of(d.name) == args.loeo
            and (not args.require_wrench
                 or rig.WRENCH_TOPIC in (d / "metadata.yaml").read_text())
        )
        folds = rig.loeo_splits(names)
        print(f"LOEO over {len(names)} episode(s) of {args.loeo!r}: "
              f"{len(folds)} fold(s)", file=sys.stderr)
        reports = []
        for i, smap in enumerate(folds):
            held = [n for n, s in smap.items() if s == "test"][0]
            out_i = f"{args.out}_fold{i}" if args.out else "/tmp/_rig_dryrun"
            print(f"--- fold {i}: held out {held} -> {out_i}", file=sys.stderr)
            r = rig.convert(args.src, out_i, fps=args.fps, ratios=ratios,
                            require_wrench=args.require_wrench,
                            fill_gaps=args.fill_gaps, split_map=smap,
                            camera_topics=_cameras(args.camera),
                            only_groups=only, dry_run=args.dry_run)
            r["fold"], r["held_out"] = i, held
            reports.append(r)
        print(json.dumps(reports, indent=2))
        if not args.dry_run:
            print(f"\nwrote {len(reports)} fold dataset(s) under {args.out}_fold*")
            print("next, per fold: modality.json, --fix-splits, then "
                  "run_train.py --prepare (the EVALUATOR needs stats.json too)")
        return 0

    report = rig.convert(args.src, args.out or "/tmp/_rig_dryrun",
                         fps=args.fps, ratios=ratios,
                         require_wrench=args.require_wrench,
                         fill_gaps=args.fill_gaps, split_map=split_map,
                         camera_topics=_cameras(args.camera),
                         only_groups=only, dry_run=args.dry_run)
    print(json.dumps(report, indent=2))
    if not args.dry_run:
        print(f"\nwrote {args.out}")
        print("next: generate modality.json + point a dataset config at it "
              "(pose_source_column: observation.state, pose_unit_scale: 1.0, "
              "streams: [ultrasound])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
