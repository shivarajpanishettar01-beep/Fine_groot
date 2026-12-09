#!/usr/bin/env python
"""Convert UR7e teleop sessions (us_teleop/vein_*/session_*) into one LeRobot v2.1 dataset.

    python scripts/convert_us_teleop.py \
        --session "/media/user/Extreme SSD/us_teleop/vein_1/session_20261123" ... \
        --train vein_1/session_20261123 --train vein_2/session_20261124 \
        --out "/media/user/Extreme SSD/lerobot/us_teleop_v12" --workers 12

Split is by session (--train names the training sessions; the rest are test; no --train
means a test-only dataset, e.g. a held-out vein).
Failure episodes go to a separate `failure` split; discards are dropped.
A session folder holding `labels_<session_id>.csv` (CAPTURE_PROTOCOL.md section 5) uses it:
its outcome and command (-> one fixed instruction sentence) win over episodes.csv, and the
commanded /teleop/twist and the key marks are exported too (see sonata_groot/us_teleop.py).
See sonata_groot/us_teleop.py for the clock, image and schema decisions.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

from sonata_groot import modality as Mo
from sonata_groot import us_teleop as U


def _job(args):
    ep, i, ti, out, streams, fps, crf = args
    return U.write_episode(ep, i, ti, Path(out), streams, fps, crf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", action="append", required=True, type=Path)
    ap.add_argument("--train", action="append", default=[], metavar="VEIN/SESSION",
                    help="training sessions; omit for a test-only dataset (e.g. a held-out vein)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=U.DEFAULT_FPS)
    ap.add_argument("--crf", type=int, default=12, help="x264 CRF (lower = higher quality)")
    ap.add_argument("--streams", default="ultrasound,wrist_camera,tpv_camera")
    ap.add_argument("--override", action="append", default=[], metavar="VEIN/SESSION/episode_NNN=DIR",
                    help="read this episode's bag from DIR instead (e.g. a corrupt copy)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N (smoke test)")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        print(f"error: {args.out} exists and is not empty", file=sys.stderr)
        return 2
    streams = args.streams.split(",")
    train = {tuple(t.split("/", 1)) for t in args.train}
    known = {(s.parent.name, s.name) for s in args.session}
    assert train <= known, f"--train names sessions not given: {sorted(train - known)}"
    overrides = dict(o.split("=", 1) for o in args.override)
    overrides = {k: Path(v) for k, v in overrides.items()}

    eps = U.plan_episodes(args.session, train, overrides)
    if args.limit:
        eps = eps[: args.limit]
    # Language: the label sheet's fixed command sentence when a session has one
    # (CAPTURE_PROTOCOL.md), else one sentence per vein (the Nov 2026 sessions).
    tasks = sorted({e.language() for e in eps})
    tix = {t: i for i, t in enumerate(tasks)}
    counts = {s: sum(e.split == s for e in eps) for s in ("train", "test", "failure")}
    print(f"{len(eps)} episodes {counts}, streams={streams}, fps={args.fps}, crf={args.crf}",
          file=sys.stderr)

    jobs = [(e, i, tix[e.language()], str(args.out), streams, args.fps, args.crf)
            for i, e in enumerate(eps)]
    records, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = {pool.submit(_job, j): j[0] for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            records.append(f.result())
            print(f"[{n}/{len(jobs)}] {records[-1]['source_bag']} -> ep {records[-1]['episode_index']}"
                  f" ({records[-1]['length']} rows) {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    info = U.write_meta(args.out, records, tasks, streams, args.fps, {
        "train_sessions": sorted("/".join(t) for t in train),
        "bag_overrides": sorted(overrides), "x264_crf": args.crf,
        "clock": "header stamp"})
    # modality.json in the UR layout (reference pose = observation.state, plus pose_delta and
    # force). Without it, run_train.py used to fall back to the TUM SonATA layout, which reads
    # the reference pose from the action column and has no pose_delta (found 2026-12-07).
    Mo.write_modality_json(args.out, streams=streams, state_groups=Mo.RIG_STATE_GROUPS,
                           action_groups=Mo.RIG_ACTION_GROUPS, overwrite=True)
    Mo.verify_modality_json(args.out)
    print(json.dumps({"out": str(args.out), "episodes": info["total_episodes"],
                      "frames": info["total_frames"], "splits": info["splits"],
                      "tasks": tasks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
