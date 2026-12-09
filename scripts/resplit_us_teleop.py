#!/usr/bin/env python
"""Re-split an existing us_teleop LeRobot dataset by session, without re-reading the bags.

    python scripts/resplit_us_teleop.py --src ../data/lerobot/us_teleop_prelim \
        --train vein_1/session_20261123 --train vein_1/session_20261124 --train vein_2/session_20261124 \
        --train vein_3/session_20261125 --train vein_3/session_20261126 \
        --out ../data/lerobot/us_teleop_bif

Every episode keeps its frames, videos and per-episode record byte-for-byte; only `episode_index` and
`split` change, so that the new splits are contiguous ranges (train, test, failure), in the same order
`us_teleop.plan_episodes` uses: (split, vein, session, source_episode). Failures stay in `failure`.
Statistics are NOT copied: they depend on the train split, so run `run_train.py --prepare` afterwards.
The output folder must not exist. Videos are copied (exFAT has no links).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from sonata_groot import us_teleop as U

ORDER = {"train": 0, "test": 1, "failure": 2}


def new_split(rec: dict, train: set[tuple[str, str]]) -> str:
    if rec["outcome"] == "failure":
        return "failure"
    return "train" if (rec["vein"], rec["session"]) in train else "test"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--train", action="append", required=True, metavar="VEIN/SESSION")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        print(f"error: {args.out} exists", file=sys.stderr)
        return 2
    info = json.loads((args.src / "meta" / "info.json").read_text())
    recs = [json.loads(line) for line in open(args.src / "meta" / "episodes.jsonl") if line.strip()]
    train = {tuple(t.split("/", 1)) for t in args.train}
    known = {(r["vein"], r["session"]) for r in recs}
    assert train <= known, f"--train names sessions not in the dataset: {sorted(train - known)}"

    for r in recs:
        r["_old"] = r["episode_index"]
        r["split"] = new_split(r, train)
    recs.sort(key=lambda r: (ORDER[r["split"]], r["vein"], r["session"], r["source_episode"]))
    (args.out / "data" / "chunk-000").mkdir(parents=True)
    tasks = [json.loads(line)["task"] for line in open(args.src / "meta" / "tasks.jsonl") if line.strip()]
    mapping = []
    for new, r in enumerate(recs):
        old = r.pop("_old")
        r["episode_index"] = new
        mapping.append({"new": new, "old": old, "source_bag": r["source_bag"], "split": r["split"]})
        t = pq.read_table(args.src / "data" / "chunk-000" / f"episode_{old:06d}.parquet")
        assert set(t.column("episode_index").to_pylist()) == {old}
        i = t.schema.get_field_index("episode_index")
        t = t.set_column(i, t.schema.field(i), pa.array([new] * t.num_rows, t.schema.field(i).type))
        pq.write_table(t, args.out / "data" / "chunk-000" / f"episode_{new:06d}.parquet")
        shutil.copytree(args.src / "videos" / f"episode_{old:06d}", args.out / "videos" / f"episode_{new:06d}")
        print(f"[{new + 1}/{len(recs)}] {r['source_bag']} {r['split']} {old} -> {new}", flush=True)

    extra = {k: v for k, v in info.items() if k in ("bag_overrides", "x264_crf", "clock")}
    extra.update({"train_sessions": sorted("/".join(t) for t in train),
                  "resplit_from": str(args.src.resolve().name)})
    new_info = U.write_meta(args.out, recs, tasks, info["image_streams"], info["fps"], extra)
    shutil.copy(args.src / "meta" / "modality.json", args.out / "meta" / "modality.json")
    (args.out / "meta" / "resplit_mapping.json").write_text(json.dumps(mapping, indent=1) + "\n")
    print(json.dumps(new_info["splits"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
