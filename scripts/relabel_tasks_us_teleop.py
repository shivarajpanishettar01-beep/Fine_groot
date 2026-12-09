#!/usr/bin/env python
"""Copy a us_teleop LeRobot dataset and replace each episode's language with its annotated task (rss27 RUN4 Run 2).

    python scripts/relabel_tasks_us_teleop.py --src ../data/lerobot/us_teleop_bif \
        --ann-root /home/user/workspace/shiv/ann/runtime/home/work --out ../data/lerobot/us_teleop_bif_lang

Only the language changes. Frames, videos, splits, episode order and every other column are copied unchanged.
The new language of an episode is the `task` field of the usann file
<ann-root>/<vein>_<YYYYMMDD>/ep_<NNNN>/steps.json (the episode-level instruction). The narrated
`global_description` and the per-step text are NOT used: the first describes the outcome and the second changes
within the episode, so neither could be given to the policy at test time without leaking when the operator moves on.
Every episode must have a non-empty task, or the script stops. Writes meta/task_relabel.json (episode -> old task,
new task, provenance, qa_status). Statistics are copied; they do not depend on language, and
`run_train.py --prepare` regenerates them anyway. The output folder must not exist. Videos are copied (exFAT).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def ann_file(ann_root: Path, source_bag: str) -> Path:
    vein, session, ep = source_bag.split("/")
    return ann_root / f"{vein}_{session.split('_')[1]}" / f"ep_{int(ep.split('_')[1]):04d}" / "steps.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--ann-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        print(f"{a.out} exists; refusing to overwrite", file=sys.stderr)
        return 2

    eps = [json.loads(x) for x in (a.src / "meta" / "episodes.jsonl").read_text().splitlines() if x.strip()]
    new_task: dict[int, str] = {}
    rows = []
    for e in eps:
        f = ann_file(a.ann_root, e["source_bag"])
        j = json.loads(f.read_text())
        t = (j.get("task") or "").strip()
        if not t:
            print(f"episode {e['episode_index']} ({e['source_bag']}): empty task in {f}", file=sys.stderr)
            return 3
        new_task[e["episode_index"]] = t
        rows.append({"episode_index": e["episode_index"], "source_bag": e["source_bag"], "split": e["split"],
                     "old_task": e["tasks"][0], "new_task": t, "provenance": j.get("provenance"),
                     "qa_status": j.get("qa_status"), "steps_json_created": j.get("created")})
    names = sorted(set(new_task.values()))
    index_of = {t: i for i, t in enumerate(names)}

    a.out.mkdir(parents=True)
    shutil.copytree(a.src / "videos", a.out / "videos", copy_function=shutil.copyfile)
    (a.out / "data").mkdir()
    for d in sorted((a.src / "data").iterdir()):
        (a.out / "data" / d.name).mkdir()
        for p in sorted(d.glob("*.parquet")):
            t = pq.read_table(p)
            ei = t.column("episode_index").to_pylist()
            assert len(set(ei)) == 1, p
            idx = index_of[new_task[ei[0]]]
            col = t.schema.get_field_index("task_index")
            t = t.set_column(col, t.schema.field(col), pa.array([idx] * t.num_rows, t.schema.field(col).type))
            pq.write_table(t, a.out / "data" / d.name / p.name)
    meta = a.out / "meta"
    meta.mkdir()
    for f in (a.src / "meta").iterdir():
        if f.name not in ("episodes.jsonl", "tasks.jsonl"):
            shutil.copyfile(f, meta / f.name)
    with open(meta / "episodes.jsonl", "w") as fh:
        for e in eps:
            e = dict(e)
            e["tasks"] = [new_task[e["episode_index"]]]
            e["task_index"] = index_of[e["tasks"][0]]
            fh.write(json.dumps(e) + "\n")
    (meta / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                              for t, i in index_of.items()))
    info = json.loads((meta / "info.json").read_text())
    if "total_tasks" in info:
        info["total_tasks"] = len(names)
        (meta / "info.json").write_text(json.dumps(info, indent=4))
    (meta / "task_relabel.json").write_text(json.dumps(
        {"source_dataset": a.src.name, "annotation_field": "steps.json:task", "n_tasks": len(names),
         "episodes": rows}, indent=1))
    print(f"wrote {a.out}: {len(eps)} episodes, {len(names)} distinct tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
