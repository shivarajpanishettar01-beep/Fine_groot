#!/usr/bin/env python
"""Score one live session against annotations made afterwards (analysis environment).

    python scripts/summarise_live.py --detector results/v2/live_detectors/<name> --session live_20270115 \
        --annotations annotations_live_20270115.csv

The annotation file has the columns scan,state,start_frame,end_frame. Frame numbers are the PNG names in scan_<number>/frames,
both ends included. States follow docs/LABEL_RULE.md: `branches` (both branches visible) and `split` (still joined). A scan
in which neither appears gets one row with state `none` and no frames. Every scan of the session must be in the file.
The annotator must not see scores.csv.

The detector and the time-only baseline are scored on the same frames with the same rule. Writes summary.json and scans.csv
into the session folder.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bifdet.eval.robot_metrics import replay_episode, robot_metrics
from bifdet.live import load_detector
from bifdet.utils.io import RESULTS, write_json

STATES = {"branches", "split", "none"}


def windows(ann: pd.DataFrame, stamps: pd.Series, t0: float, state: str) -> list[tuple[float, float]]:
    out = []
    for r in ann[ann["state"] == state].itertuples():
        for k in (r.start_frame, r.end_frame):
            if k not in stamps.index:
                raise SystemExit(f"scan {r.scan}: frame {k} does not exist")
        if r.end_frame < r.start_frame:
            raise SystemExit(f"scan {r.scan}: the end is before the start")
        out.append((float(stamps[r.start_frame] - t0), float(stamps[r.end_frame] - t0)))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    a = ap.parse_args()
    root = RESULTS / "live" / a.session
    _, time_head, info = load_detector(a.detector)
    ann = pd.read_csv(a.annotations)
    if not set(ann["state"]) <= STATES:
        raise SystemExit(f"unknown states: {sorted(set(ann['state']) - STATES)}")
    folders = sorted(root.glob("scan_*"))
    scans = {json.loads((p / "scan.json").read_text())["scan"]: p for p in folders}
    if not scans:
        raise SystemExit(f"no scans in {root}")
    if set(ann["scan"]) != set(scans):
        raise SystemExit(f"annotations and scans differ: {sorted(set(ann['scan']) ^ set(scans))}")

    rows: dict[str, list[dict]] = {"detector": [], "time_only": []}
    delays, failed, sources, received, scored = [], [], set(), 0, 0
    for n, p in scans.items():
        meta = json.loads((p / "scan.json").read_text())
        if meta["detector_id"] != info["id"]:
            raise SystemExit(f"scan {n} was recorded with another detector ({meta['detector_id']}, not {info['id']})")
        sources.add("live" if meta["source"] == "live" else "bag")
        if meta["status"] != "complete":
            failed.append({"scan": n, "status": meta["status"], "error": meta.get("error")})
            continue
        s = pd.read_csv(p / "scores.csv")
        stamps = pd.read_csv(p / "frames.csv").set_index("frame")["stamp"]
        here = ann[ann["scan"] == n]
        if (here["state"] == "none").any() and len(here) > 1:
            raise SystemExit(f"scan {n}: `none` together with other states")
        view, join = (windows(here, stamps, meta["first_stamp"], k) for k in ("branches", "split"))
        t = s["t"].to_numpy(float)
        for name, y, theta in (("detector", s["score"].to_numpy(float), info["theta"]),
                               ("time_only", time_head.score(t[:, None]), info["time_theta"])):
            r = replay_episode(t, y, view, theta, info["refractory_s"], info["match_tol_s"], join)
            rows[name].append({"scan": n, "vein": meta["vein"], **r})
        if len(rows["detector"][-1]["event_times"]) != int(s["event"].sum()):
            raise SystemExit(f"scan {n}: the detections shown live differ from the rule applied afterwards")
        delays.append(s["delay_ms"].to_numpy(float))
        received, scored = received + meta["frames_received"], scored + meta["frames_scored"]
    if not delays:
        raise SystemExit("no complete scan")
    if len(sources) > 1:
        raise SystemExit("the session mixes live scans and bags")
    d = np.concatenate(delays)
    out = {"session": a.session, "source": sources.pop(), "detector": info["name"], "detector_id": info["id"],
           "theta": info["theta"], "theta_source": info["theta_source"], "n_scans": len(scans), "failed_scans": failed,
           "frames_received": received, "frames_scored": scored,
           "delay_ms": {"median": float(np.median(d)), "p95": float(np.percentile(d, 95)), "max": float(d.max())}}
    tables = []
    for name, r in rows.items():
        df = pd.DataFrame(r)
        tgt, non = df[df["target"]], df[~df["target"]]
        out[name] = {**robot_metrics(df), "scans_detected": int((tgt["n_tp"] > 0).sum()),
                     "scans_with_false_detection": int((df["n_fp"] > 0).sum()),
                     "nontarget_scans_with_false_detection": int((non["n_fp"] > 0).sum())}
        tables.append(df.assign(method=name))
    pd.concat(tables).to_csv(root / "scans.csv", index=False)
    write_json(root / "summary.json", out)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
