#!/usr/bin/env python
"""Run an exported detector on the live ultrasound stream (GPU environment, ROS 2 sourced). It never moves the robot.

    # in the lab, one command for a whole session; a person teleoperates the robot
    python scripts/run_live.py --detector results/v2/live_detectors/<name> --session live_20270115 --operator op1
    # the same code on a recorded bag, to check it before the lab
    python scripts/run_live.py --detector results/v2/live_detectors/<name> --session check_1 --bag <bag folder>

For every scan: type the vein that will be scanned (or q to finish), press Enter to start, Ctrl+C to end. Every started scan is
kept, also a failed one. Files go to results/<run>/live/<session>/scan_<number>/ (see docs/LIVE_DETECTION.md).
--hide keeps the score and the detections off the screen, so that they cannot influence the operator.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bifdet.data.frames import SIZE, match_training_shape, to_model_size
from bifdet.live import (US_TOPIC, WARMUP_FRAMES, BagSource, Frame, LatestFrame, OnlineRule, Recorder, RosSource, load_detector)
from bifdet.utils.io import REPO, RESULTS

NO_FRAME_S = 5.0


def code_version() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def build_encoder(folder: Path, info: dict[str, Any]) -> Any:
    from train_groot import _encoder

    enc = _encoder({"pipeline_profile": info["pipeline_profile"]})
    if info["adapters"]:
        enc.load_lora(folder / info["adapters"])
    return enc


def scan(folder: Path, a: argparse.Namespace, info: dict[str, Any], score: Callable[[np.ndarray], float],
         meta: dict[str, Any]) -> None:
    """One scan, from the first frame to Ctrl+C (or the end of the bag)."""
    latest, rule = LatestFrame(), OnlineRule(info["theta"], info["refractory_s"])
    rec = Recorder(folder, meta)
    count = 0

    def on_image(stamp: float, grey: np.ndarray) -> None:
        nonlocal count
        f = Frame(count, stamp, time.perf_counter(), grey)
        count += 1
        rec.frame(f)
        latest.put(f)

    src = BagSource(a.bag, on_image, rec.signal, a.topic) if a.bag else RosSource(on_image, rec.signal, a.topic)
    status, extra, t0, last, n_scored, n_events, shown = "failed", {}, None, -np.inf, 0, 0, 0.0
    try:
        src.start()
        waiting = time.perf_counter()
        while True:
            f = latest.take(timeout=0.2)
            if f is None:
                if src.error is not None:
                    raise src.error
                if src.finished.is_set():
                    break
                if time.perf_counter() - waiting > NO_FRAME_S:
                    raise RuntimeError(f"no ultrasound frame for {NO_FRAME_S:.0f} s on {a.topic}")
                continue
            waiting = time.perf_counter()
            if f.stamp <= last:                                # a repeated or late message
                continue
            t0, last = f.stamp if t0 is None else t0, f.stamp
            image = to_model_size(match_training_shape(f.grey, tuple(info["video_shape"]), a.fit))
            p = score(image)
            event = rule.update(f.stamp - t0, p)
            delay = (time.perf_counter() - f.received) * 1000
            rec.score(f, f.stamp - t0, p, event, delay)
            if n_scored == 0:
                rec.model_input(image)
            n_scored, n_events = n_scored + 1, n_events + event
            if not a.hide and (event or time.perf_counter() - shown > 0.2):
                shown = time.perf_counter()
                print(f"  {f.stamp - t0:6.1f} s   p = {p:.3f}   {'BRANCH VIEW' if p >= rule.theta else '':11s}   {delay:4.0f} ms"
                      + ("   << detection" if event else ""), flush=True)
        status = "complete"
    except KeyboardInterrupt:
        status = "complete" if n_scored else "failed"
    except Exception as e:
        extra["error"] = repr(e)
        raise
    finally:
        src.close()
        rec.close(status, first_stamp=t0, frames_received=count, frames_scored=n_scored, **extra)
        print(f"  {rec.info['status']}: {n_scored} of {count} frames scored" + ("" if a.hide else f", {n_events} detections"))
    if rec.error is not None:
        raise RuntimeError("the scan could not be saved") from rec.error


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", type=Path, required=True, help="folder written by scripts/export_live_detector.py")
    ap.add_argument("--session", required=True, help="a new name; not a session of the training dataset")
    ap.add_argument("--operator", default="", help="a code such as op1, not a name")
    ap.add_argument("--bag", type=Path, default=None, help="play a recorded bag instead of the live topics")
    ap.add_argument("--topic", default=US_TOPIC)
    ap.add_argument("--fit", choices=["exact", "stretch", "pad"], default="exact")
    ap.add_argument("--hide", action="store_true", help="do not show scores and detections")
    a = ap.parse_args()
    if not re.fullmatch(r"\w[\w-]*", a.session):
        ap.error("--session: letters, digits, _ and - only")
    head, _, info = load_detector(a.detector)
    if not a.bag and a.session in info["dataset_sessions"]:
        ap.error(f"{a.session} is a session of the labelled dataset; a live test needs a new session")
    if info["theta_source"] == "in_sample":
        print("WARNING: this threshold was set on training frames. Use it only to check the pipeline.")
    out = RESULTS / "live" / a.session

    print(f"loading {info['name']} (id {info['id']}) ...", flush=True)
    enc = build_encoder(a.detector, info)

    def score(image: np.ndarray) -> float:
        return float(head.score(enc.encode_all(image[None]))[0])

    for _ in range(WARMUP_FRAMES):                             # the first passes on the GPU are slow
        score(np.zeros(SIZE, np.uint8))

    meta = {"session": a.session, "operator": a.operator, "source": str(a.bag) if a.bag else "live", "topic": a.topic,
            "fit": a.fit, "hidden": a.hide, "detector": info["name"], "detector_id": info["id"], "theta": info["theta"],
            "code_version": code_version()}
    while True:
        try:
            vein = "bag" if a.bag else input("\nvein to scan (1-4), or q to finish: ").strip()
            if vein == "q":
                break
            if not a.bag:
                if vein not in {"1", "2", "3", "4"}:
                    continue
                input("Enter to start, Ctrl+C to end the scan ")
        except (KeyboardInterrupt, EOFError):
            break
        number = 1 + max((int(p.name[5:]) for p in out.glob("scan_*")), default=0)
        print(f"scan {number}", flush=True)
        scan(out / f"scan_{number:03d}", a, info, score,
             {**meta, "scan": number, "vein": vein, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if a.bag:
            break
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
