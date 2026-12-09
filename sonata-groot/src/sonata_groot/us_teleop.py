"""Convert the UR7e teleop recordings (`us_teleop/vein_*/session_*`) into LeRobot v2.1.

These bags are not the old `DATA-US-POS` rig (see `rig.py`), and the
differences matter:

    /micrus/bmode                sensor_msgs/Image  mono8 793x800  27.4 Hz  (raw, not PNG)
    /wrist/d415/color/image_raw  sensor_msgs/Image  rgb8  640x480  14.9 Hz
    /tpv/camera/color/image_raw  sensor_msgs/Image  rgb8  640x480  30.0 Hz
    /robot/tcp_pose              PoseStamped  frame "base"          50 Hz
    /robot/wrench                WrenchStamped frame "base"         50 Hz

1. **Clock = header stamp, not bag receive time.** The wrist camera arrives
   ~69-79 ms after its stamp and the TPV ~35-45 ms (each bag's `check.txt`),
   while pose/wrench arrive within 0.2 ms. Receive time would shift the wrist
   image ~70 ms against the pose it is paired with; the stamp does not.
2. **Images are raw.** B-mode is single-channel; it is encoded as grey (Y only,
   neutral chroma) so a decoder returns R=G=B. 793 px is odd and yuv420p needs
   even sizes, so ONE black column is padded on the right -- no pixel is
   resampled or dropped.
3. **One grid for everything** (`fps`, default 15 Hz = the wrist camera rate),
   on the overlap of all five topics. Pose is SLERP'd, wrench linear, every image
   stream takes its nearest frame. Uniform by construction (GR00T-H chunks by
   index -- see `rig.resample`).

Schema is the rig's, unchanged, so the same loader/contract/eval apply:

    observation.state             7   x, y, z, qx, qy, qz, qw   metres, base
    action                        7   absolute pose at t+1 (== state[t+1])
    observation.state_delta       6   per-step [dxyz, axis-angle]
    observation.meta.force_torque 6   fx, fy, fz, tx, ty, tz    base
    observation.meta.teleop_twist 6   commanded vx, vy, vz (m/s), wx, wy, wz (rad/s), in the
                                      twist's own header frame (recorded per episode); held
                                      from the last command at or before each grid time

The commanded twist is NOT the action (the action stays the measured next pose); it is
exported so the command, its pauses and its speed can be analysed and used later.

Per episode, `episodes.jsonl` also gets (2026-12-07, CAPTURE_PROTOCOL.md):

    marks   operator key events from /episode/marks (std_msgs/String, timed by bag receive
            time) and /episode/events (EpisodeEvent, header stamp): key, name, t_s from the
            first grid row, the nearest grid frame. Keys A/B/R/F are named view_onset /
            view_complete / recovery_start / failure_onset.
    labels  the row of the session's label sheet `labels_<session_id>.csv`, when one exists.
            Its `command` (A / B / both) sets the episode's language to one fixed sentence,
            and its `outcome` replaces the recorder's.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Sequence

import numpy as np

from . import derived_state as DS
from .rig import FORCE_COLUMN, _slerp_pose, video_key

logger = logging.getLogger(__name__)

POSE_TOPIC = "/robot/tcp_pose"
WRENCH_TOPIC = "/robot/wrench"
STREAM_TOPICS: dict[str, str] = {           # stream name -> topic
    "ultrasound": "/micrus/bmode",
    "wrist_camera": "/wrist/d415/color/image_raw",
    "tpv_camera": "/tpv/camera/color/image_raw",
}
DEFAULT_FPS = 15.0
TRAIN_OUTCOMES = ("success", "recovery")

TWIST_TOPIC = "/teleop/twist"
TWIST_COLUMN = "observation.meta.teleop_twist"
TWIST_NAMES = ["vx", "vy", "vz", "wx", "wy", "wz"]
MARKS_TOPIC = "/episode/marks"        # std_msgs/String (the capture PC's teleop GUI)
EVENTS_TOPIC = "/episode/events"      # usrig_interfaces/EpisodeEvent (the usrig_episode stack)
MARK_NAMES = {"A": "view_onset", "B": "view_complete",
              "R": "recovery_start", "F": "failure_onset"}

# CAPTURE_PROTOCOL.md section 2.4: the only three instructions, copied exactly.
COMMAND_SENTENCES = {
    "A": "At the bifurcation of vein 2, take branch A.",
    "B": "At the bifurcation of vein 2, take branch B.",
    "both": "At the bifurcation of vein 2, show both branches.",
}
# Label-sheet outcome -> the converter's outcome vocabulary.
LABEL_OUTCOMES = {"success": "success", "recovery_success": "recovery",
                  "failure": "failure", "discard": "discard"}


def vein_task(vein: str) -> str:
    """`vein_1` -> 'Scan vein 1 with the ultrasound probe.' One fixed command per vein.

    Only the Nov 2026 `vein_<N>` folders get a sentence from their name. Any other folder
    (e.g. `bifurcated_vein`, the Dec 2026 campaign) must carry a label sheet whose `command`
    sets the language; without one this refuses rather than invent a sentence
    ('Scan vein vein ...' before 2026-12-08).
    """
    head, _, n = vein.partition("_")
    if head != "vein" or not n.isdigit():
        raise ValueError(
            f"folder {vein!r} is not vein_<N>, so it has no default instruction: put a "
            f"labels_<session>.csv with a command (A / B / both) per episode in the session "
            f"folder (CAPTURE_PROTOCOL.md section 5)")
    return f"Scan vein {n} with the ultrasound probe."


def stamp_s(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def nearest_index(src_t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the nearest `src_t` sample to each grid time (ties -> earlier)."""
    j = np.searchsorted(src_t, grid).clip(1, len(src_t) - 1)
    left, right = src_t[j - 1], src_t[j]
    return np.where(np.abs(grid - left) <= np.abs(right - grid), j - 1, j)


def make_grid(starts: Sequence[float], ends: Sequence[float], fps: float) -> np.ndarray:
    """Uniform grid over the overlap of every stream's [start, end]."""
    lo, hi = max(starts), min(ends)
    assert hi > lo, f"streams do not overlap: lo={lo} hi={hi}"
    return lo + np.arange(int(np.floor((hi - lo) * fps)) + 1) / fps


def hold_previous(src_t: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The last value at or before each grid time; zeros before the first sample.

    A teleop command is a step signal (it holds until the next message), so it is
    sampled, not interpolated: interpolation would invent ramps the operator never sent.
    """
    values = np.asarray(values, dtype=np.float64)
    j = np.searchsorted(np.asarray(src_t), grid, side="right") - 1
    out = np.zeros((len(grid), values.shape[1]))
    ok = j >= 0
    out[ok] = values[j[ok]]
    return out


def parse_mark(text: str) -> tuple[str, str | None]:
    """(key, name) from a /episode/marks message.

    No mark was ever recorded before 2026-12-07, so the format is not fixed yet. Accepted:
    a bare key ("A"), or JSON with the key under "key", "mark", "cmd" or "kind"
    ({"key": "B"}). The name is MARK_NAMES[key] when the key is one of A/B/R/F, else None,
    and the raw text is kept by the caller either way.
    """
    s = text.strip()
    key = s
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            obj = {}
        key = next((str(obj[k]) for k in ("key", "mark", "cmd", "kind") if k in obj), s)
    key = key.strip()
    name = MARK_NAMES.get(key.upper()) if len(key) == 1 else None
    return (key.upper() if name else key), name


@dataclass
class Episode:
    """One source episode and where it lands in the dataset."""

    bag_dir: Path            # directory holding the .mcap (may be an override)
    meta_dir: Path           # the SSD episode dir (meta.json, check.txt)
    vein: str
    session: str
    episode: int
    outcome: str
    split: str
    task: str = ""                                   # language; vein_task(vein) when empty
    labels: dict[str, str] | None = None             # the label-sheet row, if any

    def language(self) -> str:
        return self.task or vein_task(self.vein)


def read_episode(bag_dir: Path, streams: Sequence[str]) -> dict[str, Any]:
    """Read pose, wrench and the requested image streams, on header-stamp time."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    topic_stream = {STREAM_TOPICS[s]: s for s in streams}
    want = {POSE_TOPIC, WRENCH_TOPIC, TWIST_TOPIC, *topic_stream}
    optional = {MARKS_TOPIC, EVENTS_TOPIC}            # absent in some stacks; may be empty
    pt, pose, wt, wrench = [], [], [], []
    tt, twist, frames = [], [], set()
    marks: list[dict[str, Any]] = []
    it: dict[str, list[float]] = {s: [] for s in streams}
    im: dict[str, list[np.ndarray]] = {s: [] for s in streams}
    with AnyReader([bag_dir], default_typestore=ts) as r:
        cons = [c for c in r.connections if c.topic in want | optional]
        missing = want - {c.topic for c in cons}
        assert not missing, f"{bag_dir}: missing topics {sorted(missing)}"
        events_ok = True
        for c, log_ns, raw in r.messages(connections=cons):
            if c.topic == EVENTS_TOPIC:
                # A custom message type: rosbags can only decode it if the bag carries
                # its definition. Never let an undecodable event stream sink the episode.
                if not events_ok:
                    continue
                try:
                    m = r.deserialize(raw, c.msgtype)
                except Exception as e:  # noqa: BLE001
                    logger.warning("%s: cannot decode %s (%s); its events are skipped",
                                   bag_dir, EVENTS_TOPIC, e)
                    events_ok = False
                    continue
            else:
                m = r.deserialize(raw, c.msgtype)
            if c.topic == TWIST_TOPIC:
                lin, ang = m.twist.linear, m.twist.angular
                tt.append(stamp_s(m.header)); frames.add(m.header.frame_id)
                twist.append([lin.x, lin.y, lin.z, ang.x, ang.y, ang.z])
            elif c.topic == MARKS_TOPIC:
                # std_msgs/String has no header: time it by bag receive time, which
                # tracks the header clock to ~0.2 ms on the capture PC (check.txt).
                key, name = parse_mark(m.data)
                marks.append({"topic": c.topic, "t": log_ns * 1e-9, "key": key, "name": name,
                              "raw": m.data})
            elif c.topic == EVENTS_TOPIC:
                if m.kind not in ("key", "view_reached", "phase", "outcome", "perturbation"):
                    continue
                marks.append({"topic": c.topic, "t": stamp_s(m.header), "key": m.kind,
                              "name": None, "raw": m.value})
            elif c.topic == POSE_TOPIC:
                p, q = m.pose.position, m.pose.orientation
                pt.append(stamp_s(m.header)); pose.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            elif c.topic == WRENCH_TOPIC:
                f, tq = m.wrench.force, m.wrench.torque
                wt.append(stamp_s(m.header)); wrench.append([f.x, f.y, f.z, tq.x, tq.y, tq.z])
            else:
                s = topic_stream[c.topic]
                ch = {"mono8": 1, "rgb8": 3}.get(m.encoding)
                assert ch, f"{bag_dir}: {c.topic} encoding {m.encoding!r} not handled"
                assert m.step == m.width * ch, f"{bag_dir}: {c.topic} has row padding"
                it[s].append(stamp_s(m.header))
                im[s].append(np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch))

    def _sorted(t, *arrs):
        o = np.argsort(t, kind="stable")
        t = np.asarray(t)[o]
        keep = np.r_[True, np.diff(t) > 0]
        return (t[keep], *[np.asarray(a)[o][keep] if not isinstance(a, list)
                           else [a[i] for i in o[keep]] for a in arrs])

    pt, pose = _sorted(pt, np.asarray(pose))
    wt, wrench = _sorted(wt, np.asarray(wrench))
    assert len(tt) > 0, f"{bag_dir}: {TWIST_TOPIC} has no messages"
    tt, twist = _sorted(tt, np.asarray(twist))
    out = {"pose_t": pt, "pose": pose, "wrench_t": wt, "wrench": wrench, "img_t": {}, "img": {},
           "twist_t": tt, "twist": twist, "twist_frame_id": sorted(frames),
           "marks": sorted(marks, key=lambda d: d["t"])}
    for s in streams:
        assert len(it[s]) > 1, f"{bag_dir}: {s} has <2 frames"
        t, frames = _sorted(it[s], im[s])
        out["img_t"][s], out["img"][s] = t, frames
    return out


def resample_episode(data: dict[str, Any], fps: float) -> dict[str, Any]:
    """Uniform grid on the overlap of all topics; nearest image, SLERP pose, linear wrench."""
    streams = list(data["img_t"])
    # Header stamps are epoch seconds (~1.8e9): shift to the earliest sample so
    # float64 keeps sub-nanosecond resolution on the grid.
    t0 = min(data["pose_t"][0], data["wrench_t"][0], *[data["img_t"][s][0] for s in streams])
    data = {**data, "pose_t": data["pose_t"] - t0, "wrench_t": data["wrench_t"] - t0,
            "img_t": {s: data["img_t"][s] - t0 for s in streams}}
    starts = [data["pose_t"][0], data["wrench_t"][0], *[data["img_t"][s][0] for s in streams]]
    ends = [data["pose_t"][-1], data["wrench_t"][-1], *[data["img_t"][s][-1] for s in streams]]
    grid = make_grid(starts, ends, fps)
    steps = np.diff(grid)
    assert np.abs(steps - 1.0 / fps).max() < 1e-9, "grid not uniform"
    state = _slerp_pose(data["pose_t"], data["pose"], grid)
    ft = np.stack([np.interp(grid, data["wrench_t"], data["wrench"][:, i]) for i in range(6)], 1)
    idx, off = {}, {}
    for s in streams:
        i = nearest_index(data["img_t"][s], grid)
        idx[s] = i
        off[s] = np.abs(data["img_t"][s][i] - grid)
    out = {"grid": grid, "state": state, "force_torque": ft, "img_index": idx, "img_offset": off,
           "t0": t0}
    if "twist_t" in data:
        out["teleop_twist"] = hold_previous(np.asarray(data["twist_t"]) - t0, data["twist"], grid)
    out["marks"] = []
    for mk in data.get("marks", []):
        t_rel = float(mk["t"] - t0 - grid[0])          # seconds from the first grid row
        frame = int(np.clip(np.rint(t_rel * fps), 0, len(grid) - 1))
        out["marks"].append({"key": mk["key"], "name": mk["name"], "t_s": round(t_rel, 4),
                             "frame": frame, "inside": bool(0.0 <= t_rel <= grid[-1] - grid[0]),
                             "topic": mk["topic"], "raw": mk["raw"]})
    return out


def encode_video(frames: Sequence[np.ndarray], order: np.ndarray, path: Path,
                 fps: float, crf: int) -> tuple[int, int]:
    """H.264 yuv420p, high quality. Grey frames stay grey; odd sizes padded by 1 px."""
    h, w, ch = frames[0].shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "gray" if ch == 1 else "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-threads", "2", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in order:
            proc.stdin.write(frames[int(i)].tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        code = proc.wait()
    assert code == 0, f"ffmpeg failed writing {path}: {err}"
    return h + (h % 2), w + (w % 2)


def write_episode(ep: Episode, ep_index: int, task_index: int, out_root: Path,
                  streams: Sequence[str], fps: float, crf: int) -> dict[str, Any]:
    """Read, resample and write one episode. Returns its episodes.jsonl record."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = read_episode(ep.bag_dir, streams)
    r = resample_episode(data, fps)
    n = int(r["grid"].size)
    state = r["state"]
    action = np.roll(state, -1, axis=0)
    action[-1] = state[-1]
    delta = DS.pose_delta(state)
    extra_cols = {}
    if "teleop_twist" in r:
        extra_cols[TWIST_COLUMN] = pa.array([x.tolist() for x in r["teleop_twist"]])
    table = pa.table({
        "episode_index": pa.array([ep_index] * n, pa.int32()),
        "frame_index": pa.array(list(range(n)), pa.int32()),
        "timestamp": pa.array((r["grid"] - r["grid"][0]).tolist(), pa.float64()),
        "task_index": pa.array([task_index] * n, pa.int32()),
        "observation.state": pa.array([x.tolist() for x in state]),
        "action": pa.array([x.tolist() for x in action]),
        DS.STATE_DELTA_COLUMN: pa.array([x.tolist() for x in delta]),
        FORCE_COLUMN: pa.array([x.tolist() for x in r["force_torque"]]),
        **extra_cols,
    })
    out_pq = out_root / "data" / f"chunk-{ep_index // 1000:03d}" / f"episode_{ep_index:06d}.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_pq)
    shapes, sync = {}, {}
    for s in streams:
        path = out_root / "videos" / f"episode_{ep_index:06d}" / f"{video_key(s)}.mp4"
        shapes[s] = encode_video(data["img"][s], r["img_index"][s], path, fps, crf)
        o = r["img_offset"][s] * 1e3
        sync[s] = {"median_ms": round(float(np.median(o)), 2), "max_ms": round(float(o.max()), 2),
                   "native_frames": int(len(data["img_t"][s])),
                   "unique_frames_used": int(len(np.unique(r["img_index"][s])))}
    twist_rec = {}
    if "teleop_twist" in r:
        speed = np.linalg.norm(r["teleop_twist"][:, :3], axis=1) * 1e3
        twist_rec = {"has_teleop_twist": True,
                     "teleop_twist_frame_id": data.get("twist_frame_id", []),
                     "teleop_zero_frac": round(float(np.mean(speed < 0.1)), 4),
                     "teleop_max_speed_mm_s": round(float(speed.max()), 2)}
    return {
        **twist_rec,
        "marks": r["marks"],
        "labels": ep.labels,
        "episode_index": ep_index, "tasks": [ep.language()], "task_index": task_index,
        "length": n, "split": ep.split, "vein": ep.vein, "session": ep.session,
        "source_episode": ep.episode, "outcome": ep.outcome,
        "source_bag": f"{ep.vein}/{ep.session}/episode_{ep.episode:03d}",
        "bag_override": ep.bag_dir != ep.meta_dir,
        "dt": 1.0 / fps, "image_shapes": {s: list(v) for s, v in shapes.items()},
        "image_sync": sync,
        "force_max_n": round(float(np.linalg.norm(r["force_torque"][:, :3], axis=1).max()), 2),
    }


def load_labels(session_dir: Path) -> dict[int, dict[str, str]] | None:
    """The session's label sheet (CAPTURE_PROTOCOL.md section 5) keyed by episode, or None.

    Looks for exactly one `labels_*.csv` in the session directory. Every row must name an
    episode, a known outcome, and (when given) a known command; anything else is an error,
    because a silently wrong label trains the wrong behaviour.
    """
    files = sorted(Path(session_dir).glob("labels_*.csv"))
    if not files:
        return None
    assert len(files) == 1, f"{session_dir}: more than one label sheet: {[f.name for f in files]}"
    with open(files[0], newline="") as fh:
        header = [h.strip() for h in (fh.readline().split(","))]
    if "type" in header and "command" not in header:
        # A detection-protocol sheet (CAPTURE_PROTOCOL.md v2, 2026-12-08): no branch command, outcomes ok/discard.
        # It is read by ../bifurcation-detection, not by this converter.
        logger.info("%s: detection label sheet (protocol v2); not used for the policy dataset", files[0].name)
        return None
    out: dict[int, dict[str, str]] = {}
    with open(files[0], newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            where = f"{files[0].name} line {i}"
            assert row.get("episode", "").isdigit(), f"{where}: episode {row.get('episode')!r}"
            ep = int(row["episode"])
            assert ep not in out, f"{where}: episode {ep} labelled twice"
            assert row.get("outcome") in LABEL_OUTCOMES, (
                f"{where}: outcome {row.get('outcome')!r} not in {sorted(LABEL_OUTCOMES)}")
            cmd = row.get("command", "")
            assert cmd == "" or cmd in COMMAND_SENTENCES, (
                f"{where}: command {cmd!r} not in {sorted(COMMAND_SENTENCES)}")
            assert row["outcome"] == "discard" or cmd, f"{where}: a kept episode needs a command"
            out[ep] = row
    return out


def plan_episodes(sessions: Sequence[Path], train_sessions: set[tuple[str, str]],
                  overrides: dict[str, Path] | None = None,
                  include_failures: bool = True) -> list[Episode]:
    """Episodes in dataset order: train, then test, then failures. Discards dropped.

    Split is BY SESSION: (vein, session) in `train_sessions` -> train, else test.
    Failure episodes are kept (for evaluation only) in their own `failure` split
    so no training include ever picks them up.
    """
    overrides = overrides or {}
    eps: list[Episode] = []
    for sdir in sessions:
        vein, session = sdir.parent.name, sdir.name
        rows = list(csv.DictReader(open(sdir / "episodes.csv")))
        labels = load_labels(sdir)
        if labels is not None:
            have = {int(r["episode"]) for r in rows}
            assert set(labels) == have, (
                f"{sdir}: the label sheet and episodes.csv disagree on episodes: only in "
                f"labels {sorted(set(labels) - have)}, only in episodes.csv {sorted(have - set(labels))}")
        for row in rows:
            outcome = (row.get("outcome") or "").strip()
            lab = labels.get(int(row["episode"])) if labels is not None else None
            if lab is not None:
                outcome = LABEL_OUTCOMES[lab["outcome"]]
                split_planned = (lab.get("split") or "").strip()
                in_train = (vein, session) in train_sessions
                assert split_planned in ("", "train" if in_train else "test"), (
                    f"{sdir} episode {row['episode']}: label sheet says split "
                    f"{split_planned!r} but this session is {'train' if in_train else 'test'} "
                    f"in this conversion (--train)")
            if outcome == "discard":
                continue
            assert outcome in ("success", "recovery", "failure"), (
                f"{sdir} episode {row['episode']}: unknown outcome {outcome!r}")
            if outcome == "failure" and not include_failures:
                continue
            k = int(row["episode"])
            meta_dir = sdir / f"episode_{k:03d}"
            key = f"{vein}/{session}/episode_{k:03d}"
            split = ("failure" if outcome == "failure"
                     else "train" if (vein, session) in train_sessions else "test")
            task = COMMAND_SENTENCES[lab["command"]] if lab and lab.get("command") else ""
            eps.append(Episode(bag_dir=overrides.get(key, meta_dir), meta_dir=meta_dir,
                               vein=vein, session=session, episode=k,
                               outcome=outcome, split=split, task=task, labels=lab))
    order = {"train": 0, "test": 1, "failure": 2}
    return sorted(eps, key=lambda e: (order[e.split], e.vein, e.session, e.episode))


def write_meta(out_root: Path, records: list[dict[str, Any]], tasks: list[str],
               streams: Sequence[str], fps: float, extra: dict[str, Any]) -> dict[str, Any]:
    """info.json / episodes.jsonl / tasks.jsonl. Splits are contiguous index ranges."""
    records = sorted(records, key=lambda r: r["episode_index"])
    splits: dict[str, str] = {}
    for name in ("train", "test", "failure"):
        idx = [r["episode_index"] for r in records if r["split"] == name]
        if idx:
            assert idx == list(range(idx[0], idx[-1] + 1)), f"split {name} not contiguous"
            # INCLUSIVE end: GR00T-H's own split parser reads "a:b" inclusively, so an
            # exclusive end put the first test episode into train (found 2026-11-28).
            # This is the format verify_dataset.py --fix-splits writes.
            splits[name] = f"{idx[0]}:{idx[-1]}"
    shapes = records[0]["image_shapes"]
    for r in records:
        assert r["image_shapes"] == shapes, f"episode {r['episode_index']} image shapes differ"
    names = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    info = {
        "codebase_version": "v2.1",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
        "fps": fps, "robot_type": "ur7e_teleop_ultrasound",
        "image_streams": list(streams),
        "total_episodes": len(records), "total_frames": int(sum(r["length"] for r in records)),
        "total_chunks": 1, "chunks_size": 1000, "splits": splits,
        "features": {
            "action": {"dtype": "float32", "shape": [7], "names": names},
            "observation.state": {"dtype": "float32", "shape": [7], "names": names},
            DS.STATE_DELTA_COLUMN: {"dtype": "float32", "shape": [6],
                                    "names": list(DS.STATE_DELTA_NAMES)},
            FORCE_COLUMN: {"dtype": "float32", "shape": [6],
                           "names": ["fx", "fy", "fz", "tx", "ty", "tz"]},
            # Only datasets converted after 2026-12-07 carry it (resplit copies older ones).
            **({TWIST_COLUMN: {"dtype": "float32", "shape": [6], "names": TWIST_NAMES}}
               if records and all(r.get("has_teleop_twist") for r in records) else {}),
            **{video_key(s): {"dtype": "video", "shape": [*shapes[s], 3],
                              "names": ["height", "width", "channels"],
                              "video_info": {"video.fps": fps, "video.codec": "h264"}}
               for s in streams},
        },
        "source": "rosbag2 us_teleop (header-stamp clock; raw mono8/rgb8 images)",
        "coordinate_frame": "base", "translation_units": "metres",
        "split_policy": "by session; failures in their own split", "total_tasks": len(tasks),
        **extra,
    }
    meta = out_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    (meta / "tasks.jsonl").write_text("\n".join(
        json.dumps({"task_index": i, "task": t}) for i, t in enumerate(tasks)) + "\n")
    return info
