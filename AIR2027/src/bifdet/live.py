"""Live branch-view detection: the exported detector, the online rule, the image source and the recorder.

Nothing here moves the robot. The detector only reads the ultrasound stream and writes its decision down.

The image source is either the ROS 2 topics of the rig or a recorded bag played at its recorded speed. The bag goes through
the same code, so the pipeline can be checked before the lab session.
"""
from __future__ import annotations

import csv
import hashlib
import json
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

US_TOPIC, POSE_TOPIC, WRENCH_TOPIC = "/micrus/bmode", "/robot/tcp_pose", "/robot/wrench"
WARMUP_FRAMES = 10


# ------------------------------------------------------------------------------------------------ detector
@dataclass(frozen=True)
class LinearHead:
    """The shared logistic head as plain numbers (scikit-learn is not installed in the GPU environment)."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def from_pipeline(cls, pipe: Any) -> LinearHead:
        scaler, reg = pipe[0], pipe[-1]
        if list(reg.classes_) != [0, 1]:
            raise ValueError(f"expected classes 0 and 1, got {list(reg.classes_)}")
        return cls(np.asarray(scaler.mean_, float), np.asarray(scaler.scale_, float), np.asarray(reg.coef_[0], float),
                   float(reg.intercept_[0]))

    def score(self, x: np.ndarray) -> np.ndarray:
        """(n, d) features -> probability of the branch view."""
        z = ((np.asarray(x, float) - self.mean) / self.scale) @ self.coef + self.intercept
        return np.exp(-np.logaddexp(0.0, -z))


def save_detector(folder: Path, head: LinearHead, time_head: LinearHead, info: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {f"{n}_{k}": getattr(h, k) for n, h in (("head", head), ("time", time_head))
              for k in ("mean", "scale", "coef", "intercept")}
    np.savez(folder / "heads.npz", **arrays)
    (folder / "detector.json").write_text(json.dumps(info, indent=2))


def load_detector(folder: Path) -> tuple[LinearHead, LinearHead, dict[str, Any]]:
    """(image head, time-only head, info). `info["id"]` changes when anything in the folder changes."""
    z = np.load(folder / "heads.npz")
    heads = [LinearHead(z[f"{n}_mean"], z[f"{n}_scale"], z[f"{n}_coef"], float(z[f"{n}_intercept"])) for n in ("head", "time")]
    info = json.loads((folder / "detector.json").read_text())
    h = hashlib.sha256()
    for p in sorted(q for q in folder.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(folder)).encode())
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    info["id"] = h.hexdigest()[:16]
    return heads[0], heads[1], info


class OnlineRule:
    """`detection.rule.events_from_scores`, one frame at a time."""

    def __init__(self, theta: float, refractory_s: float = 1.0) -> None:
        self.theta, self.refractory_s = theta, refractory_s
        self._above, self._last_event, self._last_t = False, -np.inf, -np.inf

    def update(self, t: float, score: float) -> bool:
        """True if a detection fires on this frame."""
        if t <= self._last_t:
            raise ValueError("times must increase")
        above = score >= self.theta
        event = above and not self._above and t - self._last_event >= self.refractory_s
        if event:
            self._last_event = t
        self._above, self._last_t = above, t
        return event


# ------------------------------------------------------------------------------------------------ stream
@dataclass(frozen=True)
class Frame:
    number: int              # counts every received frame, also the ones the detector had no time for
    stamp: float             # time in the message header, s
    received: float          # time.perf_counter() on arrival, s
    grey: np.ndarray


class LatestFrame:
    """Holds only the newest frame. If the detector is slower than the stream, older frames are skipped, not queued, so
    the delay cannot build up."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None

    def put(self, frame: Frame) -> None:
        with self._cond:
            self._frame = frame
            self._cond.notify()

    def take(self, timeout: float) -> Frame | None:
        with self._cond:
            if self._frame is None:
                self._cond.wait(timeout)
            f, self._frame = self._frame, None
            return f


def decode_image(msg: Any) -> np.ndarray:
    """sensor_msgs/Image -> (H, W) uint8 grey, copied."""
    channels = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3}.get(msg.encoding)
    if channels is None:
        raise ValueError(f"image encoding {msg.encoding!r} is not supported")
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    if channels == 1:
        return a.copy()
    a = a.reshape(msg.height, msg.width, 3)
    weights = np.array([0.299, 0.587, 0.114])
    return (a @ (weights if msg.encoding == "rgb8" else weights[::-1])).round().astype(np.uint8)


def stamp_s(header: Any) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def signal_values(msg: Any) -> list[float]:
    """Pose (x, y, z, qx, qy, qz, qw) or wrench (fx, fy, fz, tx, ty, tz)."""
    if hasattr(msg, "pose"):
        p, q = msg.pose.position, msg.pose.orientation
        return [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
    f, m = msg.wrench.force, msg.wrench.torque
    return [f.x, f.y, f.z, m.x, m.y, m.z]


OnImage = Callable[[float, np.ndarray], None]
OnSignal = Callable[[str, float, list[float]], None]


class _Source:
    """Calls `on_image` and `on_signal` from its own thread. `finished` is set when no more data will come."""

    def __init__(self, on_image: OnImage, on_signal: OnSignal, image_topic: str = US_TOPIC) -> None:
        self.on_image, self.on_signal, self.image_topic = on_image, on_signal, image_topic
        self.finished, self._quit = threading.Event(), threading.Event()
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._quit.set()
        if self._thread.is_alive():
            self._thread.join(5.0)

    def _guarded(self) -> None:
        try:
            self._run()
        except BaseException as e:  # noqa: BLE001  (handed to the main thread)
            self.error = e
        finally:
            self.finished.set()

    def _run(self) -> None:
        raise NotImplementedError


class RosSource(_Source):
    """The rig's live topics. Needs a sourced ROS 2 (its Python version must match this environment)."""

    def _run(self) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped, WrenchStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl+C belongs to the main thread
        node = rclpy.create_node("branch_view_detector")
        try:
            node.create_subscription(Image, self.image_topic, lambda m: self.on_image(stamp_s(m.header), decode_image(m)),
                                     qos_profile_sensor_data)
            for kind, name, topic in ((PoseStamped, "pose", POSE_TOPIC), (WrenchStamped, "wrench", WRENCH_TOPIC)):
                node.create_subscription(kind, topic, lambda m, n=name: self.on_signal(n, stamp_s(m.header), signal_values(m)),
                                         qos_profile_sensor_data)
            ex = SingleThreadedExecutor()
            ex.add_node(node)
            while not self._quit.is_set():
                ex.spin_once(timeout_sec=0.1)
        finally:
            node.destroy_node()
            rclpy.shutdown()


class BagSource(_Source):
    """A recorded ROS 2 bag, played at its recorded speed."""

    def __init__(self, bag: Path, *a: Any, **k: Any) -> None:
        super().__init__(*a, **k)
        self.bag = bag

    def _run(self) -> None:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_typestore

        names = {self.image_topic: "image", POSE_TOPIC: "pose", WRENCH_TOPIC: "wrench"}
        with AnyReader([self.bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
            cons = [c for c in r.connections if c.topic in names]
            if self.image_topic not in {c.topic for c in cons}:
                raise ValueError(f"{self.bag} has no topic {self.image_topic}")
            wall = first = None
            for c, log_ns, raw in r.messages(connections=cons):
                if wall is None:
                    wall, first = time.perf_counter(), log_ns
                wait = (log_ns - first) * 1e-9 - (time.perf_counter() - wall)
                if (wait > 0 and self._quit.wait(wait)) or self._quit.is_set():
                    return
                m = r.deserialize(raw, c.msgtype)
                if names[c.topic] == "image":
                    self.on_image(stamp_s(m.header), decode_image(m))
                else:
                    self.on_signal(names[c.topic], stamp_s(m.header), signal_values(m))


# ------------------------------------------------------------------------------------------------ recorder
class Recorder:
    """One folder per scan. Every received frame is stored without loss, also the frames the detector skipped.

    frames/<number>.png, frames.csv (number, stamp), signals.csv (pose and wrench), scores.csv (one row per scored frame),
    model_input.png (the first image as the model saw it), scan.json.
    """

    SCORES = ["frame", "stamp", "t", "score", "event", "delay_ms"]

    def __init__(self, folder: Path, info: dict[str, Any]) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "frames").mkdir()
        self.folder, self.info = folder, {**info, "status": "running"}
        self._write_info()
        self._q: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self.error: BaseException | None = None
        self._scores = open(folder / "scores.csv", "w", newline="")
        self._score_rows = csv.writer(self._scores)
        self._score_rows.writerow(self.SCORES)
        self._thread = threading.Thread(target=self._work)
        self._thread.start()

    def _write_info(self) -> None:
        (self.folder / "scan.json").write_text(json.dumps(self.info, indent=2))

    def frame(self, f: Frame) -> None:
        self._q.put(("frame", f))

    def signal(self, name: str, stamp: float, values: list[float]) -> None:
        self._q.put(("signal", (name, stamp, values)))

    def model_input(self, image: np.ndarray) -> None:
        self._q.put(("input", image))

    def score(self, f: Frame, t: float, score: float, event: bool, delay_ms: float) -> None:
        self._score_rows.writerow([f.number, repr(f.stamp), repr(t), repr(score), int(event), f"{delay_ms:.2f}"])

    def _work(self) -> None:
        from PIL import Image

        with open(self.folder / "frames.csv", "w", newline="") as ff, open(self.folder / "signals.csv", "w", newline="") as fs:
            frames, signals = csv.writer(ff), csv.writer(fs)
            frames.writerow(["frame", "stamp"])
            signals.writerow(["stream", "stamp", *(f"v{i}" for i in range(7))])
            while (item := self._q.get()) is not None:
                if self.error is not None:
                    continue                                   # keep emptying the queue; the scan is marked as failed
                try:
                    kind, x = item
                    if kind == "frame":
                        Image.fromarray(x.grey).save(self.folder / "frames" / f"{x.number:06d}.png", compress_level=1)
                        frames.writerow([x.number, repr(x.stamp)])
                    elif kind == "signal":
                        signals.writerow([x[0], repr(x[1]), *x[2]])
                    else:
                        Image.fromarray(x).save(self.folder / "model_input.png")
                except Exception as e:  # noqa: BLE001
                    self.error = e

    def close(self, status: str, **info: Any) -> None:
        self._q.put(None)
        self._thread.join()
        self._scores.close()
        if self.error is not None:
            status, info["error"] = "failed", f"recorder: {self.error!r}"
        self.info.update(status=status, **info)
        self._write_info()
