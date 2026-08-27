"""Write LeRobot v2.1 the way SonATA writes it -- with named, deliberate fixes.

The point of this module is that a demonstration recorded on our own rig loads
through `dataset.py`, `modality.py` and GR00T-H's own loader without a single
special case. Everything structural therefore matches SonATA: one parquet per
episode, `data/chunk-XXX/episode_NNNNNN.parquet`, video directories named after
the *full* feature key, and all six meta files.

Where we diverge, each divergence fixes something actually found in SonATA's
data rather than expressing a preference. They are listed here so that nobody
"corrects" them back:

1. **Our arm is 6-DoF.** `observation.state` carries 6 joints, not 7.

2. **Rotation is stored as translation plus quaternion**, not Euler. Lossless,
   and it has no seam. SonATA's Euler storage is the reason 0.24% of
   transitions -- across ~60% of episodes -- contain a +/-pi wrap that injects
   6.28 rad into a target if it is not unwrapped first.
   `actions.quat_pose_to_euler_pose` derives Euler at load, so downstream code
   is unchanged.

3. **Measured end-effector pose is its own column**, `observation.eef_pose`,
   separate from the commanded `action`. SonATA reuses the action column for
   both, which is why its `state.eef_pose` group is literally the target: the
   model's own answer, handed to it as proprioception. With the two apart,
   state is genuine proprioception and an ablation with state enabled means
   something.

4. **Force and torque live in `observation.state`**, not `observation.meta.*`.
   They are proprioception. Putting them under `meta` in SonATA is why a
   modality.json has to reach across into another column to find them.
   `observation.state` is `[j0..j5, fx, fy, fz, tx, ty, tz]`, 12 wide.

5. **Phantom identity is a controlled enum.** SonATA's `arm_phantom` / `arm` /
   `arm_phathom` -- and `thyrod_phantom`, and `abdomen_phathom` -- are what
   free-text entry produces. A filter that matches one spelling silently drops
   the rest.

6. **Acquisition parameters are validated at write time.** Some SonATA arm
   episodes record a 0.2 MHz centre frequency on a 6.7-8.4 MHz linear array:
   an unset default that looks like a measurement. Rejecting it at the moment
   of writing is the only point at which it is cheap to fix.

7. **`modality.json` is written from the start**, including the annotation
   group -- documented as inert for GR00T-H d8369db, but present so the mapping
   from column to meaning is recorded with the data rather than inferred later.

Timebase: every episode is resampled onto a uniform 30 Hz grid anchored to the
ultrasound frame timestamps, offline. SonATA did the same -- its timestamps are
spaced 33.333 ms with a standard deviation of 0.0003 ms, which is a resampled
grid, not a live clock. Frame counts are asserted equal to row counts before
anything is written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np

from . import actions as A

logger = logging.getLogger(__name__)


CODEBASE_VERSION = "v2.1"
DEFAULT_FPS = 30.0
DEFAULT_CHUNK_SIZE = 1000

N_JOINTS = 6
STATE_DIM = N_JOINTS + 6          # joints + force/torque
POSE_DIM = A.POSE_DIM_QUAT        # xyz + xyzw quaternion

DEFAULT_STREAMS = ("tpv_camera", "wrist_camera", "ultrasound")


class Phantom(Enum):
    """Controlled vocabulary. Divergence 5.

    SonATA spells the arm phantom three ways in one dataset. An enum makes that
    impossible rather than merely discouraged.
    """

    ARM = "arm_phantom"
    THYROID = "thyroid_phantom"
    ABDOMEN = "abdomen_phantom"
    VESSEL = "vessel_phantom"

    @classmethod
    def coerce(cls, value: "str | Phantom") -> "Phantom":
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        for member in cls:
            if key in (member.value, member.name.lower()):
                return member
        raise ValueError(
            f"unknown phantom {value!r}. Allowed: "
            f"{[m.value for m in cls]}. Add a member rather than passing free "
            f"text -- free text is how SonATA ended up with 'arm_phathom'."
        )


class Task(Enum):
    PLACEMENT = "placement"
    SCANNING = "scanning"
    NAVIGATION = "navigation"

    @classmethod
    def coerce(cls, value: "str | Task") -> "Task":
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        for member in cls:
            if key == member.value:
                return member
        raise ValueError(
            f"unknown task {value!r}. Allowed: {[m.value for m in cls]}"
        )


@dataclass
class ProbeAcquisition:
    """Ultrasound acquisition parameters, validated. Divergence 6.

    Field order matches SonATA's `observation.meta.probe_acquisition_param`, so
    the two are directly comparable.
    """

    center_freq_mhz: float
    num_elements: int
    depth_cm: float
    linear_fov_mm: float = 0.0
    convex_radius_mm: float = 0.0
    convex_fov_deg: float = 0.0

    # Bounds for a clinical ultrasound probe. The ACUSON 12L3 linear array used
    # for the SonATA arm and thyroid subsets is 192 elements, 51.3 mm lateral
    # field of view, 5.5-6.5 cm depth, 6.7-8.4 MHz.
    MIN_FREQ_MHZ = 1.0
    MAX_FREQ_MHZ = 25.0

    def validate(self) -> None:
        assert self.MIN_FREQ_MHZ <= self.center_freq_mhz <= self.MAX_FREQ_MHZ, (
            f"centre frequency {self.center_freq_mhz} MHz is outside "
            f"[{self.MIN_FREQ_MHZ}, {self.MAX_FREQ_MHZ}]. SonATA has 0.2 MHz "
            f"entries on a 12 MHz probe -- an unset default that reads as a "
            f"measurement. Fix the acquisition, do not write it."
        )
        assert 1 <= self.num_elements <= 1024, (
            f"num_elements {self.num_elements} is implausible"
        )
        assert 0.5 <= self.depth_cm <= 40.0, (
            f"depth {self.depth_cm} cm is implausible"
        )
        assert (self.linear_fov_mm > 0) != (self.convex_fov_deg > 0), (
            "exactly one of linear_fov_mm and convex_fov_deg must be set: a "
            "probe is either a linear array or a curved one"
        )

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.center_freq_mhz, float(self.num_elements), self.depth_cm,
                self.linear_fov_mm, self.convex_radius_mm, self.convex_fov_deg,
            ],
            dtype=np.float32,
        )


@dataclass
class Instruction:
    text: str
    task: "str | Task"
    sub_task: str
    phantom: "str | Phantom"
    cmd_sets: Sequence[str] = field(default_factory=tuple)

    def validate(self) -> "Instruction":
        assert self.text.strip(), "instruction.text must not be empty"
        assert self.sub_task.strip(), "instruction.sub_task must not be empty"
        return Instruction(
            text=self.text.strip(),
            task=Task.coerce(self.task),
            sub_task=self.sub_task.strip(),
            phantom=Phantom.coerce(self.phantom),
            cmd_sets=tuple(self.cmd_sets),
        )


@dataclass
class RawSignal:
    """An irregularly-sampled signal, with its own clock."""

    timestamps: np.ndarray            # (N,) seconds, monotonically increasing
    values: np.ndarray                # (N, D)

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64).ravel()
        self.values = np.atleast_2d(np.asarray(self.values, dtype=np.float64))
        if self.values.shape[0] != self.timestamps.shape[0]:
            self.values = self.values.T
        assert self.values.shape[0] == self.timestamps.shape[0], (
            f"signal has {self.timestamps.shape[0]} timestamps and "
            f"{self.values.shape[0]} samples"
        )
        assert self.timestamps.size >= 2, "a signal needs at least two samples"
        assert np.all(np.diff(self.timestamps) > 0), (
            "timestamps must be strictly increasing"
        )


@dataclass
class RawEpisode:
    """One recording, before resampling."""

    # The anchor clock. Everything else is resampled onto the grid derived from
    # these, because the ultrasound frames are the observation that matters and
    # interpolating them is not an option.
    ultrasound_timestamps: np.ndarray

    joints: RawSignal                 # (N, 6) radians
    force_torque: RawSignal           # (N, 6) N and Nm
    measured_pose: RawSignal          # (N, 7) xyz + xyzw quaternion
    commanded_pose: RawSignal         # (N, 7) xyz + xyzw quaternion

    instruction: Instruction
    acquisition: ProbeAcquisition
    probe_type: str = "Siemens ACUSON 12L3"

    # tx, ty, tz, qx, qy, qz, qw per frame of reference.
    calibration: dict[str, Sequence[float]] = field(default_factory=dict)

    # Already-encoded mp4 per stream. Copied, never re-encoded: re-encoding is
    # a lossy step performed for no reason.
    videos: dict[str, "str | Path"] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------


def uniform_grid(timestamps: np.ndarray, fps: float = DEFAULT_FPS) -> np.ndarray:
    """The 30 Hz grid an episode is resampled onto.

    Anchored to the first ultrasound timestamp and truncated to the last, so no
    grid point requires extrapolation. Both ends are inside the recorded
    interval by construction.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64).ravel()
    assert timestamps.size >= 2, "need at least two ultrasound timestamps"
    assert np.all(np.diff(timestamps) > 0), (
        "ultrasound timestamps must be strictly increasing"
    )
    duration = timestamps[-1] - timestamps[0]
    n = int(np.floor(duration * fps)) + 1
    return timestamps[0] + np.arange(n, dtype=np.float64) / fps


def resample_linear(signal: RawSignal, grid: np.ndarray) -> np.ndarray:
    """Per-column linear interpolation onto `grid`."""
    out = np.empty((grid.size, signal.values.shape[1]), dtype=np.float64)
    for j in range(signal.values.shape[1]):
        out[:, j] = np.interp(grid, signal.timestamps, signal.values[:, j])
    return out


def resample_pose(signal: RawSignal, grid: np.ndarray) -> np.ndarray:
    """Resample an xyz+quaternion pose: linear on position, SLERP on rotation.

    Component-wise interpolation of a quaternion does not give a rotation, and
    normalising afterwards does not give the *right* rotation. SLERP does. This
    is the concrete payoff of storing quaternions rather than Euler angles:
    resampling is well defined, with no wrap to reason about.
    """
    from scipy.spatial.transform import Rotation, Slerp

    assert signal.values.shape[1] == POSE_DIM, (
        f"pose signal must be (N, {POSE_DIM}) xyz+quat, got {signal.values.shape}"
    )
    out = np.empty((grid.size, POSE_DIM), dtype=np.float64)
    for j in range(3):
        out[:, j] = np.interp(grid, signal.timestamps, signal.values[:, j])

    quats = signal.values[:, 3:7]
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    assert np.all(norms > 1e-8), "pose contains a zero-norm quaternion"
    rotations = Rotation.from_quat(quats / norms)

    clipped = np.clip(grid, signal.timestamps[0], signal.timestamps[-1])
    out[:, 3:7] = Slerp(signal.timestamps, rotations)(clipped).as_quat()
    return out


# --------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------


class LeRobotWriter:
    """Accumulate episodes, then write a complete LeRobot v2.1 dataset.

    Usage:
        writer = LeRobotWriter("/data/ours/arm_v1")
        for raw in recordings:
            writer.add_episode(raw)
        writer.close(splits={"train": (0, 69), "val": (70, 79), "test": (80, 99)})
    """

    def __init__(
        self,
        root: str | Path,
        *,
        fps: float = DEFAULT_FPS,
        streams: Sequence[str] = DEFAULT_STREAMS,
        robot_type: str = "ur5e",
        video_height: int = 480,
        video_width: int = 640,
        chunks_size: int = DEFAULT_CHUNK_SIZE,
        overwrite: bool = False,
    ):
        self.root = Path(root)
        self.fps = float(fps)
        self.streams = tuple(streams)
        self.robot_type = robot_type
        self.video_height = int(video_height)
        self.video_width = int(video_width)
        self.chunks_size = int(chunks_size)

        assert self.streams, "at least one video stream is required"
        if self.root.exists():
            assert overwrite, (
                f"{self.root} exists. Pass overwrite=True to replace it -- "
                f"writing into a populated dataset directory produces a mixture "
                f"of two datasets that looks like one."
            )
            shutil.rmtree(self.root)
        (self.root / "meta").mkdir(parents=True)

        self._episodes: list[dict[str, Any]] = []
        self._tasks: dict[str, int] = {}
        self._episode_stats: list[dict[str, Any]] = []
        self._global_index = 0

    # -- paths ------------------------------------------------------------

    def _chunk(self, episode_index: int) -> int:
        return episode_index // self.chunks_size

    def parquet_path(self, episode_index: int) -> Path:
        return self.root / (
            f"data/chunk-{self._chunk(episode_index):03d}/"
            f"episode_{episode_index:06d}.parquet"
        )

    def video_path(self, episode_index: int, stream: str) -> Path:
        # Named after the FULL feature key, exactly as SonATA does. A short
        # directory name here is what makes a substring path filter downstream
        # match nothing and succeed.
        return self.root / (
            f"videos/chunk-{self._chunk(episode_index):03d}/"
            f"observation.images.{stream}/episode_{episode_index:06d}.mp4"
        )

    # -- writing ----------------------------------------------------------

    def add_episode(self, raw: RawEpisode) -> int:
        """Resample, validate and write one episode. Returns its index."""
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq_mod

        instruction = raw.instruction.validate()
        raw.acquisition.validate()

        grid = uniform_grid(raw.ultrasound_timestamps, self.fps)
        n = grid.size
        assert n >= 2, f"episode resampled to {n} frames"

        joints = resample_linear(raw.joints, grid)
        force_torque = resample_linear(raw.force_torque, grid)
        measured = resample_pose(raw.measured_pose, grid)
        commanded = resample_pose(raw.commanded_pose, grid)

        assert joints.shape == (n, N_JOINTS), (
            f"joints resampled to {joints.shape}, expected ({n}, {N_JOINTS}). "
            f"Our arm is {N_JOINTS}-DoF; a 7-column signal is a Panda log."
        )
        assert force_torque.shape == (n, 6), f"force_torque is {force_torque.shape}"

        episode_index = len(self._episodes)
        self._assert_video_frame_counts(raw, episode_index, n)

        state = np.concatenate([joints, force_torque], axis=1).astype(np.float32)
        assert state.shape[1] == STATE_DIM

        task_text = instruction.text
        task_index = self._tasks.setdefault(task_text, len(self._tasks))

        frame = {
            "observation.state": list(state),
            # Commanded target. What the policy must predict.
            "action": list(commanded.astype(np.float32)),
            # Measured pose. Genuine proprioception, kept apart from the target
            # -- SonATA's single column is the state leak.
            "observation.eef_pose": list(measured.astype(np.float32)),
            "observation.meta.probe_acquisition_param": [
                raw.acquisition.to_array() for _ in range(n)
            ],
            "observation.meta.probe_type": [raw.probe_type] * n,
            "instruction.text": [instruction.text] * n,
            "instruction.task": [instruction.task.value] * n,
            "instruction.sub_task": [instruction.sub_task] * n,
            "instruction.phantom": [instruction.phantom.value] * n,
            "instruction.cmd_sets": ["\n".join(instruction.cmd_sets)] * n,
            "timestamp": (grid - grid[0]).astype(np.float32),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, episode_index, dtype=np.int64),
            "index": np.arange(self._global_index, self._global_index + n, dtype=np.int64),
            "task_index": np.full(n, task_index, dtype=np.int64),
        }
        for name, values in raw.calibration.items():
            arr = np.asarray(values, dtype=np.float32).ravel()
            assert arr.size == 7, (
                f"calibration {name!r} must be 7 values "
                f"(tx, ty, tz, qx, qy, qz, qw), got {arr.size}"
            )
            frame[f"observation.meta.{name}_cali_mtx"] = [arr for _ in range(n)]

        df = pd.DataFrame(frame)
        assert len(df) == n, f"assembled {len(df)} rows for {n} grid points"

        path = self.parquet_path(episode_index)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq_mod.write_table(pa.Table.from_pandas(df, preserve_index=False), path)

        for stream, source in raw.videos.items():
            assert stream in self.streams, (
                f"video for unconfigured stream {stream!r}; configured: "
                f"{self.streams}"
            )
            destination = self.video_path(episode_index, stream)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), destination)

        self._episodes.append(
            {"episode_index": episode_index, "tasks": [task_text], "length": n}
        )
        self._episode_stats.append(
            {
                "episode_index": episode_index,
                "stats": {
                    "observation.state": _column_stats(state),
                    "action": _column_stats(commanded),
                    "observation.eef_pose": _column_stats(measured),
                    "timestamp": _column_stats(
                        (grid - grid[0]).reshape(-1, 1)
                    ),
                },
            }
        )
        self._global_index += n
        logger.info(
            "episode %d: %d frames, %.2f s, sub_task=%r",
            episode_index, n, n / self.fps, instruction.sub_task,
        )
        return episode_index

    def _assert_video_frame_counts(
        self, raw: RawEpisode, episode_index: int, n_rows: int
    ) -> None:
        """One row is one frame in every stream. Checked before writing.

        Asserted rather than warned about: a video one frame short pairs every
        subsequent image with the wrong row, and nothing downstream would
        notice.
        """
        if not raw.videos:
            return
        from .dataset import video_info

        missing = [s for s in self.streams if s not in raw.videos]
        assert not missing, (
            f"episode {episode_index} has no video for {missing}. Configured "
            f"streams are {self.streams}; write all of them or reconfigure."
        )
        mismatched = []
        for stream, source in raw.videos.items():
            info = video_info(source)
            if info["n_frames"] != n_rows:
                mismatched.append((stream, info["n_frames"]))
            if (info["height"], info["width"]) != (self.video_height, self.video_width):
                mismatched.append(
                    (stream, f"{info['height']}x{info['width']}")
                )
        assert not mismatched, (
            f"episode {episode_index}: expected {n_rows} frames at "
            f"{self.video_height}x{self.video_width} in every stream, got "
            f"{mismatched}"
        )

    # -- finalisation -----------------------------------------------------

    def close(
        self,
        *,
        splits: dict[str, tuple[int, int]] | None = None,
        include_annotation_group: bool = True,
    ) -> dict[str, Path]:
        """Write all six meta files. Returns their paths."""
        assert self._episodes, (
            "no episodes were added. Refusing to write an empty dataset that "
            "would load successfully and evaluate to nothing."
        )
        meta = self.root / "meta"
        n_episodes = len(self._episodes)
        total_frames = sum(e["length"] for e in self._episodes)

        if splits is None:
            splits = _default_splits(n_episodes)
        _assert_splits_cover(splits, n_episodes)

        info = {
            "codebase_version": CODEBASE_VERSION,
            "robot_type": self.robot_type,
            "total_episodes": n_episodes,
            "total_frames": total_frames,
            "total_tasks": len(self._tasks),
            "total_videos": n_episodes * len(self.streams),
            "total_chunks": self._chunk(n_episodes - 1) + 1,
            "chunks_size": self.chunks_size,
            "fps": int(self.fps),
            "splits": {k: f"{a}:{b}" for k, (a, b) in splits.items()},
            "data_path": (
                "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
            ),
            "video_path": (
                "videos/chunk-{episode_chunk:03d}/{video_key}/"
                "episode_{episode_index:06d}.mp4"
            ),
            "features": self._features(),
        }
        paths = {
            "info.json": _write_json(meta / "info.json", info),
            "episodes.jsonl": _write_jsonl(meta / "episodes.jsonl", self._episodes),
            "tasks.jsonl": _write_jsonl(
                meta / "tasks.jsonl",
                [
                    {"task_index": i, "task": t}
                    for t, i in sorted(self._tasks.items(), key=lambda kv: kv[1])
                ],
            ),
            "episodes_stats.jsonl": _write_jsonl(
                meta / "episodes_stats.jsonl", self._episode_stats
            ),
            "stats.json": _write_json(
                meta / "stats.json", _aggregate_stats(self._episode_stats)
            ),
        }
        paths["modality.json"] = _write_json(
            meta / "modality.json",
            self.modality_json(include_annotation_group=include_annotation_group),
        )

        logger.info(
            "wrote %d episodes, %d frames to %s",
            n_episodes, total_frames, self.root,
        )
        return paths

    def modality_json(self, *, include_annotation_group: bool = True) -> dict[str, Any]:
        """Our column mapping. Divergences 1, 3, 4 and 7 are all visible here.

        Note the action config this implies: `eef_pose` is 7 wide, so the
        embodiment's ActionConfig needs `input_rotation_format="quat"` and
        `reference_rotation_format="quat"` with the default `xyzw` ordering --
        not SonATA's `"euler"` on both.
        """
        doc: dict[str, Any] = {
            "video": {
                name: {"original_key": f"observation.images.{name}"}
                for name in self.streams
            },
            "state": {
                # Divergences 1 and 4: six joints, force/torque alongside them.
                "joint_angles": {"start": 0, "end": N_JOINTS},
                "force_torque": {"start": N_JOINTS, "end": STATE_DIM},
                # Divergence 3: the *measured* pose, not the commanded one.
                "eef_pose": {
                    "start": 0, "end": POSE_DIM,
                    "original_key": "observation.eef_pose",
                },
            },
            # Divergence 2: xyz + quaternion.
            "action": {"eef_pose": {"start": 0, "end": POSE_DIM}},
        }
        if include_annotation_group:
            doc["annotation"] = dict(modality_annotation_groups())
        return doc

    def _features(self) -> dict[str, Any]:
        features: dict[str, Any] = {}
        for name in self.streams:
            features[f"observation.images.{name}"] = {
                "dtype": "video",
                "shape": [self.video_height, self.video_width, 3],
                "names": ["height", "width", "rgb"],
                "info": {
                    "video.height": self.video_height,
                    "video.width": self.video_width,
                    "video.codec": "av1",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": self.fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }

        joint_names = [f"joint_{i}" for i in range(N_JOINTS)]
        ft_names = ["fx", "fy", "fz", "tx", "ty", "tz"]
        pose_names = ["x", "y", "z", "qx", "qy", "qz", "qw"]

        features["observation.state"] = {
            "dtype": "float32", "shape": [STATE_DIM],
            "names": {"motors": joint_names + ft_names},
        }
        features["action"] = {
            "dtype": "float32", "shape": [POSE_DIM],
            "names": {"motors": pose_names},
        }
        features["observation.eef_pose"] = {
            "dtype": "float32", "shape": [POSE_DIM],
            "names": {"motors": pose_names},
        }
        features["observation.meta.probe_acquisition_param"] = {
            "dtype": "float32", "shape": [6],
            "names": {
                "params": [
                    "center_freq_mhz", "num_elements", "depth_cm",
                    "linear_fov_mm", "convex_radius_mm", "convex_fov_deg",
                ]
            },
        }
        for name in ("observation.meta.probe_type", "instruction.text",
                     "instruction.task", "instruction.sub_task",
                     "instruction.phantom", "instruction.cmd_sets"):
            features[name] = {"dtype": "string", "shape": [1], "names": None}
        for name in ("timestamp",):
            features[name] = {"dtype": "float32", "shape": [1], "names": None}
        for name in ("frame_index", "episode_index", "index", "task_index"):
            features[name] = {"dtype": "int64", "shape": [1], "names": None}
        return features


def modality_annotation_groups() -> dict[str, Any]:
    """The annotation block, shared with modality.py.

    Inert for GR00T-H d8369db -- language reaches the model through
    episodes.jsonl -- but written anyway so the mapping from column to meaning
    travels with the data.
    """
    from .modality import ANNOTATION_GROUPS

    return dict(ANNOTATION_GROUPS)


# --------------------------------------------------------------------------


def _default_splits(n: int) -> dict[str, tuple[int, int]]:
    """70/10/20 by episode index, matching SonATA's convention.

    Ranges are inclusive at both ends, which is what
    `gr00t/data/split_utils.parse_split_ranges` expects.
    """
    assert n >= 3, f"need at least 3 episodes to split, got {n}"
    n_train = max(1, int(round(0.7 * n)))
    n_val = max(1, int(round(0.1 * n)))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    return {
        "train": (0, n_train - 1),
        "val": (n_train, n_train + n_val - 1),
        "test": (n_train + n_val, n - 1),
    }


def _assert_splits_cover(splits: dict[str, tuple[int, int]], n: int) -> None:
    seen: set[int] = set()
    for name, (a, b) in splits.items():
        assert 0 <= a <= b < n, f"split {name!r} range ({a}, {b}) outside [0, {n})"
        indices = set(range(a, b + 1))
        overlap = seen & indices
        assert not overlap, f"split {name!r} overlaps an earlier split at {sorted(overlap)[:5]}"
        seen |= indices
    missing = set(range(n)) - seen
    assert not missing, (
        f"{len(missing)} episodes are in no split: {sorted(missing)[:10]}. An "
        f"episode outside every split is silently unusable."
    )


def _column_stats(values: np.ndarray) -> dict[str, list[float]]:
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _aggregate_stats(episode_stats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Dataset-level stats.json from the per-episode stats.

    Means and standard deviations are pooled by frame count, so a 2,000-frame
    episode counts for more than a 60-frame one. Averaging the per-episode
    means instead is a subtle, common error that shifts every normalisation.
    """
    keys = sorted({k for entry in episode_stats for k in entry["stats"]})
    out: dict[str, Any] = {}
    for key in keys:
        entries = [e["stats"][key] for e in episode_stats if key in e["stats"]]
        counts = np.array([e["count"][0] for e in entries], dtype=np.float64)
        means = np.array([e["mean"] for e in entries], dtype=np.float64)
        stds = np.array([e["std"] for e in entries], dtype=np.float64)
        total = counts.sum()

        pooled_mean = (counts[:, None] * means).sum(axis=0) / total
        # E[x^2] pooled, then variance about the pooled mean.
        second = (counts[:, None] * (stds**2 + means**2)).sum(axis=0) / total
        pooled_std = np.sqrt(np.maximum(second - pooled_mean**2, 0.0))

        out[key] = {
            "min": np.min([e["min"] for e in entries], axis=0).tolist(),
            "max": np.max([e["max"] for e in entries], axis=0).tolist(),
            "mean": pooled_mean.tolist(),
            "std": pooled_std.tolist(),
            "count": [int(total)],
        }
    return out


def _write_json(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path
