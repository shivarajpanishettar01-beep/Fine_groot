"""Convert our UR rig's ROS 2 bags into a LeRobot v2.1 dataset.

The rig (`DATA-US-POS`) records three topics per scan:

    us_image     sensor_msgs/Image        ~18 Hz
    tcp_pose     geometry_msgs/PoseStamped  ~482 Hz, frame_id "base_link"
    tcp_wrench   geometry_msgs/WrenchStamped ~482 Hz, frame_id "base_link"

Three things about this data are not what they look like, and each one would
silently corrupt a naive conversion:

1. **The ultrasound frames are PNG-compressed**, even though the message type is
   `sensor_msgs/Image` and the header claims raw `rgb8` with `step=1920`. The
   payload carries the PNG magic `89 50 4E 47` and its length varies per frame
   (the header's implied 921,600 bytes is never what is stored). Decoding it as
   raw bytes yields garbage; it must go through a PNG decoder. Whoever published
   it should have used `CompressedImage`.

2. **The rates differ by 26x.** Pose and wrench arrive at ~482 Hz, ultrasound at
   ~18 Hz. Everything is resampled onto one uniform grid: the pose is
   interpolated with SLERP (linear on a quaternion would not stay on the unit
   sphere), the wrench linearly, and each grid point takes the *nearest* real
   ultrasound frame within half a frame interval -- never an invented image.

3. **The default grid is 20 Hz, not the native ~18.4 Hz**, so the rig shares
   HKBU's temporal semantics: a horizon of 16 means 0.8 s on both. That
   upsamples ultrasound slightly (~8% of grid points reuse their nearest frame);
   `fps` is an argument if you would rather keep the native rate.

Output schema deliberately mirrors HKBU (so the same loader path and contract
apply) plus the force channel HKBU lacks:

    observation.state             7   x, y, z, qx, qy, qz, qw   metres, base_link
    action                        7   absolute pose at t+1 (== state[t+1])
    observation.state_delta       6   per-step [dxyz, axis-angle]
    observation.meta.force_torque 6   fx, fy, fz, tx, ty, tz    base_link

`writer.py` is deliberately not reused here: its schema assumes a 6-joint
`observation.state`, and this rig publishes no joint states at all -- only TCP
pose. Fabricating joints to fit that schema would be worse than a second writer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Sequence

import numpy as np

from . import derived_state as DS


logger = logging.getLogger(__name__)

US_TOPIC = "us_image"
POSE_TOPIC = "tcp_pose"
WRENCH_TOPIC = "tcp_wrench"
VIDEO_KEY = "observation.images.ultrasound"

# Extra image topics to ingest alongside the ultrasound, as {topic: stream}.
# EMPTY BY DEFAULT: the recordings made so far carry only `us_image`, and a
# converter that silently expected a camera would fail on every existing bag.
# Pass `camera_topics=` to read_bag/convert, or set this once a camera is
# permanently on the arm. The stream name becomes
# `observation.images.<stream>`, which is what an embodiment's `streams:` list
# and meta/modality.json refer to.
#
#   camera_topics={"/wrist_cam/image_raw": "wrist_camera"}
CAMERA_TOPICS: dict[str, str] = {}


def video_key(stream: str) -> str:
    """`observation.images.<stream>` -- the LeRobot feature key for a stream."""
    return f"observation.images.{stream}"
FORCE_COLUMN = "observation.meta.force_torque"
DEFAULT_FPS = 20.0
PNG_MAGIC = b"\x89PNG"
JPEG_MAGIC = b"\xff\xd8\xff"

# --- imaging domains ------------------------------------------------------
#
# `DATA-US-POS` is NOT one dataset. Measured 2026-09-11 by intersecting the
# per-bag imaging sector (the non-black pixel mask, maxed over 25 frames):
# IoU is 0.99-1.00 between bags of the same group and 0.58-0.77 across groups,
# i.e. three different probe/depth presets on three different targets. Calling
# them all "the vascular phantom" put a target the policy has never seen into
# the test split and labelled it with the wrong instruction.
#
#   clp-*        the vascular phantom -- the deployment target. Anechoic vessel
#                lumens, narrow trapezoid field. 6 bags, all with wrench.
#   reboa-*      a different target and preset: wide curvilinear fan, layered
#                tissue, bright linear reflectors. 4 bags, all with wrench,
#                155-197 s each (3x longer than any clp bag), genuine 3-D
#                motion but near-stationary step-to-step (p50 0.05 mm).
#   us_pose_*    legacy: no wrench at all, and motion is 1-D -- X spans under
#   poses_*      1.2 mm over a whole episode. 5 bags. `require_wrench` drops
#                them; they are here so the group is named rather than implied.
#
# A bag is assigned by longest matching prefix; an unknown name is a hard error
# rather than a silent default, so new rig data has to be classified on arrival.
BAG_GROUPS: dict[str, str] = {
    "clp-": "vascular_phantom",
    "reboa-": "reboa",
    "us_pose_bag": "legacy_planar",
    "poses_images_bag": "legacy_planar",
}

GROUP_TASKS: dict[str, str] = {
    "vascular_phantom": "Scan the vascular phantom with the ultrasound probe.",
    "reboa": "Scan the abdominal phantom with the ultrasound probe.",
    "legacy_planar": "Sweep the ultrasound probe along the phantom.",
}


def group_of(bag_name: str) -> str:
    """Imaging domain for a bag. Raises on an unclassified name -- deliberately.

    Guessing a group would put an unknown target under an existing instruction
    and into whatever split the ordering happened to give it. Add the prefix to
    `BAG_GROUPS` instead.
    """
    hits = [p for p in BAG_GROUPS if bag_name.startswith(p)]
    if not hits:
        raise KeyError(
            f"bag {bag_name!r} matches no prefix in BAG_GROUPS "
            f"({sorted(BAG_GROUPS)}). Classify it: which target and probe "
            f"preset is it? See the comment above BAG_GROUPS."
        )
    return BAG_GROUPS[max(hits, key=len)]


@dataclass
class BagData:
    """Raw signals from one bag, on the bag clock (seconds, zero-based)."""

    us_times: np.ndarray            # (N,)
    us_png: list[bytes]             # N encoded frames
    pose_times: np.ndarray          # (M,)
    pose: np.ndarray                # (M, 7) xyz + quat xyzw
    wrench_times: np.ndarray        # (K,) -- empty when the bag has no wrench
    wrench: np.ndarray              # (K, 6) force + torque
    frame_ids: dict[str, str]
    #: Extra image streams, {stream: (times (P,), encoded frames)}. The
    #: ultrasound is NOT in here -- it keeps its own fields so that every
    #: existing caller, dataset and test goes on working untouched.
    cameras: dict[str, tuple[np.ndarray, list[bytes]]] = field(default_factory=dict)

    @property
    def has_wrench(self) -> bool:
        return self.wrench_times.size > 0

    @property
    def streams(self) -> list[str]:
        """Every image stream in this bag, ultrasound first."""
        return ["ultrasound", *sorted(self.cameras)]

    def stream_times(self, stream: str) -> np.ndarray:
        return self.us_times if stream == "ultrasound" else self.cameras[stream][0]

    def stream_frames(self, stream: str) -> list[bytes]:
        return self.us_png if stream == "ultrasound" else self.cameras[stream][1]


def read_bag(bag_dir: str | Path, *,
             camera_topics: dict[str, str] | None = None) -> BagData:
    """Read one rosbag2 directory. Uses bag receive time as the common clock.

    `camera_topics` maps a ROS topic to a stream name, e.g.
    ``{"/wrist_cam/image_raw": "wrist_camera"}``. Defaults to `CAMERA_TOPICS`
    (empty), so bags recorded before a camera existed read exactly as before.

    Camera payloads may be PNG or JPEG. Unlike the ultrasound -- whose
    PNG-in-Image quirk is asserted, because a raw frame there would mean the
    reader is looking at something it does not understand -- a camera that
    publishes raw `sensor_msgs/Image` is a normal configuration, and is
    rejected with an explicit message rather than an assertion on magic bytes.
    """
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    bag_dir = Path(bag_dir)
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    us_t: list[float] = []
    us_png: list[bytes] = []
    p_t: list[float] = []
    poses: list[list[float]] = []
    w_t: list[float] = []
    wrenches: list[list[float]] = []
    frame_ids: dict[str, str] = {}

    cams = dict(CAMERA_TOPICS if camera_topics is None else camera_topics)
    cam_t: dict[str, list[float]] = {n: [] for n in cams.values()}
    cam_f: dict[str, list[bytes]] = {n: [] for n in cams.values()}

    with AnyReader([bag_dir], default_typestore=typestore) as reader:
        topics = {US_TOPIC, POSE_TOPIC, WRENCH_TOPIC} | set(cams)
        wanted = [c for c in reader.connections if c.topic in topics]
        assert wanted, f"{bag_dir} has none of the expected topics"
        present = {c.topic for c in wanted}
        missing = set(cams) - present
        assert not missing, (
            f"{bag_dir}: camera topic(s) {sorted(missing)} requested but not in "
            f"this bag. Present: {sorted(present)}. A bag recorded before the "
            f"camera was mounted must be converted without them, or the two "
            f"halves of the dataset will disagree on how many views exist."
        )
        for conn, stamp, raw in reader.messages(connections=wanted):
            msg = reader.deserialize(raw, conn.msgtype)
            t = stamp / 1e9
            if conn.topic == US_TOPIC:
                data = bytes(msg.data)
                assert data[:4] == PNG_MAGIC, (
                    f"{bag_dir}: ultrasound payload is not PNG (starts "
                    f"{data[:4]!r}). This reader assumes the rig's "
                    f"PNG-in-Image quirk; a raw frame needs a different path."
                )
                us_t.append(t)
                us_png.append(data)
                frame_ids.setdefault(US_TOPIC, getattr(msg.header, "frame_id", ""))
            elif conn.topic in cams:
                name = cams[conn.topic]
                data = bytes(msg.data)
                assert data[:4] == PNG_MAGIC or data[:3] == JPEG_MAGIC, (
                    f"{bag_dir}: camera topic {conn.topic!r} carries neither "
                    f"PNG nor JPEG (starts {data[:4]!r}). Raw sensor_msgs/Image "
                    f"needs encoding at record time, or a decode step here."
                )
                cam_t[name].append(t)
                cam_f[name].append(data)
                frame_ids.setdefault(conn.topic, getattr(msg.header, "frame_id", ""))
            elif conn.topic == POSE_TOPIC:
                p, q = msg.pose.position, msg.pose.orientation
                p_t.append(t)
                poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                frame_ids.setdefault(POSE_TOPIC, msg.header.frame_id)
            else:
                f, tq = msg.wrench.force, msg.wrench.torque
                w_t.append(t)
                wrenches.append([f.x, f.y, f.z, tq.x, tq.y, tq.z])
                frame_ids.setdefault(WRENCH_TOPIC, msg.header.frame_id)

    assert us_t, f"{bag_dir} has no {US_TOPIC} messages"
    assert p_t, f"{bag_dir} has no {POSE_TOPIC} messages"
    for name, ts in cam_t.items():
        assert ts, f"{bag_dir}: camera stream {name!r} has no messages"
    t0 = min([us_t[0], p_t[0]]
             + ([w_t[0]] if w_t else [])
             + [v[0] for v in cam_t.values()])
    return BagData(
        us_times=np.asarray(us_t) - t0, us_png=us_png,
        pose_times=np.asarray(p_t) - t0, pose=np.asarray(poses, dtype=np.float64),
        wrench_times=np.asarray(w_t) - t0 if w_t else np.zeros(0),
        wrench=np.asarray(wrenches, dtype=np.float64) if w_t else np.zeros((0, 6)),
        frame_ids=frame_ids,
        cameras={n: (np.asarray(cam_t[n]) - t0, cam_f[n]) for n in cam_t},
    )


def _slerp_pose(times: np.ndarray, pose: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate (M,7) xyz+quat onto `grid`. SLERP for rotation, linear for xyz."""
    from scipy.spatial.transform import Rotation, Slerp

    xyz = np.stack([np.interp(grid, times, pose[:, i]) for i in range(3)], axis=1)
    rots = Rotation.from_quat(pose[:, 3:7])
    quat = Slerp(times, rots)(np.clip(grid, times[0], times[-1])).as_quat()
    return np.concatenate([xyz, quat], axis=1)


def resample(
    bag: BagData, fps: float = DEFAULT_FPS, *, fill_gaps: bool = True
) -> dict[str, np.ndarray]:
    """Put every signal on one uniform grid. Returns arrays plus source indices.

    Two policies for a grid point with no real ultrasound frame nearby:

    `fill_gaps=False` (the original): DROP it, so no image is ever fabricated.
    Honest about frames -- and dishonest about time. The kept timestamps are no
    longer uniform: on `rig_force_18hz` 6.8% of steps carry a 111-167 ms gap
    and a 16-step chunk spans 0.889-1.222 s (mean 0.953) instead of a fixed
    0.889 s. GR00T-H chunks by INDEX, not time, so the action targets and the
    per-step pose_delta are time-inconsistent by up to 37%, and a controller
    executing 16 steps at 18 Hz runs ~7% fast on average and 37% fast on a
    gappy chunk. `verify_dataset.py` correctly fails such a dataset.

    `fill_gaps=True`: KEEP every grid point and take the nearest real frame
    however far it is. Some frames are duplicated (the source index is
    recorded, so how many is measurable), but the timeline is exactly uniform:
    every step is 1/fps, every chunk spans horizon/fps, and pose_delta means the
    same thing everywhere. A duplicated image is a far smaller lie to a policy
    that executes in real time than a variable-length second is.

    Pose and wrench are interpolated at the grid times in both cases, so they
    are always exact; only the image is nearest-frame.
    """
    lo = max(bag.us_times[0], bag.pose_times[0],
             bag.wrench_times[0] if bag.has_wrench else -np.inf)
    hi = min(bag.us_times[-1], bag.pose_times[-1],
             bag.wrench_times[-1] if bag.has_wrench else np.inf)
    assert hi > lo, "no overlapping time range across topics"

    grid = np.arange(lo, hi, 1.0 / float(fps))
    idx = np.searchsorted(bag.us_times, grid).clip(1, len(bag.us_times) - 1)
    left, right = bag.us_times[idx - 1], bag.us_times[idx]
    nearest = np.where(np.abs(grid - left) <= np.abs(right - grid), idx - 1, idx)

    native_dt = float(np.median(np.diff(bag.us_times)))
    within = np.abs(bag.us_times[nearest] - grid) <= native_dt / 2.0 + 1e-9
    if not fill_gaps:
        grid, nearest = grid[within], nearest[within]
    assert grid.size > 1, "resampling kept fewer than 2 frames"
    n_filled = int((~within).sum()) if fill_gaps else 0

    # The timeline this episode actually has, reported rather than assumed.
    # `dt` is exact by construction here -- the grid is np.arange(lo, hi, 1/fps)
    # -- and `n_gapped` counts the grid points whose nearest real ultrasound
    # frame was further than half a native period away, i.e. the ones carrying
    # a duplicated image. That is the honest number: the TIME axis is uniform
    # and the IMAGE axis is not, and a manifest that reported only the first
    # would be telling half the truth.
    steps = np.diff(grid)
    max_dev = float(np.abs(steps - 1.0 / float(fps)).max()) if steps.size else 0.0
    if fill_gaps:
        # Assert the OUTPUT grid, not the input. The raw bags are gapped by
        # design -- 6.8% of steps on rig_force_18hz carry a 111-167 ms hole --
        # and refusing to write them would reject every recording this project
        # owns. What must hold is that the grid we EMIT is uniform, because
        # GR00T-H chunks by index and a ragged timeline makes per-step
        # pose_delta mean something different at every step. With fill_gaps
        # this is true by construction; the assertion is here so that a future
        # change to the grid cannot quietly stop it being true.
        assert max_dev < 1e-9, (
            f"emitted timeline is not uniform: worst interval deviates "
            f"{max_dev * 1e3:.3f} ms from 1/{fps:g} s. GR00T-H chunks by index, "
            f"so a ragged grid silently changes what one step means."
        )
    out = {
        "timestamp": grid - grid[0],
        "dt": np.float64(1.0 / float(fps)),
        "n_steps": np.int64(grid.size),
        "n_gapped": np.int64(int((~within).sum())),
        "dt_max_deviation_s": np.float64(max_dev),
        "us_index": nearest,
        "n_filled": np.int64(n_filled),   # grid points that reused a distant frame
        "state": _slerp_pose(bag.pose_times, bag.pose, grid),
    }

    # Every extra camera is resampled onto THE SAME grid, by nearest frame. The
    # grid is fixed by the ultrasound (and, with fill_gaps, kept complete), so
    # adding a camera can never change the number of rows or their timing -- a
    # camera dropout shows as a repeated frame, never as a hole in the
    # timeline. That is the property the whole pipeline depends on: GR00T-H
    # chunks by index, so rows must stay uniformly spaced in time.
    cam_index: dict[str, np.ndarray] = {}
    cam_filled: dict[str, int] = {}
    for name in bag.cameras:
        ct = bag.stream_times(name)
        assert ct.size > 1, f"camera {name!r} has fewer than 2 frames"
        j = np.searchsorted(ct, grid).clip(1, len(ct) - 1)
        l, r_ = ct[j - 1], ct[j]
        near = np.where(np.abs(grid - l) <= np.abs(r_ - grid), j - 1, j)
        cam_dt = float(np.median(np.diff(ct)))
        cam_index[name] = near
        cam_filled[name] = int((np.abs(ct[near] - grid) > cam_dt / 2.0 + 1e-9).sum())
    out["camera_index"] = cam_index
    out["camera_filled"] = cam_filled
    if bag.has_wrench:
        out["force_torque"] = np.stack(
            [np.interp(grid, bag.wrench_times, bag.wrench[:, i]) for i in range(6)],
            axis=1,
        )
    else:
        out["force_torque"] = np.zeros((grid.size, 6))
    return out


def _encode_video(png: Sequence[bytes], order: np.ndarray, path: Path,
                  fps: float, size: tuple[int, int]) -> None:
    """Decode the selected PNGs and pipe them into an mp4 (H.264)."""
    from PIL import Image

    height, width = size
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", f"{fps}",
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    cache_i, cache_frame = -1, None
    try:
        for i in order:
            i = int(i)
            if i != cache_i:
                cache_frame = np.asarray(
                    Image.open(io.BytesIO(png[i])).convert("RGB"), dtype=np.uint8
                )
                cache_i = i
            proc.stdin.write(cache_frame.tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        code = proc.wait()
    assert code == 0, f"ffmpeg failed writing {path}: {err}"


def loeo_splits(bag_names: Sequence[str]) -> list[dict[str, str]]:
    """Leave-one-episode-out split maps: N folds, train on N-1, test on 1.

    Why this exists: with 6 `clp` episodes, any single train/val/test split
    wastes most of the target-domain data (the 6/2/2 build leaves 1,842 training
    frames, FEWER than the 6-bag build's 2,740) and yields exactly one test
    number with no way to tell signal from episode difficulty. Measured
    2026-09-11, `copy_last` ranges 0.25-0.56 mm ACROSS episodes -- a 2.2x
    spread, larger than any plausible model effect. Six folds give ~5,044
    training frames each and six paired numbers.

    There is no val split: selecting per fold on the held-out episode is
    selecting on test. Fix the step budget a priori instead, and compare folds
    pairwise. See docs/EXPERIMENT_PLAN.md sections 2 and 5a.
    """
    names = list(bag_names)
    assert len(names) >= 3, f"LOEO needs at least 3 episodes, got {len(names)}"
    return [{n: ("test" if n == held else "train") for n in names}
            for held in names]


def convert(
    src_root: str | Path,
    out_root: str | Path,
    *,
    fps: float = DEFAULT_FPS,
    ratios: tuple[float, float, float] = (0.5, 0.25, 0.25),
    require_wrench: bool = False,
    fill_gaps: bool = True,
    camera_topics: dict[str, str] | None = None,
    split_map: dict[str, str] | None = None,
    only_groups: Sequence[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Convert every bag under `src_root` into one LeRobot dataset at `out_root`.

    One bag becomes one episode (the bags are single continuous scans and carry
    no segmentation), so the result is a handful of long episodes -- suitable as
    a transfer/validation set, not as a training corpus. Split is BY BAG.

    **Split.** Pass `split_map` ({bag name: "train"|"val"|"test"}) to place bags
    explicitly; it must place every kept bag. Without it, `ratios` are applied
    WITHIN each imaging group (see `BAG_GROUPS`) rather than over the sorted bag
    list, because the latter put all 6 `clp` bags in train and all 4 `reboa`
    bags in val/test -- a different target in test than in train.

    **Tasks.** Each group carries its own instruction string (`GROUP_TASKS`) and
    its own `task_index`; `tasks.jsonl` gets one row per group present.

    **`require_wrench` matters.** Three legacy bags (`us_pose_bag_*`,
    `poses_images_bag_*`) record no `tcp_wrench`. Their force column is
    zero-filled, which is indistinguishable from "probe not touching" to the
    contact-phase classifier and would be a fabricated zero if force were fed as
    state. Pass `require_wrench=True` to drop them whenever force is used as an
    input or a phase signal; leave it False only for pose-and-image-only work.
    Either way every episode records `has_wrench` in episodes.jsonl.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    src_root, out_root = Path(src_root), Path(out_root)
    bags = sorted(d for d in src_root.iterdir()
                  if d.is_dir() and (d / "metadata.yaml").exists())
    assert bags, f"no rosbag2 directories under {src_root}"

    if only_groups is not None:
        want = set(only_groups)
        unknown = want - set(GROUP_TASKS)
        assert not unknown, (
            f"unknown group(s) {sorted(unknown)}; known: {sorted(GROUP_TASKS)}")
        bags = [b for b in bags if group_of(b.name) in want]
        assert bags, f"no bag under {src_root} is in group(s) {sorted(want)}"

    skipped: list[str] = []
    if require_wrench:
        kept = []
        for d in bags:
            topics = (d / "metadata.yaml").read_text()
            (kept if WRENCH_TOPIC in topics else skipped).append(d)
        skipped = [d.name for d in skipped]
        bags = kept
        assert bags, f"no bag under {src_root} records {WRENCH_TOPIC}"
        if skipped:
            logger.warning(
                "skipping %d bag(s) with no %s: %s. Their force would be a "
                "fabricated zero.", len(skipped), WRENCH_TOPIC, skipped,
            )

    groups = {b.name: group_of(b.name) for b in bags}

    if split_map is not None:
        unknown = set(split_map) - {b.name for b in bags}
        assert not unknown, f"--split names bags that are not here: {sorted(unknown)}"
        missing = [b.name for b in bags if b.name not in split_map]
        assert not missing, (
            f"--split does not place {missing}. Every kept bag must be assigned; "
            f"an unplaced bag would silently vanish from the dataset."
        )
        bad = {v for v in split_map.values()} - {"train", "val", "test"}
        assert not bad, f"--split has unknown split name(s): {sorted(bad)}"
        split_of = dict(split_map)
    else:
        # Stratify by imaging group. The old code sliced the SORTED bag list,
        # which for DATA-US-POS put all 6 clp bags in train and all 4 reboa
        # bags in val/test -- a cross-target generalisation test, read as a
        # same-target one. Dealing bags out within each group instead keeps
        # every group represented in every split it can reach.
        split_of = {}
        for g in sorted(set(groups.values())):
            members = [b.name for b in bags if groups[b.name] == g]
            n = len(members)
            n_train = max(1, round(ratios[0] * n))
            n_val = max(1, round(ratios[1] * n)) if n - n_train >= 2 else 0
            for i, name in enumerate(members):
                split_of[name] = ("train" if i < n_train
                                  else "val" if i < n_train + n_val else "test")
    n = len(bags)
    order = ([b for b in bags if split_of[b.name] == "train"]
             + [b for b in bags if split_of[b.name] == "val"]
             + [b for b in bags if split_of[b.name] == "test"])

    episodes: list[dict[str, Any]] = []
    split_eps: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    total_frames = 0
    size: tuple[int, int] | None = None

    # One task index per imaging group actually present, in a stable order.
    task_names = sorted({GROUP_TASKS[groups[b.name]] for b in bags})
    task_index_of = {name: i for i, name in enumerate(task_names)}

    filled_total = 0
    camera_streams: set[str] = set()
    for ep_index, bag_dir in enumerate(order):
        bag = read_bag(bag_dir, camera_topics=camera_topics)
        r = resample(bag, fps=fps, fill_gaps=fill_gaps)
        n_rows = int(r["timestamp"].size)
        filled_total += int(r["n_filled"])
        if size is None:
            probe = Image.open(io.BytesIO(bag.us_png[0])).convert("RGB")
            size = (probe.height, probe.width)

        camera_streams.update(bag.cameras)
        group = groups[bag_dir.name]
        task = GROUP_TASKS[group]
        task_idx = task_index_of[task]

        state = r["state"]
        action = np.roll(state, -1, axis=0)
        action[-1] = state[-1]                      # terminal frame: hold pose
        delta = DS.pose_delta(state)
        total_frames += n_rows

        logger.info("%s -> episode %d: %d frames @ %.1f Hz (wrench=%s)",
                    bag_dir.name, ep_index, n_rows, fps, bag.has_wrench)

        if not dry_run:
            table = pa.table({
                "episode_index": pa.array([ep_index] * n_rows, pa.int32()),
                "frame_index": pa.array(list(range(n_rows)), pa.int32()),
                "timestamp": pa.array(r["timestamp"].tolist(), pa.float64()),
                "task_index": pa.array([task_idx] * n_rows, pa.int32()),
                "observation.state": pa.array([x.tolist() for x in state]),
                "action": pa.array([x.tolist() for x in action]),
                DS.STATE_DELTA_COLUMN: pa.array([x.tolist() for x in delta]),
                FORCE_COLUMN: pa.array([x.tolist() for x in r["force_torque"]]),
            })
            out_pq = (out_root / "data" / f"chunk-{ep_index // 1000:03d}"
                      / f"episode_{ep_index:06d}.parquet")
            out_pq.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, out_pq)
            vid_dir = out_root / "videos" / f"episode_{ep_index:06d}"
            _encode_video(bag.us_png, r["us_index"], vid_dir / f"{VIDEO_KEY}.mp4",
                          fps, size)
            # One video per extra camera, same grid, same row count. Each keeps
            # its own native resolution: a wrist camera is not an ultrasound
            # sector and letterboxing it to match would waste pixels.
            for name, idx in r.get("camera_index", {}).items():
                frames = bag.stream_frames(name)
                probe = Image.open(io.BytesIO(frames[0])).convert("RGB")
                _encode_video(frames, idx, vid_dir / f"{video_key(name)}.mp4",
                              fps, (probe.height, probe.width))

        episodes.append({
            "episode_index": ep_index,
            "tasks": [task], "task_index": task_idx, "group": group,
            "length": n_rows, "source_bag": bag_dir.name,
            # Timing, per episode. GR00T-H chunks by INDEX, so a non-uniform
            # timeline makes every per-step pose_delta mean something different
            # from its neighbours. `dt_max_deviation_s` is the proof the grid is
            # uniform (it is 0 by construction and asserted below), and
            # `n_gapped` is how many of those uniform steps reuse an image
            # because no real frame landed near them.
            "dt": float(r["dt"]), "n_steps": int(r["n_steps"]),
            "n_gapped": int(r["n_gapped"]),
            "dt_max_deviation_s": float(r["dt_max_deviation_s"]),
            **({"camera_filled": r["camera_filled"]} if r.get("camera_filled") else {}),
            "split": split_of[bag_dir.name], "has_wrench": bag.has_wrench,
            "pose_frame_id": bag.frame_ids.get(POSE_TOPIC, ""),
        })
        split_eps[split_of[bag_dir.name]].append(ep_index)

    def _range(eps: list[int]) -> str:
        return f"{eps[0]}:{eps[-1] + 1}" if eps else "0:0"

    report = {
        "bags": n, "episodes": len(episodes), "frames": total_frames,
        "skipped_no_wrench": skipped,
        "fps": fps, "resolution": list(size or ()),
        "fill_gaps": fill_gaps,
        "camera_topics": dict(camera_topics or {}),
        # grid points that reused a frame farther than half an interval away;
        # 0 when fill_gaps=False (they were dropped instead, leaving gaps in time)
        "frames_filled": filled_total,
        "split_bags": {s: sum(1 for b in bags if split_of[b.name] == s)
                       for s in ("train", "val", "test")},
        "split_episodes": {s: len(v) for s, v in split_eps.items()},
        "split_groups": {
            s: {g: sum(1 for b in bags
                       if split_of[b.name] == s and groups[b.name] == g)
                for g in sorted(set(groups.values()))
                if any(split_of[b.name] == s and groups[b.name] == g for b in bags)}
            for s in ("train", "val", "test")},
        "bag_splits": {b.name: split_of[b.name] for b in bags},
        "tasks": task_names,
        "split_ranges": {s: _range(sorted(v)) for s, v in split_eps.items()},
        "out_root": str(out_root), "dry_run": dry_run,
        "image_streams": ["ultrasound", *sorted(camera_streams)],
    }
    if dry_run:
        return report

    # A dataset whose episodes disagree on how many views exist cannot be
    # trained on: the embodiment declares a fixed `streams:` list, and an
    # episode missing one would fail at load time, deep into a run.
    if camera_streams:
        for rec in episodes:
            have = set((rec.get("camera_filled") or {}).keys())
            assert have == camera_streams or not rec.get("camera_filled"), (
                f"episode {rec['episode_index']} has cameras {sorted(have)} but "
                f"the build has {sorted(camera_streams)}. Convert bags with and "
                f"without a camera into SEPARATE datasets."
            )

    height, width = size
    info = {
        "codebase_version": "v2.1",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
        "fps": fps, "robot_type": "ur_rig_ultrasound",
        "image_streams": ["ultrasound", *sorted(camera_streams)],
        "total_episodes": len(episodes), "total_frames": total_frames,
        "total_chunks": 1, "chunks_size": 1000,
        "splits": report["split_ranges"],
        "features": {
            "action": {"dtype": "float32", "shape": [7],
                       "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
            "observation.state": {"dtype": "float32", "shape": [7],
                                  "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
            DS.STATE_DELTA_COLUMN: {"dtype": "float32", "shape": [6],
                                    "names": list(DS.STATE_DELTA_NAMES)},
            FORCE_COLUMN: {"dtype": "float32", "shape": [6],
                           "names": ["fx", "fy", "fz", "tx", "ty", "tz"]},
            VIDEO_KEY: {"dtype": "video", "shape": [height, width, 3],
                        "names": ["height", "width", "channels"],
                        "video_info": {"video.fps": fps, "video.codec": "h264"}},
            **{video_key(n): {"dtype": "video", "shape": [height, width, 3],
                              "names": ["height", "width", "channel"],
                              "video_info": {"video.fps": fps, "video.codec": "h264"}}
               for n in sorted(camera_streams)},
        },
        "source": "rosbag2 (us_image PNG-in-Image, tcp_pose, tcp_wrench)",
        "coordinate_frame": "base_link", "translation_units": "metres",
        "split_policy": "explicit" if split_map is not None else "by bag, stratified by imaging group",
        "total_tasks": len(task_names),
    }
    meta = out_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n")
    (meta / "tasks.jsonl").write_text("\n".join(
        json.dumps({"task_index": i, "task": name})
        for name, i in sorted(task_index_of.items(), key=lambda kv: kv[1])) + "\n")
    return report
