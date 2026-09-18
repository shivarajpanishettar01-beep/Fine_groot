"""Local LeRobot v2.1 reader for the TUM SonATA subset.

Local disk only. Nothing here contacts HuggingFace; `scripts/download_openh.py`
does that once, up front.

Three things in this file exist because of specific failures:

1. Video streams are resolved against the feature keys in `meta/info.json`,
   never by substring. SonATA names its video directories after the *full*
   feature key -- `videos/chunk-000/observation.images.ultrasound/` -- so a
   filter like `'/ultrasound/' in path` matches nothing, and a pipeline built
   on it completes successfully with no data. That has already happened once in
   this project.

2. Structural expectations are asserted, not warned about. A missing column, a
   frame-count mismatch, or an empty episode list raises. An empty results
   table is a worse outcome than a crash because it looks like a result.

3. The arm phantom is spelled `arm_phantom`, `arm` and `arm_phathom` in the
   same dataset. All three are matched.

Targets are always reference-relative chunks, never absolute pose. The cameras
do not observe the robot base frame.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, asdict
import json
import logging
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover -- annotations only, never imported at runtime
    import pandas as pd

from . import actions as A
from . import metrics


logger = logging.getLogger(__name__)

VIDEO_KEY_PREFIX = "observation.images."
ACTION_COLUMN = "action"
MEASURED_POSE_COLUMN = "observation.eef_pose"
FORCE_TORQUE_COLUMN = "observation.meta.force_torque"
STATE_COLUMN = "observation.state"
ACQ_PARAM_COLUMN = "observation.meta.probe_acquisition_param"
INSTRUCTION_PREFIX = "instruction."
PHANTOM_COLUMN = "instruction.phantom"

PHANTOM_PRESETS: dict[str, list[str]] = {
    # Spellings verified against the real dataset, all 2,397 episodes.
    # Free-text entry means the count matters as much as the name.
    "arm": ["arm_phantom", "arm", "arm_phathom"],          # 564 + 39 + 2 = 605
    "thyroid": ["thyrod_phantom", "thyroid_phantom", "thyroid"],   # 260, typo only
    "abdomen": ["abdomen_phantom"],                        # 1524, curved 5C1
    "abdomen_linear": ["abdomen_phathom"],                 # 8, linear 12L3 -- see below
    "all": [],                                             # empty list = no filter
}
"""Phantom filters by anatomy, with the dataset's actual spellings.

Two traps this exists to remove:

1. **The thyroid phantom is only ever spelled `thyrod_phantom`.** The correct
   spelling does not occur once in 2,397 episodes. Filtering on
   `thyroid_phantom` returns nothing -- and returns it successfully.

2. **`abdomen_phathom` is not merely a typo of `abdomen_phantom`.** Those 8
   episodes were recorded with the *linear* ACUSON 12L3 at 16 cm depth, while
   the 1,524 `abdomen_phantom` episodes use the *curved* 5C1. Folding them
   together mixes two probe geometries, so `abdomen` deliberately excludes them
   and `abdomen_linear` isolates them.
"""

ACQ_PARAM_NAMES = (
    "center_freq_mhz",
    "num_elements",
    "depth_cm",
    "linear_fov_mm",
    "convex_radius_mm",
    "convex_fov_deg",
)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass
class HeldOutConfig:
    enabled: bool = True
    key: str = "text"


@dataclass
class DatasetConfig:
    """Mirror of configs/dataset.yaml. See that file for the commentary."""

    root: str = "/data/openh"
    subset: str = (
        "Ultrasound/tum/computer_aided_medical_procedures_camp_lab/sonata_all"
    )
    phantom_values: list[str] = field(
        default_factory=lambda: ["arm_phantom", "arm", "arm_phathom"]
    )
    min_centre_freq_mhz: float = 0.0
    streams: list[str] = field(
        default_factory=lambda: ["tpv_camera", "wrist_camera", "ultrasound"]
    )
    horizon: int = A.DEFAULT_HORIZON
    chunk_end_policy: str = A.DEFAULT_CHUNK_END_POLICY
    eval_stride: int = 5
    splits: dict[str, str] = field(
        default_factory=lambda: {"train": "train", "val": "val", "test": "test"}
    )
    held_out_instructions: HeldOutConfig = field(default_factory=HeldOutConfig)
    verify_frame_counts: bool = False
    # Which parquet column holds the absolute EEF pose trajectory. TUM/SonATA
    # reuses `action` (the state leak); HKBU keeps a genuine current pose in
    # `observation.state` (with action[t] == state[t+1]), so point the reader
    # there for HKBU. Whatever the source, targets are still reference-relative.
    pose_source_column: str = ACTION_COLUMN
    # Multiply pose translation by this on read, to normalise units to metres.
    # TUM is already metres (1.0); HKBU is millimetres (0.001). Keeping one
    # internal unit means the mm/degree thresholds, deadbands and metrics stay
    # valid across datasets without rewriting any parquet.
    pose_unit_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dataset_config(path: str | Path | None = None) -> DatasetConfig:
    """Load configs/dataset.yaml. $SONATA_ROOT overrides `root` when set."""
    import os

    import yaml

    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "dataset.yaml"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset config not found: {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    held = raw.pop("held_out_instructions", None)
    cfg = DatasetConfig(**raw)
    if held is not None:
        cfg.held_out_instructions = HeldOutConfig(**held)

    env_root = os.environ.get("SONATA_ROOT")
    if env_root:
        cfg.root = env_root
    return cfg


# --------------------------------------------------------------------------
# Video probing -- ffprobe, because AV1 is where OpenCV fails quietly
# --------------------------------------------------------------------------


class VideoProbeError(RuntimeError):
    """ffprobe/ffmpeg could not read a video. Never swallowed."""


def _run(cmd: Sequence[str]) -> str:
    try:
        out = subprocess.run(
            list(cmd), capture_output=True, text=True, check=True, timeout=300
        )
    except FileNotFoundError as exc:
        raise VideoProbeError(
            f"{cmd[0]} not found on PATH. environment.yml installs ffmpeg from "
            f"conda-forge; activate the environment."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise VideoProbeError(
            f"{' '.join(cmd[:3])} ... failed (exit {exc.returncode}):\n{exc.stderr}"
        ) from exc
    return out.stdout


def video_info(path: str | Path) -> dict[str, Any]:
    """Codec, resolution and frame count for one video.

    Frame count comes from `nb_frames` when the container carries it and from a
    packet count otherwise. AV1 in mp4 usually carries `nb_frames`; when it does
    not, the packet count is exact for a stream with no B-frame reordering
    weirdness, and it is still far better than trusting a decoder that returns
    an empty array.
    """
    path = Path(path)
    if not path.exists():
        raise VideoProbeError(f"video does not exist: {path}")

    out = _run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,nb_frames,r_frame_rate",
            "-of", "json",
            str(path),
        ]
    )
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise VideoProbeError(f"no video stream in {path}")
    s = streams[0]

    nb = s.get("nb_frames")
    n_frames = int(nb) if nb not in (None, "", "N/A") else None
    if n_frames is None:
        out2 = _run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-count_packets",
                "-show_entries", "stream=nb_read_packets",
                "-of", "csv=p=0",
                str(path),
            ]
        )
        text = out2.strip()
        if not text.isdigit():
            raise VideoProbeError(f"could not determine frame count for {path}")
        n_frames = int(text)

    return {
        "path": str(path),
        "codec": s.get("codec_name"),
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "n_frames": n_frames,
        "r_frame_rate": s.get("r_frame_rate"),
    }


def extract_frames(
    path: str | Path, indices: Sequence[int], width: int = 640, height: int = 480
) -> np.ndarray:
    """Decode specific frames through ffmpeg. Returns (N, H, W, 3) uint8.

    ffmpeg rather than OpenCV: several OpenCV builds have no AV1 decoder and
    return an all-zero array without raising, which turns a decode failure into
    a black image the model happily trains on.

    This is a correctness-first implementation (one decode pass, select filter);
    it is not the fast path. Training goes through GR00T-H's own video loader.
    """
    path = Path(path)
    indices = [int(i) for i in indices]
    if not indices:
        return np.zeros((0, height, width, 3), dtype=np.uint8)

    expr = "+".join(f"eq(n\\,{i})" for i in indices)
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", str(path),
        "-vf", f"select='{expr}'",
        # -fps_mode passthrough, not -vsync 0: ffmpeg 8 removed the -vsync
        # alias outright ("Unrecognized option 'vsync'"), and conda-forge now
        # ships 9.x. -fps_mode has existed since 5.0, so this covers the whole
        # supported range (environment.yml requires >= 6.0).
        "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise VideoProbeError(
            f"ffmpeg failed decoding {path} (exit {proc.returncode}):\n"
            f"{proc.stderr.decode(errors='replace')}"
        )

    frame_bytes = width * height * 3
    if len(proc.stdout) == 0:
        raise VideoProbeError(
            f"ffmpeg decoded 0 bytes from {path}. If the codec is AV1, this "
            f"ffmpeg build has no AV1 decoder -- install ffmpeg from "
            f"conda-forge (built with libdav1d)."
        )
    if len(proc.stdout) % frame_bytes != 0:
        raise VideoProbeError(
            f"decoded {len(proc.stdout)} bytes from {path}, not a multiple of "
            f"{frame_bytes} ({height}x{width}x3). Resolution assumption wrong?"
        )
    n = len(proc.stdout) // frame_bytes
    if n != len(indices):
        raise VideoProbeError(
            f"asked for {len(indices)} frames from {path}, got {n}"
        )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    return arr.reshape(n, height, width, 3)


# --------------------------------------------------------------------------
# Episode records
# --------------------------------------------------------------------------


@dataclass
class EpisodeRecord:
    """One SonATA episode, before any frame data is read."""

    index: int
    length: int
    split: str
    tasks: list[str]
    parquet: Path
    instruction: dict[str, str] = field(default_factory=dict)
    centre_freq_mhz: float = float("nan")

    @property
    def phantom(self) -> str:
        return self.instruction.get("phantom", "")

    @property
    def centre_freq_group(self) -> str:
        """Acquisition group by logged centre frequency.

        `bogus_0.2MHz` marks the 189 arm episodes whose frequency field is an
        unset default on a 6.7-8.4 MHz probe. They are kept, not dropped -- see
        configs/dataset.yaml -- and this label exists so results can be broken
        down by the group and the choice can be revisited from the numbers.
        """
        freq = self.centre_freq_mhz
        if not np.isfinite(freq):
            return "unknown"
        if freq < 1.0:
            return f"bogus_{freq:.1f}MHz"
        return f"{freq:.1f}MHz"

    @property
    def sub_task(self) -> str:
        return self.instruction.get("sub_task", "")

    @property
    def text(self) -> str:
        return self.instruction.get("text", "")


@dataclass
class EvalSample:
    """One evaluation unit: an episode, a chunk start, and its ground truth."""

    episode_index: int
    t: int
    target: np.ndarray            # (horizon, 9) reference-relative, 6D rotation
    reference_pose: np.ndarray    # (6,) absolute pose at t
    history_poses: np.ndarray     # (n_hist + 1, 6) absolute poses ending at t
    force_magnitude: float        # |F| at t, in newtons -- analysis only
    speed_mm_s: float             # smoothed probe speed at t -- analysis only
    phase: str                    # approach / contact_onset / sweeping / holding
    split: str
    sub_task: str
    _n_padded: int = 0            # how many leading history poses are edge-fill

    @property
    def n_real_history(self) -> int:
        """How many of the history transitions are real rather than edge-padded.

        At t = 0 there is no past, and the padding repeats the earliest
        available pose, so history-based baselines see zero motion rather than a
        fabricated velocity.
        """
        return int(self.history_poses.shape[0] - 1 - self._n_padded)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


class SonataDataset:
    """Reader over one downloaded SonATA subset."""

    def __init__(self, cfg: DatasetConfig | None = None):
        self.cfg = cfg or load_dataset_config()
        self.subset_root = self._resolve_subset_root()
        self.info = self._load_info()
        self.video_keys = self._resolve_video_keys()
        self._episodes: list[EpisodeRecord] | None = None
        self._load_report: dict[str, Any] = {}
        self._pose_cache: dict[int, np.ndarray] = {}
        self._split_convention_logged: str | None = None
        self.split_convention: str | None = None

    # -- layout ------------------------------------------------------------

    def _resolve_subset_root(self) -> Path:
        root = Path(self.cfg.root).expanduser()
        if not root.exists():
            raise FileNotFoundError(
                f"dataset root does not exist: {root}. Run "
                f"scripts/download_openh.py --out {root} first."
            )

        direct = root / self.cfg.subset
        if (direct / "meta" / "info.json").exists():
            return direct

        # Substring match against every discovered LeRobot root, mirroring the
        # downloader's ENABLED matching.
        candidates = sorted(
            p.parent.parent for p in root.rglob("meta/info.json")
        )
        hits = [c for c in candidates if self.cfg.subset in str(c)]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise FileNotFoundError(
                f"no LeRobot dataset under {root} matches subset "
                f"{self.cfg.subset!r}. Found {len(candidates)} dataset roots: "
                + ", ".join(str(c.relative_to(root)) for c in candidates[:10])
            )
        raise ValueError(
            f"subset {self.cfg.subset!r} is ambiguous, it matches "
            f"{len(hits)} roots: {[str(h) for h in hits]}"
        )

    def _load_info(self) -> dict[str, Any]:
        info_path = self.subset_root / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        assert info.get("codebase_version", "").startswith("v2"), (
            f"expected LeRobot v2.x, info.json says "
            f"{info.get('codebase_version')!r}. The v3 layout is different; "
            f"convert first."
        )
        assert "features" in info, f"{info_path} has no 'features' block"
        return info

    def _resolve_video_keys(self) -> dict[str, str]:
        """Short stream name -> full feature key, resolved against info.json.

        Asserts every requested stream exists. A stream silently missing here
        is the failure mode this whole function exists to prevent.
        """
        feature_keys = [
            k for k in self.info["features"] if k.startswith(VIDEO_KEY_PREFIX)
        ]
        assert feature_keys, (
            f"no {VIDEO_KEY_PREFIX}* features in "
            f"{self.subset_root / 'meta' / 'info.json'}"
        )
        by_short = {k[len(VIDEO_KEY_PREFIX):]: k for k in feature_keys}

        resolved: dict[str, str] = {}
        for want in self.cfg.streams:
            key = by_short.get(want) or (want if want in feature_keys else None)
            assert key is not None, (
                f"stream {want!r} is not in this dataset. Available: "
                f"{sorted(by_short)}. Note the on-disk directories are named "
                f"after the full feature key, e.g. {feature_keys[0]!r}."
            )
            resolved[want] = key
        return resolved

    def _episode_chunk(self, episode_index: int) -> int:
        return episode_index // int(self.info.get("chunks_size", 1000))

    def parquet_path(self, episode_index: int) -> Path:
        template = self.info["data_path"]
        rel = template.format(
            episode_chunk=self._episode_chunk(episode_index),
            episode_index=episode_index,
        )
        return self.subset_root / rel

    def video_path(self, episode_index: int, stream: str) -> Path:
        assert stream in self.video_keys, (
            f"unknown stream {stream!r}; configured streams are "
            f"{list(self.video_keys)}"
        )
        template = self.info["video_path"]
        rel = template.format(
            episode_chunk=self._episode_chunk(episode_index),
            video_key=self.video_keys[stream],
            episode_index=episode_index,
        )
        return self.subset_root / rel

    # -- metadata ----------------------------------------------------------

    def split_ranges(self) -> dict[str, np.ndarray]:
        """Episode indices per split, from info.json's `splits` field.

        **The range convention is detected, not assumed.** SonATA writes
        `train: "0:1677", val: "1677:1915", test: "1915:2397"` with a Python
        slice's *exclusive* end -- which gives 1677/238/482 episodes, exactly
        the counts its own README states. GR00T-H's
        `split_utils.parse_split_ranges` documents `"0:499"` as an *inclusive*
        end and builds `range(start, end + 1)`.

        Read SonATA's splits the GR00T-H way and you get:

          - episode 1677 in **both** train and val
          - episode 1915 in **both** val and test
          - episode 2397 requested, which does not exist (indices are 0..2396)

        Two episodes of train/eval contamination. Small, silent, and exactly the
        kind of thing that makes a result indefensible. See
        `scripts/verify_dataset.py --fix-splits`, which rewrites info.json into
        the inclusive form so GR00T-H's own loader agrees with this one -- our
        reader is not the only consumer of this field.

        Detection: parse both ways, keep the interpretation that partitions
        [0, total_episodes) without overlap or overflow. If both or neither
        qualify, raise rather than guess.
        """
        specs = self.info.get("splits") or {}
        assert specs, (
            f"meta/info.json for {self.subset_root.name} has no 'splits'. "
            f"SonATA ships train/val/test ranges; without them we would have to "
            f"invent a split, which this study will not do silently."
        )
        total = int(self.info.get("total_episodes", 0)) or None

        candidates = {
            "exclusive": self._parse_splits(specs, inclusive=False),
            "inclusive": self._parse_splits(specs, inclusive=True),
        }
        problems = {
            name: _split_problems(parsed, total) for name, parsed in candidates.items()
        }
        clean = [name for name, issues in problems.items() if not issues]

        if len(clean) == 1:
            convention = clean[0]
        elif len(clean) == 2:
            # Degenerate only when the splits are single indices; prefer the
            # convention that accounts for every episode.
            convention = max(
                clean, key=lambda n: sum(len(v) for v in candidates[n].values())
            )
        else:
            raise AssertionError(
                "meta/info.json splits are not a clean partition under either "
                "range convention. Neither reading is safe:\n"
                + "\n".join(f"  {n}: {issues}" for n, issues in problems.items())
                + f"\n  specs: {specs}, total_episodes: {total}"
            )

        if convention != self._split_convention_logged:
            counts = ", ".join(
                f"{k}={len(v)}" for k, v in candidates[convention].items()
            )
            if convention == "inclusive":
                # Agreement, not a warning. This line used to tell every run to
                # go and fix splits that were ALREADY fixed, which reads as an
                # outstanding dataset problem and is not one.
                logger.info(
                    "info.json split ranges are in GR00T-H's inclusive form "
                    "(%s); its parser and ours agree. Nothing to fix.", counts,
                )
            else:
                logger.warning(
                    "info.json split ranges read with an EXCLUSIVE end (%s), "
                    "but GR00T-H's own parser assumes inclusive -- it would put "
                    "the first episode of val in train as well, and the first "
                    "of test in val. Run scripts/verify_dataset.py --fix-splits "
                    "before training through this.", counts,
                )
            self._split_convention_logged = convention
        self.split_convention = convention
        return candidates[convention]

    @staticmethod
    def _parse_splits(
        specs: dict[str, Any], *, inclusive: bool
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, spec in specs.items():
            idx: list[int] = []
            for part in str(spec).replace(",", " ").split():
                if ":" in part:
                    a, b = part.split(":", 1)
                elif "-" in part.lstrip("-"):
                    a, b = part.split("-", 1)
                else:
                    a = b = part
                start, end = int(a), int(b)
                assert end >= start, f"bad split range {part!r} in split {name!r}"
                idx.extend(range(start, end + 1 if inclusive else end))
            out[name.lower()] = np.array(sorted(set(idx)), dtype=int)
        return out

    def _split_of(self, episode_index: int, ranges: dict[str, np.ndarray]) -> str:
        for name, idx in ranges.items():
            if episode_index in idx:
                return name
        return "unassigned"

    def episodes(self) -> list[EpisodeRecord]:
        """Every episode that survives the phantom and acquisition filters.

        Reads one row per episode from parquet to pick up the instruction
        fields and the probe centre frequency, which live in the frame table
        rather than in meta/.
        """
        if self._episodes is not None:
            return self._episodes

        jsonl = self.subset_root / "meta" / "episodes.jsonl"
        assert jsonl.exists(), f"missing {jsonl}"
        raw = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        assert raw, f"{jsonl} is empty"

        ranges = self.split_ranges()
        wanted = {v.strip().lower() for v in self.cfg.phantom_values}

        kept: list[EpisodeRecord] = []
        n_total = len(raw)
        n_missing_parquet = 0
        phantom_counts: Counter[str] = Counter()
        n_dropped_freq = 0

        for entry in raw:
            ep = int(entry["episode_index"])
            pq = self.parquet_path(ep)
            if not pq.exists():
                n_missing_parquet += 1
                continue

            meta = self._episode_head(pq)
            phantom = str(meta.get("phantom", "")).strip()
            phantom_counts[phantom] += 1
            if wanted and phantom.lower() not in wanted:
                continue

            freq = meta.get("centre_freq_mhz", float("nan"))
            if np.isfinite(freq) and freq < self.cfg.min_centre_freq_mhz:
                n_dropped_freq += 1
                continue

            kept.append(
                EpisodeRecord(
                    index=ep,
                    length=int(entry["length"]),
                    split=self._split_of(ep, ranges),
                    tasks=list(entry.get("tasks", [])),
                    parquet=pq,
                    instruction=meta["instruction"],
                    centre_freq_mhz=freq,
                )
            )

        freq_groups = Counter(e.centre_freq_group for e in kept)
        self._load_report = {
            "episodes_in_metadata": n_total,
            "episodes_missing_parquet": n_missing_parquet,
            "phantom_values_seen": dict(phantom_counts.most_common()),
            "phantom_values_requested": sorted(wanted),
            "dropped_low_centre_freq": n_dropped_freq,
            "centre_freq_groups_kept": dict(freq_groups.most_common()),
            "episodes_kept": len(kept),
        }
        n_bogus = sum(v for k, v in freq_groups.items() if k.startswith("bogus"))
        if n_bogus:
            logger.info(
                "%d of %d kept episodes carry an implausible centre frequency "
                "(unset default on a 6.7-8.4 MHz probe). Kept deliberately and "
                "labelled `centre_freq_group`; the field is never a model input.",
                n_bogus, len(kept),
            )

        assert kept, (
            "the phantom filter matched zero episodes. Values present in this "
            f"subset: {dict(phantom_counts.most_common(12))}; requested: "
            f"{sorted(wanted)}. Refusing to continue with an empty dataset."
        )
        if n_missing_parquet:
            logger.warning(
                "%d episodes in episodes.jsonl have no parquet on disk "
                "(partial download?)", n_missing_parquet
            )

        self._episodes = kept
        return kept

    def _episode_head(self, parquet: Path) -> dict[str, Any]:
        """Instruction fields and centre frequency, from row 0 of an episode.

        These are constant within an episode in every episode inspected. Read
        as a whole column and checked for constancy only in verify_dataset.py,
        which is where slow assertions belong.
        """
        import pyarrow.parquet as pq_mod

        schema = pq_mod.read_schema(parquet)
        names = set(schema.names)

        instr_cols = sorted(n for n in names if n.startswith(INSTRUCTION_PREFIX))
        cols = list(instr_cols)
        if ACQ_PARAM_COLUMN in names:
            cols.append(ACQ_PARAM_COLUMN)

        table = pq_mod.read_table(parquet, columns=cols).slice(0, 1)
        row = {c: table.column(c)[0].as_py() for c in cols}

        instruction = {
            c[len(INSTRUCTION_PREFIX):]: ("" if row[c] is None else str(row[c]))
            for c in instr_cols
        }
        freq = float("nan")
        if ACQ_PARAM_COLUMN in row and row[ACQ_PARAM_COLUMN] is not None:
            arr = np.asarray(row[ACQ_PARAM_COLUMN], dtype=float).ravel()
            if arr.size:
                freq = float(arr[0])

        return {
            "instruction": instruction,
            "phantom": instruction.get("phantom", ""),
            "centre_freq_mhz": freq,
        }

    def load_report(self) -> dict[str, Any]:
        """What the filters actually did. Call `episodes()` first."""
        self.episodes()
        return dict(self._load_report)

    # -- frame data --------------------------------------------------------

    def frame_table(
        self, episode_index: int, columns: Sequence[str] | None = None
    ) -> "pd.DataFrame":  # noqa: F821 -- pandas imported lazily, see below
        """One episode's parquet as a DataFrame.

        pandas and pyarrow are imported here rather than at module scope. They
        are only needed when real data is on disk, and keeping module import
        cheap is what lets the pure-logic tests run on a machine that has
        neither the dataset nor the full environment.
        """
        import pyarrow.parquet as pq_mod

        path = self.parquet_path(episode_index)
        assert path.exists(), f"missing parquet for episode {episode_index}: {path}"
        table = pq_mod.read_table(path, columns=list(columns) if columns else None)
        return table.to_pandas()

    def absolute_pose(self, episode_index: int) -> np.ndarray:
        """(T, 6) absolute end-effector pose: x, y, z, roll, pitch, yaw.

        This is SonATA's `action` column. It is *also* what modality.json feeds
        into `state.eef_pose`, which is precisely why this study does not give
        the model state -- see docs/NOTES.md, "the state leak".
        """
        if episode_index in self._pose_cache:
            return self._pose_cache[episode_index]

        poses = self._pose_column(episode_index, self.cfg.pose_source_column)
        scale = float(self.cfg.pose_unit_scale)
        if scale != 1.0:
            poses = poses.copy()
            poses[:, 0:3] *= scale       # translation only; rotation is unitless
        logger.debug(
            "episode %d absolute_pose shape=%s dtype=%s",
            episode_index, poses.shape, poses.dtype,
        )
        self._pose_cache[episode_index] = poses
        return poses

    def measured_pose(self, episode_index: int) -> np.ndarray:
        """(T, 6) *measured* end-effector pose, if the dataset records one.

        SonATA does not: it reuses the `action` column for both the commanded
        target and the current pose, which is the state leak. Data written by
        `writer.py` keeps them apart in `observation.eef_pose`, so this returns
        genuine proprioception there and raises here.
        """
        assert self.has_measured_pose(), (
            f"{self.subset_root.name} has no {MEASURED_POSE_COLUMN!r} column. "
            f"SonATA reuses `action` for both the commanded and the current "
            f"pose; use absolute_pose() and be aware of what it is."
        )
        return self._pose_column(episode_index, MEASURED_POSE_COLUMN)

    def has_measured_pose(self) -> bool:
        return MEASURED_POSE_COLUMN in self.info["features"]

    def has_force(self) -> bool:
        """Whether a force/torque signal exists for phase segmentation.

        SonATA does; the HKBU simulation ships only ultrasound + pose, so phases
        fall back to a speed-only split there. Force is analysis-only either way.
        """
        if (self.modality_meta().get("state") or {}).get("force_torque"):
            return True
        return FORCE_TORQUE_COLUMN in self.info["features"]

    def _pose_column(self, episode_index: int, column: str) -> np.ndarray:
        """Read a pose column as (T, 6) xyz+Euler, whichever way it is stored.

        6 columns are read as xyz + roll/pitch/yaw, which is SonATA's layout.
        7 are read as xyz + xyzw quaternion, which is what writer.py emits --
        lossless, and with no +/-pi seam. Everything downstream sees Euler
        either way, so our own recordings load through this same reader.
        """
        df = self.frame_table(episode_index, columns=[column])
        raw = np.stack([np.asarray(v, dtype=np.float64) for v in df[column]])
        assert raw.ndim == 2, f"episode {episode_index}: {column} is {raw.shape}"

        if raw.shape[1] == A.POSE_DIM:
            poses = raw
        elif raw.shape[1] == A.POSE_DIM_QUAT:
            poses = A.quat_pose_to_euler_pose(raw)
        else:
            raise AssertionError(
                f"episode {episode_index}: {column} has width {raw.shape[1]}; "
                f"expected {A.POSE_DIM} (xyz+euler) or {A.POSE_DIM_QUAT} "
                f"(xyz+quat)"
            )

        assert np.all(np.isfinite(poses)), (
            f"episode {episode_index}: non-finite values in {column}"
        )
        return poses

    def modality_meta(self) -> dict[str, Any]:
        """`meta/modality.json`, or {} when it has not been placed yet.

        `open_h/prepare_datasets.sh` copies it in as its first step, and
        `modality.write_modality_json` does the same with verification, so it
        is absent only before dataset preparation has been run.
        """
        path = self.subset_root / "meta" / "modality.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text())

    def force_torque(self, episode_index: int) -> np.ndarray:
        """(T, 6) wrist force/torque: fx, fy, fz, tx, ty, tz. Newtons and Nm.

        Located through `meta/modality.json` when that file is present, so it
        works for both layouts without a flag: SonATA puts it in its own
        `observation.meta.force_torque` column, while `writer.py` puts it inside
        `observation.state[6:12]` where proprioception belongs.

        Analysis only. It is never a model input in this study -- it is used to
        segment episodes into contact phases so that errors can be reported
        where they matter.
        """
        column, start, end = self._force_torque_location()
        df = self.frame_table(episode_index, columns=[column])
        raw = np.stack([np.asarray(v, dtype=np.float64) for v in df[column]])
        ft = raw[:, start:end]
        assert ft.shape[1] == 6, (
            f"episode {episode_index}: force/torque resolved to "
            f"{column}[{start}:{end}] which is {ft.shape[1]} wide, not 6"
        )
        return ft

    def _force_torque_location(self) -> tuple[str, int, int]:
        entry = (self.modality_meta().get("state") or {}).get("force_torque")
        if entry is not None:
            column = entry.get("original_key", STATE_COLUMN)
            return column, int(entry.get("start", 0)), int(entry.get("end", 6))

        features = self.info["features"]
        assert FORCE_TORQUE_COLUMN in features, (
            f"no force/torque found. meta/modality.json has no state."
            f"force_torque group and there is no {FORCE_TORQUE_COLUMN!r} "
            f"column. Available: {sorted(features)}"
        )
        return FORCE_TORQUE_COLUMN, 0, 6

    def has_acquisition_params(self) -> bool:
        """Whether this dataset carries the ACUSON probe-parameter column.

        True for TUM; False for HKBU (simulation) and the rig. Lets callers
        that handle every dataset skip the TUM-only checks instead of raising.
        """
        try:
            ep = int(self.episode_indices(None)[0])
        except Exception:  # noqa: BLE001
            return False
        try:
            import pyarrow.parquet as pq

            names = pq.read_schema(self.parquet_path(ep)).names
        except Exception:  # noqa: BLE001
            return False
        return ACQ_PARAM_COLUMN in names

    def acquisition_params(self, episode_index: int) -> dict[str, float]:
        df = self.frame_table(episode_index, columns=[ACQ_PARAM_COLUMN])
        arr = np.asarray(df[ACQ_PARAM_COLUMN].iloc[0], dtype=float).ravel()
        return {n: float(v) for n, v in zip(ACQ_PARAM_NAMES, arr)}

    # -- the dataset's own README ------------------------------------------

    def find_readme(self) -> Path | None:
        """Locate SonATA's shipped README.

        Every Open-H dataset ships a structured README recording how the data
        was collected. Searched at the subset root first, then upward toward
        the download root, because the downloader pulls `{root}/README.md`
        alongside `meta/`.
        """
        candidates = [self.subset_root]
        parent = self.subset_root.parent
        download_root = Path(self.cfg.root).expanduser().resolve()
        while parent != parent.parent:
            candidates.append(parent)
            if parent.resolve() == download_root:
                break
            parent = parent.parent

        for directory in candidates:
            for name in ("README.md", "README.MD", "readme.md", "README"):
                path = directory / name
                if path.exists() and path.stat().st_size > 0:
                    return path
        return None

    def readme_fields(self) -> dict[str, Any]:
        """The four collection facts the Open-H READMEs record.

        - collection_method       teleoperation or autonomous execution
        - operator_skill_level    bears directly on demonstration quality
        - synchronisation         how the streams were aligned
        - kinematic_representation

        Returns each field's value, or None when the README does not state it.
        Nothing is inferred: a field that is not present comes back as None and
        `headings` and `unmatched_labels` are returned alongside so you can see
        what the README *does* say rather than guessing.
        """
        path = self.find_readme()
        if path is None:
            return {
                "path": None,
                "found": False,
                "note": (
                    "no README found. scripts/download_openh.py pulls "
                    "'{root}/README.md' via META_PATTERNS; re-run it with "
                    "--meta-only if this subset was fetched another way."
                ),
            }

        text = path.read_text(errors="replace")
        pairs = _readme_pairs(text)
        wanted = {
            "collection_method": (
                "collection method", "data collection", "collection type",
                "acquisition method", "control mode", "teleoperation",
                "demonstration type", "data collection method",
            ),
            "operator_skill_level": (
                "operator skill", "skill level", "operator experience",
                "expertise", "operator", "user expertise",
            ),
            "synchronisation": (
                "synchronization", "synchronisation", "sync strategy",
                "time sync", "temporal alignment", "synchronization strategy",
            ),
            "kinematic_representation": (
                "kinematic representation", "kinematics", "action space",
                "action representation", "control space", "pose representation",
            ),
        }

        out: dict[str, Any] = {"path": str(path), "found": True}
        matched: set[str] = set()
        for field_name, keys in wanted.items():
            value = None
            for label, text_value in pairs.items():
                if any(key in label for key in keys):
                    value = text_value
                    matched.add(label)
                    break
            out[field_name] = value

        out["headings"] = [
            line.lstrip("#").strip()
            for line in text.splitlines()
            if line.startswith("#")
        ][:30]
        out["unmatched_labels"] = sorted(set(pairs) - matched)[:40]
        out["missing"] = [k for k in wanted if out.get(k) is None]
        return out

    # -- integrity ---------------------------------------------------------

    def assert_frame_counts(self, episode_index: int) -> dict[str, int]:
        """Every video's frame count equals the parquet row count. Raises if not.

        One parquet row is one frame across all three streams in every episode
        inspected. Downstream code indexes video by row index and would happily
        pair frame 100 with row 100 of a table that has drifted.
        """
        n_rows = len(self.frame_table(episode_index, columns=[ACTION_COLUMN]))
        counts = {"parquet_rows": n_rows}
        mismatched = []
        for stream in self.video_keys:
            info = video_info(self.video_path(episode_index, stream))
            counts[stream] = info["n_frames"]
            if info["n_frames"] != n_rows:
                mismatched.append((stream, info["n_frames"]))
        assert not mismatched, (
            f"episode {episode_index}: frame/row mismatch. parquet has "
            f"{n_rows} rows, but {mismatched}"
        )
        return counts

    # -- splits ------------------------------------------------------------

    def episode_indices(self, split: str | None = None) -> np.ndarray:
        eps = self.episodes()
        if split is None:
            return np.array([e.index for e in eps], dtype=int)
        name = self.cfg.splits.get(split, split).lower()
        return np.array([e.index for e in eps if e.split == name], dtype=int)

    def split_report(self) -> dict[str, Any]:
        """Post-filter split proportions and sub-task distribution.

        SonATA's split is defined over all 2,397 episodes across three
        phantoms. Restricting to the arm subset does not preserve 70/10/20, and
        a split stratified over phantoms can be badly skewed inside one of them.
        We report what we got. We do not re-split.
        """
        eps = self.episodes()
        by_split: dict[str, list[EpisodeRecord]] = {}
        for e in eps:
            by_split.setdefault(e.split, []).append(e)

        total = len(eps)
        report: dict[str, Any] = {
            "total_episodes": total,
            "total_frames": int(sum(e.length for e in eps)),
            "splits": {},
        }
        for name, group in sorted(by_split.items()):
            sub_counts = Counter(e.sub_task for e in group)
            report["splits"][name] = {
                "episodes": len(group),
                "fraction": len(group) / total if total else 0.0,
                "frames": int(sum(e.length for e in group)),
                "n_distinct_sub_tasks": len(sub_counts),
                "top_sub_tasks": sub_counts.most_common(8),
            }

        train = {e.sub_task for e in by_split.get("train", [])}
        for name, group in by_split.items():
            if name == "train":
                continue
            unseen = {e.sub_task for e in group} - train
            report["splits"][name]["sub_tasks_unseen_in_train"] = sorted(unseen)
            report["splits"][name]["episodes_with_unseen_sub_task"] = sum(
                1 for e in group if e.sub_task in unseen
            )
        return report

    def held_out_instruction_episodes(self) -> np.ndarray:
        """Test episodes whose instruction template never appears in training.

        The second evaluation split. Same trained model, evaluated twice: once
        on the standard test split, once on the subset of it that uses language
        the model was never trained against.
        """
        key = self.cfg.held_out_instructions.key
        eps = self.episodes()
        train_keys = {
            e.instruction.get(key, "") for e in eps if e.split == "train"
        }
        test_name = self.cfg.splits.get("test", "test").lower()
        out = [
            e.index
            for e in eps
            if e.split == test_name and e.instruction.get(key, "") not in train_keys
        ]
        if not out:
            logger.warning(
                "held-out-instruction split is empty: every %r value in the "
                "test split also occurs in training. Report this rather than "
                "quietly evaluating twice on the same episodes.", key
            )
        return np.array(sorted(out), dtype=int)

    # -- samples -----------------------------------------------------------

    def phase_signals(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        """(|F| in N, smoothed speed in mm/s) per frame. Analysis only.

        When the dataset has no force channel (HKBU), `|F|` comes back as zeros
        and `iter_samples` segments phases by speed alone.
        """
        poses = self.absolute_pose(episode_index)
        fps = float(self.info.get("fps", 30))
        step_mm = np.linalg.norm(np.diff(poses[:, 0:3], axis=0), axis=1) * 1000.0
        speed = np.concatenate([[0.0], step_mm * fps])
        speed = _moving_average(speed, window=int(round(fps / 3)) or 1)

        if self.has_force():
            ft = self.force_torque(episode_index)
            f_mag = np.linalg.norm(ft[:, 0:3], axis=1)
        else:
            f_mag = np.zeros(poses.shape[0], dtype=np.float64)

        assert len(f_mag) == len(speed) == len(poses), (
            f"episode {episode_index}: phase signal lengths disagree "
            f"({len(f_mag)}, {len(speed)}, {len(poses)})"
        )
        return f_mag, speed

    def iter_samples(
        self,
        split: str | None = "test",
        *,
        episode_indices: Sequence[int] | None = None,
        stride: int | None = None,
        n_history: int = 4,
        max_episodes: int | None = None,
    ) -> Iterator[EvalSample]:
        """Evaluation samples: one per chunk start, ground truth included.

        The same generator feeds the baselines and the model, so the two cannot
        drift onto different frames.

        `history_poses` is the last `n_history` + 1 absolute poses ending at t,
        which the copy-last and constant-velocity baselines need. It is
        *privileged information*: it is proprioception, which the vision-only
        model does not receive. See the note at the top of baselines.py.
        """
        cfg = self.cfg
        stride = cfg.eval_stride if stride is None else stride
        assert stride >= 1, f"stride must be >= 1, got {stride}"

        if episode_indices is None:
            episode_indices = self.episode_indices(split)
        episode_indices = list(episode_indices)
        if max_episodes is not None:
            episode_indices = episode_indices[:max_episodes]
        assert episode_indices, (
            f"no episodes for split {split!r}. Check split_report()."
        )

        by_index = {e.index: e for e in self.episodes()}
        n_yielded = 0

        for ep in episode_indices:
            record = by_index[int(ep)]
            poses = self.absolute_pose(int(ep))
            if poses.shape[0] < 2:
                logger.warning("episode %d has %d frames, skipping", ep, poses.shape[0])
                continue

            n_transitions = poses.shape[0] - 1
            f_mag, speed = self.phase_signals(int(ep))
            if self.has_force():
                phases = metrics.classify_phases(
                    f_mag, speed, fps=float(self.info.get("fps", 30))
                )
            else:
                # No contact signal (HKBU): split on motion alone. There is no
                # approach/contact_onset distinction without force, so this is
                # deliberately coarse and labelled as such.
                phases = np.where(
                    speed > metrics.MOVING_MM_S, "sweeping", "holding"
                ).astype(object)
            starts = A.valid_chunk_starts(
                n_transitions, cfg.horizon, cfg.chunk_end_policy
            )[::stride]

            for t in starts:
                t = int(t)
                lo = max(0, t - n_history)
                hist = poses[lo : t + 1]
                n_padded = (n_history + 1) - hist.shape[0]
                if n_padded > 0:
                    # Repeat the earliest available pose. A history-based
                    # baseline then sees zero motion, not an invented velocity.
                    hist = np.concatenate(
                        [np.repeat(hist[:1], n_padded, axis=0), hist], axis=0
                    )

                yield EvalSample(
                    episode_index=int(ep),
                    t=t,
                    target=A.to_relative_chunk(
                        poses, t, cfg.horizon, cfg.chunk_end_policy
                    ),
                    reference_pose=poses[t],
                    history_poses=hist,
                    force_magnitude=float(f_mag[t]),
                    speed_mm_s=float(speed[t]),
                    phase=str(phases[t]),
                    split=record.split,
                    sub_task=record.sub_task,
                    _n_padded=n_padded,
                )
                n_yielded += 1

        assert n_yielded > 0, (
            f"iter_samples produced nothing for split {split!r} with horizon "
            f"{cfg.horizon} and policy {cfg.chunk_end_policy!r}. Every episode "
            f"may be shorter than the horizon."
        )


def _split_problems(
    parsed: dict[str, np.ndarray], total: int | None
) -> list[str]:
    """Why a split reading is not a clean partition. Empty means it is."""
    issues: list[str] = []
    names = list(parsed)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = np.intersect1d(parsed[names[i]], parsed[names[j]])
            if overlap.size:
                issues.append(
                    f"{names[i]}/{names[j]} overlap at {overlap[:5].tolist()}"
                )
    if total is not None:
        for name, idx in parsed.items():
            if idx.size and int(idx.max()) >= total:
                issues.append(
                    f"{name} reaches episode {int(idx.max())}, but there are "
                    f"only {total} (0..{total - 1})"
                )
    return issues


def _readme_pairs(text: str) -> dict[str, str]:
    """Label -> value pairs from a markdown README.

    Handles the three shapes Open-H READMEs actually use: two-column tables,
    bold-label lines, and plain `Label: value`. Labels are lowercased; values
    keep their case. Deliberately permissive, because the exact schema of
    SonATA's README could not be inspected before writing this -- which is also
    why `readme_fields` returns the unmatched labels rather than pretending the
    absence of a match means the absence of the fact.
    """
    pairs: dict[str, str] = {}

    def put(label: str, value: str) -> None:
        label = label.strip().strip("*_`").strip().lower()
        value = value.strip().strip("|").strip().strip("*_`").strip()
        if label and value and value not in ("---", "--", "-") and len(label) < 80:
            pairs.setdefault(label, value)

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("|") and line.count("|") >= 3:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 2 and not set(cells[0]) <= set("-: "):
                put(cells[0], cells[1])
            continue
        bold = re.match(r"^[-*+]?\s*\*\*(.+?)\*\*\s*[::]\s*(.+)$", line)
        if bold:
            put(bold.group(1), bold.group(2))
            continue
        plain = re.match(r"^[-*+]?\s*([A-Za-z][A-Za-z0-9 _/()-]{2,60})\s*[::]\s*(.+)$", line)
        if plain:
            put(plain.group(1), plain.group(2))

    return pairs


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with edge padding. Window is clamped to >= 1."""
    window = max(1, int(window))
    if window == 1:
        return np.asarray(x, dtype=np.float64)
    pad = window // 2
    padded = np.pad(np.asarray(x, dtype=np.float64), (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    out = np.convolve(padded, kernel, mode="valid")
    return out[: len(x)]
