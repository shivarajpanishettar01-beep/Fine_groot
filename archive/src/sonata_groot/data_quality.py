"""Training-data quality analysis (Phase 5 / Experiment 5).

Produces a *report*, never a deletion. Filtering the training set is a
controlled experiment (original vs filtered), and §14 is explicit that any
filter must be deterministic, documented, and chosen without looking at test
labels. This module supplies the evidence that would justify such a filter and
the deterministic predicates that would implement it -- it does not apply them.

Everything here reads only the pose (`action`) column of each episode's
parquet, so it runs on the dataset alone (tier 2) with no video decode and no
GPU. It answers:

- **split integrity** -- is any episode in two splits? (the contamination bug
  `verify_dataset.py --fix-splits` addresses, re-checked from the filtered set)
- **length** -- episodes too short to yield a single horizon-50 chunk
- **temporal discontinuities** -- frame-to-frame pose jumps far above the motion
  distribution (a teleport, a dropped frame, a logging glitch)
- **action outliers** -- per-step motion beyond a high percentile
- **near-duplicate episodes** -- episodes with the same start/end pose, length
  and path length within tolerance (a re-recorded or copied trajectory)
- **label consistency** -- episodes missing a task or phantom label

Thresholds are explicit arguments with documented defaults, so the report is
reproducible and a reader can see exactly what "abnormal" meant.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np

from . import actions as A
from .dataset import SonataDataset


logger = logging.getLogger(__name__)


# Deterministic thresholds. Defaults are set well above the measured motion
# distribution (median per-step translation 0.354 mm, p99 ~8.8 mm) so a flag
# means a genuine anomaly, not ordinary fast motion.
JUMP_TRANS_MM = 50.0        # per-step translation above this is a discontinuity
JUMP_ROT_DEG = 45.0         # per-step rotation above this is a discontinuity
OUTLIER_PERCENTILE = 99.9   # per-step motion percentile used to report a tail
DUP_POSE_TOL_MM = 1.0       # start+end pose agreement for a near-duplicate
DUP_PATH_TOL_MM = 5.0       # path-length agreement for a near-duplicate


@dataclass
class EpisodeQuality:
    episode_index: int
    split: str
    n_frames: int
    phantom: str
    sub_task: str
    task_present: bool
    too_short: bool
    max_jump_trans_mm: float
    max_jump_rot_deg: float
    n_discontinuities: int
    path_len_mm: float
    fingerprint: tuple


@dataclass
class QualityReport:
    n_episodes: int
    horizon: int
    thresholds: dict[str, float]
    split_overlap: dict[str, list[int]]
    too_short: list[int]
    missing_labels: list[int]
    discontinuous: list[dict[str, Any]]
    duplicate_groups: list[list[int]]
    action_outlier_percentile: dict[str, float]
    per_episode: list[EpisodeQuality] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["per_episode"] = [
            {**ep.__dict__, "fingerprint": _jsonify(ep.fingerprint)}
            for ep in self.per_episode
        ]
        return _jsonify(d)

    def summary_md(self) -> str:
        L = ["# Data-quality report", "",
             f"Episodes analysed: **{self.n_episodes}** (horizon {self.horizon})", "",
             "Thresholds: " + ", ".join(f"{k}={v}" for k, v in self.thresholds.items()),
             "", "## Findings", ""]
        overlap = {k: v for k, v in self.split_overlap.items() if v}
        L.append(f"- **Split integrity**: " + (
            "clean — no episode in two splits." if not overlap
            else f"OVERLAP {overlap}"))
        L.append(f"- **Too short for a horizon-{self.horizon} chunk**: "
                 f"{len(self.too_short)} episodes" +
                 (f" {self.too_short[:10]}" if self.too_short else ""))
        L.append(f"- **Missing task/phantom label**: {len(self.missing_labels)}"
                 + (f" {self.missing_labels[:10]}" if self.missing_labels else ""))
        L.append(f"- **Temporal discontinuities** (jump > "
                 f"{self.thresholds['jump_trans_mm']} mm or "
                 f"{self.thresholds['jump_rot_deg']} deg in one 33 ms step): "
                 f"{len(self.discontinuous)} episodes")
        for d in self.discontinuous[:10]:
            L.append(f"  - ep {d['episode_index']}: "
                     f"{d['n']} step(s), max {d['max_trans_mm']:.1f} mm / "
                     f"{d['max_rot_deg']:.1f} deg")
        L.append(f"- **Near-duplicate episode groups**: {len(self.duplicate_groups)}")
        for g in self.duplicate_groups[:10]:
            L.append(f"  - {g}")
        p = self.action_outlier_percentile
        L.append(f"- **Action tail** (p{OUTLIER_PERCENTILE}): "
                 f"translation {p['trans_mm']:.1f} mm/step, "
                 f"rotation {p['rot_deg']:.2f} deg/step")
        L += ["", "## Recommended (NOT applied) filter predicates", "",
              "Any filter below is a controlled experiment (original vs filtered), "
              "chosen without test labels, applied deterministically:",
              f"- drop episodes with a per-step jump > {self.thresholds['jump_trans_mm']} mm "
              f"or > {self.thresholds['jump_rot_deg']} deg (likely logging glitches)",
              "- keep one representative per near-duplicate group",
              f"- drop episodes shorter than {self.horizon}+1 frames (no valid chunk)"]
        return "\n".join(L) + "\n"


def analyse(dataset: SonataDataset, *, horizon: int | None = None,
            jump_trans_mm: float = JUMP_TRANS_MM,
            jump_rot_deg: float = JUMP_ROT_DEG,
            max_episodes: int | None = None) -> QualityReport:
    """Run every check over the dataset's filtered episode set. Reads pose only."""
    horizon = horizon or dataset.cfg.horizon
    episodes = dataset.episodes()
    if max_episodes:
        episodes = episodes[:max_episodes]

    # Split integrity, recomputed from the detected convention.
    ranges = dataset.split_ranges()
    overlap: dict[str, list[int]] = {}
    names = list(ranges)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = np.intersect1d(ranges[names[i]], ranges[names[j]])
            if ov.size:
                overlap[f"{names[i]}/{names[j]}"] = ov.tolist()

    per_episode: list[EpisodeQuality] = []
    too_short: list[int] = []
    missing_labels: list[int] = []
    discontinuous: list[dict[str, Any]] = []
    all_step_trans: list[np.ndarray] = []
    all_step_rot: list[np.ndarray] = []
    fingerprints: dict[tuple, list[int]] = defaultdict(list)

    for rec in episodes:
        ep = rec.index
        poses = dataset.absolute_pose(ep)
        n = poses.shape[0]
        if n < 2:
            too_short.append(ep)
            continue
        rel = A.to_relative_eef(poses)                 # (n-1, 9) per-step
        step_trans = np.linalg.norm(rel[:, 0:3], axis=1) * 1000.0   # mm
        step_rot = _per_step_rot_deg(rel[:, 3:9])
        all_step_trans.append(step_trans)
        all_step_rot.append(step_rot)

        disc = (step_trans > jump_trans_mm) | (step_rot > jump_rot_deg)
        n_disc = int(disc.sum())
        if n_disc:
            discontinuous.append({
                "episode_index": ep, "n": n_disc,
                "max_trans_mm": float(step_trans.max()),
                "max_rot_deg": float(step_rot.max()),
            })
        if n < horizon + 1:
            too_short.append(ep)
        if not rec.sub_task and not rec.text or not rec.phantom:
            missing_labels.append(ep)

        path_len = float(step_trans.sum())
        fp = (
            tuple(np.round(poses[0, 0:3] * 1000.0 / DUP_POSE_TOL_MM).astype(int)),
            tuple(np.round(poses[-1, 0:3] * 1000.0 / DUP_POSE_TOL_MM).astype(int)),
            n,
            int(round(path_len / DUP_PATH_TOL_MM)),
        )
        fingerprints[fp].append(ep)
        per_episode.append(EpisodeQuality(
            episode_index=ep, split=rec.split, n_frames=n, phantom=rec.phantom,
            sub_task=rec.sub_task, task_present=bool(rec.sub_task or rec.text),
            too_short=n < horizon + 1,
            max_jump_trans_mm=float(step_trans.max()),
            max_jump_rot_deg=float(step_rot.max()),
            n_discontinuities=n_disc, path_len_mm=path_len, fingerprint=fp,
        ))

    dup_groups = [sorted(v) for v in fingerprints.values() if len(v) > 1]
    trans_cat = np.concatenate(all_step_trans) if all_step_trans else np.zeros(1)
    rot_cat = np.concatenate(all_step_rot) if all_step_rot else np.zeros(1)

    return QualityReport(
        n_episodes=len(per_episode), horizon=horizon,
        thresholds={"jump_trans_mm": jump_trans_mm, "jump_rot_deg": jump_rot_deg,
                    "dup_pose_tol_mm": DUP_POSE_TOL_MM, "dup_path_tol_mm": DUP_PATH_TOL_MM},
        split_overlap=overlap,
        too_short=sorted(set(too_short)),
        missing_labels=sorted(set(missing_labels)),
        discontinuous=sorted(discontinuous, key=lambda d: -d["max_trans_mm"]),
        duplicate_groups=dup_groups,
        action_outlier_percentile={
            "trans_mm": float(np.percentile(trans_cat, OUTLIER_PERCENTILE)),
            "rot_deg": float(np.percentile(rot_cat, OUTLIER_PERCENTILE)),
        },
        per_episode=per_episode,
    )


def _jsonify(obj: Any) -> Any:
    """Coerce numpy scalars/arrays and nested tuples to JSON-native types."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _per_step_rot_deg(rot6d: np.ndarray) -> np.ndarray:
    """Geodesic angle of each per-step relative rotation, in degrees."""
    R = A.rot6d_to_matrix(rot6d)
    trace = np.einsum("hii->h", R)
    cos = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))
