"""Probe trajectories mapped into base-frame 3D, decomposed by contact mode.

What this is for
----------------
`visualization.plot_trajectory` draws XY and XZ projections. Two projections of
a 3D path are not the path: an error that is 0.4 mm in-plane and 9 mm along z
looks identical, in the XY panel, to one that is 0.4 mm in every direction. This
module composes the chunks into actual 3D curves in the robot base frame, splits
every quantity into the two components that mean different things on this rig,
and **writes the result to disk** so a claim about a trajectory can be re-checked
without re-running an evaluation.

The decomposition is the same one the loss and the interlock use
(`loss_axes.py`, `safety.py`), and it is not cosmetic:

    in-plane (x, y)   where the probe sweeps. Error here costs image content.
    contact  (z)      how hard it presses. Error here is a safety property.

Per-step `state_delta` std is 0.021 / 0.036 / 0.368 mm in x / y / z, so a single
3D norm is roughly a z norm with decoration. Reporting the two separately is the
only way to see which one moved.

Base-frame semantics
--------------------
Composition goes through `actions.from_relative_chunk`, which adds the chunk's
translation to the reference position **without rotating it** by the reference
orientation. That is GR00T-H's convention, not an oversight: the action is a
base-frame displacement, not a tool-frame one. Getting this wrong tilts every
path by the probe's orientation and still produces a plausible-looking picture,
which is why it is stated here rather than left to the reader.

Splits
------
Nothing here selects a model, so it runs on whatever split you point it at. It
reads recorded evaluations only -- it never touches a checkpoint -- so it cannot
spend a test split that a scoring run has not already spent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import actions as A
from . import results as R


logger = logging.getLogger(__name__)


M_TO_MM = 1000.0

PHASES = ("approach", "contact_onset", "sweeping", "holding")
"""Mirrors `metrics.PHASES`. Repeated as a constant so a reordering there is a
test failure here rather than a silently relabelled figure."""


def compose_paths(
    relative_chunks: np.ndarray, reference_poses: np.ndarray
) -> np.ndarray:
    """(N,H,9) reference-relative chunks -> (N,H,3) base-frame positions in mm.

    One call per method. Rotation is composed correctly by
    `from_relative_chunk` and then dropped: this module is about where the probe
    went, and carrying a (N,H,6) Euler array through every downstream reduction
    to use three columns of it would only invite someone to average an angle.
    """
    rel = np.asarray(relative_chunks, dtype=np.float64)
    ref = np.asarray(reference_poses, dtype=np.float64)
    assert rel.ndim == 3 and rel.shape[2] >= A.RELATIVE_DIM, (
        f"expected (N,H,>={A.RELATIVE_DIM}) chunks, got {rel.shape}"
    )
    assert ref.shape == (rel.shape[0], A.POSE_DIM), (
        f"expected ({rel.shape[0]},{A.POSE_DIM}) reference poses, got {ref.shape}"
    )
    out = np.empty((rel.shape[0], rel.shape[1], 3), dtype=np.float64)
    for i in range(rel.shape[0]):
        out[i] = A.from_relative_chunk(rel[i, :, : A.RELATIVE_DIM], ref[i])[:, 0:3]
    return out * M_TO_MM


def path_lengths(paths_mm: np.ndarray) -> dict[str, np.ndarray]:
    """Arc length travelled per chunk, split into in-plane and contact.

    Arc length, not endpoint displacement: a probe that sweeps 4 mm out and 4 mm
    back has travelled 8 mm and displaced 0. Both numbers are wanted, and only
    this one distinguishes "held still" from "returned".
    """
    p = np.asarray(paths_mm, dtype=np.float64)
    assert p.ndim == 3 and p.shape[2] == 3, f"expected (N,H,3), got {p.shape}"
    step = np.diff(p, axis=1)
    return {
        "in_plane_mm": np.linalg.norm(step[:, :, :2], axis=2).sum(axis=1),
        "contact_mm": np.abs(step[:, :, 2]).sum(axis=1),
        "total_mm": np.linalg.norm(step, axis=2).sum(axis=1),
    }


def endpoint_errors(truth_mm: np.ndarray, pred_mm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-chunk endpoint error, split the same way.

    `in_plane` is a 2D norm and `contact` a signed-magnitude along z, so
    `in_plane^2 + contact^2 == total^2` holds exactly. The signed version is
    kept too: whether the policy presses too hard or lifts off is the difference
    between a bruise and a lost image, and a magnitude hides it.
    """
    t = np.asarray(truth_mm, dtype=np.float64)
    p = np.asarray(pred_mm, dtype=np.float64)
    assert t.shape == p.shape, f"shape mismatch {t.shape} vs {p.shape}"
    d = p[:, -1, :] - t[:, -1, :]
    return {
        "in_plane_mm": np.linalg.norm(d[:, :2], axis=1),
        "contact_mm": np.abs(d[:, 2]),
        "contact_signed_mm": d[:, 2],
        "total_mm": np.linalg.norm(d, axis=1),
    }


@dataclass
class TrajectoryMap:
    """One episode's chunks as 3D curves, plus everything derived from them."""

    episode_index: int
    method: str
    truth_mm: np.ndarray                 # (N,H,3) base frame
    pred_mm: np.ndarray                  # (N,H,3)
    reference_mm: np.ndarray             # (N,3) chunk start
    phase: np.ndarray                    # (N,) one of PHASES
    force_n: np.ndarray                  # (N,)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chunks(self) -> int:
        return int(self.truth_mm.shape[0])

    def summary(self) -> dict[str, Any]:
        """Scalars only -- the part that goes in JSON and into a table.

        Broken out per phase as well as overall, because the overall number is
        dominated by `sweeping` (76% of chunks on the E8 test split) and the
        contact-mode question lives in the other three.
        """
        lens = path_lengths(self.truth_mm)
        errs = endpoint_errors(self.truth_mm, self.pred_mm)
        out: dict[str, Any] = {
            "episode_index": self.episode_index,
            "method": self.method,
            "n_chunks": self.n_chunks,
            "travelled": {k: float(v.sum()) for k, v in lens.items()},
            "endpoint_error_mm": _stats(errs),
            "per_phase": {},
        }
        for ph in PHASES:
            m = self.phase == ph
            if not m.any():
                continue
            out["per_phase"][ph] = {
                "n_chunks": int(m.sum()),
                "endpoint_error_mm": _stats({k: v[m] for k, v in errs.items()}),
                "travelled": {k: float(v[m].sum()) for k, v in lens.items()},
            }
        return out

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        """Write the curves (npz) and the scalars (json). This is "keep it".

        Two files on purpose. The npz is the evidence -- every 3D point, so a
        different plot or a different reduction can be made later without an
        evaluation run. The json is the claim, small enough to read, diff and
        paste into a table.
        """
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        npz = d / f"trajectory_ep{self.episode_index:06d}_{self.method}.npz"
        js = npz.with_suffix(".json")
        np.savez_compressed(
            npz,
            truth_mm=self.truth_mm.astype(np.float32),
            pred_mm=self.pred_mm.astype(np.float32),
            reference_mm=self.reference_mm.astype(np.float32),
            phase=self.phase.astype("U16"),
            force_n=self.force_n.astype(np.float32),
        )
        js.write_text(json.dumps(self.summary(), indent=2))
        logger.info("wrote %s and %s", npz, js)
        return {"arrays": npz, "summary": js}


def _stats(errs: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean / median / p95 / max for each component of an error dict."""
    out: dict[str, float] = {}
    for name, v in errs.items():
        if v.size == 0:
            continue
        out[f"{name}_mean"] = float(np.mean(v))
        out[f"{name}_median"] = float(np.median(v))
        out[f"{name}_p95"] = float(np.percentile(v, 95))
        out[f"{name}_max"] = float(np.max(np.abs(v)))
    return out


def map_episode(
    split_dir: str | Path, episode_index: int, *, method: str
) -> TrajectoryMap:
    """Build one episode's 3D map from a recorded evaluation."""
    ep = R.load_episode(split_dir, episode_index)
    arrays = ep.get("arrays")
    assert arrays is not None, (
        f"episode {episode_index} has no arrays.npz -- the run was recorded "
        f"without them and the paths cannot be reconstructed"
    )
    key = f"pred_{method}"
    assert key in arrays, (
        f"no {key!r} in episode {episode_index}; available: "
        f"{sorted(k[5:] for k in arrays if k.startswith('pred_'))}"
    )
    ref = np.asarray(arrays["reference_pose"], dtype=np.float64)
    return TrajectoryMap(
        episode_index=int(episode_index),
        method=method,
        truth_mm=compose_paths(arrays["target"], ref),
        pred_mm=compose_paths(arrays[key], ref),
        reference_mm=ref[:, 0:3] * M_TO_MM,
        phase=np.asarray(arrays["phase"]).astype("U16"),
        force_n=np.asarray(arrays["force_n"], dtype=np.float64),
        meta=ep.get("meta", {}),
    )


def map_split(
    split_dir: str | Path,
    *,
    method: str,
    episodes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Map every recorded episode and aggregate. Returns the JSON record.

    Aggregation is **chunk-weighted, not episode-weighted**: a 400-chunk episode
    and a 12-chunk one are not two equal votes. Per-episode rows are kept
    alongside so the other weighting stays available.
    """
    split_dir = Path(split_dir)
    manifest = json.loads((split_dir / "manifest.json").read_text())
    idx = list(episodes) if episodes is not None else [
        int(e) for e in manifest["episodes"]
    ]
    assert idx, "no episodes to map"

    rows, all_err, all_len, all_ph = [], [], [], []
    for e in idx:
        tm = map_episode(split_dir, e, method=method)
        rows.append(tm.summary())
        all_err.append(endpoint_errors(tm.truth_mm, tm.pred_mm))
        all_len.append(path_lengths(tm.truth_mm))
        all_ph.append(tm.phase)

    err = {k: np.concatenate([a[k] for a in all_err]) for k in all_err[0]}
    lens = {k: np.concatenate([a[k] for a in all_len]) for k in all_len[0]}
    phase = np.concatenate(all_ph)

    record: dict[str, Any] = {
        "split_dir": str(split_dir),
        "method": method,
        "n_episodes": len(idx),
        "n_chunks": int(phase.size),
        "endpoint_error_mm": _stats(err),
        "travelled": {k: float(v.sum()) for k, v in lens.items()},
        "per_phase": {},
        "episodes": rows,
    }
    for ph in PHASES:
        m = phase == ph
        if not m.any():
            continue
        record["per_phase"][ph] = {
            "n_chunks": int(m.sum()),
            "endpoint_error_mm": _stats({k: v[m] for k, v in err.items()}),
            "travelled": {k: float(v[m].sum()) for k, v in lens.items()},
        }

    # The number this module exists to surface. A ratio near 1 would mean the
    # 3D norm is telling you about the sweep; on this rig it is not.
    ip = record["endpoint_error_mm"]["in_plane_mm_mean"]
    cz = record["endpoint_error_mm"]["contact_mm_mean"]
    record["contact_over_in_plane"] = cz / (ip + 1e-12)
    return record


def save_split_map(record: dict[str, Any], out: str | Path) -> Path:
    """Persist the aggregate record."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    logger.info("wrote %s", path)
    return path
