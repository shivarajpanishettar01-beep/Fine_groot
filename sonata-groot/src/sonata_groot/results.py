"""Per-episode result storage.

`evaluate.py` streams samples into running sums, which is the right shape for a
results table and the wrong shape for looking at one episode afterwards. This
module writes the other half: everything each episode produced, on disk, in one
folder, so a number in a table can be traced back to the frames it came from.

Layout under the run directory:

    runs/eval/<run>/
      runconfig.json                  what produced all of this
      report.txt                      the printed tables
      <split>.json                    aggregate summary per split
      <split>/
        manifest.json                 methods, horizon, episode list, totals
        episodes.csv                  one row per (episode, method)
        chunks.csv                    one row per (episode, chunk, method)
        episodes/
          episode_000417/
            meta.json                 instruction, phantom, acquisition,
                                      phase distribution, source file paths
            chunks.csv                this episode's rows only
            arrays.npz                targets, predictions, reference poses

`arrays.npz` holds, for one episode:

    t                (S,)        chunk start index, into the episode's frames
    reference_pose   (S, 6)      absolute pose at t -- what the chunk is relative to
    target           (S, H, 9)   ground truth, reference-relative
    pred_<method>    (S, H, 9)   one array per method, same space as target
    force_n          (S,)        |F| at t
    speed_mm_s       (S,)        smoothed probe speed at t
    phase            (S,)        approach / contact_onset / sweeping / holding

The 9 columns are 3 relative translation plus a 6D rotation. Arrays are
stored float32 -- these are
millimetres and radians and float64 would double the size for precision nothing
here needs. The *metrics* in the CSVs are computed at full precision from the
same arrays the aggregate table saw, so the two never disagree.

To reconstruct absolute predicted poses from a saved chunk:

    import numpy as np
    from sonata_groot.actions import from_relative_chunk
    d = np.load("arrays.npz")
    poses = from_relative_chunk(d["pred_groot_h"][3], d["reference_pose"][3])
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import actions as A
from . import metrics as M


logger = logging.getLogger(__name__)


CHUNK_COLUMNS = (
    "episode_index", "t", "method", "split", "phase", "sub_task",
    "force_n", "speed_mm_s",
    "trans_mae_mm", "trans_rmse_mm", "trans_step1_mm", "trans_final_mm",
    # Per-axis decomposition. A single translation number on this rig is close
    # to a z number by construction -- per-step state_delta std is
    # 0.021 / 0.036 / 0.368 mm in x / y / z -- and the two axes mean different
    # things: in-plane error costs image content, contact-axis error is a
    # safety property. `contact_signed` is kept because pressing too hard and
    # lifting off are not the same failure and a magnitude hides which one.
    "inplane_mae_mm", "contact_mae_mm",
    "inplane_final_mm", "contact_final_mm", "contact_signed_final_mm",
    "rot_mae_deg", "rot_rmse_deg", "rot_step1_deg", "rot_final_deg",
    "endpoint_drift_mm", "sign_agree", "sign_scored",
)

EPISODE_COLUMNS = (
    "episode_index", "method", "split", "sub_task", "phantom",
    "n_chunks", "n_frames",
    "trans_mae_mm", "trans_rmse_mm", "rot_mae_deg", "rot_rmse_deg",
    "inplane_mae_mm", "contact_mae_mm", "contact_over_inplane",
    "endpoint_drift_mm", "sign_agreement",
)


@dataclass
class _EpisodeBuffer:
    """One episode's rows and arrays, held until the episode is done."""

    episode_index: int
    t: list[int] = field(default_factory=list)
    reference_pose: list[np.ndarray] = field(default_factory=list)
    target: list[np.ndarray] = field(default_factory=list)
    predictions: dict[str, list[np.ndarray]] = field(default_factory=dict)
    force_n: list[float] = field(default_factory=list)
    speed_mm_s: list[float] = field(default_factory=list)
    phase: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)


class EpisodeRecorder:
    """Writes per-episode predictions, targets and metrics as evaluation runs.

    Flushes one episode at a time. `iter_samples` yields episodes in order and
    never returns to one, so a single buffer is enough and memory stays flat
    regardless of how many episodes are scored.

    Args:
        output_dir: the split's directory. Created if absent.
        methods: predictor names, in table order.
        horizon: recorded in the manifest and used to shape the saved arrays.
        save_arrays: write `arrays.npz` per episode. Turning this off keeps the
            CSVs and drops the bulk -- useful for a stride-1 sweep over the
            whole subset, where the arrays dominate.
        deadband_mm: sign-agreement deadband, matched to the aggregate table so
            the per-chunk and summary numbers cannot disagree.
    """

    def __init__(
        self,
        output_dir: str | Path,
        methods: Sequence[str],
        *,
        horizon: int = A.DEFAULT_HORIZON,
        split: str = "",
        save_arrays: bool = True,
        deadband_mm: float = 0.1,
        model_provenance: dict[str, Any] | None = None,
        fps: float = A.FPS,
    ):
        self.output_dir = Path(output_dir)
        # The dataset's frame rate. us_teleop is 15 Hz; the 30 Hz default made
        # horizon_seconds read 0.53 s for a 1.07 s chunk (fixed 2026-12-07).
        self.fps = float(fps)
        self.episodes_dir = self.output_dir / "episodes"
        self.methods = list(methods)
        self.horizon = int(horizon)
        self.split = split
        self.save_arrays = save_arrays
        self.deadband_mm = float(deadband_mm)
        # Which weights produced these predictions (empty for baselines-only).
        # Recorded in every split's manifest so a table is never orphaned from
        # the checkpoint that made it.
        self.model_provenance = dict(model_provenance or {})

        assert self.methods, "a recorder needs at least one method"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        self._buffer: _EpisodeBuffer | None = None
        self._episode_rows: list[dict[str, Any]] = []
        self._all_chunk_rows: list[dict[str, Any]] = []
        self._episode_meta: dict[int, dict[str, Any]] = {}
        self._n_chunks = 0
        self._closed = False

    # -- recording ---------------------------------------------------------

    def add(
        self,
        sample: Any,
        predictions: dict[str, np.ndarray],
        *,
        episode_meta: dict[str, Any] | None = None,
    ) -> None:
        """Record one chunk: its ground truth and every method's prediction."""
        assert not self._closed, "recorder is closed"
        missing = set(self.methods) - set(predictions)
        assert not missing, (
            f"episode {sample.episode_index} step {sample.t}: no prediction "
            f"from {sorted(missing)}"
        )

        if self._buffer is None or self._buffer.episode_index != sample.episode_index:
            self._flush()
            self._buffer = _EpisodeBuffer(episode_index=int(sample.episode_index))
            if episode_meta is not None:
                self._episode_meta[int(sample.episode_index)] = episode_meta

        buf = self._buffer
        target = np.asarray(sample.target, dtype=np.float64)

        buf.t.append(int(sample.t))
        buf.reference_pose.append(np.asarray(sample.reference_pose, dtype=np.float32))
        buf.target.append(target.astype(np.float32))
        buf.force_n.append(float(sample.force_magnitude))
        buf.speed_mm_s.append(float(sample.speed_mm_s))
        buf.phase.append(str(sample.phase))

        for method in self.methods:
            # Metrics are computed at full precision, from the same array the
            # aggregate table saw, so the per-chunk CSV and the printed table
            # agree exactly. Only the *stored* copy is narrowed to float32:
            # otherwise the oracle row would show a few nanometres of error
            # here and none there, and the two files would be quietly
            # inconsistent.
            pred = np.asarray(predictions[method], dtype=np.float64)
            buf.predictions.setdefault(method, []).append(pred.astype(np.float32))
            buf.rows.append(self._chunk_row(sample, method, pred, target))

        self._n_chunks += 1

    def _chunk_row(
        self, sample: Any, method: str, pred: np.ndarray, target: np.ndarray
    ) -> dict[str, Any]:
        trans = M.translation_error_mm(pred, target)
        rot = M.rotation_error_deg(pred, target)
        # Per-axis, from the same arrays: in-plane is a 2-D norm and contact a
        # signed z difference, so inplane^2 + contact^2 == trans^2 exactly.
        d = np.asarray(pred, dtype=np.float64)[:, :3] - np.asarray(
            target, dtype=np.float64)[:, :3]
        d_mm = d * M.M_TO_MM
        inplane = np.linalg.norm(d_mm[:, :2], axis=1)
        contact = d_mm[:, 2]
        agree, scored = M.sign_agreement(
            pred, target, deadband_mm=self.deadband_mm
        )["all"]
        return {
            "episode_index": int(sample.episode_index),
            "t": int(sample.t),
            "method": method,
            "split": sample.split,
            "phase": sample.phase,
            "sub_task": sample.sub_task,
            "force_n": round(float(sample.force_magnitude), 4),
            "speed_mm_s": round(float(sample.speed_mm_s), 4),
            "trans_mae_mm": float(np.mean(trans)),
            "trans_rmse_mm": float(np.sqrt(np.mean(trans**2))),
            "trans_step1_mm": float(trans[0]),
            "trans_final_mm": float(trans[-1]),
            "inplane_mae_mm": float(np.mean(inplane)),
            "contact_mae_mm": float(np.mean(np.abs(contact))),
            "inplane_final_mm": float(inplane[-1]),
            "contact_final_mm": float(abs(contact[-1])),
            "contact_signed_final_mm": float(contact[-1]),
            "rot_mae_deg": float(np.mean(rot)),
            "rot_rmse_deg": float(np.sqrt(np.mean(rot**2))),
            "rot_step1_deg": float(rot[0]),
            "rot_final_deg": float(rot[-1]),
            "endpoint_drift_mm": float(trans[-1]),
            "sign_agree": int(agree),
            "sign_scored": int(scored),
        }

    # -- flushing ----------------------------------------------------------

    def _flush(self) -> None:
        buf = self._buffer
        self._buffer = None
        if buf is None or not buf.t:
            return

        directory = self.episodes_dir / f"episode_{buf.episode_index:06d}"
        directory.mkdir(parents=True, exist_ok=True)

        _write_csv(directory / "chunks.csv", buf.rows, CHUNK_COLUMNS)
        self._all_chunk_rows.extend(buf.rows)

        if self.save_arrays:
            arrays: dict[str, np.ndarray] = {
                "t": np.asarray(buf.t, dtype=np.int32),
                "reference_pose": np.stack(buf.reference_pose),
                "target": np.stack(buf.target),
                "force_n": np.asarray(buf.force_n, dtype=np.float32),
                "speed_mm_s": np.asarray(buf.speed_mm_s, dtype=np.float32),
                "phase": np.asarray(buf.phase),
            }
            for method, chunks in buf.predictions.items():
                arrays[f"pred_{method}"] = np.stack(chunks)
            np.savez_compressed(directory / "arrays.npz", **arrays)

        meta = dict(self._episode_meta.get(buf.episode_index, {}))
        phases, counts = np.unique(np.asarray(buf.phase), return_counts=True)
        meta.update(
            {
                "episode_index": buf.episode_index,
                "split": self.split or buf.rows[0]["split"],
                "n_chunks": len(buf.t),
                "horizon": self.horizon,
                "horizon_seconds": A.horizon_seconds(self.horizon, self.fps),
                "chunk_starts": [int(v) for v in buf.t],
                "phase_counts": {str(p): int(c) for p, c in zip(phases, counts)},
                "files": {
                    "chunks": "chunks.csv",
                    "arrays": "arrays.npz" if self.save_arrays else None,
                },
            }
        )
        (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

        self._episode_rows.extend(self._episode_summary_rows(buf, meta))

    def _episode_summary_rows(
        self, buf: _EpisodeBuffer, meta: dict[str, Any]
    ) -> list[dict[str, Any]]:
        rows = []
        for method in self.methods:
            chunk_rows = [r for r in buf.rows if r["method"] == method]
            scored = sum(r["sign_scored"] for r in chunk_rows)
            agree = sum(r["sign_agree"] for r in chunk_rows)
            rows.append(
                {
                    "episode_index": buf.episode_index,
                    "method": method,
                    "split": meta.get("split", ""),
                    "sub_task": meta.get("sub_task", chunk_rows[0]["sub_task"]),
                    "phantom": meta.get("phantom", ""),
                    "n_chunks": len(chunk_rows),
                    "n_frames": meta.get("length", ""),
                    "trans_mae_mm": _mean(chunk_rows, "trans_mae_mm"),
                    "trans_rmse_mm": _rms(chunk_rows, "trans_rmse_mm"),
                    "rot_mae_deg": _mean(chunk_rows, "rot_mae_deg"),
                    "rot_rmse_deg": _rms(chunk_rows, "rot_rmse_deg"),
                    "inplane_mae_mm": _mean(chunk_rows, "inplane_mae_mm"),
                    "contact_mae_mm": _mean(chunk_rows, "contact_mae_mm"),
                    # The one number that says whether the contact axis is
                    # where this policy's error actually lives. On E8 it came
                    # out at 0.67 -- in-plane error is LARGER, across every
                    # phase -- so the ratio is worth reporting rather than
                    # assuming.
                    "contact_over_inplane": (
                        _mean(chunk_rows, "contact_mae_mm")
                        / (_mean(chunk_rows, "inplane_mae_mm") + 1e-12)
                    ),
                    "endpoint_drift_mm": _mean(chunk_rows, "endpoint_drift_mm"),
                    "sign_agreement": (agree / scored) if scored else float("nan"),
                }
            )
        return rows

    def close(self) -> dict[str, Any]:
        """Flush the last episode and write the split-level rollups."""
        if self._closed:
            return self.manifest()
        self._flush()
        self._closed = True

        _write_csv(self.output_dir / "episodes.csv", self._episode_rows, EPISODE_COLUMNS)
        _write_csv(self.output_dir / "chunks.csv", self._all_chunk_rows, CHUNK_COLUMNS)

        manifest = self.manifest()
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str)
        )
        logger.info(
            "recorded %d chunks over %d episodes to %s",
            self._n_chunks, len(self._episode_meta) or manifest["n_episodes"],
            self.output_dir,
        )
        return manifest

    def manifest(self) -> dict[str, Any]:
        episodes = sorted({r["episode_index"] for r in self._episode_rows})
        return {
            "split": self.split,
            "methods": self.methods,
            "model_provenance": self.model_provenance,
            "horizon": self.horizon,
            "horizon_seconds": A.horizon_seconds(self.horizon, self.fps),
            "chunk_dim": A.RELATIVE_DIM,
            "sign_deadband_mm": self.deadband_mm,
            "arrays_saved": self.save_arrays,
            "n_episodes": len(episodes),
            "n_chunks": self._n_chunks,
            "episodes": episodes,
            "files": {
                "episodes_csv": "episodes.csv",
                "chunks_csv": "chunks.csv",
                "per_episode": "episodes/episode_NNNNNN/",
            },
            "array_keys": (
                ["t", "reference_pose", "target", "force_n", "speed_mm_s", "phase"]
                + [f"pred_{m}" for m in self.methods]
                if self.save_arrays else []
            ),
        }


# --------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap over EPISODES for a split-level mean.

    Resamples episodes, not chunks. Chunks within an episode are strongly
    dependent -- consecutive chunks of one sweep share most of their path --
    so a chunk bootstrap understates the interval by roughly the average
    episode length. Episodes are the exchangeable unit here.

    Why this exists. The chunk-weighted split mean carried a 95% interval of
    about +/-48% of its own value while being used to adjudicate differences
    of 2-6%, and it produced a false conclusion three times on this project
    (E9, V1, V2). An aggregate without an interval is not a measurement.

    NOTE the interval says how precisely THIS run's mean is estimated from
    these episodes. It says nothing about run-to-run variation from a
    different seed, which is a separate and larger source of spread and needs
    a replicate to measure -- see `v1_visual_last4_seed43`. Two arms whose
    intervals overlap are certainly not separated; two whose intervals miss
    each other are still not separated if the difference is within the
    between-run spread.
    """
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                   dtype=np.float64)
    if x.size == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"),
                "hi": float("nan"), "half_width_pct": float("nan")}
    if x.size == 1:
        m = float(x[0])
        return {"n": 1, "mean": m, "lo": m, "hi": m, "half_width_pct": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    m = float(x.mean())
    half = (hi - lo) / 2.0
    return {"n": int(x.size), "mean": m, "lo": lo, "hi": hi,
            "half_width_pct": float(100.0 * half / m) if m else float("nan")}


def bootstrap_paired_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Interval on the PAIRED per-episode difference a - b.

    Paired, because the two arms are scored on the same episodes and episode
    difficulty dominates the unpaired spread. An unpaired comparison of two
    means whose intervals are +/-28-48% cannot resolve a 2-5% effect; the
    paired difference can, which is why every arm comparison on this project
    is paired and why the unpaired generalisation-gap table was withdrawn.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    assert x.shape == y.shape, f"paired bootstrap needs equal lengths, got {x.shape} vs {y.shape}"
    d = x - y
    ok = np.isfinite(d)
    d = d[ok]
    if d.size < 2:
        return {"n": int(d.size), "mean_diff": float(d.mean()) if d.size else float("nan"),
                "lo": float("nan"), "hi": float("nan"), "excludes_zero": False}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return {"n": int(d.size), "mean_diff": float(d.mean()), "lo": lo, "hi": hi,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def intervals_from_episodes_csv(
    episodes_csv: str | Path,
    *,
    metric: str = "trans_mae_mm",
    reference: str = "copy_last",
    seed: int = 0,
) -> dict[str, Any]:
    """Episode-level intervals for every method in a written split.

    Reads the `episodes.csv` an evaluation already produced, so it adds no
    forward passes and can be run over archived results. Returns, per method:
    the episode-weighted mean with its 95% interval, and the PAIRED interval
    on (method - reference) over the episodes both scored.

    Read the paired row, not the unpaired one. Two arms on this dataset have
    per-episode spreads wide enough that their unpaired intervals overlap at
    any effect size this project has produced; the paired difference is what
    can separate them, and it is what every arm comparison here uses.
    """
    import csv as _csv
    from collections import defaultdict

    rows = list(_csv.DictReader(Path(episodes_csv).open()))
    by_method: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        try:
            by_method[r["method"]][int(r["episode_index"])] = float(r[metric])
        except (KeyError, ValueError):
            continue

    ref_map = by_method.get(reference, {})
    out: dict[str, Any] = {
        "metric": metric, "reference": reference,
        "unit_of_analysis": "episode",
        "methods": {},
        "caveat": (
            "These intervals describe how precisely THIS run's mean is "
            "estimated from these episodes. They do NOT cover run-to-run "
            "variation from a different seed, which is a separate and larger "
            "source of spread. A difference between two training configs is "
            "not established by an episode-level interval, however tight: the "
            "unit of analysis for that claim is the RUN, and one run per arm "
            "makes the episodes pseudo-replicates."
        ),
    }
    for method, vals in sorted(by_method.items()):
        eps = sorted(vals)
        entry: dict[str, Any] = {"ci": bootstrap_ci([vals[e] for e in eps], seed=seed)}
        if method != reference and ref_map:
            shared = [e for e in eps if e in ref_map]
            if len(shared) >= 2:
                entry["paired_vs_reference"] = bootstrap_paired_ci(
                    [vals[e] for e in shared],
                    [ref_map[e] for e in shared],
                    seed=seed,
                )
        out["methods"][method] = entry
    return out


# --------------------------------------------------------------------------
# Reading results back
# --------------------------------------------------------------------------


def load_episode(split_dir: str | Path, episode_index: int) -> dict[str, Any]:
    """Load one recorded episode: meta, per-chunk rows, and the arrays.

    The counterpart to the recorder, so that inspecting a result does not mean
    remembering the layout.
    """
    directory = Path(split_dir) / "episodes" / f"episode_{int(episode_index):06d}"
    assert directory.exists(), (
        f"no recorded results for episode {episode_index} in {split_dir}. "
        f"Recorded episodes are listed in manifest.json."
    )
    out: dict[str, Any] = {
        "meta": json.loads((directory / "meta.json").read_text()),
        "chunks": list(csv.DictReader((directory / "chunks.csv").open())),
    }
    arrays_path = directory / "arrays.npz"
    if arrays_path.exists():
        with np.load(arrays_path, allow_pickle=False) as data:
            out["arrays"] = {k: data[k] for k in data.files}
    return out


def worst_episodes(
    split_dir: str | Path,
    method: str,
    *,
    column: str = "trans_mae_mm",
    n: int = 10,
) -> list[dict[str, Any]]:
    """The n worst episodes for one method. Where to look first.

    An aggregate table says a method is worse; this says which episodes made it
    worse, which is usually a different and more useful question.
    """
    path = Path(split_dir) / "episodes.csv"
    assert path.exists(), f"missing {path}"
    rows = [r for r in csv.DictReader(path.open()) if r["method"] == method]
    assert rows, f"no rows for method {method!r} in {path}"
    rows.sort(key=lambda r: float(r[column]), reverse=True)
    return rows[:n]


# --------------------------------------------------------------------------


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float:
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def _rms(rows: Sequence[dict[str, Any]], key: str) -> float:
    """Pool per-chunk RMSE values into one RMSE: root of the mean of squares."""
    if not rows:
        return float("nan")
    return float(np.sqrt(np.mean([r[key] ** 2 for r in rows])))


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
