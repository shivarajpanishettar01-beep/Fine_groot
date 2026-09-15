"""Offline error analysis of a finished evaluation run.

This is the Phase 3/4 error-analysis layer: it answers *where and why* GR00T-H
makes its largest action-prediction errors, using only the per-episode
``arrays.npz`` an evaluation already wrote. No dataset, no GPU, no GR00T-H --
the same few megabytes of artifacts that ``visualization.py`` reads.

It computes nothing a table hides and nothing the tables already computed a
different way: every per-chunk number here comes from the same ``metrics``
functions ``results.EpisodeRecorder`` used, so ``chunk_records`` aggregated back
reproduces ``report.txt`` (``reproduce_aggregate`` checks exactly that, and is
the Phase 2 baseline-verification wiring test -- the oracle method must show
0.000 mm).

What it produces:

- ``chunk_records``  -- one row per (episode, chunk) with error + metadata,
                        so failure can be correlated with task/phase/phantom/
                        probe-motion/horizon.
- ``horizon_curve``  -- error at t+1 … t+H, mean/rmse/median and per axis. The
                        error-growth curve, not a single averaged number.
- ``failure_buckets``-- best 10% / median / worst 10/5/1%, with the metadata
                        distribution of each bucket.
- ``correlate``      -- how error moves with horizon, phase, phantom, task,
                        translation axis, and probe-motion magnitude.
- ``action_distribution`` -- the ground-truth per-step displacement / rotation
                        distribution, to see whether rare motions are the ones
                        the model gets wrong.

Metadata is read from each episode's ``meta.json`` (task, phantom, sub_task);
nothing is invented -- a field the recorder did not save comes back empty.
Pandas is imported lazily so ``test_imports`` stays green.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from . import actions as A
from . import metrics as M


logger = logging.getLogger(__name__)


# Per-horizon-step probe points the report tables highlight. Kept here so every
# consumer (analysis, comparison, report) reads the same steps.
HORIZON_PROBES = (1, 5, 10, 20, 30, 40, 50)


# --------------------------------------------------------------------------
# Loading the saved run
# --------------------------------------------------------------------------


def _split_dir(run_dir: str | Path, split: str) -> Path:
    path = Path(run_dir) / split
    assert (path / "manifest.json").exists(), (
        f"no per-episode result tree at {path}. The run needs arrays.npz "
        f"(do not pass --no-per-episode / --no-arrays when producing it)."
    )
    return path


def _iter_episode_dirs(split_dir: Path) -> Iterator[Path]:
    manifest = json.loads((split_dir / "manifest.json").read_text())
    for ep in manifest["episodes"]:
        d = split_dir / "episodes" / f"episode_{int(ep):06d}"
        if (d / "arrays.npz").exists():
            yield d


def _episode_meta(episode_dir: Path) -> dict[str, Any]:
    path = episode_dir / "meta.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Per-chunk records
# --------------------------------------------------------------------------


def chunk_records(
    run_dir: str | Path,
    split: str,
    method: str,
    *,
    deadband_mm: float = 0.1,
) -> "Any":  # -> pandas.DataFrame
    """One row per (episode, chunk) for ``method``: error measures + metadata.

    Columns:
        episode_index, t, phase, phantom, sub_task, task,
        trans_mae_mm, trans_rmse_mm, trans_median_mm, endpoint_mm,
        err_x_mm, err_y_mm, err_z_mm,               (per-axis mean abs error)
        rot_mae_deg, rot_rmse_deg, rot_median_deg,
        sign_agree, sign_scored,
        true_endpoint_mm, true_path_mm             (ground-truth probe motion)

    ``true_endpoint_mm`` is the straight-line displacement of the true chunk and
    ``true_path_mm`` its summed per-step travel -- the "how much did the probe
    actually move" signal a large error must be read against.
    """
    import pandas as pd

    split_dir = _split_dir(run_dir, split)
    key = f"pred_{method}"
    rows: list[dict[str, Any]] = []

    for ep_dir in _iter_episode_dirs(split_dir):
        with np.load(ep_dir / "arrays.npz", allow_pickle=False) as d:
            if key not in d.files:
                raise KeyError(
                    f"{key!r} not in {ep_dir/'arrays.npz'}; methods present: "
                    f"{[k[5:] for k in d.files if k.startswith('pred_')]}"
                )
            target = d["target"].astype(np.float64)     # (S, H, 9)
            pred = d[key].astype(np.float64)
            t = d["t"].astype(int)
            phase = d["phase"].astype(str)
        meta = _episode_meta(ep_dir)
        episode_index = int(meta.get("episode_index", int(ep_dir.name.split("_")[-1])))
        phantom = str(meta.get("phantom", ""))
        sub_task = str(meta.get("sub_task", ""))
        task = ""
        tasks = meta.get("tasks") or []
        if tasks:
            task = str(tasks[0])
        elif meta.get("instruction"):
            task = str(meta["instruction"].get("text", ""))

        for i in range(pred.shape[0]):
            p, tg = pred[i], target[i]
            trans = M.translation_error_mm(p, tg)               # (H,)
            rot = M.rotation_error_deg(p, tg)                   # (H,)
            axis_err = np.abs(p[:, 0:3] - tg[:, 0:3]) * M.M_TO_MM  # (H,3)
            agree, scored = M.sign_agreement(p, tg, deadband_mm=deadband_mm)["all"]
            true_xyz_mm = tg[:, 0:3] * M.M_TO_MM
            true_path = float(
                np.linalg.norm(np.diff(true_xyz_mm, axis=0, prepend=0.0), axis=1).sum()
            )
            rows.append({
                "episode_index": episode_index,
                "t": int(t[i]),
                "phase": str(phase[i]),
                "phantom": phantom,
                "sub_task": sub_task,
                "task": task,
                "trans_mae_mm": float(trans.mean()),
                "trans_rmse_mm": float(np.sqrt(np.mean(trans ** 2))),
                "trans_median_mm": float(np.median(trans)),
                "endpoint_mm": float(trans[-1]),
                "err_x_mm": float(axis_err[:, 0].mean()),
                "err_y_mm": float(axis_err[:, 1].mean()),
                "err_z_mm": float(axis_err[:, 2].mean()),
                "rot_mae_deg": float(rot.mean()),
                "rot_rmse_deg": float(np.sqrt(np.mean(rot ** 2))),
                "rot_median_deg": float(np.median(rot)),
                "sign_agree": int(agree),
                "sign_scored": int(scored),
                "true_endpoint_mm": float(np.linalg.norm(true_xyz_mm[-1])),
                "true_path_mm": true_path,
            })

    assert rows, f"no chunks with a {method!r} prediction under {split_dir}"
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Horizon error curve (t+1 … t+H)
# --------------------------------------------------------------------------


def horizon_curve(
    run_dir: str | Path,
    split: str,
    method: str,
) -> dict[str, np.ndarray]:
    """Error at every horizon step, pooled over all chunks.

    Returns arrays indexed by step 1..H: translation mean/rmse/median (mm),
    per-axis mean abs (mm), rotation mean/rmse/median (deg). The mean and rmse
    reproduce the aggregate ``per_step`` block in ``<split>.json``; the median
    and per-axis columns are new and cannot be recovered from it.
    """
    split_dir = _split_dir(run_dir, split)
    key = f"pred_{method}"
    trans_cols: list[np.ndarray] = []   # each (S_ep, H)
    rot_cols: list[np.ndarray] = []
    axis_cols: list[np.ndarray] = []    # each (S_ep, H, 3)

    for ep_dir in _iter_episode_dirs(split_dir):
        with np.load(ep_dir / "arrays.npz", allow_pickle=False) as d:
            target = d["target"].astype(np.float64)
            pred = d[key].astype(np.float64)
        # Vectorised per-step translation and rotation error over the episode.
        diff = (pred[:, :, 0:3] - target[:, :, 0:3]) * M.M_TO_MM     # (S,H,3)
        trans_cols.append(np.linalg.norm(diff, axis=2))             # (S,H)
        axis_cols.append(np.abs(diff))                              # (S,H,3)
        rp = A.rot6d_to_matrix(pred[:, :, 3:9].reshape(-1, 6))
        rt = A.rot6d_to_matrix(target[:, :, 3:9].reshape(-1, 6))
        rel = np.einsum("nji,njk->nik", rp, rt)
        cos = np.clip((np.einsum("nii->n", rel) - 1.0) / 2.0, -1.0, 1.0)
        rot_cols.append(np.degrees(np.arccos(cos)).reshape(pred.shape[0], -1))

    trans = np.concatenate(trans_cols, axis=0)   # (N, H)
    rot = np.concatenate(rot_cols, axis=0)
    axis = np.concatenate(axis_cols, axis=0)     # (N, H, 3)
    h = trans.shape[1]
    return {
        "step": np.arange(1, h + 1),
        "ahead_s": np.arange(1, h + 1) / A.FPS,
        "trans_mae_mm": trans.mean(axis=0),
        "trans_rmse_mm": np.sqrt((trans ** 2).mean(axis=0)),
        "trans_median_mm": np.median(trans, axis=0),
        "err_x_mm": axis[:, :, 0].mean(axis=0),
        "err_y_mm": axis[:, :, 1].mean(axis=0),
        "err_z_mm": axis[:, :, 2].mean(axis=0),
        "rot_mae_deg": rot.mean(axis=0),
        "rot_rmse_deg": np.sqrt((rot ** 2).mean(axis=0)),
        "rot_median_deg": np.median(rot, axis=0),
        "n_chunks": np.array([trans.shape[0]]),
    }


# --------------------------------------------------------------------------
# Reproduce the aggregate table -- Phase 2 verification / oracle wiring check
# --------------------------------------------------------------------------


def reproduce_aggregate(
    run_dir: str | Path,
    split: str,
    method: str,
) -> dict[str, float]:
    """Recompute the split's headline metrics for ``method`` from the arrays.

    This is the offline baseline-verification check: the numbers here must match
    ``<split>.json`` ``methods[method].overall`` (translation/rotation MAE,
    endpoint, sign) to floating tolerance, and for ``oracle`` must be exactly 0.
    A mismatch means the saved predictions do not aggregate to the published
    table -- a wiring or precision fault worth stopping on.
    """
    df = chunk_records(run_dir, split, method)
    # Sign agreement pools counts, not per-chunk fractions (matching metrics.py).
    sign = (df["sign_agree"].sum() / df["sign_scored"].sum()
            if df["sign_scored"].sum() else float("nan"))
    return {
        "n": int(len(df)),
        "trans_mae_mm": float(df["trans_mae_mm"].mean()),
        "trans_rmse_mm": float(np.sqrt((df["trans_rmse_mm"] ** 2).mean())),
        "rot_mae_deg": float(df["rot_mae_deg"].mean()),
        "rot_rmse_deg": float(np.sqrt((df["rot_rmse_deg"] ** 2).mean())),
        "endpoint_drift_mm": float(df["endpoint_mm"].mean()),
        "sign_agreement": float(sign),
    }


# --------------------------------------------------------------------------
# Failure buckets
# --------------------------------------------------------------------------


@dataclass
class Bucket:
    name: str
    lo_pct: float
    hi_pct: float
    n: int
    mean_metric: float
    rows: "Any"   # pandas.DataFrame slice


def failure_buckets(
    df: "Any",
    *,
    metric: str = "trans_mae_mm",
    group: str = "chunk",
) -> list[Bucket]:
    """Best 10% / median band / worst 10/5/1% of ``metric``.

    ``group='chunk'`` buckets individual chunks; ``group='episode'`` first
    reduces to per-episode means. The worst buckets are where a fine-tuning
    direction has to earn its keep, so they are returned with their full rows
    (episode/task/phase/phantom/horizon-proxy) for downstream correlation.
    """
    import pandas as pd

    data = df
    if group == "episode":
        agg = {c: "mean" for c in df.columns
               if df[c].dtype.kind in "fi" and c not in ("episode_index", "t")}
        data = df.groupby("episode_index", as_index=False).agg(
            {**agg, "phantom": "first", "sub_task": "first", "task": "first"}
        )
    data = data.sort_values(metric).reset_index(drop=True)
    n = len(data)

    def band(lo: float, hi: float, name: str) -> Bucket:
        a, b = int(np.floor(lo * n)), int(np.ceil(hi * n))
        a, b = max(0, a), min(n, max(b, a + 1))
        rows = data.iloc[a:b]
        return Bucket(name, lo, hi, len(rows), float(rows[metric].mean()), rows)

    return [
        band(0.0, 0.10, "best_10pct"),
        band(0.45, 0.55, "median_band"),
        band(0.90, 1.00, "worst_10pct"),
        band(0.95, 1.00, "worst_5pct"),
        band(0.99, 1.00, "worst_1pct"),
    ]


# --------------------------------------------------------------------------
# Correlations -- what conditions drive error
# --------------------------------------------------------------------------


def correlate(df: "Any", *, metric: str = "trans_mae_mm") -> dict[str, Any]:
    """Where the error concentrates: group means and continuous correlations.

    Categorical drivers (phase, phantom, task) are reported as per-group mean
    error with counts. Continuous drivers (probe motion magnitude, per-axis
    error share) are reported as Pearson/Spearman correlation with ``metric``.
    Nothing here proves causation; it points the failure analysis at the
    conditions worth a controlled experiment.
    """
    import pandas as pd

    out: dict[str, Any] = {"metric": metric, "n": int(len(df))}

    for col in ("phase", "phantom", "task", "sub_task"):
        if col not in df or df[col].replace("", np.nan).isna().all():
            continue
        g = df.groupby(col)[metric].agg(["mean", "count"]).sort_values(
            "mean", ascending=False
        )
        g = g[g["count"] >= 5]     # ignore singleton groups
        out[f"by_{col}"] = [
            {col: str(idx), "mean": float(r["mean"]), "n": int(r["count"])}
            for idx, r in g.head(15).iterrows()
        ]

    # Continuous: does error track how much the probe actually moved?
    cont: dict[str, dict[str, float]] = {}
    for col in ("true_endpoint_mm", "true_path_mm"):
        if col in df and df[col].std() > 0:
            cont[col] = {
                "pearson": float(df[[col, metric]].corr(method="pearson").iloc[0, 1]),
                "spearman": float(df[[col, metric]].corr(method="spearman").iloc[0, 1]),
            }
    out["continuous"] = cont

    # Which translation axis dominates the error, on average.
    if all(c in df for c in ("err_x_mm", "err_y_mm", "err_z_mm")):
        out["axis_share"] = {
            "x": float(df["err_x_mm"].mean()),
            "y": float(df["err_y_mm"].mean()),
            "z": float(df["err_z_mm"].mean()),
        }
    return out


# --------------------------------------------------------------------------
# Ground-truth action distribution (Phase 6/15)
# --------------------------------------------------------------------------


def action_distribution(run_dir: str | Path, split: str) -> dict[str, Any]:
    """Distribution of the ground-truth per-step probe motion, from the targets.

    Reads ``target`` (reference-relative, cumulative) and differences it along
    the horizon to recover per-step displacement, then reports percentiles of
    the per-step translation magnitude, per-axis displacement, and the per-step
    rotation magnitude. This is what tells whether the data is dominated by
    near-still frames -- the reason a near-zero predictor scores well on mm and
    at chance on sign.
    """
    split_dir = _split_dir(run_dir, split)
    step_mm: list[np.ndarray] = []       # per-step |translation|, mm
    axis_mm: list[np.ndarray] = []       # per-step signed x/y/z, mm
    step_deg: list[np.ndarray] = []      # per-step rotation, deg

    for ep_dir in _iter_episode_dirs(split_dir):
        with np.load(ep_dir / "arrays.npz", allow_pickle=False) as d:
            target = d["target"].astype(np.float64)      # (S,H,9)
        xyz_mm = target[:, :, 0:3] * M.M_TO_MM
        d_xyz = np.diff(xyz_mm, axis=1, prepend=xyz_mm[:, :1] * 0.0)  # per-step
        axis_mm.append(d_xyz.reshape(-1, 3))
        step_mm.append(np.linalg.norm(d_xyz, axis=2).reshape(-1))
        # Per-step rotation angle between consecutive chunk rotations.
        R = A.rot6d_to_matrix(target[:, :, 3:9].reshape(-1, 6)).reshape(
            target.shape[0], target.shape[1], 3, 3
        )
        rel = np.einsum("shji,shjk->shik", R[:, :-1], R[:, 1:])
        cos = np.clip((np.einsum("shii->sh", rel) - 1.0) / 2.0, -1.0, 1.0)
        step_deg.append(np.degrees(np.arccos(cos)).reshape(-1))

    mag = np.concatenate(step_mm)
    axes = np.concatenate(axis_mm, axis=0)
    ang = np.concatenate(step_deg)
    pct = [1, 5, 25, 50, 75, 95, 99]

    def describe(x: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            **{f"p{p}": float(np.percentile(x, p)) for p in pct},
        }

    return {
        "n_steps": int(mag.size),
        "step_translation_mm": describe(mag),
        "step_rotation_deg": describe(ang),
        "axis_x_mm": describe(axes[:, 0]),
        "axis_y_mm": describe(axes[:, 1]),
        "axis_z_mm": describe(axes[:, 2]),
        "fraction_below_0.1mm": float(np.mean(mag < 0.1)),
        "fraction_below_0.354mm": float(np.mean(mag < 0.354)),
    }
