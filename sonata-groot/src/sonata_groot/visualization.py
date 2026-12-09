"""Offline visualisations of a saved evaluation run.

Everything here reads the per-episode result tree that ``results.EpisodeRecorder``
already writes -- ``<run>/<split>/{manifest,episodes.csv}`` and
``<run>/<split>/episodes/episode_NNNNNN/arrays.npz`` -- plus the aggregate
``<run>/<split>.json``. It never touches the dataset, the GR00T-H stack or a
GPU, so the same figures a workstation run produces can be regenerated on any
laptop from the few megabytes of result artifacts, long after the checkpoint is
gone.

That is the point: a number in ``report.txt`` is only as trustworthy as the
frames behind it, and these plots put the frames back. Five views, mapped to
the questions they answer:

1. ``plot_per_step``      -- does the model beat ``copy_last`` *late* in the
                             chunk, or only at step 1 where momentum is trivial?
2. ``plot_phase_bars``    -- where does the error live (approach vs sweeping),
                             and does directional sign agreement hold up?
3. ``plot_episode_scatter`` -- how does the win vary episode to episode; is it a
                             few easy episodes or a broad improvement?
4. ``plot_action_timeline`` -- for one episode, predicted vs ground-truth action
                             over time, per axis, shaded by contact phase.
5. ``plot_trajectory``    -- predicted vs ground-truth probe path in space, for
                             a handful of chunks.

Metrics are computed with the same ``metrics``/``actions`` functions the tables
use, so a plotted error and a tabled error are the same number. Matplotlib is
imported lazily inside the functions and forced onto the headless ``Agg``
backend; importing this module pulls in nothing heavy, and ``test_imports``
stays green.

Colours are a fixed, colour-blind-safe map keyed by method name so the same
method is the same colour across every figure. The model is always drawn on top.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import actions as A
from . import metrics as M
from .results import load_episode


logger = logging.getLogger(__name__)


# Fixed method -> colour map. Okabe-Ito, colour-blind safe. The model gets the
# strong vermillion; the privileged baselines share cool hues so a reader never
# mistakes one for the learned policy.
METHOD_COLOURS: dict[str, str] = {
    "oracle": "#000000",
    "zero_delta": "#999999",
    "copy_last": "#0072B2",
    "constant_velocity": "#56B4E9",
    "groot_h": "#D55E00",
}
_FALLBACK_COLOURS = ["#009E73", "#CC79A7", "#E69F00", "#F0E442"]

# Phase band colours for the timeline. Muted so the data lines stay readable.
PHASE_COLOURS: dict[str, str] = {
    "approach": "#F0E442",
    "contact_onset": "#E69F00",
    "sweeping": "#009E73",
    "holding": "#56B4E9",
}


def _method_colour(name: str, _seen: dict[str, str] = {}) -> str:
    if name in METHOD_COLOURS:
        return METHOD_COLOURS[name]
    if name not in _seen:
        _seen[name] = _FALLBACK_COLOURS[len(_seen) % len(_FALLBACK_COLOURS)]
    return _seen[name]


def _pyplot():
    """matplotlib.pyplot on the Agg backend, imported lazily.

    Kept out of module scope on purpose: this module must import with no GUI,
    no display, and without dragging matplotlib into the pure-logic import test.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: str | Path, dpi: int = 130) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    logger.info("wrote %s", path)
    return path


# --------------------------------------------------------------------------
# Reading the saved run
# --------------------------------------------------------------------------


def _load_split_summary(run_dir: str | Path, split: str) -> dict[str, Any]:
    """The aggregate ``<run>/<split>.json`` an evaluation pass writes."""
    path = Path(run_dir) / f"{split}.json"
    assert path.exists(), (
        f"no aggregate summary at {path}. Pass the run directory (the one that "
        f"holds report.txt and {split}.json), not the split subdirectory."
    )
    return json.loads(path.read_text())


def _split_dir(run_dir: str | Path, split: str) -> Path:
    path = Path(run_dir) / split
    assert (path / "manifest.json").exists(), (
        f"no per-episode result tree at {path}. The run was written with "
        f"--no-per-episode, so only the aggregate tables exist; the per-episode "
        f"figures need arrays.npz."
    )
    return path


def _read_episode_rows(split_dir: Path) -> list[dict[str, Any]]:
    path = split_dir / "episodes.csv"
    assert path.exists(), f"missing {path}"
    return list(csv.DictReader(path.open()))


def available_methods(run_dir: str | Path, split: str) -> list[str]:
    return list(_load_split_summary(run_dir, split)["methods"].keys())


# --------------------------------------------------------------------------
# 1. Error vs horizon step -- the "does it beat copy_last late" figure
# --------------------------------------------------------------------------


def plot_per_step(
    run_dir: str | Path,
    split: str,
    out: str | Path,
    *,
    methods: Sequence[str] | None = None,
    horizon_seconds: float | None = None,
) -> Path:
    """Translation and rotation error against horizon step, one line per method.

    Reads ``per_step`` straight from the aggregate summary, so it is the exact
    curve behind the ``per horizon step`` block in ``report.txt``. The x axis is
    wall-clock seconds ahead, because "step 50" means nothing without "1.67 s".
    """
    plt = _pyplot()
    summary = _load_split_summary(run_dir, split)
    all_methods = summary["methods"]
    if methods is None:
        methods = [m for m in all_methods if all_methods[m]["overall"]["n"] > 0]
    fps = A.FPS

    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in methods:
        ps = all_methods[name].get("per_step")
        if not ps or not ps.get("step"):
            continue
        steps = np.asarray(ps["step"], dtype=float)
        ahead = steps / fps
        c = _method_colour(name)
        lw = 2.4 if name == "groot_h" else 1.6
        z = 3 if name == "groot_h" else 2
        ax_t.plot(ahead, ps["trans_mae_mm"], color=c, lw=lw, zorder=z, label=name)
        ax_r.plot(ahead, ps["rot_mae_deg"], color=c, lw=lw, zorder=z, label=name)

    ax_t.set_ylabel("translation MAE / mm")
    ax_r.set_ylabel("rotation MAE / deg")
    for ax in (ax_t, ax_r):
        ax.set_xlabel("horizon step ahead / s")
        ax.grid(True, alpha=0.25)
    ax_t.legend(fontsize=8, loc="upper left")
    fig.suptitle(
        f"error vs horizon step  |  {split}  "
        f"({summary['n_episodes']} episodes, {summary['n_samples']} chunks)"
    )
    return _save(fig, out)


# --------------------------------------------------------------------------
# 2. Per-phase bars -- where the error lives, and whether direction survives
# --------------------------------------------------------------------------


def plot_phase_bars(
    run_dir: str | Path,
    split: str,
    out: str | Path,
    *,
    methods: Sequence[str] | None = None,
) -> Path:
    """Grouped bars: translation MAE and sign agreement per contact phase.

    The scalar table is dominated by whichever phase has the most chunks. This
    breaks it out so a headline improvement can be attributed to a phase, and so
    sign agreement -- the metric a near-zero predictor cannot cheat -- is visible
    next to the millimetres.
    """
    plt = _pyplot()
    summary = _load_split_summary(run_dir, split)
    all_methods = summary["methods"]
    if methods is None:
        methods = [m for m in all_methods if all_methods[m]["overall"]["n"] > 0]

    phases = [p for p in M.PHASES]
    x = np.arange(len(phases))
    width = 0.8 / max(1, len(methods))

    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, name in enumerate(methods):
        by_phase = all_methods[name].get("by_phase", {})
        trans = [by_phase.get(p, {}).get("trans_mae_mm", np.nan) for p in phases]
        sign = [by_phase.get(p, {}).get("sign_agreement", np.nan) for p in phases]
        offset = (i - (len(methods) - 1) / 2) * width
        c = _method_colour(name)
        ax_t.bar(x + offset, trans, width, color=c, label=name)
        ax_s.bar(x + offset, sign, width, color=c, label=name)

    ax_t.set_ylabel("translation MAE / mm")
    ax_t.set_title("translation error by phase")
    ax_s.set_ylabel("sign agreement")
    ax_s.set_title("directional sign agreement by phase")
    ax_s.axhline(0.5, color="#999999", ls=":", lw=1, zorder=0)
    for ax in (ax_t, ax_s):
        ax.set_xticks(x)
        ax.set_xticklabels(phases, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
    ax_t.legend(fontsize=8)
    fig.suptitle(f"error by contact phase  |  {split}")
    return _save(fig, out)


# --------------------------------------------------------------------------
# 3. Per-episode scatter -- how the win is distributed across episodes
# --------------------------------------------------------------------------


def plot_episode_scatter(
    run_dir: str | Path,
    split: str,
    out: str | Path,
    *,
    method: str = "groot_h",
    reference: str = "copy_last",
    column: str = "trans_mae_mm",
) -> Path:
    """Per-episode error of ``method`` against ``reference``, one point per episode.

    A point below the diagonal is an episode the model wins. This distinguishes
    "wins a few easy episodes by a lot" from "wins almost every episode by a
    little" -- two stories a mean cannot tell apart. The margin histogram on the
    right quantifies it.
    """
    plt = _pyplot()
    split_dir = _split_dir(run_dir, split)
    rows = _read_episode_rows(split_dir)

    def by_method(m: str) -> dict[int, float]:
        return {
            int(r["episode_index"]): float(r[column])
            for r in rows
            if r["method"] == m and r[column] not in ("", "nan")
        }

    a = by_method(method)
    b = by_method(reference)
    common = sorted(set(a) & set(b))
    assert common, f"no episodes shared between {method!r} and {reference!r}"
    mv = np.array([a[e] for e in common])
    rv = np.array([b[e] for e in common])

    fig, (ax, ax_h) = plt.subplots(1, 2, figsize=(12, 5))
    lim = max(mv.max(), rv.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#999999", ls="--", lw=1, zorder=1)
    wins = int(np.sum(mv < rv))
    ax.scatter(rv, mv, s=18, alpha=0.6, color=_method_colour(method), zorder=2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(f"{reference}  {column}")
    ax.set_ylabel(f"{method}  {column}")
    ax.set_title(
        f"{method} vs {reference} per episode\n"
        f"{wins}/{len(common)} episodes below the diagonal (model wins)"
    )
    ax.grid(True, alpha=0.25)

    margin = rv - mv  # positive = model better
    ax_h.hist(margin, bins=40, color=_method_colour(method), alpha=0.85)
    ax_h.axvline(0.0, color="#999999", ls="--", lw=1)
    ax_h.axvline(
        float(np.median(margin)), color="#000000", ls=":", lw=1.2,
        label=f"median {np.median(margin):+.2f} mm",
    )
    ax_h.set_xlabel(f"{reference} - {method}  ({column}), + = model better")
    ax_h.set_ylabel("episodes")
    ax_h.set_title("per-episode improvement")
    ax_h.legend(fontsize=8)
    ax_h.grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"per-episode comparison  |  {split}")
    return _save(fig, out)


# --------------------------------------------------------------------------
# 4. Action timeline -- predicted vs ground-truth action over one episode
# --------------------------------------------------------------------------


def plot_action_timeline(
    split_dir: str | Path,
    episode_index: int,
    out: str | Path,
    *,
    method: str = "groot_h",
    step: int = -1,
) -> Path:
    """Predicted vs ground-truth action across one episode, shaded by phase.

    For each chunk start ``t`` the action is the reference-relative motion at a
    single horizon ``step`` (default the last, i.e. the endpoint of the chunk).
    Top: the three translation components, ground truth solid, prediction
    dashed. Bottom: per-chunk translation and rotation error, on the same time
    axis, with the contact phase drawn as background bands.

    ``split_dir`` is the split subdirectory (``.../<split>``), the level that
    holds ``episodes/``.
    """
    plt = _pyplot()
    ep = load_episode(split_dir, episode_index)
    arrays = ep.get("arrays")
    assert arrays is not None, (
        f"episode {episode_index} has no arrays.npz; the run was written with "
        f"--no-arrays and the timeline needs the raw chunks."
    )
    key = f"pred_{method}"
    assert key in arrays, (
        f"no {key!r} in episode {episode_index}. Methods present: "
        f"{[k[5:] for k in arrays if k.startswith('pred_')]}"
    )

    t = np.asarray(arrays["t"], dtype=float)
    time_s = t / A.FPS
    target = np.asarray(arrays["target"], dtype=np.float64)      # (S, H, 9)
    pred = np.asarray(arrays[key], dtype=np.float64)             # (S, H, 9)
    phase = np.asarray(arrays["phase"]).astype(str)

    tgt_xyz = target[:, step, 0:3] * M.M_TO_MM
    prd_xyz = pred[:, step, 0:3] * M.M_TO_MM

    trans_err = np.array([M.translation_error_mm(pred[i], target[i]).mean()
                          for i in range(pred.shape[0])])
    rot_err = np.array([M.rotation_error_deg(pred[i], target[i]).mean()
                        for i in range(pred.shape[0])])

    fig, (ax_a, ax_e) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    _shade_phases(ax_a, time_s, phase)
    _shade_phases(ax_e, time_s, phase)

    axis_colours = ("#D55E00", "#0072B2", "#009E73")
    for j, (lab, c) in enumerate(zip("xyz", axis_colours)):
        ax_a.plot(time_s, tgt_xyz[:, j], color=c, lw=1.8, label=f"{lab} truth")
        ax_a.plot(time_s, prd_xyz[:, j], color=c, lw=1.4, ls="--",
                  label=f"{lab} pred")
    step_lbl = "endpoint" if step in (-1, target.shape[1] - 1) else f"step {step}"
    ax_a.set_ylabel(f"relative translation / mm\n({step_lbl})")
    ax_a.set_title(
        f"episode {episode_index}  |  {method}  |  action vs ground truth"
    )
    ax_a.legend(fontsize=7, ncol=3, loc="upper right")
    ax_a.grid(True, alpha=0.2)

    ax_e.plot(time_s, trans_err, color=_method_colour(method), lw=1.8,
              label="trans MAE / mm")
    ax_e.plot(time_s, rot_err, color="#000000", lw=1.2, ls="-.",
              label="rot MAE / deg")
    ax_e.set_ylabel("chunk error")
    ax_e.set_xlabel("episode time / s")
    ax_e.legend(fontsize=8, loc="upper right")
    ax_e.grid(True, alpha=0.2)
    _phase_legend(ax_e, phase)
    return _save(fig, out)


# --------------------------------------------------------------------------
# 5. Trajectory -- predicted vs ground-truth probe path in space
# --------------------------------------------------------------------------


def plot_trajectory(
    split_dir: str | Path,
    episode_index: int,
    out: str | Path,
    *,
    method: str = "groot_h",
    n_chunks: int = 6,
) -> Path:
    """Predicted vs ground-truth probe path for a sample of chunks in one episode.

    Each selected chunk is integrated back to absolute poses with
    ``actions.from_relative_chunk`` against its own reference pose, so the paths
    are in the robot base frame in millimetres. XY and XZ projections; the
    reference (chunk start) is marked. This is the qualitative counterpart to
    the endpoint-drift number.
    """
    plt = _pyplot()
    ep = load_episode(split_dir, episode_index)
    arrays = ep.get("arrays")
    assert arrays is not None, f"episode {episode_index} has no arrays.npz"
    key = f"pred_{method}"
    assert key in arrays, f"no {key!r} in episode {episode_index}"

    target = np.asarray(arrays["target"], dtype=np.float64)
    pred = np.asarray(arrays[key], dtype=np.float64)
    ref = np.asarray(arrays["reference_pose"], dtype=np.float64)
    s = target.shape[0]
    idx = np.unique(np.linspace(0, s - 1, min(n_chunks, s)).round().astype(int))

    fig, (ax_xy, ax_xz) = plt.subplots(1, 2, figsize=(12, 5.5))
    c_t, c_p = "#000000", _method_colour(method)
    for k, i in enumerate(idx):
        abs_t = A.from_relative_chunk(target[i], ref[i]) * M.M_TO_MM
        abs_p = A.from_relative_chunk(pred[i], ref[i]) * M.M_TO_MM
        r = ref[i, 0:3] * M.M_TO_MM
        first = k == 0
        ax_xy.plot(abs_t[:, 0], abs_t[:, 1], color=c_t, lw=1.6,
                   label="truth" if first else None)
        ax_xy.plot(abs_p[:, 0], abs_p[:, 1], color=c_p, lw=1.4, ls="--",
                   label=method if first else None)
        ax_xy.scatter([r[0]], [r[1]], color="#999999", s=22, zorder=3)
        ax_xz.plot(abs_t[:, 0], abs_t[:, 2], color=c_t, lw=1.6)
        ax_xz.plot(abs_p[:, 0], abs_p[:, 2], color=c_p, lw=1.4, ls="--")
        ax_xz.scatter([r[0]], [r[2]], color="#999999", s=22, zorder=3)

    ax_xy.set_xlabel("x / mm")
    ax_xy.set_ylabel("y / mm")
    ax_xy.set_title("XY projection")
    ax_xy.legend(fontsize=8)
    ax_xz.set_xlabel("x / mm")
    ax_xz.set_ylabel("z / mm")
    ax_xz.set_title("XZ projection")
    for ax in (ax_xy, ax_xz):
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(
        f"episode {episode_index}  |  {method}  |  probe path, "
        f"{len(idx)} chunks (grey = chunk start)"
    )
    return _save(fig, out)


def plot_trajectory_3d(
    split_dir: str | Path,
    episode_index: int,
    out: str | Path,
    *,
    method: str = "groot_h",
    n_chunks: int = 8,
    elev: float = 22.0,
    azim: float = -58.0,
) -> Path:
    """The same probe paths as `plot_trajectory`, but as actual 3D curves.

    Two panels, because one 3D view cannot carry both questions:

    left   the path in space, truth solid and prediction dashed, chunk starts
           coloured by contact mode. This is the "where did it go" panel.
    right  endpoint error decomposed -- in-plane against contact -- one point
           per chunk, same colouring. This is the "which axis moved" panel, and
           it is the one that shows z error is not in the same league as
           in-plane error rather than asserting it.

    The 3D axes deliberately share one scale across x, y and z. Matplotlib's
    default stretches each axis to fill the box, which on a trajectory that
    spans 40 mm in x and 2 mm in z draws the z wobble as tall as the sweep and
    makes the contact axis look catastrophic. Every 3D probe plot in this
    project must be equal-aspect or it is lying about the thing it exists to
    show.
    """
    plt = _pyplot()
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers "3d")

    from . import trajectory as T

    tm = T.map_episode(split_dir, episode_index, method=method)
    n = tm.n_chunks
    idx = np.unique(np.linspace(0, n - 1, min(n_chunks, n)).round().astype(int))

    fig = plt.figure(figsize=(13.5, 5.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)

    # The EPISODE path is the trajectory; a chunk is a 1.67 s sample of it. An
    # earlier version of this plot drew only the sampled chunks, and at episode
    # scale (a 250 mm sweep) a 3 mm chunk renders as a dot -- six of eight
    # "paths" were invisible. So the spine of this panel is the whole probe
    # path, drawn as segments coloured by the contact mode in force at the time,
    # and the sampled predictions hang off it as short departures.
    track = tm.reference_mm
    for ph in T.PHASES:
        m = tm.phase == ph
        if not m.any():
            continue
        ax.scatter(track[m, 0], track[m, 1], track[m, 2], s=9, alpha=0.85,
                   color=_PHASE_COLOUR[ph], depthshade=False,
                   label=f"{ph} ({int(m.sum())})")
    ax.plot(track[:, 0], track[:, 1], track[:, 2], color="#bbbbbb", lw=0.8,
            zorder=1)

    c_p = _method_colour(method)
    for k, i in enumerate(idx):
        t, p = tm.truth_mm[i], tm.pred_mm[i]
        first = k == 0
        ax.plot(t[:, 0], t[:, 1], t[:, 2], color="#000000", lw=1.8,
                label="truth chunk" if first else None)
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=c_p, lw=1.5, ls="--",
                label=f"{method} chunk" if first else None)

    _equal_aspect_3d(ax, track, tm.truth_mm[idx], tm.pred_mm[idx])
    ax.set_xlabel("x / mm"); ax.set_ylabel("y / mm"); ax.set_zlabel("z / mm")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"probe path in base frame ({tm.n_chunks} chunks, "
                 f"{len(idx)} predicted)")
    ax.legend(fontsize=7, loc="upper left")

    errs = T.endpoint_errors(tm.truth_mm, tm.pred_mm)
    for ph in T.PHASES:
        m = tm.phase == ph
        if not m.any():
            continue
        ax2.scatter(errs["in_plane_mm"][m], errs["contact_mm"][m], s=18, alpha=0.75,
                    color=_PHASE_COLOUR[ph], label=f"{ph} ({int(m.sum())})")
    hi = max(float(errs["in_plane_mm"].max()), float(errs["contact_mm"].max()), 1e-6)
    ax2.plot([0, hi], [0, hi], color="#999999", lw=1, ls=":", label="equal error")
    ax2.set_xlabel("in-plane endpoint error / mm")
    ax2.set_ylabel("contact (z) endpoint error / mm")
    ax2.set_title("error decomposed by axis and contact mode")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)
    ax2.set_aspect("equal", adjustable="box")

    fig.suptitle(f"episode {episode_index}  |  {method}  |  3D trajectory map")
    return _save(fig, out)


_PHASE_COLOUR = {
    "approach": "#4c72b0",
    "contact_onset": "#dd8452",
    "sweeping": "#55a868",
    "holding": "#c44e52",
}


def _equal_aspect_3d(ax, *point_sets) -> None:
    """One millimetre is one millimetre on all three axes. See the docstring above."""
    pts = np.concatenate([np.asarray(p).reshape(-1, 3) for p in point_sets], axis=0)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = (lo + hi) / 2.0
    half = max(float((hi - lo).max()) / 2.0, 1e-3)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)


# --------------------------------------------------------------------------
# 6. Error-analysis figures (Phase 3/4) -- driven by error_analysis.py
# --------------------------------------------------------------------------


def plot_horizon_breakdown(
    run_dir: str | Path,
    split: str,
    out: str | Path,
    *,
    method: str = "groot_h",
) -> Path:
    """Horizon error curve with the detail the aggregate per_step block hides.

    Left: translation mean vs median vs per-axis x/y/z, against seconds ahead --
    the mean sits well above the median because the error is tail-dominated, and
    that gap is itself a finding. Right: rotation mean vs median. This is the
    figure the long-horizon failure mode is read from.
    """
    from . import error_analysis as EA

    plt = _pyplot()
    hc = EA.horizon_curve(run_dir, split, method)
    ahead = hc["ahead_s"]

    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(12, 4.6))
    c = _method_colour(method)
    ax_t.plot(ahead, hc["trans_mae_mm"], color=c, lw=2.4, label="mean")
    ax_t.plot(ahead, hc["trans_median_mm"], color=c, lw=1.6, ls="--", label="median")
    for lab, col in zip("xyz", ("#D55E00", "#0072B2", "#009E73")):
        ax_t.plot(ahead, hc[f"err_{lab}_mm"], color=col, lw=1.0, alpha=0.7,
                  label=f"|err {lab}|")
    ax_t.set_ylabel("translation error / mm")
    ax_t.set_title(f"translation error vs horizon ({method})")
    ax_t.legend(fontsize=8)

    ax_r.plot(ahead, hc["rot_mae_deg"], color=c, lw=2.4, label="mean")
    ax_r.plot(ahead, hc["rot_median_deg"], color=c, lw=1.6, ls="--", label="median")
    ax_r.set_ylabel("rotation error / deg")
    ax_r.set_title("rotation error vs horizon")
    ax_r.legend(fontsize=8)
    for ax in (ax_t, ax_r):
        ax.set_xlabel("horizon step ahead / s")
        ax.grid(True, alpha=0.25)
    fig.suptitle(
        f"horizon breakdown  |  {split}  ({int(hc['n_chunks'][0])} chunks)"
    )
    return _save(fig, out)


def plot_error_distribution(
    run_dir: str | Path,
    split: str,
    out: str | Path,
    *,
    method: str = "groot_h",
    reference: str | None = "copy_last",
) -> Path:
    """CDF and histogram of per-chunk translation error, model vs a reference.

    A mean is one point on this curve. The CDF shows the whole story: where the
    model wins, and the heavy right tail the worst-case buckets come from. The
    median and 90th percentile are marked.
    """
    from . import error_analysis as EA

    plt = _pyplot()
    df = EA.chunk_records(run_dir, split, method)
    series = {method: df["trans_mae_mm"].to_numpy()}
    if reference:
        try:
            series[reference] = EA.chunk_records(
                run_dir, split, reference
            )["trans_mae_mm"].to_numpy()
        except (KeyError, AssertionError):
            pass

    fig, (ax_c, ax_h) = plt.subplots(1, 2, figsize=(12, 4.6))
    hi = np.percentile(np.concatenate(list(series.values())), 99)
    for name, vals in series.items():
        c = _method_colour(name)
        s = np.sort(vals)
        cdf = np.arange(1, s.size + 1) / s.size
        ax_c.plot(s, cdf, color=c, lw=2 if name == method else 1.4, label=name)
        ax_h.hist(vals, bins=np.linspace(0, hi, 50), color=c, alpha=0.5,
                  label=name)
    med = np.median(series[method])
    p90 = np.percentile(series[method], 90)
    ax_c.axvline(med, color="#000", ls=":", lw=1, label=f"median {med:.1f} mm")
    ax_c.axvline(p90, color="#666", ls="-.", lw=1, label=f"p90 {p90:.1f} mm")
    ax_c.set_xlim(0, hi)
    ax_c.set_xlabel("per-chunk translation MAE / mm")
    ax_c.set_ylabel("cumulative fraction of chunks")
    ax_c.set_title("error CDF")
    ax_c.legend(fontsize=8)
    ax_c.grid(True, alpha=0.25)
    ax_h.set_xlabel("per-chunk translation MAE / mm")
    ax_h.set_ylabel("chunks")
    ax_h.set_title("error histogram (to p99)")
    ax_h.legend(fontsize=8)
    ax_h.grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"error distribution  |  {split}")
    return _save(fig, out)


def plot_action_distribution(
    run_dir: str | Path,
    split: str,
    out: str | Path,
) -> Path:
    """Ground-truth per-step probe motion distribution, from the target chunks.

    Shows how near-still the data is -- half the steps move less than the
    0.354 mm median -- which is why a near-zero predictor scores well on
    millimetres and why sign agreement is the metric that separates skill from
    stillness. Translation magnitude and rotation magnitude, log-count.
    """
    from . import actions as A
    from . import error_analysis as EA
    from . import metrics as M

    plt = _pyplot()
    split_dir = EA._split_dir(run_dir, split)
    mags: list[np.ndarray] = []
    angs: list[np.ndarray] = []
    for ep_dir in EA._iter_episode_dirs(split_dir):
        with np.load(ep_dir / "arrays.npz", allow_pickle=False) as d:
            target = d["target"].astype(np.float64)
        xyz = target[:, :, 0:3] * M.M_TO_MM
        dd = np.diff(xyz, axis=1, prepend=xyz[:, :1] * 0.0)
        mags.append(np.linalg.norm(dd, axis=2).reshape(-1))
        R = A.rot6d_to_matrix(target[:, :, 3:9].reshape(-1, 6)).reshape(
            target.shape[0], target.shape[1], 3, 3
        )
        rel = np.einsum("shji,shjk->shik", R[:, :-1], R[:, 1:])
        cos = np.clip((np.einsum("shii->sh", rel) - 1.0) / 2.0, -1.0, 1.0)
        angs.append(np.degrees(np.arccos(cos)).reshape(-1))
    mag = np.concatenate(mags)
    ang = np.concatenate(angs)
    mag_med, mag_p95, mag_p99 = np.percentile(mag, [50, 95, 99])
    ang_p99 = np.percentile(ang, 99)
    frac = float(np.mean(mag < 0.354))

    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax_t.hist(mag, bins=np.linspace(0, mag_p99, 60), color="#0072B2", alpha=0.6)
    ax_t.axvline(mag_med, color="#000", ls=":", lw=1, label=f"median {mag_med:.3f} mm")
    ax_t.axvline(mag_p95, color="#666", ls="-.", lw=1, label=f"p95 {mag_p95:.2f} mm")
    ax_t.set_yscale("log")
    ax_t.set_xlim(0, mag_p99)
    ax_t.set_xlabel("per-step |translation| / mm  (to p99)")
    ax_t.set_ylabel("steps (log)")
    ax_t.set_title(f"probe translation per step\n{frac:.0%} below the 0.354 mm median")
    ax_t.legend(fontsize=8)

    ax_r.hist(ang, bins=np.linspace(0, ang_p99, 60), color="#009E73", alpha=0.6)
    ax_r.set_yscale("log")
    ax_r.set_xlim(0, ang_p99)
    ax_r.set_xlabel("per-step rotation / deg  (to p99)")
    ax_r.set_ylabel("steps (log)")
    ax_r.set_title("probe rotation per step")
    fig.suptitle(f"ground-truth action distribution  |  {split}")
    return _save(fig, out)


# --------------------------------------------------------------------------
# Phase shading helpers
# --------------------------------------------------------------------------


def _contiguous_runs(labels: np.ndarray) -> list[tuple[int, int, str]]:
    """[(start, end, label), ...] over equal-label runs of a 1-D array."""
    runs: list[tuple[int, int, str]] = []
    if labels.size == 0:
        return runs
    start = 0
    for i in range(1, labels.size):
        if labels[i] != labels[start]:
            runs.append((start, i, str(labels[start])))
            start = i
    runs.append((start, labels.size, str(labels[start])))
    return runs


def _shade_phases(ax, time_s: np.ndarray, phase: np.ndarray) -> None:
    if time_s.size < 2:
        return
    dt = float(np.median(np.diff(time_s))) if time_s.size > 1 else 1.0
    for start, end, label in _contiguous_runs(phase):
        colour = PHASE_COLOURS.get(label)
        if colour is None:
            continue
        x0 = time_s[start]
        x1 = time_s[end - 1] + dt
        ax.axvspan(x0, x1, color=colour, alpha=0.13, lw=0, zorder=0)


def _phase_legend(ax, phase: np.ndarray) -> None:
    from matplotlib.patches import Patch

    present = [p for p in M.PHASES if p in set(phase.tolist())]
    handles = [Patch(color=PHASE_COLOURS[p], alpha=0.3, label=p) for p in present]
    if handles:
        ax.legend(
            handles=ax.get_legend_handles_labels()[0]
            + handles,
            labels=ax.get_legend_handles_labels()[1] + present,
            fontsize=7, loc="upper right", ncol=2,
        )


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _pick_episodes(split_dir: Path, method: str, n: int = 3) -> list[int]:
    """Best, median and worst episodes for ``method`` by translation MAE.

    A single hand-picked episode flatters or maligns; showing the spread is
    honest. Returns up to ``n`` distinct episode indices.
    """
    rows = [r for r in _read_episode_rows(split_dir) if r["method"] == method]
    rows = [r for r in rows if r["trans_mae_mm"] not in ("", "nan")]
    assert rows, f"no episode rows for method {method!r} in {split_dir}"
    rows.sort(key=lambda r: float(r["trans_mae_mm"]))
    picks = {int(rows[0]["episode_index"]),
             int(rows[len(rows) // 2]["episode_index"]),
             int(rows[-1]["episode_index"])}
    return sorted(picks)[:n]


def render_run(
    run_dir: str | Path,
    split: str = "test",
    *,
    out_dir: str | Path | None = None,
    method: str = "groot_h",
    reference: str = "copy_last",
    episodes: Sequence[int] | None = None,
) -> list[Path]:
    """Generate the standard figure set for one evaluation split.

    Aggregate figures (per-step, per-phase) always render. The per-episode
    figures (timeline, trajectory) render for ``episodes`` if given, else for an
    automatically chosen best/median/worst triple, and only when the run kept
    ``arrays.npz``. Every figure is written under ``out_dir`` (default
    ``<run_dir>/figures/<split>/``) and the paths are returned.

    The ``method`` need not be present -- a baselines-only run still gets the
    aggregate and per-episode figures for whatever methods it recorded, with
    ``method`` falling back to the reference when the model is absent.
    """
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir else run_dir / "figures" / split
    out.mkdir(parents=True, exist_ok=True)

    methods = available_methods(run_dir, split)
    if method not in methods:
        logger.warning(
            "method %r not in run (%s); per-episode figures fall back to %r",
            method, methods, reference,
        )
        method = reference if reference in methods else methods[-1]

    written: list[Path] = []
    written.append(plot_per_step(run_dir, split, out / "per_step.png"))
    written.append(plot_phase_bars(run_dir, split, out / "phase_bars.png"))
    if method != reference and reference in methods:
        written.append(
            plot_episode_scatter(
                run_dir, split, out / "episode_scatter.png",
                method=method, reference=reference,
            )
        )

    split_dir = _split_dir(run_dir, split)
    if episodes is None:
        episodes = _pick_episodes(split_dir, method)
    for ep in episodes:
        try:
            written.append(
                plot_action_timeline(
                    split_dir, ep, out / f"timeline_ep{ep:06d}.png", method=method
                )
            )
            written.append(
                plot_trajectory(
                    split_dir, ep, out / f"trajectory_ep{ep:06d}.png", method=method
                )
            )
        except AssertionError as exc:  # arrays absent, or method missing
            logger.warning("skipping per-episode figures for %d: %s", ep, exc)
            break

    logger.info("rendered %d figures to %s", len(written), out)
    return written
