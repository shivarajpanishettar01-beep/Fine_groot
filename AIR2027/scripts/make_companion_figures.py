#!/usr/bin/env python
"""Extra figures for the technical companion (paper/companion/). Analysis env. All from real data and results.

    python scripts/make_companion_figures.py   -> paper/companion/figures/*.pdf
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA

from bifdet import methods as M
from bifdet.baselines import bifurc_like as B
from bifdet.data.augment import AugmentConfig, augment
from bifdet.data.labels import task_frames, view_windows
from bifdet.data.splits import named_split
from bifdet.detection.calibrate import load_threshold
from bifdet.utils.io import LABELS, REPO, RESULTS, pilot_only, require, score_name

OUT = REPO / "paper" / "companion" / "figures"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "font.family": "serif", "pdf.fonttype": 42})
W = 6.3   # text width, inches


def frames_and_index():  # type: ignore[no-untyped-def]
    z = np.load(require(RESULTS / "frames" / "ultrasound_256.npz"))
    key = pd.Series(np.arange(len(z["episode"])), index=pd.MultiIndex.from_arrays([z["episode"], z["frame_index"]]))
    return z["frames"], key


def pick(lab: pd.DataFrame, phase: str, ep: int = 4) -> pd.Series:
    g = lab[(lab.phase == phase) & (lab.episode == ep)]
    return g.iloc[len(g) // 2]


def fig_augment(lab, frames, key) -> None:  # type: ignore[no-untyped-def]
    row = pick(lab, "both_branches")
    img = frames[key[(row.episode, row.frame_idx)]].astype(np.float32) / 255
    zero = dict(speckle_sigma=0, gain_range=0, brightness_range=0, contrast_range=0, tgc_range=0, attenuation_max=0,
                elastic_alpha=0)
    variants = [("original", None), ("speckle", dict(zero, speckle_sigma=0.3)),
                ("gain + contrast", dict(zero, gain_range=0.3, contrast_range=0.3)),
                ("TGC jitter", dict(zero, tgc_range=0.35)), ("depth attenuation", dict(zero, attenuation_max=0.5)),
                ("elastic", dict(zero, elastic_alpha=8.0)), ("all (training)", {})]
    fig, ax = plt.subplots(1, len(variants), figsize=(W, 1.35))
    for a, (t, kw) in zip(ax, variants):
        rng = np.random.default_rng(3)
        x = img if kw is None else augment(img, AugmentConfig(**kw), rng)
        a.imshow(x, cmap="gray", vmin=0, vmax=1)
        a.set_title(t, fontsize=6.5)
        a.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.01, wspace=0.03)
    fig.savefig(OUT / "fig_augment.pdf")
    plt.close(fig)


def fig_bifurc(lab, frames, key) -> None:  # type: ignore[no-untyped-def]
    from scipy.ndimage import binary_closing, binary_opening, median_filter
    from skimage.filters import threshold_otsu
    from skimage.morphology import disk, remove_small_objects, skeletonize

    row = pick(lab, "both_branches")
    raw = frames[key[(row.episode, row.frame_idx)]].astype(np.float64)
    g = B._resize(raw, B.WORK_SIZE)
    g = median_filter(g, size=B.MEDIAN_SIZE)
    lo, hi = np.percentile(g, [1, 99])
    g = np.clip((g - lo) / (hi - lo), 0, 1)
    h = g.shape[0]
    band = np.zeros_like(g, bool)
    band[int(B.DEPTH_BAND[0] * h): int(B.DEPTH_BAND[1] * h)] = True
    th = threshold_otsu(g[band])
    m0 = (g < th) & band
    m = binary_closing(binary_opening(m0, structure=disk(B.MORPH_RADIUS)), structure=disk(B.MORPH_RADIUS))
    m = remove_small_objects(m, max_size=B.MIN_AREA - 1)
    sk = skeletonize(m)
    bp = B.branch_points(sk)
    res = B.score_frame(raw)
    panels = [("input frame", raw / 255, "gray"), ("median + stretch", g, "gray"),
              (f"Otsu mask (t={th:.2f})", m0, "gray"), ("open/close, area filter", m, "gray"),
              ("skeleton + branch pts", sk, "gray")]
    fig, ax = plt.subplots(1, 5, figsize=(W, 1.5))
    for a, (t, im, cm) in zip(ax, panels):
        a.imshow(im, cmap=cm)
        a.set_title(t, fontsize=6.5)
        a.axis("off")
    yy, xx = np.nonzero(bp)
    ax[4].scatter(xx, yy, s=4, c="#e63946")
    for a in ax[3:]:
        w = m.shape[1]
        a.axvline(B.ROI[0] * w, color="#2a9d8f", lw=0.6)
        a.axvline(B.ROI[1] * w, color="#2a9d8f", lw=0.6)
    fig.suptitle(f"score = 0.7 x two_lumens({res['two_lumens']:.0f}) + 0.3 x junction({res['junction']:.0f}) "
                 f"= {res['score']:.1f}   (episode {row.episode}, t = {row.t:.1f} s, label: both branches)", fontsize=6.8,
                 y=0.04)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.12, wspace=0.03)
    fig.savefig(OUT / "fig_bifurc_stages.pdf")
    plt.close(fig)


def replay_scores(lab: pd.DataFrame, method: str, split: str = "s1_to_s2") -> tuple[pd.DataFrame, float]:
    m = M.get(method)
    x = M.load(m, lab, "branch_view", split)
    sp = named_split(lab, split)
    rows = task_frames(lab, "branch_view")
    tr = rows[sp.is_train(rows.session)]
    head = M.head_with_seed(m, 0)()
    head.fit(x[tr.index.to_numpy()], tr.label.to_numpy())
    te = lab[sp.is_test(lab.session)].copy()
    te["score"] = head.predict_proba(x[te.index.to_numpy()])[:, 1]
    return te, load_threshold(score_name(method, "branch_view", split))["theta"]


def fig_heatmap(lab) -> None:  # type: ignore[no-untyped-def]
    methods = [("time_only_elapsed", "Time-only (elapsed)"), ("bifurc_like", "BIFURC-like"),
               ("act_encoder", "ACT encoder"), ("diffusion_encoder", "Diffusion encoder"),
               ("groot_frozen_bmode", "GR00T-H frozen"), ("groot_lora", "GR00T-H LoRA (ours)")]
    win = view_windows(lab)
    eps = sorted(lab[lab.session == "session_20261125"].episode.unique())
    fig, axes = plt.subplots(len(methods), 1, figsize=(W, 1.35 * len(methods)), sharex=True,
                             gridspec_kw={"hspace": 0.55})
    for a, (m, title) in zip(axes, methods):
        te, theta = replay_scores(lab, m)
        tmax = te.t.max()
        grid = np.full((len(eps), int(tmax * 30) + 1), np.nan)
        for i, e in enumerate(eps):
            g = te[te.episode == e]
            grid[i, (g.t * 30).round().astype(int).to_numpy()] = g.score.to_numpy()
        im = a.imshow(grid, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=(0, tmax, len(eps) - 0.5, -0.5),
                      interpolation="nearest")
        for i, e in enumerate(eps):
            for on, off in win.get(int(e), []):
                a.add_patch(Rectangle((on, i - 0.45), off - on, 0.9, fill=False, ec="#2ec4b6", lw=1.1))
        a.set_yticks(range(len(eps)), [f"ep {e}" for e in eps], fontsize=6)
        a.set_title(f"{title}   (threshold $\\theta$ = {theta:.3g})", fontsize=7.5, loc="left", pad=3)
    axes[-1].set_xlabel("time in episode (s)")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="$p_t$")
    fig.savefig(OUT / "fig_score_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_pca(lab) -> None:  # type: ignore[no-untyped-def]
    x = M.load(M.get("groot_frozen_bmode"), lab, "branch_view", "s1_to_s2")
    t = task_frames(lab, "branch_view")
    z = PCA(2, random_state=0).fit_transform((x[t.index] - x[t.index].mean(0)) / (x[t.index].std(0) + 1e-6))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.5), sharex=True, sharey=True)
    s1 = (t.session == "session_20261124").to_numpy()
    a1.scatter(z[~s1, 0], z[~s1, 1], s=2, c="#8ecae6", label="S2 (7 episodes)")
    a1.scatter(z[s1, 0], z[s1, 1], s=2, c="#fb8500", label="S1 (episode 4)")
    a1.set_title("(a) coloured by session")
    a1.legend(markerscale=4, fontsize=6.5)
    y = t.label.to_numpy() == 1
    a2.scatter(z[~y, 0], z[~y, 1], s=2, c="0.75", label="other bifurcated-vein view")
    a2.scatter(z[y, 0], z[y, 1], s=2, c="#2a9d8f", label="branch view (target)")
    a2.set_title("(b) coloured by label")
    a2.legend(markerscale=4, fontsize=6.5)
    for a in (a1, a2):
        a.set_xlabel("PC 1")
    a1.set_ylabel("PC 2")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_pca.pdf")
    plt.close(fig)


def fig_training() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.2))
    for log, ls, lab_ in (("lora_train.log", "-", "LoRA"), ("full_train.log", "--", "full FT")):
        cur: dict[str, list[tuple[int, float]]] = {}
        for line in open(RESULTS / "logs" / log, errors="ignore"):
            mm = re.search(r"train_lora: (\w+) (s\d_to_s\d) step (\d+)/\d+ loss ([\d.]+)", line)
            if mm:
                cur.setdefault(f"{mm[1]} {mm[2]}", []).append((int(mm[3]), float(mm[4])))
        for k, v in cur.items():
            s, l = zip(*v)
            a1.plot(s, l, ls=ls, lw=0.9, label=f"{lab_}: {k.replace('_', ' ')}")
    a1.set_yscale("log")
    a1.set(xlabel="step", ylabel="training loss (focal + 0.5 CE)", title="(a) GR00T-H detection objective")
    a1.legend(fontsize=5.2)
    for log, c in (("policy_act.log", "#ff7f0e"), ("policy_diffusion.log", "#bcbd22")):
        v = [(int(m[1]), float(m[2])) for m in
             (re.search(r"step (\d+)/\d+ loss ([\d.]+)", l) for l in open(RESULTS / "logs" / log, errors="ignore")) if m]
        s, l = zip(*v)
        a2.plot(s, l, c=c, lw=0.9, label=log.split("_")[1].split(".")[0])
    a2.set_yscale("log")
    a2.set(xlabel="step", ylabel="behaviour-cloning loss", title="(b) policy encoders (ACT, Diffusion Policy)")
    a2.legend(fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_training.pdf")
    plt.close(fig)


def fig_threshold(lab) -> None:  # type: ignore[no-untyped-def]
    """Training-session score distributions and the selected threshold, vs the test-session distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
    for a, m in zip(axes, ("time_only_frac", "groot_lora")):
        d = pd.read_parquet(RESULTS / "scores" / f"{score_name(m, 'branch_view', 's1_to_s2')}.parquet")
        th = load_threshold(score_name(m, "branch_view", "s1_to_s2"))["theta"]
        bins = np.linspace(0, 1, 31)
        a.hist(d.score[d.label == 0], bins=bins, alpha=0.6, color="0.6", label="S2 negatives", density=True)
        a.hist(d.score[d.label == 1], bins=bins, alpha=0.7, color="#2a9d8f", label="S2 positives", density=True)
        a.axvline(th, color="k", ls="--", lw=0.8, label=f"$\\theta$ from S1 = {th:.3g}")
        a.set_title(M.get(m).name.replace("_", " "))
        a.set_xlabel("score $p_t$")
        a.legend(fontsize=6)
    axes[0].set_ylabel("density")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_threshold.pdf")
    plt.close(fig)


def main() -> int:
    pilot_only("make_companion_figures.py")
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_parquet(LABELS / "frames.parquet")
    frames, key = frames_and_index()
    fig_augment(lab, frames, key)
    fig_bifurc(lab, frames, key)
    fig_heatmap(lab)
    fig_pca(lab)
    fig_training()
    fig_threshold(lab)
    print(sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
