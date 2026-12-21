#!/usr/bin/env python
"""Schematic figures of the paper (no result numbers), built around real frames of the recorded data.

    python scripts/extract_figure_frames.py --root /path/to/OpenH-V2_Sample   # once; writes paper/figures/source/
    python scripts/make_architecture_figures.py
-> paper/figures/fig_system.pdf   the complete system: UR7e capture, recorded streams, split, encoders, head, evaluation
   paper/figures/fig_task.pdf     the clinical task: short-axis planes across the venous bifurcation + real B-mode
   paper/figures/fig_groot.pdf    how the GR00T-H feature is taken (wrist slot blank, LoRA, mean over ultrasound tokens)
   paper/figures/fig_rule.pdf     the detection rule

Style: flat boxes and arrows; 2.5D is used only for the vein sketch in fig_task, where the 3D geometry (two
short-axis planes cutting a Y-shaped vessel) is the point. Every photo and B-mode frame is real
(paper/figures/source/, see extract_figure_frames.py). Each figure is checked before it is saved: no text may touch
another text, a box edge, a line or a photo unless it is placed inside that box or marked as a label on a photo.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"
SRC = FIG / "source"
COL, FULL = 3.33, 7.0  # ACM sigconf column / text width, inches

plt.rcParams.update({
    "font.family": "Linux Biolinum O", "font.size": 6.5, "mathtext.fontset": "custom",
    "mathtext.rm": "Linux Biolinum O", "mathtext.it": "Linux Biolinum O:italic", "mathtext.bf": "Linux Biolinum O:bold",
    "pdf.fonttype": 42, "axes.linewidth": 0.5,
})

INK, MUTED = "#222222", "#5c5c5c"
BLUE, BLUE_D, BLUE_L = "#3d6fa5", "#24476e", "#e3ebf4"
GREY_L, BOX = "#d6d6d6", "#f2f2f2"
RED = "#b8352b"
GREEN = "#2f6b3d"
TISSUE = "#ead9c0"
PHASE_COL = {"approach_and_contact": "#bdbdbd", "target_localisation": "#9fb8d3", "sweep_scan": "#6f97c2",
             "view_acquisition": "#2f6b3d", "reacquisition_recovery": "#d98c3a"}


def mix(c, w):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * w)


# --------------------------------------------------------------------------------------------- drawing helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h)          # one data unit = one inch
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def text(ax, xy, s, ha="center", va="center", size=6.5, col=INK, weight="normal", gid=None, **kw):
    t = ax.text(xy[0], xy[1], s, ha=ha, va=va, fontsize=size, color=col, fontweight=weight, zorder=8,
                linespacing=1.2, **kw)
    if gid:
        t.set_gid(gid)
    return t


def box(ax, x, y, w, h, fc=BOX, ec="#9a9a9a", lw=0.6, ls="-", r=0.04):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=ec,
                       linewidth=lw, linestyle=ls, zorder=2)
    p.set_gid("container")
    ax.add_patch(p)
    return p


def arrow(ax, a, b, col=INK, lw=0.7, ms=5.5, conn="arc3"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, linewidth=lw, zorder=5,
                                 shrinkA=0, shrinkB=0, connectionstyle=conn))


def photo(ax, img, x, y, w=None, h=None, border=True):
    """Place an image with its lower-left corner at (x, y); give w or h, the other follows the aspect."""
    ih, iw = img.shape[:2]
    if w is None:
        w = h * iw / ih
    if h is None:
        h = w * ih / iw
    ax.imshow(img, extent=[x, x + w, y, y + h], zorder=3, interpolation="lanczos",
              cmap="gray" if img.ndim == 2 else None)
    if border:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#333333", linewidth=0.5, zorder=3.5))
    return w, h


def on_photo_label(ax, xy, s, target, ha="left"):
    """A small label inside a photo, on a dark chip, with a leader line to target (both in inches)."""
    t = ax.text(xy[0], xy[1], s, ha=ha, va="center", fontsize=6.0, color="white", zorder=9,
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.05", facecolor=(0, 0, 0, 0.62), edgecolor="none"))
    t.set_gid("onphoto")
    ln, = ax.plot([xy[0], target[0]], [xy[1], target[1]], color="white", linewidth=0.5, zorder=8.5)
    ln.set_gid("leader")
    d, = ax.plot(*target, marker="o", markersize=1.8, color="white", zorder=8.6)
    d.set_gid("leader")


def tag(ax, xy, s="LoRA"):
    t = ax.text(xy[0], xy[1], s, ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.04", facecolor=RED, edgecolor="none"))
    t.set_gid("tag")
    return t


def load(name, crop=None, grey=False):
    im = Image.open(SRC / name).convert("L" if grey else "RGB")
    if crop:
        im = im.crop(crop)
    return np.asarray(im)


# --------------------------------------------------------------------------------------------- overlap check
def check(fig, ax, name):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip()]
    bbs = []
    for t in texts:
        bb = t.get_bbox_patch().get_window_extent(rend) if t.get_bbox_patch() is not None else t.get_window_extent(rend)
        bbs.append(bb.padded(1.0))
    inside = lambda a, b: b.x0 <= a.x0 and a.x1 <= b.x1 and b.y0 <= a.y0 and a.y1 <= b.y1
    bad = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if bbs[i].overlaps(bbs[j]):
                bad.append(f"'{texts[i].get_text()[:28]}' x '{texts[j].get_text()[:28]}'")
    for t, bb in zip(texts, bbs):
        s = t.get_text()[:28]
        for p in ax.patches:
            if isinstance(p, FancyArrowPatch):
                if p.get_path().intersects_bbox(bb, filled=False):
                    bad.append(f"'{s}' x arrow")
            elif p.get_gid() == "container":
                ext = p.get_window_extent(rend)
                if ext.overlaps(bb) and not inside(bb, ext):
                    bad.append(f"'{s}' crosses a box edge")
            elif t.get_gid() != "onphoto":
                path = p.get_path().transformed(p.get_transform())
                if path.intersects_bbox(bb, filled=bool(p.get_fill())):
                    bad.append(f"'{s}' x shape")
        for ln in ax.lines:
            if ln.get_gid() == "leader":
                continue
            if ln.get_path().transformed(ln.get_transform()).intersects_bbox(bb, filled=False):
                bad.append(f"'{s}' x line")
        if t.get_gid() != "onphoto":
            for im in ax.images:
                if im.get_window_extent(rend).overlaps(bb):
                    bad.append(f"'{s}' x photo")
        elif not any(inside(bb, im.get_window_extent(rend)) for im in ax.images):
            bad.append(f"'{s}' photo label leaves its photo")
    for extra in fig.axes[1:]:                     # inset axes (e.g. the force trace) count as photos
        e = extra.get_window_extent(rend)
        for t, bb in zip(texts, bbs):
            if e.overlaps(bb):
                bad.append(f"'{t.get_text()[:28]}' x inset plot")
    if bad:
        fig.savefig(FIG / f"{name}_FAILED.png", dpi=200)
        raise SystemExit(f"{name}: {len(set(bad))} text clash(es)\n  " + "\n  ".join(sorted(set(bad))))


def save(fig, ax, name):
    check(fig, ax, name)
    fig.savefig(FIG / f"{name}.pdf", pad_inches=0)
    fig.savefig(FIG / f"{name}.png", dpi=220, pad_inches=0)   # preview only
    plt.close(fig)
    (FIG / f"{name}_FAILED.png").unlink(missing_ok=True)
    print("wrote", FIG / f"{name}.pdf")


# --------------------------------------------------------------------------------------------- figures
US_CROP = (20, 0, 540, 480)       # drop the empty right margin of the 640 x 480 B-mode frame


def fig_system():
    W, H = FULL, 2.55
    fig, ax = canvas(W, H)

    # (a) capture: real third-person frame of the UR7e rig --------------------------------------------------
    rig = load("tpv_rig.png", crop=(70, 0, 400, 470))
    x0, y0, ph = 0.0, 0.12, 2.25
    pw, _ = photo(ax, rig, x0, y0, h=ph)
    sx, sy = pw / rig.shape[1], ph / rig.shape[0]
    P = lambda u, v: (x0 + u * sx, y0 + ph - v * sy)          # pixel (crop) -> inches
    on_photo_label(ax, P(235, 28), "UR7e arm", P(200, 80), ha="left")
    on_photo_label(ax, P(8, 215), "wrist camera", P(105, 287), ha="left")
    on_photo_label(ax, P(8, 330), "linear probe", P(140, 340), ha="left")
    on_photo_label(ax, P(8, 448), "VATA 4-vein phantom", P(150, 400), ha="left")
    text(ax, (x0, H - 0.02), "(a) Capture", ha="left", va="top", size=6.8, weight="bold")

    # (b) recorded streams, same instant --------------------------------------------------------------------
    bx = pw + 0.14
    text(ax, (bx, H - 0.02), "(b) Recorded streams, 30 fps", ha="left", va="top", size=6.8, weight="bold")
    us = load("us_branches.png", crop=US_CROP, grey=True)
    wr = load("wrist.png")
    th = 0.56
    w1, _ = photo(ax, us, bx, 1.55, h=th)
    text(ax, (bx + w1 + 0.06, 1.55 + th / 2), "B-mode,\nshort axis", ha="left", size=6.0)
    w2, _ = photo(ax, wr, bx, 0.85, h=th)
    text(ax, (bx + w2 + 0.06, 0.85 + th / 2), "wrist\ncamera", ha="left", size=6.0)
    # force and phase labels of the same episode (real signals)
    sig = pd.read_csv(SRC / "ep0_signals.csv")
    fa = fig.add_axes([bx / W, 0.27 / H, 0.74 / W, 0.42 / H])
    fa.plot(sig.t, -sig.fz, color=INK, linewidth=0.6)
    fa.set_xlim(sig.t.min(), sig.t.max()); fa.set_ylim(-0.5, 9)
    fa.set_xticks([]); fa.set_yticks([])
    for sp_ in fa.spines.values():
        sp_.set_linewidth(0.5)
    ph_ = sig.phase.fillna("")
    runs = (ph_ != ph_.shift()).cumsum()
    span = sig.t.max() - sig.t.min()
    for _, g in sig.groupby(runs):
        c = PHASE_COL.get(str(g.phase.iloc[0]), "#ffffff")
        ax.add_patch(Rectangle((bx + 0.74 * (g.t.iloc[0] - sig.t.min()) / span, 0.14),
                               0.74 * (g.t.iloc[-1] - g.t.iloc[0] + 1 / 30) / span, 0.08,
                               facecolor=c, edgecolor="none", zorder=3))
    text(ax, (bx + 0.8, 0.5), "contact\nforce", ha="left", size=6.0)
    text(ax, (bx + 0.8, 0.18), "phase", ha="left", size=6.0)

    # (c) benchmark: flat flow ---------------------------------------------------------------------------------
    cx = bx + 1.32
    text(ax, (cx, H - 0.02), "(c) Benchmark", ha="left", va="top", size=6.8, weight="bold")
    top = 1.42
    sp_w, en_w, hd_w, th_w = 0.72, 1.32, 0.66, 0.82
    xs = cx
    box(ax, xs, top, sp_w, 0.78)
    text(ax, (xs + sp_w / 2, top + 0.6), "Split", size=6.2, weight="bold")
    text(ax, (xs + sp_w / 2, top + 0.3), "train on one\nsession, test\non the other", size=5.8)
    xe = xs + sp_w + 0.17
    box(ax, xe, top - 0.08, en_w, 0.94, fc=BLUE_L, ec=BLUE)
    text(ax, (xe + 0.06, top + 0.75), "Encoder $\\phi$ (one per row)", ha="left", size=6.2, weight="bold",
         col=BLUE_D)
    text(ax, (xe + 0.06, top + 0.32),
         "GR00T-H: frozen, LoRA (ours),\n   full fine-tune, action FT\nACT, Diffusion Policy encoders\n"
         "raw-pixel CNN, raw pixels\nBIFURC-like classical pipeline", ha="left", size=5.8)
    xh = xe + en_w + 0.17
    box(ax, xh, top + 0.08, hd_w, 0.62)
    text(ax, (xh + hd_w / 2, top + 0.39), "shared\nlogistic head", size=6.0)
    xt = xh + hd_w + 0.17
    box(ax, xt, top + 0.08, th_w, 0.62)
    text(ax, (xt + th_w / 2, top + 0.39), "threshold $\\theta$\nfrom training\nsession, 1 s\nrefractory",
         size=5.8)
    ya = top + 0.39
    arrow(ax, (bx + 1.2, ya), (xs, ya))
    arrow(ax, (xs + sp_w, ya), (xe, ya))
    arrow(ax, (xe + en_w, ya), (xh, ya))
    text(ax, (xe + en_w + 0.085, ya + 0.12), "$\\phi_t$", size=6.2)
    arrow(ax, (xh + hd_w, ya), (xt, ya))
    text(ax, (xh + hd_w + 0.085, ya + 0.12), "$p_t$", size=6.2)

    # time-only control (no image) feeds the same head
    box(ax, xe, 0.55, en_w, 0.42, fc="white", ec="#777777", ls=(0, (3, 2)))
    text(ax, (xe + en_w / 2, 0.76), "time-only control\nelapsed time, no image", size=5.9)
    ax.plot([xe + en_w, xe + en_w + 0.085], [0.76, 0.76], color=INK, linewidth=0.7, zorder=5)
    arrow(ax, (xe + en_w + 0.085, 0.76), (xe + en_w + 0.085, ya - 0.0), )

    # evaluation: two equal boxes under the detector
    ex0, ex1 = xh, W - 0.02
    ew = (ex1 - ex0 - 0.08) / 2
    ey, eh = 0.12, 0.92
    for k, (head, body) in enumerate((("Frame level", "AUROC, AUPRC\nECE, sensitivity\nepisode CIs\npermutation test"),
                                      ("Robot replay", "detection success\nwrong-vein false\npositives, FP/min\ntime to detection"))):
        x = ex0 + k * (ew + 0.08)
        box(ax, x, ey, ew, eh, fc="white", ec="#9a9a9a")
        text(ax, (x + 0.05, ey + eh - 0.13), head, ha="left", size=6.0, weight="bold")
        text(ax, (x + 0.05, ey + eh - 0.27), body, ha="left", va="top", size=5.6)
    arrow(ax, (xt + th_w / 2, top + 0.08), (xt + th_w / 2, ey + eh))
    ax.plot([ex0 + ew / 2, xt + th_w / 2], [ey + eh + 0.12, ey + eh + 0.12], color=INK, linewidth=0.7, zorder=5)
    arrow(ax, (ex0 + ew / 2, ey + eh + 0.12), (ex0 + ew / 2, ey + eh))
    save(fig, ax, "fig_system")


def fig_task():
    W, H = COL, 1.5
    fig, ax = canvas(W, H)
    # 2.5D sketch: a Y-shaped vein cut by two short-axis imaging planes
    C, S = np.cos(np.pi / 6), np.sin(np.pi / 6)
    o, s = np.array([0.15, 0.7]), 0.16
    P = lambda x, y, z: o + s * (x * np.array([C, -S]) + y * np.array([C, S]) + z * np.array([0.0, 1.0]))
    floor = [P(-0.3, -0.4, 0), P(6.7, -0.4, 0), P(6.7, 3.3, 0), P(-0.3, 3.3, 0)]
    ax.add_patch(Polygon(floor, closed=True, facecolor=mix(TISSUE, 0.35), edgecolor="#8a8a8a", linewidth=0.5,
                         zorder=1))
    segs = ([(0, 1.45, 0.7), (3, 1.45, 0.7)], [(3, 1.45, 0.7), (6.4, 0.25, 0.7)], [(3, 1.45, 0.7), (6.4, 2.65, 0.7)])
    for seg in (segs[2], segs[0], segs[1]):
        xy = np.array([P(*q) for q in seg])
        ax.plot(xy[:, 0], xy[:, 1], color=BLUE_D, linewidth=5.4, solid_capstyle="round", zorder=2)
        ax.plot(xy[:, 0], xy[:, 1], color=mix(BLUE, 0.35), linewidth=3.4, solid_capstyle="round", zorder=2.1)
    for xp, name in ((1.5, "A"), (5.0, "B")):
        plane = [P(xp, -0.3, 0), P(xp, 3.2, 0), P(xp, 3.2, 1.8), P(xp, -0.3, 1.8)]
        ax.add_patch(Polygon(plane, closed=True, facecolor=mix(BLUE, 0.6), alpha=0.4, edgecolor=BLUE_D,
                             linewidth=0.5, zorder=2.5))
        q = P(xp, 3.2, 1.8)
        text(ax, (q[0], q[1] + 0.08), name, size=7, weight="bold", col=BLUE_D)
    text(ax, (0.08, H - 0.05), "short-axis planes across the bifurcation", ha="left", va="top", size=6.0,
         col=MUTED)
    # real B-mode frames at the two planes
    for i, (f, name, lab) in enumerate((("us_trunk.png", "A", "trunk: one lumen\n(negative)"),
                                        ("us_branches.png", "B", "both branches visible\nand separate (positive)"))):
        img = load(f, crop=US_CROP, grey=True)
        x = 1.68 + i * 0.83
        w, h = photo(ax, img, x, 0.42, w=0.78)
        on = ax.text(x + 0.04, 0.42 + h - 0.04, name, ha="left", va="top", fontsize=7, color="white",
                     fontweight="bold", zorder=9)
        on.set_gid("onphoto")
        text(ax, (x + w / 2, 0.36), lab, va="top", size=5.6)
    save(fig, ax, "fig_task")


def fig_groot():
    W, H = FULL, 1.3
    fig, ax = canvas(W, H)
    us = load("us_branches.png", crop=US_CROP, grey=True)
    ax.add_patch(Rectangle((0.02, 0.72), 0.5, 0.46, facecolor="black", edgecolor="#333333", linewidth=0.5, zorder=3))
    text(ax, (0.6, 0.95), "wrist slot:\nblack frame", ha="left", size=5.9)
    photo(ax, us, 0.02, 0.12, h=0.46)
    text(ax, (0.6, 0.35), "B-mode\nframe", ha="left", size=5.9)
    box(ax, 1.25, 0.3, 0.95, 0.7, fc=BLUE_L, ec=BLUE)
    text(ax, (1.725, 0.65), "vision encoder\n24 blocks, shared\n64 tokens / image", size=5.8)
    tag(ax, (1.725, 1.14))
    arrow(ax, (1.08, 0.95), (1.25, 0.8))
    arrow(ax, (1.08, 0.35), (1.25, 0.5))
    x = 2.4
    groups = (("wrist", 4, "#3a3a3a", "64 wrist"), ("us", 4, BLUE, "64 ultrasound"), ("txt", 3, GREY_L, "text"))
    arrow(ax, (2.2, 0.65), (2.38, 0.65))
    for _, n, col, lab in groups:
        x_start = x
        for _ in range(n):
            ax.add_patch(Rectangle((x, 0.56), 0.12, 0.18, facecolor=col, edgecolor="#333333", linewidth=0.4,
                                   zorder=3))
            x += 0.15
        text(ax, ((x_start + x - 0.03) / 2, 0.42), lab, va="top", size=5.7, col=BLUE_D if col == BLUE else INK)
        x += 0.07
    text(ax, (3.33, 1.02), "image tokens precede the text, so the prompt\ncannot change the ultrasound tokens",
         size=5.6, col=MUTED)
    xl = x + 0.12
    arrow(ax, (x - 0.05, 0.65), (xl, 0.65))
    box(ax, xl, 0.3, 0.9, 0.7, fc="#e7e9ef", ec="#7d8aa6")
    text(ax, (xl + 0.45, 0.65), "language model\n16 layers,\ncausal attention", size=5.8)
    tag(ax, (xl + 0.45, 1.14), "LoRA on Q, K, V, O")
    xp = xl + 0.9 + 0.18
    arrow(ax, (xl + 0.9, 0.65), (xp, 0.65))
    box(ax, xp, 0.36, 0.82, 0.58, fc=BLUE_L, ec=BLUE)
    text(ax, (xp + 0.41, 0.65), "mean over the\n64 ultrasound\nstates", size=5.8)
    xo = xp + 0.82 + 0.16
    arrow(ax, (xp + 0.82, 0.65), (xo, 0.65))
    text(ax, (xo + 0.02, 0.76), "$\\phi_t\\in\\mathbb{R}^{2048}$", ha="left", size=6.3, col=BLUE_D)
    text(ax, (xo + 0.02, 0.5), "to the\nshared head", ha="left", size=5.7)
    box(ax, xp, 1.0, 0.82, 0.26, fc="white", ec="#9a9a9a", ls=(0, (3, 2)))
    text(ax, (xp + 0.41, 1.12), "action head\n(not used)", size=5.2, col="#8a8a8a")
    save(fig, ax, "fig_groot")


def fig_rule():
    fig = plt.figure(figsize=(COL, 1.25))
    ax = fig.add_axes([0.07, 0.24, 0.86, 0.62])
    t = np.linspace(0, 10, 400)
    kt = [0, 1, 2, 2.4, 2.7, 3.2, 4.5, 5.4, 6.5, 7.5, 8, 10]
    kp = [0.1, 0.15, 0.68, 0.62, 0.66, 0.3, 0.25, 0.7, 0.8, 0.65, 0.3, 0.2]
    p = np.convolve(np.pad(np.interp(t, kt, kp), 12, mode="edge"), np.ones(25) / 25, "valid")
    theta = 0.55
    ax.axvspan(5.2, 7.6, color=mix(GREEN, 0.78), lw=0, zorder=0)
    ax.text(6.4, 1.04, "human view window", ha="center", va="bottom", fontsize=6.0, color=GREEN)
    ax.plot(t, p, color=BLUE_D, linewidth=1.0, zorder=3)
    ax.axhline(theta, color=INK, linewidth=0.6, linestyle=(0, (4, 2)), zorder=2)
    ax.text(10.12, theta, "$\\theta$", va="center", fontsize=7)
    up = np.flatnonzero((p[1:] >= theta) & (p[:-1] < theta)) + 1
    last = -9.0
    for i in up:
        if t[i] - last < 1.0:
            continue
        last = t[i]
        true = abs(t[i] - 5.2) <= 1.0
        col = GREEN if true else RED
        ax.axvline(t[i], color=col, linewidth=1.0, zorder=4)
        ax.text(t[i], -0.08, "true detection" if true else "false detection", ha="center", va="top", fontsize=6.0,
                color=col)
        if not true:
            ax.axvspan(t[i], t[i] + 1.0, color=GREY_L, alpha=0.7, lw=0, zorder=1)
            ax.text(t[i] + 0.5, 1.04, "1 s refractory", ha="center", va="bottom", fontsize=5.8, color=MUTED)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([0, 1])
    ax.set_ylabel("$p_t$", rotation=0, labelpad=6, va="center")
    ax.text(10.0, -0.08, "time", ha="right", va="top", fontsize=6.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tb = [(t_.get_text(), t_.get_window_extent(rend)) for t_ in ax.texts]
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            if tb[i][1].overlaps(tb[j][1]):
                raise SystemExit(f"fig_rule: '{tb[i][0]}' x '{tb[j][0]}'")
    fig.savefig(FIG / "fig_rule.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / "fig_rule.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", FIG / "fig_rule.pdf")


if __name__ == "__main__":
    for f in ("tpv_rig.png", "wrist.png", "us_trunk.png", "us_branches.png", "ep0_signals.csv"):
        if not (SRC / f).exists():
            raise SystemExit(f"missing {SRC / f}: run scripts/extract_figure_frames.py --root <OpenH-V2_Sample>")
    fig_system()
    fig_task()
    fig_groot()
    fig_rule()
