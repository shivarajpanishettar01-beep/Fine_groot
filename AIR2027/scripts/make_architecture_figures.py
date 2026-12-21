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


def badge(ax, xy, n):
    """Numbered marker of a contribution (red disc, white digit); the caption says what each number is."""
    t = ax.text(xy[0], xy[1], str(n), ha="center", va="center", fontsize=5.8, color="white", fontweight="bold",
                zorder=9, bbox=dict(boxstyle="circle,pad=0.18", facecolor=RED, edgecolor="none"))
    t.set_gid("badge")
    return t


def clock(ax, c, r=0.09, col=INK):
    ax.add_patch(plt.Circle(c, r, facecolor="white", edgecolor=col, linewidth=0.7, zorder=4))
    ax.plot([c[0], c[0]], [c[1], c[1] + 0.75 * r], color=col, linewidth=0.7, zorder=4.5)
    ax.plot([c[0], c[0] + 0.55 * r], [c[1], c[1] - 0.3 * r], color=col, linewidth=0.7, zorder=4.5)


def snowflake(ax, c, r=0.05, col=BLUE):
    for k in range(3):
        a = np.pi / 2 + k * np.pi / 3
        ax.plot([c[0] - r * np.cos(a), c[0] + r * np.cos(a)], [c[1] - r * np.sin(a), c[1] + r * np.sin(a)],
                color=col, linewidth=0.8, solid_capstyle="round", zorder=9)


def flat_text_strip(ax, x, y, w, h, fc, s, col="white"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor="none", zorder=3))
    if s:
        t = ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=5.2, color=col, zorder=8)
        t.set_gid("onstrip")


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
            elif t.get_gid() not in ("onphoto", "onstrip") and p.get_gid() != "badge":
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
    """Overview in the style of robotic-ultrasound system figures: real rig, one real episode on its clock,
    and the benchmark drawn with the frames it consumes. Red numbers mark the four contributions."""
    W, H = FULL, 2.62
    fig, ax = canvas(W, H)
    head = lambda x, s: text(ax, (x, H - 0.02), s, ha="left", va="top", size=6.8, weight="bold")

    # (a) recording: real third-person frame of the UR7e rig ------------------------------------------------
    rig = load("tpv_rig.png", crop=(70, 0, 400, 470))
    x0, y0, ph = 0.0, 0.06, 2.3
    pw, _ = photo(ax, rig, x0, y0, h=ph)
    sx, sy = pw / rig.shape[1], ph / rig.shape[0]
    P = lambda u, v: (x0 + u * sx, y0 + ph - v * sy)
    on_photo_label(ax, P(235, 28), "UR7e", P(200, 80), ha="left")
    on_photo_label(ax, P(8, 215), "wrist camera", P(105, 287), ha="left")
    on_photo_label(ax, P(8, 330), "linear probe", P(140, 340), ha="left")
    on_photo_label(ax, P(8, 448), "VATA 4-vein phantom", P(150, 400), ha="left")
    head(x0, "(a) Recording rig")

    # (b) one real episode on its clock -------------------------------------------------------------------------
    bx = pw + 0.16
    head(bx, "(b) One recorded episode")
    lab_w = 0.34                                   # row labels on the left
    tx0, tx1 = bx + lab_w, bx + lab_w + 2.25
    sig = pd.read_csv(SRC / "ep0_signals.csv")
    T = float(sig.t.max())
    X = lambda t: tx0 + (tx1 - tx0) * t / T
    frames = ((120, "no contact"), (375, "vein"), (472, "trunk"), (604, "two branches"), (750, "lifted"))
    tw = 0.41
    th = tw * 480 / 520
    ty = 1.66
    for k, (fi, cap) in enumerate(frames):
        cx_ = tx0 + tw / 2 + k * (tx1 - tx0 - tw) / 4
        photo(ax, load(f"us_ep0_f{fi}.png", crop=US_CROP, grey=True), cx_ - tw / 2, ty, w=tw)
        text(ax, (cx_, ty + th + 0.04), cap, va="bottom", size=5.6,
             col=GREEN if fi == 604 else INK, weight="bold" if fi == 604 else "normal")
        ax.plot([cx_, X(fi / 30)], [ty - 0.01, 1.47], color="#9a9a9a", linewidth=0.45, zorder=2)
    text(ax, (bx, ty + th / 2), "B-mode", ha="left", size=5.6)
    # contact force (real Fz, pressing is negative)
    fa = fig.add_axes([tx0 / W, 1.1 / H, (tx1 - tx0) / W, 0.36 / H])
    fa.plot(sig.t, -sig.fz, color=INK, linewidth=0.6)
    fa.set_xlim(0, T); fa.set_ylim(-0.5, 9); fa.set_xticks([]); fa.set_yticks([]); fa.patch.set_alpha(0)
    for sp_ in fa.spines.values():
        sp_.set_linewidth(0.4); sp_.set_color("#9a9a9a")
    text(ax, (bx, 1.28), "force", ha="left", size=5.6)
    # annotated phase and the branch-view label (both are per-frame annotations of the dataset)
    ph_ = sig.phase.fillna("lift")
    runs = (ph_ != ph_.shift()).cumsum()
    names = {"approach_and_contact": ("contact", "#8c8c8c"), "target_localisation": ("localise", "#6f97c2"), "sweep_scan": ("", "#3d6fa5"),
             "view_acquisition": ("view", GREEN), "lift": ("lift", "#c4c4c4")}
    for _, g in sig.assign(ph=ph_).groupby(runs):
        nm, c = names.get(g.ph.iloc[0], ("", "#bbbbbb"))
        x_a, x_b = X(g.t.iloc[0]), X(g.t.iloc[-1] + 1 / 30)
        flat_text_strip(ax, x_a, 0.93, x_b - x_a - 0.008, 0.12, c, nm,
                        col="white" if nm != "lift" else INK)
    text(ax, (bx, 0.99), "phase", ha="left", size=5.6)
    pos = sig.step.str.startswith("Keep both branches")
    ax.add_patch(Rectangle((tx0, 0.77), tx1 - tx0, 0.11, facecolor="#ededed", edgecolor="none", zorder=3))
    t_on, t_off = sig.t[pos].min(), sig.t[pos].max() + 1 / 30
    flat_text_strip(ax, X(t_on), 0.77, X(t_off) - X(t_on), 0.11, GREEN, "positive")
    text(ax, (bx, 0.825), "label", ha="left", size=5.6)
    # the clock: time-only control
    tt = np.linspace(0, T, 200)
    ramp = 0.44 + 0.26 / (1 + np.exp(-(tt - 17) / 2.5))     # schematic: a score that only reads the clock
    ax.plot(X(tt), ramp, color=INK, linewidth=0.8, linestyle=(0, (3, 1.5)), zorder=4)
    text(ax, (X(0.6), 0.64), "time-only score, sees no image", ha="left", size=5.6, col=MUTED)
    clock(ax, (bx + 0.09, 0.55), r=0.075)
    badge(ax, (bx + 0.26, 0.55), 2)
    ax.plot([tx0, tx1], [0.32, 0.32], color=INK, linewidth=0.6, zorder=4)
    for tk in (0, 10, 20):
        ax.plot([X(tk), X(tk)], [0.32, 0.28], color=INK, linewidth=0.6, zorder=4)
        text(ax, (X(tk), 0.25), f"{tk} s", va="top", size=5.4)

    # (c) benchmark ------------------------------------------------------------------------------------------------
    cx = tx1 + 0.22
    head(cx, "(c) Benchmark")
    cw = W - cx - 0.02
    # sessions: S1 one episode, S2 seven; train on one, test on the other
    sy0 = 1.99
    import re
    mac = (REPO / "paper" / "generated" / "macros.tex").read_text()
    n_ep = {k: int(re.search(r"\\newcommand\{\\%s\}\{(\d+)\}" % k, mac).group(1)) for k in ("nSOneEp", "nSTwoEp")}
    for k, (nm, n) in enumerate((("S1, day 1", n_ep["nSOneEp"]), ("S2, day 2", n_ep["nSTwoEp"]))):
        x = cx + k * (cw / 2 + 0.03)
        w = cw / 2 - 0.03
        box(ax, x, sy0, w, 0.44, fc="white", ec="#9a9a9a")
        text(ax, (x + 0.05, sy0 + 0.33), nm, ha="left", size=5.8, weight="bold")
        for j in range(n):
            ax.add_patch(Rectangle((x + 0.05 + j * 0.135, sy0 + 0.06), 0.11, 0.14, facecolor="#4a4a4a",
                                   edgecolor="none", zorder=3))
    text(ax, (cx + cw / 2, sy0 - 0.08), "episodes; train on one session, test on the other", size=5.6)
    badge(ax, (cx + cw - 0.08, sy0 + 0.33), 1)

    # detectors: image path and clock path into the same head
    ry = 1.38
    us = load("us_ep0_f604.png", crop=US_CROP, grey=True)
    photo(ax, us, cx, ry - 0.17, h=0.34)
    ex = cx + 0.48
    arrow(ax, (cx + 0.38, ry), (ex, ry))
    box(ax, ex, ry - 0.2, 0.78, 0.4, fc=BLUE_L, ec=BLUE)
    text(ax, (ex + 0.39, ry + 0.06), "GR00T-H", size=6.0, weight="bold", col=BLUE_D)
    text(ax, (ex + 0.39, ry - 0.1), "or a baseline", size=5.4)
    tag(ax, (ex + 0.26, ry + 0.3))
    badge(ax, (ex + 0.6, ry + 0.3), 3)
    hx = ex + 0.78 + 0.22
    box(ax, hx, ry - 0.5, 0.5, 0.7, fc="white", ec="#9a9a9a")
    text(ax, (hx + 0.25, ry - 0.15), "same\nlogistic\nhead", size=5.6)
    arrow(ax, (ex + 0.78, ry), (hx, ry))
    text(ax, (ex + 0.89, ry + 0.09), "$\\phi_t$", size=6.0)
    clock(ax, (cx + 0.19, ry - 0.42), r=0.075)
    arrow(ax, (cx + 0.29, ry - 0.42), (hx, ry - 0.42))
    text(ax, (ex + 0.39, ry - 0.34), "$t$ only", size=5.8)
    ox = hx + 0.5
    arrow(ax, (ox, ry - 0.15), (ox + 0.16, ry - 0.15))
    text(ax, (ox + 0.18, ry - 0.15), "$p_t$", ha="left", size=6.2)

    # evaluation: frame level and robot replay with the wrong-vein audit
    ey = 0.06
    fw = cw / 2 - 0.03
    box(ax, cx, ey, fw, 0.66, fc="white", ec="#9a9a9a")
    text(ax, (cx + 0.05, ey + 0.56), "Frame level", ha="left", size=5.8, weight="bold")
    text(ax, (cx + 0.05, ey + 0.42), "AUROC, image vs\nclock, episode CIs,\n$\\theta$ from train session",
         ha="left", va="top", size=5.4)
    rx = cx + fw + 0.06
    box(ax, rx, ey, fw, 0.66, fc="white", ec="#9a9a9a")
    text(ax, (rx + 0.05, ey + 0.56), "Robot replay", ha="left", size=5.8, weight="bold")
    wv = load("us_wrong_vein.png", crop=US_CROP, grey=True)
    ww, wh = photo(ax, wv, rx + 0.05, ey + 0.06, h=0.38)
    ax.plot([rx + 0.07, rx + 0.03 + ww], [ey + 0.08, ey + 0.42], color=RED, linewidth=1.0, zorder=6)
    ax.plot([rx + 0.07, rx + 0.03 + ww], [ey + 0.42, ey + 0.08], color=RED, linewidth=1.0, zorder=6)
    text(ax, (rx + ww + 0.1, ey + 0.3), "alarm on\nthe wrong\nvein?", ha="left", size=5.4)
    badge(ax, (rx + fw - 0.1, ey + 0.56), 4)
    arrow(ax, (ox + 0.08, ry - 0.24), (ox + 0.08, ey + 0.66), conn="arc3")
    save(fig, ax, "fig_system")


def fig_task():
    """The VATA 4-vein bifurcated phantom (own vector drawing, layout from the vendor's description) with the
    two short-axis planes of the task, and real B-mode frames from those planes and from the wrong vein."""
    W, H = COL, 2.62
    fig, ax = canvas(W, H)
    C, S = np.cos(np.pi / 6), np.sin(np.pi / 6)
    o, s = np.array([0.8, 2.19]), 0.28
    P = lambda x, y, z: o + s * (x * np.array([C, -S]) + y * np.array([C, S]) + z * np.array([0.0, 1.0]))
    L, Wd, D = 5.0, 2.8, 1.5                      # block length (along the veins), width, depth
    tan, tan_d = "#c99a6e", "#9c7048"
    face = lambda pts, fc, a, z: ax.add_patch(Polygon([P(*q) for q in pts], closed=True, facecolor=fc, alpha=a,
                                                      edgecolor=tan_d, linewidth=0.5, zorder=z))
    # back faces (bottom), then veins, then the visible faces translucent
    face([(0, 0, -D), (L, 0, -D), (L, Wd, -D), (0, Wd, -D)], mix(tan, 0.5), 1.0, 1)
    veins = [  # (y, depth z, radius, colour): superficial, wrong (mid, not bifurcated), target, deep
        (0.4, -0.2, 0.09, "#7f8fa0"), (0.95, -0.38, 0.15, "#8a4f9e"), (None, -0.62, 0.19, BLUE_D),
        (2.4, -1.0, 0.24, "#7f8fa0")]

    def tube(pts, r, col, z):
        xy = np.array([P(*q) for q in pts])
        lw = r * s * 72 * 2
        ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=lw, solid_capstyle="butt", zorder=z, alpha=0.95)
        ax.plot(xy[:, 0], xy[:, 1] + 0.18 * r * s, color=mix(col, 0.55), linewidth=lw * 0.3,
                solid_capstyle="butt", zorder=z + 0.01)

    fork = 2.3
    br = [(1.4, 0.13), (2.0, 0.13)]
    for y, z, r, col in sorted(veins, key=lambda v: v[1]):
        if y is None:
            tube([(0, 1.7, z), (fork, 1.7, z)], r, col, 1.2)
            for yb, rb in br:
                tube([(fork, 1.7, z), (fork + 0.7, yb, z), (L, yb, z)], rb, col, 1.2)
        else:
            tube([(0, y, z), (L, y, z)], r, col, 1.2)
    face([(0, 0, 0), (L, 0, 0), (L, Wd, 0), (0, Wd, 0)], tan, 0.3, 1.5)           # top skin
    face([(0, 0, 0), (L, 0, 0), (L, 0, -D), (0, 0, -D)], tan, 0.5, 1.6)           # long side
    face([(L, 0, 0), (L, Wd, 0), (L, Wd, -D), (L, 0, -D)], tan, 0.75, 1.6)        # end face
    # cross-sections on the end face
    for y, z, r, col in veins:
        for yy, rr in ([(y, r)] if y is not None else br):
            th_ = np.linspace(0, 2 * np.pi, 40)
            ax.add_patch(Polygon([P(L, yy + rr * np.cos(a), z + rr * np.sin(a)) for a in th_], closed=True,
                                 facecolor=col, edgecolor="none", zorder=1.7))
    # short-axis imaging planes under a linear probe footprint
    for xp, name, yc in ((1.1, "A", 1.7), (4.1, "B", 1.7)):
        y_a, y_b = yc - 0.7, yc + 0.7
        ax.add_patch(Polygon([P(xp, y_a, 0), P(xp, y_b, 0), P(xp, y_b, -1.15), P(xp, y_a, -1.15)], closed=True,
                             facecolor=mix(BLUE, 0.55), alpha=0.5, edgecolor=BLUE_D, linewidth=0.5, zorder=1.8))
        foot = np.array([P(xp, y_a, 0.02), P(xp, y_b, 0.02)])
        ax.plot(foot[:, 0], foot[:, 1], color=INK, linewidth=2.2, solid_capstyle="butt", zorder=1.9)
        q = P(xp, y_b, 0.02)
        t_ = ax.text(q[0] + 0.08, q[1] + 0.06, name, ha="center", va="center", fontsize=7, color=BLUE_D,
                     fontweight="bold", zorder=9,
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
        t_.set_gid("onstrip")
    # vein labels with leaders, outside the block
    def lead(target, xy, s_, col=INK):
        t = text(ax, xy, s_, ha="right", size=5.6, col=col)
        ln, = ax.plot([xy[0] + 0.03, target[0]], [xy[1], target[1]], color="#7a7a7a", linewidth=0.45, zorder=7)
        ln.set_gid("leader")
        d, = ax.plot(*target, marker="o", markersize=1.5, color=INK, zorder=7)
        d.set_gid("leader")
    lead(P(0, 1.7, -0.62), (0.72, 2.47), "target vein\n(bifurcates)", col=BLUE_D)
    lead(P(0, 0.95, -0.38), (0.72, 2.28), "wrong vein", col="#8a4f9e")
    lead(P(0, 0.4, -0.2), (0.72, 2.1), "superficial")
    lead(P(0, 2.4, -1.0), (0.72, 1.88), "deep")
    text(ax, (W - 0.02, H - 0.04), "VATA 4-vein phantom (drawn)", ha="right", va="top", size=5.6, col=MUTED)

    # real frames: A trunk, B branches, C wrong vein, and the phantom seen by the wrist camera
    tiles = (("us_trunk.png", "A", "trunk\nnegative", True), ("us_branches.png", "B", "both branches\npositive", True),
             ("us_wrong_vein.png", "C", "wrong vein\nnegative", True), ("wrist.png", "", "real phantom,\nwrist view", False))
    tw, gap = 0.8, 0.043
    for k, (f, nm, lab, grey) in enumerate(tiles):
        img = load(f, crop=US_CROP if grey else (60, 40, 600, 480), grey=grey)
        x = k * (tw + gap)
        w, h = photo(ax, img, x, 0.27, w=tw)
        if nm:
            on = ax.text(x + 0.04, 0.27 + h - 0.04, nm, ha="left", va="top", fontsize=7, color="white",
                         fontweight="bold", zorder=9)
            on.set_gid("onphoto")
        text(ax, (x + w / 2, 0.235), lab, va="top", size=5.6, col=GREEN if nm == "B" else INK)
    save(fig, ax, "fig_task")


def fig_groot():
    """GR00T-H drawn the way the GR00T N1 paper draws it (inputs, System 2 VLM with image and text tokens,
    System 1 DiT action head), with our detection probe added and the unused action path greyed out."""
    W, H = FULL, 1.86
    fig, ax = canvas(W, H)
    GREY_T = "#9a9a9a"
    # inputs
    text(ax, (0.02, H - 0.03), "Image observation", ha="left", va="top", size=6.0, weight="bold")
    ax.add_patch(Rectangle((0.02, 1.0), 0.48, 0.44, fill=False, edgecolor="#333333", linewidth=0.5, zorder=3.5))
    on = ax.text(0.26, 1.22, "wrist slot:\nblack", ha="center", va="center", fontsize=5.4, color="white", zorder=9)
    on.set_gid("onphoto")
    ax.imshow(np.zeros((2, 2)), extent=[0.02, 0.5, 1.0, 1.44], cmap="gray", zorder=2.9)
    us = load("us_branches.png", crop=US_CROP, grey=True)
    photo(ax, us, 0.56, 1.0, h=0.44)
    text(ax, (0.02, 0.86), "Language instruction", ha="left", va="center", size=6.0, weight="bold")
    box(ax, 0.02, 0.5, 1.02, 0.26, fc="white", ec="#9a9a9a")
    text(ax, (0.53, 0.63), "\u201cKeep both branches\nof vein in view.\u201d", size=5.6)
    text(ax, (0.02, 0.36), "Robot state", ha="left", va="center", size=6.0, weight="bold", col=GREY_T)
    box(ax, 0.02, 0.06, 1.02, 0.2, fc="white", ec=GREY_L, ls=(0, (3, 2)))
    text(ax, (0.53, 0.16), "to the action head only", size=5.6, col=GREY_T)

    # System 2: the vision-language backbone
    s2x, s2w = 1.24, 3.66
    box(ax, s2x, 0.36, s2w, 1.46, fc="#f5f7fa", ec="#7d8aa6", r=0.06)
    text(ax, (s2x + 0.06, 1.71), "System 2: vision-language model (Cosmos-Reason2-2B)", ha="left", size=6.0,
         weight="bold", col="#45526e")
    box(ax, s2x + 0.12, 0.98, 0.78, 0.42, fc=BLUE_L, ec=BLUE)
    text(ax, (s2x + 0.51, 1.19), "vision\nencoder", size=5.8)
    tag(ax, (s2x + 0.51, 1.47))
    box(ax, s2x + 0.12, 0.47, 0.78, 0.36, fc="white", ec="#9a9a9a")
    text(ax, (s2x + 0.51, 0.65), "text\ntokenizer", size=5.8)
    arrow(ax, (1.04, 1.22), (s2x + 0.12, 1.19))
    arrow(ax, (1.04, 0.63), (s2x + 0.12, 0.65))
    # tokens
    tx = s2x + 1.06
    groups = (("wrist", 4, "#3a3a3a"), ("ultrasound", 4, BLUE), ("text", 3, GREY_L))
    x = tx
    centers = {}
    for nm, n, col in groups:
        xs_ = x
        for _ in range(n):
            ax.add_patch(Rectangle((x, 0.98), 0.1, 0.15, facecolor=col, edgecolor="#333333", linewidth=0.4,
                                   zorder=3))
            x += 0.125
        centers[nm] = (xs_ + x - 0.025) / 2
        text(ax, (centers[nm], 0.9), nm, va="top", size=5.4, col=BLUE_D if col == BLUE else INK)
        x += 0.05
    arrow(ax, (s2x + 0.9, 1.19), (tx - 0.02, 1.08))
    ax.plot([s2x + 0.9, centers["text"]], [0.65, 0.65], color=INK, linewidth=0.7, zorder=5)
    arrow(ax, (centers["text"], 0.65), (centers["text"], 0.96))
    text(ax, (tx + 0.02, 1.3), "64 tokens per image", ha="left", size=5.4, col=MUTED)
    lx = x + 0.06
    box(ax, lx, 0.98, 0.74, 0.42, fc="#e7e9ef", ec="#7d8aa6")
    text(ax, (lx + 0.37, 1.19), "LLM, 16\nlayers, causal", size=5.8)
    tag(ax, (lx + 0.37, 1.47), "LoRA Q,K,V,O")
    arrow(ax, (x - 0.04, 1.06), (lx, 1.06))
    snowflake(ax, (tx + 0.06, 0.47), r=0.055)
    text(ax, (tx + 0.16, 0.47), "frozen regime: no LoRA", ha="left", size=5.4, col=BLUE)

    # System 1: the action head, not used
    s1x = s2x + s2w + 0.16
    box(ax, s1x, 1.0, 0.94, 0.8, fc="white", ec=GREY_L, ls=(0, (3, 2)), r=0.06)
    text(ax, (s1x + 0.47, 1.55), "System 1: DiT\naction head", size=5.8, col=GREY_T)
    text(ax, (s1x + 0.47, 1.14), "not used", size=5.6, col=GREY_T)
    ax.add_patch(FancyArrowPatch((lx + 0.74, 1.3), (s1x, 1.3), arrowstyle="-|>", mutation_scale=5.5, color=GREY_L,
                                 linewidth=0.7, zorder=5, linestyle=(0, (3, 2))))

    # ours: the detection probe on the ultrasound states
    ox = s1x
    box(ax, ox, 0.06, W - ox - 0.02, 0.8, fc=mix(RED, 0.92), ec=RED, ls=(0, (4, 2)), r=0.06)
    text(ax, (ox + 0.06, 0.76), "Ours: branch-view probe", ha="left", size=6.0, weight="bold", col=RED)
    box(ax, ox + 0.08, 0.17, 0.62, 0.46, fc="white", ec="#9a9a9a")
    text(ax, (ox + 0.39, 0.4), "mean over\n64 ultra-\nsound states", size=5.5)
    box(ax, ox + 0.92, 0.17, 0.52, 0.46, fc="white", ec="#9a9a9a")
    text(ax, (ox + 1.18, 0.4), "logistic\nhead", size=5.6)
    arrow(ax, (ox + 0.7, 0.4), (ox + 0.92, 0.4))
    text(ax, (ox + 0.81, 0.5), "$\\phi_t$", size=5.8)
    arrow(ax, (ox + 1.44, 0.4), (ox + 1.56, 0.4))
    text(ax, (ox + 1.58, 0.4), "$p_t$", ha="left", size=6.2)
    ax.plot([lx + 0.37, lx + 0.37], [0.98, 0.25], color=RED, linewidth=0.8, zorder=5)
    arrow(ax, (lx + 0.37, 0.25), (ox + 0.08, 0.25), col=RED, lw=0.8)
    text(ax, (lx + 0.31, 0.47), "ultrasound states only", ha="right", size=5.4, col=RED)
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
