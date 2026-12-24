#!/usr/bin/env python
"""Schematic figures of the paper (no result numbers), built around real frames of the recorded data.

    python scripts/extract_figure_frames.py --root /path/to/OpenH-V2_Sample   # once; writes paper/figures/source/
    python scripts/make_architecture_figures.py
-> paper/figures/fig_system.pdf   the complete system: UR7e capture, recorded streams, split, encoders, head, evaluation
   paper/figures/fig_task.pdf     the clinical task: short-axis planes across the venous bifurcation + real B-mode
   paper/figures/fig_groot.pdf    how the GR00T-H feature is taken (wrist slot blank, LoRA, mean over ultrasound tokens)
   paper/figures/fig_rule.pdf     the detection rule

Style: flat boxes and arrows, one meaning per colour, text >= 6.5 pt. Every photo and B-mode frame is real
(paper/figures/source/, see extract_figure_frames.py). Each figure is checked before it is saved: no text may touch
another text, a box edge, a line or a photo unless it is placed inside that box or marked as a label on a photo.
"""
from __future__ import annotations

import json
import re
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
    "font.family": "Linux Biolinum O", "font.size": 7, "mathtext.fontset": "custom",
    "mathtext.rm": "Linux Biolinum O", "mathtext.it": "Linux Biolinum O:italic", "mathtext.bf": "Linux Biolinum O:bold",
    "pdf.fonttype": 42, "axes.linewidth": 0.5,
})

INK, MUTED = "#222222", "#5c5c5c"
BLUE, BLUE_D, BLUE_L = "#3d6fa5", "#24476e", "#e3ebf4"
GREY_L, BOX = "#d6d6d6", "#f2f2f2"
RED = "#b8352b"
GREEN = "#2f6b3d"
# one meaning per colour, shared with fig_teaser / fig_confound: teal = target view (positive),
# orange = wrong vein, purple = clock (time-only control), blue = image models, grey = neutral
POS, WRONG, CLOCK, LIFT = "#2a9d8f", "#e76f51", "#6a3d9a", "#c8c8c8"
NEUT = "#4d4d4d"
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


def text(ax, xy, s, ha="center", va="center", size=7, col=INK, weight="normal", gid=None, **kw):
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
    """A label inside a photo, on a dark chip; the white leader starts at the chip edge nearest the target."""
    t = ax.text(xy[0], xy[1], s, ha=ha, va="center", fontsize=6.5, color="white", zorder=9,
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.05", facecolor=(0, 0, 0, 0.66), edgecolor="none"))
    t.set_gid("onphoto")
    fig = ax.figure
    fig.canvas.draw()
    bb = t.get_bbox_patch().get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    cands = [(bb.x1, (bb.y0 + bb.y1) / 2), (bb.x0, (bb.y0 + bb.y1) / 2), ((bb.x0 + bb.x1) / 2, bb.y1),
             ((bb.x0 + bb.x1) / 2, bb.y0)]
    st = min(cands, key=lambda c: (c[0] - target[0]) ** 2 + (c[1] - target[1]) ** 2)
    ln, = ax.plot([st[0], target[0]], [st[1], target[1]], color="white", linewidth=0.6, zorder=8.5)
    ln.set_gid("leader")
    d, = ax.plot(*target, marker="o", markersize=1.8, color="white", zorder=8.6)
    d.set_gid("leader")


def tag(ax, xy, s="LoRA"):
    t = ax.text(xy[0], xy[1], s, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.04", facecolor=NEUT, edgecolor="none"))
    t.set_gid("tag")
    return t


def load(name, crop=None, grey=False):
    im = Image.open(SRC / name).convert("L" if grey else "RGB")
    if crop:
        im = im.crop(crop)
    return np.asarray(im)


def badge(ax, xy, n):
    """Numbered marker of a contribution (grey disc, white digit); the caption says what each number is."""
    t = ax.text(xy[0], xy[1], str(n), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold",
                zorder=9, bbox=dict(boxstyle="circle,pad=0.16", facecolor=NEUT, edgecolor="none"))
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
        t = ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=6.5, color=col, zorder=8)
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
US_CROP = (40, 0, 470, 480)       # drop the reverberation band on the right of the 640 x 480 B-mode frame
US_W = US_CROP[2] - US_CROP[0]


RES = REPO / "results"
EP = 0            # sample episode 0 == pilot episode 0 (session S2), a test episode of the S1->S2 split
SPLIT = "s1_to_s2"


def _scores(method):
    d = pd.read_parquet(RES / "scores" / f"{method}__branch_view__{SPLIT}__seed0.parquet")
    theta = json.loads((RES / "calibration" / f"{method}__branch_view__{SPLIT}__seed0.json").read_text())["theta"]
    auroc = json.loads((RES / "metrics" / f"{method}__branch_view__{SPLIT}__seed0.json").read_text())["auroc"]
    return d[d.episode == EP].sort_values("t"), theta, auroc


def _macro(name):
    mac = (REPO / "paper" / "generated" / "macros.tex").read_text()
    v = re.search(r"\\newcommand\{\\%s\}\{(\w+)\}" % name, mac).group(1)
    words = "zero one two three four five six seven eight nine ten".split()      # small counts are written as words
    return int(v) if v.isdigit() else words.index(v)


PHASE_NAME = {"probe_lifted": ("probe lifted", LIFT, INK), "wrong_vein": ("wrong vein", WRONG, "white"),
              "slide_across": ("slide across", "#e2e2e2", INK), "scan_along": ("scan along", "#cfdcea", INK),
              "follow_branches": ("follow", mix(POS, 0.45), INK), "both_branches": ("both", POS, "white")}


def _text_clashes(fig, name):
    """Plain-axes figures: no two texts (labels, tick labels, titles) may overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ts = [t for a in fig.axes for t in (a.texts + ((a.get_xticklabels() + a.get_yticklabels()) if a.axison else [])
                                          + [a.title, a.xaxis.label])
          if t.get_visible() and t.get_text().strip()] + [t for t in fig.texts if t.get_text().strip()]
    bbs = [t.get_window_extent(r) for t in ts]
    bad = [f"'{ts[i].get_text()[:24]}' x '{ts[j].get_text()[:24]}'" for i in range(len(ts))
           for j in range(i + 1, len(ts)) if bbs[i].overlaps(bbs[j])]
    if bad:
        fig.savefig(FIG / f"{name}_FAILED.png", dpi=200)
        raise SystemExit(f"{name}: " + "; ".join(bad))


def trapezoid(ax, x, y, w, h, shrink=0.28, fc=BLUE_L, ec=BLUE):
    """Encoder drawn the usual way: wide at the input side (left), narrow at the output side."""
    p = Polygon([(x, y), (x + w, y + shrink * h), (x + w, y + h - shrink * h), (x, y + h)], closed=True,
                facecolor=fc, edgecolor=ec, linewidth=0.7, zorder=2)
    p.set_gid("container")
    ax.add_patch(p)


def feature(ax, x, yc, n=7, cw=0.07, ch=0.075, col=BLUE):
    """A feature vector as a column of cells with graded shades."""
    for i in range(n):
        ax.add_patch(Rectangle((x, yc - n * ch / 2 + i * ch), cw, ch, facecolor=mix(col, 0.15 + 0.7 * ((i * 37) % n) / n),
                               edgecolor="white", linewidth=0.5, zorder=3))


def sigma(ax, c, r=0.13, col=INK):
    ax.add_patch(plt.Circle(c, r, facecolor="white", edgecolor=col, linewidth=0.8, zorder=3))
    xs = np.linspace(-0.7, 0.7, 30)
    ax.plot(c[0] + xs * r, c[1] + (1 / (1 + np.exp(-xs * 7)) - 0.5) * 1.1 * r, color=col, linewidth=0.8, zorder=4)


def fig_system():
    """System architecture in the usual left-to-right style: robot recording -> inputs at time t -> GR00T-H
    backbone -> pooled feature -> logistic head -> threshold set on the training session -> detection; a parallel
    lane feeds elapsed time alone to the same kind of head (the time-only control). No plots."""
    W, H = FULL, 2.45
    fig, ax = canvas(W, H)
    yi, yc = 1.62, 0.22                      # image lane, clock lane

    # robot recording (real photo)
    rig = load("tpv_rig.png", crop=(100, 0, 370, 470))
    ph = 2.3
    pw, _ = photo(ax, rig, 0.0, 0.08, h=ph)
    sx, sy = pw / rig.shape[1], ph / rig.shape[0]
    P = lambda u, v: (u * sx, 0.08 + ph - v * sy)
    for (u, v), s_ in (((150, 40), "UR7e"), ((22, 300), "probe"), ((20, 445), "VATA phantom")):
        t_ = ax.text(*P(u, v), s_, ha="left", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=9)
        t_.set_gid("onphoto")

    # inputs at time t
    ix = pw + 0.28
    iw = 0.56
    ih = iw * 480 / US_W
    ax.imshow(np.zeros((2, 2)), extent=[ix, ix + iw, yi + 0.06, yi + 0.06 + 0.42], cmap="gray", vmin=0, vmax=1,
              zorder=3)
    ax.add_patch(Rectangle((ix, yi + 0.06), iw, 0.42, fill=False, edgecolor="#333333", linewidth=0.5, zorder=3.5))
    t_ = ax.text(ix + iw / 2, yi + 0.27, "wrist:\nblack", ha="center", va="center", fontsize=6.5, color="white", zorder=9)
    t_.set_gid("onphoto")
    photo(ax, load("us_ep0_f604.png", crop=US_CROP, grey=True), ix, yi - 0.06 - ih, w=iw)
    text(ax, (ix + iw / 2, yi + 0.62), "frame $t$", size=6.5, col=MUTED)
    arrow(ax, (pw + 0.04, yi), (ix - 0.04, yi))

    # GR00T-H backbone group
    gx, gw = ix + iw + 0.22, 1.98
    box(ax, gx, yi - 1.04, gw, 1.74, fc="white", ec="#7d8aa6", ls=(0, (3, 2)), r=0.06)
    text(ax, (gx + 0.07, yi + 0.58), "GR00T-H backbone", ha="left", size=7, weight="bold", col="#45526e")
    vx = gx + 0.12
    trapezoid(ax, vx, yi - 0.42, 0.52, 0.84)
    text(ax, (vx + 0.24, yi + 0.1), "vision\nencoder", size=6.5, col=BLUE_D)
    text(ax, (vx + 0.24, yi - 0.14), "24 layers", size=6.5, col=BLUE_D)
    arrow(ax, (ix + iw, yi + 0.27), (vx, yi + 0.2))
    arrow(ax, (ix + iw, yi - 0.06 - ih / 2), (vx, yi - 0.2))
    tx_ = vx + 0.62
    for j in range(5):                                                    # W, W, U, U, T tokens
        ax.add_patch(Rectangle((tx_, yi + 0.3 - j * 0.15), 0.1, 0.1,
                               facecolor="#3a3a3a" if j < 2 else (BLUE if j < 4 else "#c8c8c8"),
                               edgecolor="#333333", linewidth=0.4, zorder=3))
    # task prompt -> tokenizer -> T token (under the encoder)
    text(ax, (ix + iw / 2, yi - 0.86), "“scan vein 2 with the\nultrasound probe”", size=6.5, col=MUTED)
    arrow(ax, (ix + iw + 0.1, yi - 0.86), (tx_ + 0.05, yi - 0.86), col="#8a8a8a")
    arrow(ax, (tx_ + 0.05, yi - 0.86), (tx_ + 0.05, yi - 0.36), col="#8a8a8a")
    arrow(ax, (vx + 0.52, yi), (tx_ - 0.02, yi))
    lx = tx_ + 0.2
    box(ax, lx, yi - 0.46, 0.52, 0.92, fc="#e7e9ef", ec="#7d8aa6")
    text(ax, (lx + 0.26, yi + 0.16), "language\nmodel", size=7, weight="bold")
    text(ax, (lx + 0.26, yi - 0.14), "16 layers", size=6.5)
    arrow(ax, (tx_ + 0.12, yi), (lx, yi))
    mx_ = lx + 0.62
    text(ax, (mx_ + 0.16, yi + 0.5), "mean of\ntokens", size=6.5, col=MUTED)
    feature(ax, mx_ + 0.12, yi)
    arrow(ax, (lx + 0.52, yi), (mx_ + 0.1, yi))
    text(ax, (gx + gw / 2 + 0.3, yi - 0.66), "frozen, or LoRA on both", size=6.5, col=MUTED)

    # head, threshold, output (image lane)
    fx = gx + gw
    text(ax, (fx + 0.13, yi + 0.12), "$\\phi_t$", size=7)
    hx = fx + 0.48
    arrow(ax, (fx, yi), (hx - 0.13, yi))
    sigma(ax, (hx, yi))
    text(ax, (hx, yi - 0.24), "logistic\nclassifier", va="top", size=6.5)
    rx = hx + 0.42
    arrow(ax, (hx + 0.13, yi), (rx, yi))
    text(ax, (hx + 0.27, yi + 0.12), "$p_t$", size=7)

    # clock lane
    clock(ax, (ix + 0.12, yc), r=0.11, col=CLOCK)
    text(ax, (ix + 0.3, yc), "elapsed time $t$ only", ha="left", size=6.5, col=CLOCK)
    arrow(ax, (ix + 1.22, yc), (hx - 0.13, yc), col=CLOCK)
    text(ax, (gx + gw / 2 + 0.35, yc + 0.12), "time-only baseline: no image", size=6.5, col=CLOCK)
    sigma(ax, (hx, yc), col=CLOCK)
    arrow(ax, (hx + 0.13, yc), (rx, yc), col=CLOCK)
    text(ax, (hx + 0.27, yc + 0.12), "$p_t$", size=7, col=CLOCK)

    # threshold block spanning both lanes
    rw = 0.78
    box(ax, rx, yc - 0.22, rw, yi - yc + 0.44, fc="white", ec="#9a9a9a")
    text(ax, (rx + rw / 2, (yi + yc) / 2 + 0.2), "$p_t \\geq \\theta$", size=7)
    text(ax, (rx + rw / 2, (yi + yc) / 2 - 0.12), "$\\theta$ set on\nthe training\nsession", size=6.5)

    # output
    ox = rx + rw + 0.22
    ow = W - ox - 0.02
    arrow(ax, (rx + rw, yi), (ox, yi))
    us = load("us_ep0_f604.png", crop=US_CROP, grey=True)
    oh = ow * 480 / US_W * 0.62
    ax.imshow(us[60:360], extent=[ox, ox + ow, yi - oh / 2, yi + oh / 2], cmap="gray", zorder=3, aspect="auto")
    ax.add_patch(Rectangle((ox, yi - oh / 2), ow, oh, fill=False, edgecolor=POS, linewidth=1.3, zorder=3.6))
    text(ax, (ox + ow / 2, yi + oh / 2 + 0.1), "branch view", size=7, weight="bold", col=POS)
    text(ax, (ox + ow / 2, yi - oh / 2 - 0.1), "detected at $t$", size=6.5)
    arrow(ax, (rx + rw, yc), (ox, yc), col=CLOCK)
    text(ax, (ox + 0.02, yc), "tested in the\nsame way", ha="left", size=6.5, col=CLOCK)

    # session split, top right
    sx0 = rx
    text(ax, (sx0, H - 0.1), "train on S1", ha="left", size=6.5)
    for j in range(_macro("nSOneEp")):
        ax.add_patch(Rectangle((sx0 + 0.6 + j * 0.09, H - 0.15), 0.07, 0.1, facecolor="#7a7a7a", edgecolor="none",
                               zorder=3))
    text(ax, (sx0, H - 0.3), "test on S2", ha="left", size=6.5)
    for j in range(_macro("nSTwoEp")):
        ax.add_patch(Rectangle((sx0 + 0.56 + j * 0.09, H - 0.35), 0.07, 0.1, facecolor="#bdbdbd", edgecolor="none",
                               zorder=3))
    text(ax, (sx0 + 1.32, H - 0.2), "and the\nreverse", ha="left", size=6.5, col=MUTED)
    save(fig, ax, "fig_system")


def fig_task():
    """The VATA 4-vein phantom as a plan view (the Y fork) and a depth section at plane B, then real B-mode
    frames under the three probe footprints A, B, C. Depths from the vendor description; layout not to scale."""
    W, H = COL, 2.86
    fig, ax = canvas(W, H)
    # plan view: x along the veins (0..150 mm), y across (0..100 mm)
    px0, py0, k = 0.02, 1.6, 0.0112
    Q = lambda x, y: (px0 + x * k, py0 + y * k)
    box(ax, px0, py0, 150 * k, 100 * k, fc=mix(TISSUE, 0.2), ec="#b59a78", r=0.03)
    tgt = INK
    lw = lambda d: d * k * 72               # diameter (mm) -> linewidth (pt)
    veins = [  # (y mm, diameter mm, depth mm, label above (+1) or below (-1))
        (12, 2.5, 4, 1), (32, 5, 7.5, 1), (84, 6, 20, 1)]
    for y, dia, dep, side in veins:
        xy = np.array([Q(0, y), Q(150, y)])
        ax.plot(xy[:, 0], xy[:, 1], color="#8a8a8a", linewidth=lw(dia), solid_capstyle="butt", zorder=3)
        text(ax, Q(3, y + side * (dia / 2 + 6)), f"{dep:g} mm deep", ha="left", size=6.5)
    trunk = np.array([Q(0, 56), Q(78, 56)])
    ax.plot(trunk[:, 0], trunk[:, 1], color=tgt, linewidth=lw(7), solid_capstyle="butt", zorder=3)
    for yb in (52.5, 59.5):
        xy = np.array([Q(78, 56), Q(96, yb), Q(150, yb)])
        ax.plot(xy[:, 0], xy[:, 1], color=tgt, linewidth=lw(4), solid_capstyle="butt", zorder=3.1)
    text(ax, Q(3, 66.5), "12 mm deep", ha="left", size=6.5, col=tgt, weight="bold")
    # probe footprints (40 mm aperture, transverse to the vein); letters beside the upper end
    for x, ya, yb, nm in ((62, 36, 76, "A"), (128, 36, 76, "B"), (104, 67, 96, "C")):
        xy = np.array([Q(x, ya), Q(x, yb)])
        ax.plot(xy[:, 0], xy[:, 1], color=INK, linewidth=2.6, solid_capstyle="butt", zorder=5)
        ly = 44 if nm != "C" else 94
        lx = x + 7 if nm != "C" else x + 8
        t_ = ax.text(*Q(lx, ly), nm, ha="center", va="center", fontsize=7, color=INK, fontweight="bold", zorder=9)
        t_.set_gid("onstrip")
    text(ax, (px0 + 75 * k, py0 + 100 * k + 0.08), "plan view: vein depths, probe at A, B, C", size=6.5, col=MUTED)

    # depth section at plane B: depth to scale, lateral spacing schematic
    sx0, sw_ = 1.84, 1.46
    dz = 0.031                                     # in per mm of depth
    top = py0 + 100 * k
    D = lambda d: top - d * dz
    box(ax, sx0, D(30), sw_, 30 * dz, fc=mix(TISSUE, 0.2), ec="#b59a78", r=0.0)
    for xr, dep, dia, col in ((0.12, 4, 2.5, "#8a8a8a"), (0.3, 7.5, 5, "#8a8a8a"), (0.53, 12, 4, tgt),
                              (0.68, 12, 4, tgt), (0.88, 20, 6, "#8a8a8a")):
        ax.add_patch(plt.Circle((sx0 + xr * sw_, D(dep)), dia / 2 * dz, facecolor=col, edgecolor="none", zorder=3))
    for d_ in (0, 10, 20, 30):
        ax.plot([sx0 - 0.04, sx0], [D(d_), D(d_)], color=INK, linewidth=0.5, zorder=4)
    text(ax, (sx0 + sw_ / 2, top + 0.08), "section at B, depth 0–30 mm", size=6.5, col=MUTED)

    # real frames under A, B, C with lumen markers
    tiles = (("us_trunk.png", "A", "main vein, one lumen\nnegative", [(237, 128)], INK),
             ("us_branches.png", "B", "both branches\npositive", [(245, 128), (360, 128)], POS),
             ("us_wrong_vein.png", "C", "another vein\nnot in the task", [(310, 200)], WRONG))
    tw, gap = (W - 0.08) / 3, 0.04
    for i, (f, nm, lab_, tips, col) in enumerate(tiles):
        img = load(f, crop=US_CROP, grey=True)
        x = i * (tw + gap)
        w, h = photo(ax, img, x, 0.3, w=tw)
        if col != INK:
            ax.add_patch(Rectangle((x, 0.3), w, h, fill=False, edgecolor=col, linewidth=1.4, zorder=3.6))
        for u, v in tips:
            cxp, cyp = x + (u + 20 - US_CROP[0]) / US_W * w, 0.3 + h - v / 480 * h
            ax.add_patch(Polygon([(cxp - 0.035, cyp + 0.07), (cxp + 0.035, cyp + 0.07), (cxp, cyp + 0.015)],
                                 closed=True, facecolor="white", edgecolor="none", zorder=6))
        on = ax.text(x + 0.05, 0.3 + h - 0.05, nm, ha="left", va="top", fontsize=7.5, color="white",
                     fontweight="bold", zorder=9)
        on.set_gid("onphoto")
        text(ax, (x + w / 2, 0.26), lab_, va="top", size=7, col=col)
    save(fig, ax, "fig_task")


def fig_groot():
    """Column-width view of how the GR00T-H feature is read: token sequence, causal attention mask, and the mean
    over the language-model states of the ultrasound tokens. The action head is not drawn (caption)."""
    W, H = COL, 2.3
    fig, ax = canvas(W, H)
    # inputs (bottom)
    ax.imshow(np.zeros((2, 2)), extent=[0.04, 0.46, 0.06, 0.45], cmap="gray", vmin=0, vmax=1, zorder=3)
    ax.add_patch(Rectangle((0.04, 0.06), 0.42, 0.39, fill=False, edgecolor="#333333", linewidth=0.5, zorder=3.5))
    t_ = ax.text(0.25, 0.255, "wrist:\nblack", ha="center", va="center", fontsize=6.5, color="white", zorder=9)
    t_.set_gid("onphoto")
    photo(ax, load("us_branches.png", crop=US_CROP, grey=True), 0.52, 0.06, h=0.39)
    box(ax, 1.0, 0.06, 1.1, 0.39, fc="white", ec="#9a9a9a")
    text(ax, (1.55, 0.255), "\u201cscan vein 2 with the\nultrasound probe\u201d", size=6.5)
    # vision encoder and tokenizer
    box(ax, 0.04, 0.53, 0.9, 0.28, fc=BLUE_L, ec=BLUE)
    text(ax, (0.34, 0.67), "vision\nencoder", col=BLUE_D)
    tag(ax, (0.76, 0.67))
    box(ax, 1.0, 0.53, 1.1, 0.28, fc="white", ec="#9a9a9a")
    text(ax, (1.55, 0.67), "tokenizer")
    for xa in (0.25, 0.73, 1.55):
        arrow(ax, (xa, 0.45), (xa, 0.53))
    # token row and output-state row
    groups = (("W", 0.1, "#3a3a3a"), ("U", 0.52, BLUE), ("T", 1.18, GREY_L))
    sq, pitch = 0.08, 0.1
    xs = {}
    for g, x0_, col in groups:
        n = 4 if g != "T" else 6
        xs[g] = (x0_, x0_ + (n - 1) * pitch + sq)
        for j in range(n):
            ax.add_patch(Rectangle((x0_ + j * pitch, 0.9), sq, sq, facecolor=col, edgecolor="#333333",
                                   linewidth=0.4, zorder=3))
            hl = g == "U"
            ax.add_patch(Rectangle((x0_ + j * pitch, 1.62), sq, sq, facecolor=BLUE if hl else "#eeeeee",
                                   edgecolor="#333333", linewidth=0.4, zorder=3))
    for xa in (0.25, 0.73, 1.55):
        arrow(ax, (xa, 0.81), (xa, 0.9))
    text(ax, (2.15, 0.94), "tokens", ha="left", size=6.5, col=MUTED)
    text(ax, (2.15, 1.66), "states", ha="left", size=6.5, col=MUTED)
    box(ax, 0.04, 1.08, 2.06, 0.44, fc="#e7e9ef", ec="#7d8aa6")
    text(ax, (0.12, 1.37), "language model, 16 layers", ha="left")
    text(ax, (0.12, 1.2), "causal attention", ha="left", size=6.5, col=MUTED)
    tag(ax, (1.66, 1.3), "LoRA on Q,K,V,O")
    for xa in (0.25, 0.73, 1.55):
        arrow(ax, (xa, 0.98), (xa, 1.08))
        arrow(ax, (xa, 1.52), (xa, 1.62))
    # bracket over the ultrasound states -> mean -> head
    ua, ub = xs["U"]
    ax.plot([ua, ua, ub, ub], [1.75, 1.79, 1.79, 1.75], color=BLUE_D, linewidth=0.7, zorder=4)
    arrow(ax, ((ua + ub) / 2, 1.79), ((ua + ub) / 2, 1.92), col=BLUE_D)
    box(ax, 0.04, 1.92, 2.06, 0.34, fc="white", ec=BLUE)
    text(ax, (1.07, 2.09), "mean of the U states $\\rightarrow\\phi_t\\rightarrow$ logistic head",
         size=6.5)
    # causal mask: rows = query block, cols = key block
    mx, my, c = 2.7, 1.12, 0.19
    order = ("W", "U", "T")
    for i, qn in enumerate(order):
        for j, kn in enumerate(order):
            on_ = j <= i
            fc = (BLUE if qn == "U" else "#9a9a9a") if on_ else "white"
            ax.add_patch(Rectangle((mx + j * c, my + (2 - i) * c), c, c, facecolor=fc, edgecolor="#555555",
                                   linewidth=0.5, zorder=3))
        text(ax, (mx - 0.07, my + (2 - i) * c + c / 2), qn, ha="right", size=6.5)
        text(ax, (mx + i * c + c / 2, my + 3 * c + 0.07), qn, size=6.5)
    text(ax, (mx + 1.5 * c, my - 0.08), "attention mask\n(by block)", va="top", size=6.5, col=MUTED)
    text(ax, (mx + 1.5 * c, my - 0.36), "U sees W, not T", va="top", size=6.5, col=BLUE_D)
    text(ax, (mx + 1.5 * c, my - 0.5), "a real W would\nleak probe\nposition", va="top", size=6.5, col=MUTED)
    save(fig, ax, "fig_groot")


def fig_rule():
    fig = plt.figure(figsize=(COL, 1.25))
    ax = fig.add_axes([0.07, 0.24, 0.86, 0.62])
    t = np.linspace(0, 10, 400)
    kt = [0, 1, 2, 2.4, 2.7, 3.2, 4.5, 5.4, 6.5, 7.5, 8, 10]
    kp = [0.1, 0.15, 0.68, 0.62, 0.66, 0.3, 0.25, 0.7, 0.8, 0.65, 0.3, 0.2]
    p = np.convolve(np.pad(np.interp(t, kt, kp), 12, mode="edge"), np.ones(25) / 25, "valid")
    theta = 0.55
    ax.axvspan(5.2, 7.6, color=mix(POS, 0.8), lw=0, zorder=0)
    ax.text(6.4, 1.04, "human view window", ha="center", va="bottom", fontsize=6.5, color=POS)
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
        col = POS if true else WRONG
        ax.axvline(t[i], color=col, linewidth=1.0, zorder=4)
        ax.text(t[i], -0.08, "true detection" if true else "false detection", ha="center", va="top", fontsize=6.5,
                color=col)
        if not true:
            ax.axvspan(t[i], t[i] + 1.0, color=GREY_L, alpha=0.7, lw=0, zorder=1)
            ax.text(t[i] + 0.5, 1.04, "1 s refractory", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([0, 1])
    ax.set_ylabel("$p_t$", rotation=0, labelpad=6, va="center")
    ax.text(10.0, -0.08, "time", ha="right", va="top", fontsize=6.5)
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


def fig_episode():
    """Results figure: one held-out pilot episode (S2 ep 0) on a shared time axis. Phase and label strips, then the
    real scores of the time-only control and of LoRA GR00T-H, each with its training-session threshold."""
    lab = pd.read_parquet(REPO / "data" / "labels" / "frames.parquet")
    lab = lab[(lab.episode == EP) & (lab.session == lab.session.max())].sort_values("t")
    T = float(lab.t.max()) + 1 / 30
    fig = plt.figure(figsize=(COL, 2.05))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.16, 0.16, 1, 1], hspace=0.28, left=0.27, right=0.8, top=0.97,
                          bottom=0.15)
    axs = [fig.add_subplot(gs[i]) for i in range(4)]
    pos_phase = ["follow_branches", "both_branches"]
    win = lab[lab.phase.isin(pos_phase)].t
    w0, w1 = win.min(), win.max() + 1 / 30

    def strip(a, segs, name):
        a.set_xlim(0, T); a.set_ylim(0, 1); a.set_axis_off()
        for t0, t1, fc, s_, tc in segs:
            a.add_patch(Rectangle((t0, 0), t1 - t0, 1, facecolor=fc, edgecolor="white", linewidth=0.8))
            if s_ and t1 - t0 > 2.5:
                a.text((t0 + t1) / 2, 0.5, s_, ha="center", va="center", fontsize=6.5, color=tc)
        a.text(-0.03, 0.5, name, transform=a.transAxes, ha="right", va="center", fontsize=7, color=INK)

    runs = (lab.phase != lab.phase.shift()).cumsum()
    strip(axs[0], [(g.t.iloc[0], g.t.iloc[-1] + 1 / 30, *PHASE_NAME[g.phase.iloc[0]][1:2],
                    PHASE_NAME[g.phase.iloc[0]][0], PHASE_NAME[g.phase.iloc[0]][2]) for _, g in lab.groupby(runs)],
          "phase")
    task = lab[lab.branch_task]
    pos = task.phase.isin(pos_phase)
    strip(axs[1], [(g.t.iloc[0], g.t.iloc[-1] + 1 / 30, POS if p_ else "#e4e4e4", "pos." if p_ else "negative",
                    "white" if p_ else INK)
                   for _, g in task.groupby((pos != pos.shift()).cumsum()) for p_ in [bool(g.phase.isin(pos_phase).iloc[0])]],
          "label")

    def auc(y, sc):
        r = sc.rank(); n1 = int(y.sum()); n0 = len(y) - n1
        return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    for a, (meth, col, nm) in zip(axs[2:], (("time_only_elapsed", CLOCK, "time-only\ncontrol"),
                                            ("groot_lora", BLUE, "LoRA\nGR00T-H"))):
        d, theta, auroc = _scores(meth)
        a.set_xlim(0, T)
        a.axvspan(w0, w1, color=mix(POS, 0.82), lw=0, zorder=0)
        a.plot(d.t, d.score, color=col, linewidth=0.9)
        a.axhline(theta, color=col, linewidth=0.6, linestyle=(0, (3, 2)))
        lo, hi = min(d.score.min(), theta), max(d.score.max(), theta)
        a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        a.set_yticks([theta]); a.set_yticklabels(["$\\theta$"])
        a.tick_params(labelsize=6.5, width=0.5, length=2, pad=1.5, colors=INK)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_linewidth(0.5)
        a.text(-0.2, 0.5, nm, transform=a.transAxes, ha="right", va="center", fontsize=7, color=col,
               fontweight="bold")
        a.text(1.02, 0.62, f"{auc(d.label, d.score):.2f}", transform=a.transAxes, ha="left", va="center",
               fontsize=7, color=col)
        a.text(1.02, 0.3, "ep. AUROC", transform=a.transAxes, ha="left", va="center", fontsize=6.5, color=MUTED)
    axs[2].set_xticks([])
    axs[2].spines["bottom"].set_visible(False)
    axs[3].set_xticks([0, 10, 20, 30][: 3 + (T >= 30)])
    axs[3].set_xlabel("time in episode (s)", fontsize=7, labelpad=1.5)
    _text_clashes(fig, "fig_episode")
    fig.savefig(FIG / "fig_episode.pdf")
    fig.savefig(FIG / "fig_episode.png", dpi=220)
    plt.close(fig)
    (FIG / "fig_episode_FAILED.png").unlink(missing_ok=True)
    print("wrote", FIG / "fig_episode.pdf")


if __name__ == "__main__":
    for f in ("tpv_rig.png", "wrist.png", "us_trunk.png", "us_branches.png", "ep0_signals.csv"):
        if not (SRC / f).exists():
            raise SystemExit(f"missing {SRC / f}: run scripts/extract_figure_frames.py --root <OpenH-V2_Sample>")
    fig_system()
    fig_task()
    fig_groot()
    fig_rule()
    fig_episode()
