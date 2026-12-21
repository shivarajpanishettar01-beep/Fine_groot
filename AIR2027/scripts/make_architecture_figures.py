#!/usr/bin/env python
"""Schematic figures of the paper (no result numbers), drawn in 2.5D (isometric) and saved as PDF.

    python scripts/make_architecture_figures.py
-> paper/figures/fig_architecture.pdf   complete system: UR7e capture -> recordings -> split -> encoders -> head -> evaluation
   paper/figures/fig_task.pdf           the clinical task: short-axis planes across a venous bifurcation
   paper/figures/fig_groot.pdf          how the GR00T-H feature is taken (wrist slot blank, LoRA, mean pool)
   paper/figures/fig_rule.pdf           the detection rule

Every robot is drawn as a UR7e-style six-joint arm. Every figure is checked before it is saved: no text may touch
another text, a shape or a line (leader lines excepted), otherwise the script stops and names the clash.
The one real B-mode frame (the 'both branches' panel of fig_teaser, episode 4) is read from the image embedded in
paper/figures/fig_teaser.pdf, so this script needs neither the data SSD nor results/frames/.

Palette, used the same way in every figure:
  blue = ultrasound stream and the encoders (what changes between rows)     grey = fixed, shared parts
  red  = LoRA adapters                                                      near-black = wrist-camera stream
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"
COL, FULL = 3.33, 7.0  # ACM sigconf column / text width, inches

plt.rcParams.update({
    "font.family": "Linux Biolinum O", "font.size": 7, "mathtext.fontset": "custom",
    "mathtext.rm": "Linux Biolinum O", "mathtext.it": "Linux Biolinum O:italic", "mathtext.bf": "Linux Biolinum O:bold",
    "pdf.fonttype": 42, "axes.linewidth": 0.5,
})

BLUE, BLUE_D = "#3d6fa5", "#24476e"
GREY, GREY_L, GREY_D = "#a3a3a3", "#d6d6d6", "#555555"
INK = "#2b2b2b"
RED = "#c0392b"
TISSUE = "#ead9c0"
WRIST = "#3a3a3a"
UR_BODY, UR_CAP = "#e4e6e8", "#7f9db9"   # light grey links, blue-grey joint caps (UR style)
FT = "#d98c3a"
BG = "#f3f4f6"

C, S = np.cos(np.pi / 6), np.sin(np.pi / 6)
VX, VY, VZ = np.array([C, -S]), np.array([C, S]), np.array([0.0, 1.0])  # screen vectors of the iso axes
VIEW = np.array([1.0, -1.0, 1.0]) / np.sqrt(3)                           # towards the viewer


def mix(c, w):
    """Blend colour c with white; w = share of white."""
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * w)


def shade(c, k):
    """Darken colour c by factor k (0 = unchanged)."""
    return tuple(np.array(to_rgb(c)) * (1 - k))


def hull(pts):
    pts = sorted(map(tuple, pts))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


class Iso:
    """Isometric drawing on a matplotlib axis; o = screen origin, s = scale."""

    def __init__(self, ax, ox=0.0, oy=0.0, s=1.0):
        self.ax, self.o, self.s = ax, np.array([ox, oy], float), s

    def at(self, ox, oy):
        self.o = np.array([ox, oy], float)
        return self

    def p(self, x, y, z):
        return self.o + self.s * (x * VX + y * VY + z * VZ)

    def box(self, x, y, z, a, b, c, col, z_order=2, lw=0.45, top=None):
        P = self.p
        faces = [([P(x, y, z), P(x + a, y, z), P(x + a, y, z + c), P(x, y, z + c)], mix(col, 0.28)),
                 ([P(x + a, y, z), P(x + a, y + b, z), P(x + a, y + b, z + c), P(x + a, y, z + c)], col),
                 ([P(x, y, z + c), P(x + a, y, z + c), P(x + a, y + b, z + c), P(x, y + b, z + c)],
                  top if top is not None else mix(col, 0.6))]
        for pts, fc in faces:
            self.ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor="#333333", linewidth=lw,
                                      joinstyle="round", zorder=z_order))

    def cyl(self, p0, p1, r, col, cap=None, z_order=2, lw=0.45):
        """Cylinder between 3D points p0 and p1 with radius r; visible end cap drawn in cap colour."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a = (p1 - p0) / np.linalg.norm(p1 - p0)
        ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(a, ref); u /= np.linalg.norm(u)
        v = np.cross(a, u)
        th = np.linspace(0, 2 * np.pi, 60)
        ring = lambda c: [c + r * (np.cos(t) * u + np.sin(t) * v) for t in th]
        r0, r1 = [self.p(*q) for q in ring(p0)], [self.p(*q) for q in ring(p1)]
        self.ax.add_patch(Polygon(hull(r0 + r1), closed=True, facecolor=col, edgecolor="#333333", linewidth=lw,
                                  zorder=z_order))
        for ends, n in ((r0, -a), (r1, a)):
            if np.dot(n, VIEW) > 1e-6:
                self.ax.add_patch(Polygon(ends, closed=True, facecolor=cap or mix(col, 0.45), edgecolor="#333333",
                                          linewidth=lw, zorder=z_order + 0.001))

    def image_face(self, img, x, y, z, b, c, z_order=3):
        """Paint img on the plane x = const, spanning y..y+b and z..z+c."""
        o = self.p(x, y, z)
        m = np.array([[VY[0] * b * self.s, 0.0, o[0]], [VY[1] * b * self.s, c * self.s, o[1]], [0, 0, 1]])
        self.ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=[0, 1, 0, 1], origin="upper",
                       interpolation="bilinear", transform=Affine2D(m) + self.ax.transData, zorder=z_order,
                       clip_on=False)
        pts = [self.p(x, y, z), self.p(x, y + b, z), self.p(x, y + b, z + c), self.p(x, y, z + c)]
        self.ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor="#333333", linewidth=0.45,
                                  zorder=z_order + 0.01))

    def slab(self, img, b, c, t=0.08, col="#555555", z_order=3):
        """A thin image tile at the origin: thickness t along x, the image on its front-right face."""
        self.box(0, 0, 0, t, b, c, col, z_order=z_order)
        self.image_face(img, t, 0, 0, b, c, z_order=z_order + 0.02)

    def poly(self, pts3, **kw):
        self.ax.add_patch(Polygon([self.p(*q) for q in pts3], closed=True, **kw))

    def line(self, pts3, **kw):
        xy = np.array([self.p(*q) for q in pts3])
        self.ax.plot(xy[:, 0], xy[:, 1], **kw)


# --------------------------------------------------------------------------------------------- 2D helpers
def canvas(w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def arrow(ax, a, b, col=INK, lw=0.8, ms=6, z=5, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, linewidth=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, linestyle=ls))


def text(ax, xy, s, ha="center", va="center", size=6.5, col=INK, weight="normal", style="normal", z=8):
    return ax.text(xy[0], xy[1], s, ha=ha, va=va, fontsize=size, color=col, fontweight=weight, fontstyle=style,
                   zorder=z, linespacing=1.18)


def leader(ax, frm, to, col="#8a8a8a"):
    ln, = ax.plot([frm[0], to[0]], [frm[1], to[1]], color=col, linewidth=0.4, zorder=7)
    ln.set_gid("leader")
    dot, = ax.plot(*to, marker="o", markersize=1.5, color=col, zorder=7)
    dot.set_gid("leader")


def tag(ax, xy, s="LoRA"):
    return ax.text(xy[0], xy[1], s, ha="center", va="center", fontsize=5.6, color="white", fontweight="bold",
                   zorder=9, bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.15", facecolor=RED, edgecolor="none"))


def band(ax, x0, x1, y0, y1, title):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25", facecolor=BG,
                       edgecolor="none", zorder=0)
    p.set_gid("bg")
    ax.add_patch(p)
    text(ax, (x0 + 0.25, y1 - 0.3), title, ha="left", va="top", size=6.8, weight="bold")


def check_no_overlap(fig, ax, name):
    """Stop if any text touches another text, a shape or a plotted line (backgrounds and leader lines excepted)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(rend)
        if t.get_bbox_patch() is not None:
            bb = t.get_bbox_patch().get_window_extent(rend)
        boxes.append(bb.expanded(1.0, 1.0).padded(0.6))
    bad = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                bad.append(f"text '{texts[i].get_text()[:30]}' x text '{texts[j].get_text()[:30]}'")
    for i, t in enumerate(texts):
        for p in ax.patches:
            if p.get_gid() == "bg":
                continue
            path = p.get_path() if isinstance(p, FancyArrowPatch) else p.get_path().transformed(p.get_transform())
            if path.intersects_bbox(boxes[i], filled=p.get_fill() and not isinstance(p, FancyArrowPatch)):
                bad.append(f"text '{t.get_text()[:30]}' x shape {type(p).__name__}")
                break
        for ln in ax.lines:
            if ln.get_gid() == "leader":
                continue
            path = ln.get_path().transformed(ln.get_transform())
            if path.intersects_bbox(boxes[i], filled=False):
                bad.append(f"text '{t.get_text()[:30]}' x line")
                break
        for im in ax.images:
            if im.get_window_extent(rend).overlaps(boxes[i]):
                bad.append(f"text '{t.get_text()[:30]}' x image")
                break
    bands = [p.get_window_extent(rend) for p in ax.patches if p.get_gid() == "bg"]
    if bands:
        for t, bb in zip(texts, boxes):
            if not any(b.x0 <= bb.x0 + 1 and bb.x1 - 1 <= b.x1 and b.y0 <= bb.y0 + 1 and bb.y1 - 1 <= b.y1
                       for b in bands):
                bad.append(f"text '{t.get_text()[:30]}' leaves its panel")
    if bad:
        fig.savefig(FIG / f"{name}.png", dpi=220)
        raise SystemExit(f"{name}: text overlaps\n  " + "\n  ".join(bad))


def save(fig, ax, name):
    check_no_overlap(fig, ax, name)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)  # preview only (gitignored)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


# --------------------------------------------------------------------------------------------- image material
def real_bmode() -> np.ndarray:
    """The 'both branches' frame of fig_teaser (episode 4), as a grey array in [0, 1]."""
    import pypdf
    from PIL import Image
    imgs = list(pypdf.PdfReader(str(FIG / "fig_teaser.pdf")).pages[0].images)
    if len(imgs) != 5:
        raise RuntimeError(f"expected 5 embedded frames in fig_teaser.pdf, found {len(imgs)}")
    a = np.asarray(Image.open(io.BytesIO(imgs[4].data)).convert("L"), dtype=float) / 255.0
    n = min(a.shape)
    return a[:n, :n]


def speckle(n=160, seed=3, level=0.24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.rayleigh(1.0, (n, n))
    k = np.ones(3) / 3
    for _ in range(2):
        a = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, a)
        a = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, a)
    return np.clip(level + 0.15 * (a - a.mean()) / a.std(), 0, 1)


def trace_tile(n=96) -> np.ndarray:
    """A small force-trace picture for the force/torque tile."""
    img = np.ones((n, n)) * 0.97
    x = np.arange(n)
    y = (0.55 * n + 0.18 * n * np.tanh((x - 0.3 * n) / 6) * -1 + 3 * np.sin(x / 4)).astype(int)
    for dx in (-1, 0, 1):
        img[np.clip(y + dx, 0, n - 1), x] = 0.15
    return img


def short_axis(ax, x0, y0, w, n_lumens, seed):
    """Sketch of a short-axis B-mode image: speckle, anechoic lumen(s) with an echogenic wall, back wall."""
    ax.imshow(speckle(seed=seed), cmap="gray", vmin=0, vmax=1, extent=[x0, x0 + w, y0, y0 + w], zorder=3,
              interpolation="bilinear")
    ax.add_patch(Rectangle((x0, y0 + 0.13 * w), w, 0.03 * w, facecolor="#dddddd", edgecolor="none", zorder=3.2))
    cx = [x0 + 0.5 * w] if n_lumens == 1 else [x0 + 0.32 * w, x0 + 0.68 * w]
    for c in cx:
        ax.add_patch(Ellipse((c, y0 + 0.56 * w), 0.25 * w, 0.21 * w, facecolor="#0b0b0b", edgecolor="#cfcfcf",
                             linewidth=0.9, zorder=3.4))
    ax.add_patch(Rectangle((x0, y0), w, w, fill=False, edgecolor="#333333", linewidth=0.5, zorder=3.5))


# --------------------------------------------------------------------------------------------- UR7e rig
def ur7e_rig(g: Iso, probe_x=1.75, probe_y=1.85, with_labels=None):
    """Table, vascular phantom with its veins, and a UR7e-style arm holding the linear probe in short-axis contact.

    Returns screen points of the parts, for leader lines."""
    g.box(-0.2, -0.2, -0.15, 5.0, 5.75, 0.15, GREY_L, z_order=1)                       # table
    g.box(0.0, 0.0, 0.0, 4.6, 3.5, 1.0, TISSUE, z_order=1.2)                           # phantom
    for yv in (0.6, 3.0):                                                              # non-bifurcated veins
        g.line([(0.15, yv, 1.0), (4.45, yv, 1.0)], color="#93a8bf", linewidth=2.0, solid_capstyle="round",
               zorder=1.4)
    for seg in ([(0.15, 1.85, 1.0), (2.6, 1.85, 1.0)], [(2.6, 1.85, 1.0), (4.45, 1.35, 1.0)],
                [(2.6, 1.85, 1.0), (4.45, 2.35, 1.0)]):                                # bifurcated vein
        g.line(seg, color=BLUE, linewidth=2.4, solid_capstyle="round", zorder=1.5)

    bx, by = 2.4, 4.75                                                                 # UR7e base, behind the phantom
    g.cyl((bx, by, 0.0), (bx, by, 0.35), 0.55, UR_BODY, cap=UR_BODY, z_order=2.0)     # base plate
    g.cyl((bx, by, 0.35), (bx, by, 0.95), 0.40, UR_BODY, cap=UR_CAP, z_order=2.05)    # J1 base joint
    g.cyl((bx - 0.45, by, 1.2), (bx + 0.45, by, 1.2), 0.38, UR_BODY, cap=UR_CAP, z_order=2.1)   # J2 shoulder
    g.cyl((bx + 0.3, by, 1.2), (bx + 0.3, by - 1.2, 3.05), 0.24, UR_BODY, z_order=2.15)          # upper arm
    g.cyl((bx - 0.1, by - 1.2, 3.05), (bx + 0.7, by - 1.2, 3.05), 0.32, UR_BODY, cap=UR_CAP, z_order=2.2)  # J3 elbow
    g.cyl((probe_x + 0.25, by - 1.2, 3.05), (probe_x + 0.25, probe_y, 2.75), 0.2, UR_BODY, z_order=2.25)  # forearm
    g.cyl((probe_x - 0.05, probe_y, 2.75), (probe_x + 0.55, probe_y, 2.75), 0.24, UR_BODY, cap=UR_CAP,
          z_order=2.3)                                                                 # J4 wrist 1
    g.cyl((probe_x, probe_y, 2.75), (probe_x, probe_y, 2.2), 0.22, UR_BODY, cap=UR_CAP, z_order=2.35)  # J5/J6
    g.cyl((probe_x, probe_y, 2.2), (probe_x, probe_y, 2.05), 0.25, FT, cap=mix(FT, 0.4), z_order=2.4)   # F/T sensor
    g.box(probe_x - 0.15, probe_y - 0.4, 1.0, 0.3, 0.8, 1.05, "#f4f4f4", z_order=2.45)  # linear probe across the vein
    g.box(probe_x - 0.65, probe_y - 0.2, 2.15, 0.35, 0.4, 0.28, WRIST, z_order=2.5)   # wrist camera
    return dict(arm=g.p(bx + 0.3, by - 0.6, 2.1), camera=g.p(probe_x - 0.65, probe_y - 0.0, 2.3),
                ft=g.p(probe_x - 0.2, probe_y, 2.12), probe=g.p(probe_x - 0.15, probe_y, 1.45),
                vein=g.p(3.8, 2.1, 1.0), veins=g.p(3.9, 0.6, 1.0), phantom=g.p(4.6, 0.6, 0.5))


# --------------------------------------------------------------------------------------------- figures
def fig_architecture(us):
    fig, ax = canvas(FULL, 2.75, (0, 29.0), (-0.2, 11.2))
    H0, H1 = 0.0, 11.0
    stages = [(0.0, 6.6, "1  Capture"), (6.85, 10.9, "2  Recordings"), (11.15, 14.1, "3  Session split"),
              (14.35, 20.3, "4  Encoders (one per row)"), (20.55, 23.5, "5  Detector"),
              (23.75, 29.0, "6  Evaluation")]
    for x0, x1, t in stages:
        band(ax, x0, x1, H0, H1, t)

    # 1 capture: UR7e rig -------------------------------------------------------------------------------------
    g = Iso(ax, ox=0.55, oy=3.35, s=0.62)
    pts = ur7e_rig(g)
    text(ax, (4.55, 9.0), "UR7e arm", ha="left", weight="bold", size=6.4)
    leader(ax, (5.2, 8.7), tuple(pts["arm"]))
    text(ax, (0.3, 9.0), "wrist camera", ha="left", size=6.0)
    leader(ax, (1.0, 8.7), tuple(pts["camera"]))
    text(ax, (0.3, 8.1), "F/T sensor", ha="left", size=6.0)
    leader(ax, (0.75, 7.8), tuple(pts["ft"]))
    text(ax, (0.3, 7.2), "linear probe", ha="left", size=6.0)
    leader(ax, (0.6, 6.9), tuple(pts["probe"]))
    text(ax, (3.3, 1.15), "vascular-access phantom with\na bifurcated vein (short-axis scan)", size=6.0)

    # 2 recordings ---------------------------------------------------------------------------------------------
    rows = [(us, "B-mode\n30 fps", None), (np.zeros((8, 8)) + 0.12, "wrist\ncamera", WRIST),
            (trace_tile(), "force /\ntorque", None)]
    for k, (img, lab, col) in enumerate(rows):
        y = 7.15 - 2.25 * k
        Iso(ax, 7.25, y, 1.0).slab(img, 1.35, 1.35, col=col or "#555555")
        text(ax, (9.35, y + 1.0), lab, ha="left", size=6.2)
    text(ax, (8.9, 1.25), "per-frame step text\n$\\rightarrow$ 6 scan phases", size=6.0, col=GREY_D)

    # 3 session split ------------------------------------------------------------------------------------------
    for k, (name, col, role) in enumerate((("S1", "#8c8c8c", "train"), ("S2", GREY_L, "test"))):
        y = 6.2 - 3.4 * k
        g = Iso(ax, 11.75, y, 1.0)
        for j in range(3):
            g.at(11.5 + 0.25 * j, y + 0.0).box(0, 0, 0, 0.1, 0.75, 1.15, col, z_order=3 + 0.01 * j)
        text(ax, (13.15, y + 1.2), name, ha="left", weight="bold", size=6.8)
        text(ax, (13.15, y + 0.6), role, ha="left", size=6.0, col=GREY_D)
    text(ax, (12.65, 4.95), "and reversed", size=5.8, col=GREY_D)
    text(ax, (12.65, 0.95), "no episode on\nboth sides", size=5.8, col=GREY_D)

    # 4 encoders -----------------------------------------------------------------------------------------------
    enc = [("GR00T-H", None, True), ("frozen", BLUE, False), ("LoRA (ours)", BLUE, False),
           ("full fine-tune", BLUE, False), ("action FT (neg. ctrl.)", BLUE, False),
           ("ACT encoder", mix(BLUE, 0.3), True), ("Diffusion Policy enc.", mix(BLUE, 0.3), True),
           ("raw-pixel CNN, pixels", mix(BLUE, 0.55), True), ("BIFURC-like (classical)", mix(BLUE, 0.55), True)]
    y = 9.35
    for name, col, top in enc:
        if col is None:
            text(ax, (14.75, y), name, ha="left", weight="bold", size=6.4)
        else:
            Iso(ax, 15.0 if not top else 14.75, y - 0.32, 0.42).box(0, 0, 0, 0.7, 0.7, 0.7, col, z_order=3)
            if name == "LoRA (ours)":
                text(ax, (15.95, y), "LoRA", ha="left", size=6.2, weight="bold", col=BLUE_D)
                text(ax, (16.9, y), "(ours)", ha="left", size=6.2, col=BLUE_D)
            else:
                text(ax, (15.95 if not top else 15.7, y), name, ha="left", size=6.2)
        y -= 0.86
    ax.plot([14.6, 20.05], [y + 0.45, y + 0.45], color=GREY, linewidth=0.5, linestyle=(0, (2, 2)), zorder=2)
    Iso(ax, 14.75, y - 0.55, 0.42).box(0, 0, 0, 0.7, 0.7, 0.7, GREY, z_order=3)
    text(ax, (15.7, y - 0.2), "time-only control", ha="left", size=6.2, weight="bold")
    text(ax, (15.7, y - 0.85), "elapsed time, no image", ha="left", size=5.8, col=GREY_D)

    # 5 shared detector ----------------------------------------------------------------------------------------
    Iso(ax, 21.25, 7.0, 0.62).box(0, 0, 0, 1.0, 1.0, 1.0, GREY, z_order=3)
    text(ax, (22.0, 6.2), "shared\nlogistic head", va="top", size=6.0)
    Iso(ax, 21.25, 3.0, 0.62).box(0, 0, 0, 1.0, 1.0, 1.0, GREY, z_order=3)
    text(ax, (22.0, 2.2), "$\\theta$ fixed on the\ntraining session,\n1 s refractory", va="top", size=6.0)
    arrow(ax, (22.0, 5.05), (22.0, 4.45))
    text(ax, (22.3, 4.75), "$p_t$", ha="left", size=6.2)

    # 6 evaluation ---------------------------------------------------------------------------------------------
    cards = [(7.0, "Frame level", "AUROC, AUPRC, ECE\nsensitivity at $\\theta$\nepisode bootstrap CI\npaired permutation test"),
             (2.4, "Robot-level replay", "detection success\nwrong-vein false positives\nFP/min, time to detection")]
    for y, head, body in cards:
        Iso(ax, 24.15, y + 0.75, 0.4).box(0, 0, 0, 0.8, 0.8, 0.8, mix(BLUE, 0.45) if head[0] == "F" else GREY,
                                         z_order=3)
        text(ax, (25.15, y + 1.85), head, ha="left", weight="bold", size=6.4)
        text(ax, (25.15, y + 1.45), body, ha="left", va="top", size=5.9)

    # flow arrows between stages (in the gaps)
    yA = 5.6
    arrow(ax, (6.3, yA), (7.1, yA))
    arrow(ax, (10.6, yA), (11.45, yA))
    arrow(ax, (14.0, yA), (14.55, yA))
    arrow(ax, (20.0, 7.6), (21.15, 7.6))
    text(ax, (20.95, 8.1), "$\\phi_t$", size=6.2)
    arrow(ax, (23.2, 3.6), (24.0, 7.9))
    arrow(ax, (23.2, 3.4), (24.0, 3.3))
    save(fig, ax, "fig_architecture")


def fig_task():
    fig, ax = canvas(COL, 1.75, (0, 13.4), (-0.4, 6.6))
    h = Iso(ax, ox=0.35, oy=2.2, s=0.5)
    h.box(-0.3, -0.4, -0.12, 7.0, 3.7, 0.12, mix(TISSUE, 0.25), z_order=1)
    trunk = [(0.0, 1.45, 0.7), (3.0, 1.45, 0.7)]
    br1, br2 = [(3.0, 1.45, 0.7), (6.4, 0.25, 0.7)], [(3.0, 1.45, 0.7), (6.4, 2.65, 0.7)]
    for seg in (br2, trunk, br1):
        h.line(seg, color=BLUE_D, linewidth=6.2, solid_capstyle="round", zorder=2)
        h.line(seg, color=mix(BLUE, 0.3), linewidth=4.0, solid_capstyle="round", zorder=2.1)
    for xp, name in ((1.5, "A"), (5.0, "B")):
        h.poly([(xp, -0.3, 0.0), (xp, 3.2, 0.0), (xp, 3.2, 1.8), (xp, -0.3, 1.8)],
               facecolor=mix(BLUE, 0.6), alpha=0.35, edgecolor=BLUE_D, linewidth=0.5, zorder=2.5)
        h.box(xp - 0.14, 1.0, 1.8, 0.28, 0.9, 0.5, "#f4f4f4", z_order=2.6)
        q = h.p(xp, -0.3, 0.0)
        text(ax, (q[0] - 0.05, q[1] - 0.45), name, size=7.2, weight="bold", col=BLUE_D)
    text(ax, (1.0, 5.6), "short-axis imaging planes\nacross a venous bifurcation", ha="left", size=6.0,
         col=GREY_D)
    w = 2.3
    for i, (n, name, lab) in enumerate(((1, "A", "trunk: one lumen\nnegative"),
                                        (2, "B", "branches: two\nseparate lumens\npositive"))):
        x0 = 8.15 + i * 2.6
        short_axis(ax, x0, 3.3, w, n, seed=11 + i)
        text(ax, (x0 + w / 2, 3.0), lab, va="top", size=5.9)
        text(ax, (x0 + w / 2, 3.3 + w + 0.3), name, size=7.2, weight="bold", col=BLUE_D)
    save(fig, ax, "fig_task")


def fig_groot(us):
    fig, ax = canvas(FULL, 1.9, (0, 29.0), (-0.3, 7.6))
    g = Iso(ax, s=1.0)
    g.at(0.4, 3.9).slab(np.zeros((8, 8)), 1.3, 1.3, col=WRIST)
    text(ax, (1.0, 7.1), "wrist slot:\nblack frame", size=6.2)
    g.at(0.4, 0.9).slab(us, 1.3, 1.3)
    text(ax, (1.0, 0.25), "B-mode frame", size=6.2)

    for k in range(6):                                                                 # vision encoder
        g.at(3.6 + 0.27 * k, 2.0).box(0, 0, 0, 0.12, 1.3, 1.7, mix(BLUE, 0.35), z_order=3 + 0.01 * k)
    text(ax, (4.95, 1.2), "vision encoder\n24 blocks, shared", size=6.0)
    tag(ax, (4.95, 6.0))
    arrow(ax, (2.05, 4.85), (3.45, 3.9))
    arrow(ax, (2.05, 2.15), (3.45, 3.0))

    # token sequence laid out left to right in screen space
    x = 7.85
    spans = {}
    for name, n, col in (("wrist", 4, WRIST), ("ultrasound", 4, BLUE), ("text", 3, GREY_L)):
        x_start = x
        for _ in range(n):
            g.at(x, 3.0).box(0, 0, 0, 0.42, 0.42, 0.42, col, z_order=3)
            x += 0.82
        spans[name] = (x_start, x - 0.2)
        x += 0.35
    for name, lab, col in (("wrist", "64 wrist\ntokens", INK), ("ultrasound", "64 ultrasound\ntokens", BLUE_D),
                           ("text", "instruction\n(text)", INK)):
        a, b = spans[name]
        text(ax, ((a + b) / 2 + 0.2, 2.25), lab, va="top", size=6.0, col=col)
    arrow(ax, (6.45, 3.5), (7.7, 3.5))
    text(ax, (12.2, 5.65), "image tokens precede the text: under causal attention\nthe prompt cannot change the ultrasound tokens",
         size=5.9, col=GREY_D)

    for k in range(16):                                                                # language model
        g.at(18.2 + 0.2 * k, 1.85).box(0, 0, 0, 0.09, 1.3, 2.0, "#7d8aa6", z_order=3 + 0.01 * k)
    text(ax, (20.35, 1.05), "language model\n16 layers, causal", size=6.0)
    tag(ax, (20.35, 6.55), "LoRA on Q, K, V, O")
    arrow(ax, (16.75, 3.5), (18.05, 3.5))

    for k in range(7):                                                                 # pooled ultrasound feature
        g.at(25.6, 2.1 + 0.2 * k).box(0, 0, 0, 0.2, 0.2, 0.2, BLUE if k % 2 else mix(BLUE, 0.3), z_order=3)
    arrow(ax, (23.0, 3.5), (25.4, 3.5))
    text(ax, (24.2, 4.25), "mean of the\nultrasound\nhidden states", va="bottom", size=5.9)
    text(ax, (25.95, 1.4), "$\\phi_t\\in\\mathbb{R}^{2048}$", size=6.6, col=BLUE_D)
    text(ax, (25.95, 0.75), "to the shared head", size=5.9)
    ab = Rectangle((26.75, 5.0), 2.15, 1.45, fill=False, edgecolor=GREY, linewidth=0.6, linestyle=(0, (3, 2)),
                   zorder=3)
    ax.add_patch(ab)
    text(ax, (27.82, 5.72), "action head\n(not used)", size=6.0, col="#8a8a8a")
    save(fig, ax, "fig_groot")


def fig_rule():
    fig = plt.figure(figsize=(COL, 1.25))
    ax = fig.add_axes([0.07, 0.24, 0.86, 0.62])
    t = np.linspace(0, 10, 400)
    kt = [0, 1, 2, 2.4, 2.7, 3.2, 4.5, 5.4, 6.5, 7.5, 8, 10]
    kp = [0.1, 0.15, 0.68, 0.62, 0.66, 0.3, 0.25, 0.7, 0.8, 0.65, 0.3, 0.2]
    p = np.convolve(np.pad(np.interp(t, kt, kp), 12, mode="edge"), np.ones(25) / 25, "valid")
    theta = 0.55
    ax.axvspan(5.2, 7.6, color=mix("#3a8a4f", 0.75), lw=0, zorder=0)
    ax.text(6.4, 1.04, "human view window", ha="center", va="bottom", fontsize=6.2, color="#2f6b3d")
    ax.plot(t, p, color=BLUE_D, linewidth=1.1, zorder=3)
    ax.axhline(theta, color=INK, linewidth=0.6, linestyle=(0, (4, 2)), zorder=2)
    ax.text(10.12, theta, "$\\theta$", va="center", fontsize=7)
    up = np.flatnonzero((p[1:] >= theta) & (p[:-1] < theta)) + 1
    last = -9.0
    for i in up:
        if t[i] - last < 1.0:
            continue
        last = t[i]
        true = abs(t[i] - 5.2) <= 1.0
        col = "#2f6b3d" if true else RED
        ax.axvline(t[i], color=col, linewidth=1.0, zorder=4)
        ax.text(t[i], -0.08, "true detection" if true else "false detection", ha="center", va="top", fontsize=6.0,
                color=col)
        if not true:
            ax.axvspan(t[i], t[i] + 1.0, color=GREY_L, alpha=0.7, lw=0, zorder=1)
            ax.text(t[i] + 0.5, 1.04, "1 s refractory", ha="center", va="bottom", fontsize=5.8, color=GREY_D)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([0, 1])
    ax.set_ylabel("$p_t$", rotation=0, labelpad=6, va="center")
    ax.annotate("", xy=(1.0, -0.02), xytext=(0.84, -0.02), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6))
    ax.text(0.84, -0.09, "time", transform=ax.transAxes, ha="left", va="top", fontsize=6.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tb = [t_.get_window_extent(rend) for t_ in ax.texts if t_.get_text().strip()]
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            if tb[i].overlaps(tb[j]):
                raise SystemExit(f"fig_rule: text overlap {ax.texts[i].get_text()} / {ax.texts[j].get_text()}")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_rule.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / "fig_rule.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", FIG / "fig_rule.pdf")


if __name__ == "__main__":
    us = real_bmode()
    fig_architecture(us)
    fig_task()
    fig_groot(us)
    fig_rule()
