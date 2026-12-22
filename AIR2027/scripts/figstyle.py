"""Shared look of the result graphs. The rules and the reasons are in docs/FIGURE_STYLE.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL, FULL = 3.33, 7.0          # ACM sigconf column and text width, inches
INK, MUTED, GREY = "#222222", "#5c5c5c", "#a8a8a8"
CLOCK, LORA, VIEW, WRONG = "#6a3d9a", "#3d6fa5", "#2a9d8f", "#e76f51"
VIEW_BAND = "#d4ebe9"

RC = {
    "font.family": ["Linux Biolinum O", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Linux Biolinum O", "mathtext.it": "Linux Biolinum O:italic",
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
    "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
}
plt.rcParams.update(RC)


def panel(ax, letter, x=0.0, y=1.03):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="left", va="bottom", fontsize=7.5)


def save(fig, path):
    """Save as PDF, but refuse a figure in which two texts overlap or a text leaves the page."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ts = list(fig.texts)
    for a in fig.axes:
        ts += list(a.texts) + [a.title]
        if a.axison:
            ts += [t for t in a.get_xticklabels() + a.get_yticklabels()] + [a.xaxis.label, a.yaxis.label]
    ts = [t for t in ts if t.get_visible() and t.get_text().strip()]
    bb = [t.get_window_extent(r) for t in ts]
    W, H = fig.bbox.width, fig.bbox.height
    bad = [f"'{ts[i].get_text()}' x '{ts[j].get_text()}'" for i in range(len(ts)) for j in range(i + 1, len(ts))
           if bb[i].overlaps(bb[j])]
    bad += [f"'{t.get_text()}' leaves the page" for t, b in zip(ts, bb)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    if bad:
        fig.savefig(path.with_name(path.stem + "_FAILED.png"), dpi=200)
        raise SystemExit(f"{path.stem}: " + "; ".join(bad))
    fig.savefig(path)
    plt.close(fig)
