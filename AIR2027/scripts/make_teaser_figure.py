"""Draw the teaser (paper/figures/fig_overview.pdf): the search, the question, and what a detector may use instead.

The robot arm, the forearm and the operator come from figures/source/teaser_art.svg (vector art taken from the mentor's teaser).
The ultrasound frames are real frames of the pilot scans. The page is printed to PDF with Chromium, so the art stays vector.
Usage: python scripts/make_teaser_figure.py
"""
import base64
import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"
SRC = FIG / "source"
W, H = 393, 93                       # drawing units; one unit is one point of the source drawing
WIDTH_IN = 7.0
CROP = (60, 0, 470, 320)             # shallow part of the 640 x 480 frame, where the lumens are
INK, GREY, BLUE, GREEN, RED, BROWN = "#222", "#7d7d7d", "#2f6db5", "#2e7d50", "#b8352b", "#6b4a2b"


def bmode(name):
    im = Image.open(SRC / name).convert("L").crop(CROP)
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def art(x, y, w, h, sx, sy):
    """Part of the source drawing: w x h units taken at (sx, sy), placed at (x, y)."""
    return (f'<svg x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{sx} {sy} {w} {h}" overflow="hidden">'
            f'<use href="#art"/></svg>')


def text(x, y, s, size=6, col=INK, anchor="start", extra=""):
    return f'<text class="t" x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" {extra}>{s}</text>'


def header(x, w, col, n, s):
    return (f'<rect x="{x}" y="0.5" width="{w}" height="11.5" fill="{col}"/>'
            + text(x + 4, 8.6, f"{n}", 7, "#fff", extra='font-weight="bold"')
            + text(x + 10.5, 8.6, s, 6.8, "#fff", extra='font-weight="bold"'))


def frame(x, y, h, name, col, marks):
    k = h / (CROP[3] - CROP[1])
    w = k * (CROP[2] - CROP[0])
    s = f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{bmode(name)}"/>'
    s += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{col}" stroke-width="0.9"/>'
    for u, v in marks:                # arrowheads just above the lumens
        a, b = x + k * (u - CROP[0]), y + k * (v - CROP[1])
        s += f'<path d="M{a - 1.6} {b - 3.2}h3.2l-1.6 3.2z" fill="#fff"/>'
    return s, w


def page():
    raw = (SRC / "teaser_art.svg").read_text()
    raw = re.sub(r'<path[^>]*stroke="#6b4a2b"[^>]*/>', "", raw)      # leader line of a label that is not used here
    raw = re.sub(r"^<svg[^>]*>", '<svg id="art" width="393.12" height="95.04" viewBox="0 0 393.12 95.04">', raw.strip())
    p = []
    # 1 search
    p += [header(0, 117, GREY, 1, "Search: sweep along the vein"), art(0, 14, 117, 78, 3, 15.5)]
    p += [text(69, 68, "probe"), text(14, 53.5, "vein", col=BROWN),
          f'<path d="M20 55V74.4" stroke="{BROWN}" stroke-width="0.4"/>']
    # 2 detect
    x = 122
    p += [header(x, 173, BLUE, 2, "Detect: are both branches in view?"), art(x, 14, 95.5, 78, 125.5, 15.5)]
    f1, w1 = frame(x + 100, 16, 34, "us_trunk.png", "#999", [(237, 118)])
    f2, _ = frame(x + 100, 56, 34, "us_branches.png", "#2a9d8f", [(245, 118), (360, 118)])
    tx = x + 100 + w1 + 2.5
    p += [f1, f2, text(tx, 30, "main vein,"), text(tx, 37, "not yet"),
          text(tx, 70, "both branches,", col="#1f776c"), text(tx, 77, "in view", col="#1f776c")]
    # 3 check
    x = 300
    p += [header(x, 93, GREEN, 3, "Check: by which cue?"), art(x + 14, 14, 68, 78, 222, 15.5),
          f'<svg x="320.3" y="47.7" width="18.1" height="12.7" viewBox="0 0 41 28.8"><image width="41" height="32" '
          f'href="{bmode("us_branches.png")}"/></svg>']
    cx = x + 11 + 34.2
    p += [text(cx, 22.6, "the two branches?", 5.9, anchor="middle"),
          text(cx, 29.2, "the time in the scan?", 5.9, RED, "middle"),
          text(cx, 35.8, "the recording session?", 5.9, RED, "middle")]
    k = WIDTH_IN / W
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Overview</title><style>
@page {{ size: {WIDTH_IN}in {H * k}in; margin: 0 }} html,body {{ margin: 0; background: #fff }}
svg text {{ font-family: "Linux Biolinum O"; }} </style></head><body>
<svg width="0" height="0" style="position:absolute">{raw}</svg>
<svg id="fig" xmlns="http://www.w3.org/2000/svg" style="display:block;width:{WIDTH_IN}in;height:{H * k - 0.005}in" viewBox="0 0 {W} {H}">{''.join(p)}</svg>
</body></html>"""


CLASH = """document.body.dataset.clash = JSON.stringify((() => { const t=[...document.querySelectorAll('text.t')].map(e=>[e.textContent,e.getBoundingClientRect()]);
const im=[...document.querySelectorAll('#fig > image')].map(e=>['image',e.getBoundingClientRect()]);
const hit=(a,b)=>a.left<b.right&&b.left<a.right&&a.top+1<b.bottom-1&&b.top+1<a.bottom-1; const bad=[];
const f=document.querySelector('#fig').getBoundingClientRect();
t.forEach((a,i)=>{ if(a[1].right>f.right||a[1].left<f.left) bad.push(a[0]+' leaves the page');
 t.slice(i+1).concat(im).forEach(b=>{ if(hit(a[1],b[1])) bad.push(a[0]+' x '+b[0]) }) }); return bad })())"""


def chromium(*args):
    exe = next(filter(None, map(shutil.which, ("chromium", "chromium-browser", "google-chrome"))), "/opt/pw-browsers/chromium")
    return subprocess.run([exe, "--headless", "--no-sandbox", "--disable-gpu", *args], check=True, capture_output=True,
                          text=True).stdout


def main():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "teaser.html"
        f.write_text(page().replace("</body>", f"<script>{CLASH}</script></body>"))
        clash = re.search(r'data-clash="(.*?)"', chromium("--dump-dom", f.as_uri())).group(1)
        if clash != "[]":
            raise SystemExit("fig_overview: " + clash)
        chromium("--no-pdf-header-footer", f"--print-to-pdf={FIG / 'fig_overview.pdf'}", f.as_uri())
    print("wrote", FIG / "fig_overview.pdf")


if __name__ == "__main__":
    main()
