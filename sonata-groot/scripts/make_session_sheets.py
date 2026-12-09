#!/usr/bin/env python3
"""Printable capture plan for CAPTURE_PROTOCOL.md v2 (detection), plus a pre-filled label sheet per session.

    python3 scripts/make_session_sheets.py            # -> capture_sheets/capture_plan.pdf (+ .html) and
                                                     #    capture_sheets/labels_det_s01.csv ... labels_det_s06.csv

Every session gets its own random episode order, start marks and hold counts, drawn with a fixed seed (the session
number), so re-running gives the same plan. Recovery episodes are on hold (protocol section 3), so they are not in
the plan. Needs google-chrome for the PDF (headless print); the HTML is written either way.
"""
from __future__ import annotations

import argparse
import csv
import html
import random
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "capture_sheets"

SESSIONS = [  # id, block, day
    ("det_s01", "S1", 1), ("det_s02", "S1", 1), ("det_s03", "S1", 2),
    ("det_s04", "S2", 3), ("det_s05", "S2", 3), ("det_s06", "S2", 4),
]
COUNTS = {"T-long": 6, "T-short": 4, "T-first": 4, "T-revisit": 4, "One-branch": 3, "Wrong vein": 5}

TEMPLATES = {
    "T-long": "T-long: started on the trunk at the FAR mark. Scanned toward the branches until both were visible and "
              "separate, held them, then followed branch {branch} and lifted. <anything odd>",
    "T-short": "T-short: started on the trunk at the NEAR mark. Both branches became visible and separate "
               "<quickly / after some searching>, held them, then lifted. <anything odd>",
    "T-first": "T-first: started with both branches already visible and separate, held them, then scanned back down "
               "the trunk to the MID mark (one lumen only) and lifted. <anything odd>",
    "T-revisit": "T-revisit: started at the MID mark. Reached both branches and held them, went back down the trunk, "
                 "returned and held both branches again, then lifted. <anything odd>",
    "One-branch": "One-branch: started past the split on branch {branch} only and followed it outward. The other "
                  "branch <was never visible / showed at the edge of the image>. Lifted. <anything odd>",
    "Wrong vein": "Wrong vein: started on vein {vein} and scanned along it. The bifurcated vein <was never visible / "
                  "showed at the edge of the image>. Lifted. <anything odd>",
}


def plan(session_no: int) -> list[dict]:
    rng = random.Random(1000 + session_no)
    rows = [t for t, n in COUNTS.items() for _ in range(n)]
    while True:                                     # random order, never 3 of a type in a row
        rng.shuffle(rows)
        if all(not (rows[i] == rows[i + 1] == rows[i + 2]) for i in range(len(rows) - 2)):
            break
    branches = iter(rng.sample(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"], 10))
    veins = iter(rng.sample(["1", "1", "1", "3", "3", "3"], 6))
    out = []
    for k, t in enumerate(rows, 1):
        hold = rng.randint(2, 6)
        d: dict = {"episode": k, "type": t, "branch": "", "vein": "", "hold_count": "", "start_mark": ""}
        if t == "T-long":
            d.update(start_mark="FAR", branch=next(branches), hold_count=hold, follow=rng.randint(3, 5))
            d["todo"] = (f"Start at FAR. Scan up the trunk to the split. Hold both branches for a slow count of "
                         f"<b>{hold}</b>. Follow branch <b>{d['branch']}</b> for a count of {d['follow']}. Lift.")
        elif t == "T-short":
            d.update(start_mark="NEAR", hold_count=hold)
            d["todo"] = f"Start at NEAR. Reach both branches. Hold for a slow count of <b>{hold}</b>. Lift."
        elif t == "T-first":
            d.update(start_mark="at split", hold_count=hold)
            d["todo"] = (f"Start with both branches already in view. Hold for a slow count of <b>{hold}</b>. Scan back "
                         f"down the trunk to MID. Lift.")
        elif t == "T-revisit":
            h1, h2 = rng.randint(2, 4), rng.randint(2, 4)
            d.update(start_mark="MID", hold_count=f"{h1}+{h2}")
            d["todo"] = (f"Start at MID. Reach both branches, hold count <b>{h1}</b>. Back down the trunk to about NEAR. "
                         f"Return, hold count <b>{h2}</b>. Lift.")
        elif t == "One-branch":
            d.update(branch=next(branches), follow=rng.randint(4, 8))
            d["start_mark"] = f"branch {d['branch']}"
            d["todo"] = (f"Start past the split on branch <b>{d['branch']}</b> only. Follow it outward for a count of "
                         f"<b>{d['follow']}</b>. Never show both branches. Lift.")
        else:
            d.update(vein=next(veins), scan=rng.choice([10, 15, 20, 25, 30]))
            d["start_mark"] = f"vein {d['vein']}"
            d["todo"] = (f"Start on vein <b>{d['vein']}</b>. Scan along it for a slow count of <b>{d['scan']}</b>. "
                         f"Never go to the bifurcated vein. Lift.")
        d["description"] = TEMPLATES[t].format(branch=d["branch"] or "<A/B>", vein=d["vein"] or "<1/3>")
        out.append(d)
    return out


CSS = """
@page { size: A4 landscape; margin: 10mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 9.5pt; color: #111; }
h1 { font-size: 16pt; margin: 0 0 4px; } h2 { font-size: 13pt; margin: 0 0 4px; } h3 { font-size: 10.5pt; margin: 8px 0 3px; }
.page { page-break-after: always; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #555; padding: 3px 5px; vertical-align: top; text-align: left; }
th { background: #e8e8e8; }
.box { display: inline-block; width: 11px; height: 11px; border: 1px solid #333; margin-right: 5px; vertical-align: -2px; }
.cols { display: flex; gap: 14px; } .cols > div { flex: 1; }
.sheet td.n { width: 18px; text-align: center; font-weight: bold; }
.sheet td.t { width: 70px; font-weight: bold; } .sheet td.s { width: 62px; }
.sheet td.ok { width: 92px; white-space: nowrap; } .sheet td.rec { width: 48px; } .sheet td.notes { width: 210px; }
.sheet tr { height: 40px; }
.hdr td { border: none; padding: 1px 8px 1px 0; }
.small { font-size: 8.5pt; color: #333; }
.tag { font-weight: bold; padding: 0 3px; border: 1px solid #333; }
"""


def overview() -> str:
    rows = "".join(f"<tr><td>{s}</td><td>{b}</td><td>Day {d}</td><td>________</td><td>________</td></tr>"
                   for s, b, d in SESSIONS)
    tmpl = "".join(f"<tr><td><b>{t}</b></td><td>{html.escape(TEMPLATES[t].format(branch='<A/B>', vein='<1/3>'))}</td></tr>"
                   for t in TEMPLATES)
    return f"""
<div class="page">
<h1>Bifurcation-view detection: capture plan</h1>
<div class="small">CAPTURE_PROTOCOL.md v2 (2026-12-08). 6 sessions × 26 episodes. Recovery episodes are on hold.
Generated by scripts/make_session_sheets.py (fixed seeds: re-running gives the same plan).</div>
<div class="cols">
<div>
<h3>Sessions (blocks are fixed: never mix S1 and S2 days)</h3>
<table><tr><th>Session</th><th>Block</th><th>Day</th><th>Date</th><th>Operator</th></tr>{rows}</table>
<h3>One-time setup (before session 1)</h3>
<div><span class="box"></span>Tape marks beside the trunk of vein 2: <span class="tag">FAR</span> ~40 mm, <span class="tag">MID</span> ~20 mm, <span class="tag">NEAR</span> ~8 mm before the split (measure once).</div>
<div><span class="box"></span>B-mode preset written down: depth 40 mm, gain, 12 MHz, focus 16 mm, TGC. <b>Frame averaging 1 or 2.</b></div>
<div><span class="box"></span>Force mode on, one setpoint for the whole campaign: ______ N. Hard stop 15 N (|F|).</div>
<div><span class="box"></span>Speed limit 10 mm/s on the vector norm (SpaceMouse preferred).</div>
<div><span class="box"></span>TPV webcam OFF. Record: B-mode, frame_info, tcp_pose, wrench, teleop/twist, wrist camera.</div>
<h3>Every episode</h3>
<ol style="margin:2px 0 0 16px;padding:0">
<li>Move above the start shown on the sheet. Start recording.</li>
<li>Lower (≤ 2 s). Do the row's script. Speed ≤ 10 mm/s, no pressing down.</li>
<li>Lift (≤ 2 s). Stop recording. <b>No timer: stop when the script is done.</b></li>
<li>Tick OK or Discard and write the recorder's episode number (a re-recorded row gets a new number). Write the description in labels_&lt;session&gt;.csv (pre-filled: pick the choices, replace &lt;anything odd&gt;).</li>
</ol>
</div>
<div>
<h3>Discard and re-record the row if</h3>
<div>force &gt; 15 N · image goes dark mid-episode (contact lost) · gel bubble hides the lumens · the script was not followed. Write the reason.</div>
<h3>"Both branches" means</h3>
<div>both branch lumens visible in the <b>same frame</b> and <b>separated by tissue</b>. Touching at the split point is not yet "both".</div>
<h3>Description templates (pick the &lt;choices&gt;, replace &lt;anything odd&gt; or write "none")</h3>
<table>{tmpl}</table>
<div class="small" style="margin-top:4px">No distances or times needed: they come from the robot pose and the frame labels afterwards.
"Near the start / middle / end" is enough to place something odd.</div>
<h3>After each session (same day)</h3>
<div><span class="box"></span>Copy bags to the SSD, check every check.txt says OK.</div>
<div><span class="box"></span>Label frames in usann with the fixed phrases; then run <code>check_session.py</code> (gates G1–G4).</div>
</div></div></div>"""


def session_page(sid: str, block: str, day: int, rows: list[dict]) -> str:
    def tr(d: dict) -> str:
        return (f"<tr><td class='n'>{d['episode']}</td><td class='t'>{d['type']}</td><td class='s'>{d['start_mark']}</td>"
                f"<td>{d['todo']}</td><td class='ok'><span class='box'></span>OK <span class='box'></span>Discard</td>"
                f"<td class='rec'></td><td class='notes'></td></tr>")
    head = ("<tr><th>#</th><th>Type</th><th>Start</th><th>What to do (hold = slow count)</th><th>Result</th>"
            "<th>Rec. ep. no.</th><th>Notes / discard reason</th></tr>")
    halves = [rows[:13], rows[13:]]
    pages = []
    for i, part in enumerate(halves):
        hdr = (f"<table class='hdr'><tr><td><h2>Session {sid}</h2></td><td>Block <b>{block}</b></td><td>Day {day}</td>"
               f"<td>Date ____________</td><td>Operator ____________</td><td>Page {i + 1}/2</td></tr></table>")
        check = "" if i else (
            "<div class='small'><span class='box'></span>phantom re-placed (photo) <span class='box'></span>fresh gel "
            "<span class='box'></span>probe remounted + TCP check <span class='box'></span>F/T zeroed in air "
            "<span class='box'></span>preset + frame averaging 1–2 <span class='box'></span>force setpoint "
            "<span class='box'></span>≥ 50 GB free <span class='box'></span>20 s test recording OK "
            "<span class='box'></span>tape marks in place</div>")
        pages.append(f"<div class='page'>{hdr}{check}<table class='sheet'>{head}{''.join(tr(d) for d in part)}</table></div>")
    return "".join(pages)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    body = [overview()]
    for n, (sid, block, day) in enumerate(SESSIONS, 1):
        rows = plan(n)
        body.append(session_page(sid, block, day, rows))
        with open(a.out / f"labels_{sid}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["session_id", "block", "plan_row", "episode", "type", "start_mark", "hold_count", "branch", "vein",
                        "outcome", "discard_reason", "operator", "description", "notes"])
            for d in rows:
                w.writerow([sid, block, d["episode"], "", d["type"], d["start_mark"], d["hold_count"], d["branch"],
                            d["vein"], "", "", "", d["description"], ""])
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    h = a.out / "capture_plan.html"
    h.write_text(page)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:
        pdf = a.out / "capture_plan.pdf"
        subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", h.as_uri()], check=True, capture_output=True)
        print(pdf)
    print(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
