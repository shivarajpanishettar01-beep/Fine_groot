#!/usr/bin/env python
"""Build the PI presentation from measured results. Re-runnable as numbers land.

Every figure comes from paper/figures/ppt/ (generated from runs/eval), and every
number in the text is one this project measured. Nothing here is illustrative.
"""
from __future__ import annotations
import json, os, sys
from pptx import Presentation
from pptx.util import Inches as I, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

FIG = "paper/figures/ppt/"
OUT = "presentation/sonata-groot-review.pptx"

TEAL   = C(0x02,0x80,0x90)   # primary
SEA    = C(0x00,0xA8,0x96)   # secondary
MINT   = C(0x02,0xC3,0x9A)   # accent
INK    = C(0x0F,0x17,0x2A)   # body text
MUTED  = C(0x64,0x74,0x8B)
WHITE  = C(0xFF,0xFF,0xFF)
PAPER  = C(0xF8,0xFA,0xFC)
WARN   = C(0xC0,0x39,0x2B)
DARK   = C(0x08,0x2F,0x38)

HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5


def _tb(slide, x, y, w, h, text, size=16, color=INK, bold=False, font=BODY,
        align=PP_ALIGN.LEFT, italic=False, space_after=6, line=None):
    box = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space_after)
        if line: p.line_spacing = line
        bullet = para.startswith("• ")
        r = p.add_run(); r.text = para
        r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
        r.font.color.rgb = color; r.font.name = font
        if bullet: p.level = 0
    return box


def _rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None):
    s = slide.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(1)
    s.shadow.inherit = False
    return s


def _blank(prs, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if dark:
        bg = _rect(s, 0, 0, W, H, DARK, MSO_SHAPE.RECTANGLE)
        bg.shadow.inherit = False
    return s


def title_slide(prs, title, sub, foot):
    s = _blank(prs, dark=True)
    _tb(s, 0.9, 2.2, 11.5, 1.8, title, 40, WHITE, True, HEAD, line=1.15)
    _tb(s, 0.9, 4.15, 10.6, 1.3, sub, 17, C(0x9C,0xD8,0xDE), font=BODY, line=1.3)
    _tb(s, 0.9, 6.35, 11.5, 0.6, foot, 12, C(0x7A,0xA5,0xAD), italic=True)
    return s


def section(prs, num, title, blurb):
    s = _blank(prs, dark=True)
    c = _rect(s, 0.9, 2.5, 0.95, 0.95, MINT, MSO_SHAPE.OVAL)
    _tb(s, 0.9, 2.72, 0.95, 0.5, num, 22, DARK, True, HEAD, PP_ALIGN.CENTER)
    _tb(s, 2.2, 2.45, 10.2, 1.1, title, 34, WHITE, True, HEAD)
    _tb(s, 2.2, 3.75, 9.8, 1.6, blurb, 16, C(0x9C,0xD8,0xDE), line=1.35)
    return s


def content(prs, title, kicker=None):
    s = _blank(prs)
    _tb(s, 0.75, 0.5, 11.9, 0.85, title, 31, INK, True, HEAD, line=1.05)
    y = 1.35
    if kicker:
        _tb(s, 0.75, 1.32, 11.9, 0.5, kicker, 14, TEAL, italic=True)
        y = 1.85
    return s, y


def stat_row(slide, y, items, w_each=None, h=1.35):
    n = len(items); gap = 0.28
    w_each = w_each or (11.9 - gap*(n-1))/n
    for i, (big, lab) in enumerate(items):
        x = 0.75 + i*(w_each+gap)
        _rect(slide, x, y, w_each, h, PAPER)
        _tb(slide, x+0.15, y+0.14, w_each-0.3, 0.6, big, 28, TEAL, True, HEAD, PP_ALIGN.CENTER)
        _tb(slide, x+0.15, y+0.82, w_each-0.3, 0.45, lab, 11, MUTED, align=PP_ALIGN.CENTER, line=1.1)


def table(slide, x, y, w, rows, col_w, header=True, fs=12, rh=0.34):
    """A NATIVE PowerPoint table, so the user can edit rows in PowerPoint.

    Drawn rectangles look identical and are miserable to edit — changing one row
    means moving every shape below it. A real table takes an inserted row.
    """
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, I(x), I(y), I(w), I(rh*nr))
    tbl = shp.table
    tbl.first_row = header
    tbl.horz_banding = True
    for ci, cw in enumerate(col_w):
        tbl.columns[ci].width = I(cw)
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = I(rh)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.margin_left = I(0.09); cell.margin_right = I(0.06)
            cell.margin_top = I(0.03); cell.margin_bottom = I(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if (ri == 0 and header) else (
                PAPER if ri % 2 == 0 else WHITE)
            tf = cell.text_frame; tf.word_wrap = True
            para = tf.paragraphs[0]
            r = para.add_run(); r.text = str(val)
            r.font.size = Pt(fs); r.font.name = BODY
            r.font.bold = (ri == 0 and header)
            r.font.color.rgb = WHITE if (ri == 0 and header) else INK
    return y + nr*rh


def pic(slide, path, x, y, w=None, h=None):
    if not os.path.exists(path):
        print(f"  ! missing figure {path}", file=sys.stderr); return None
    kw = {}
    if w: kw["width"] = I(w)
    if h: kw["height"] = I(h)
    return slide.shapes.add_picture(path, I(x), I(y), **kw)


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ===========================================================================
# Results loaded from disk, so the deck tracks the measurements.
# ===========================================================================
def load_results():
    r = {"e8_ready": False}
    try:
        with open("presentation/e8_summary.json") as fh:
            r.update(json.load(fh)); r["e8_ready"] = True
    except FileNotFoundError:
        pass
    return r


def build():
    R = load_results()
    prs = Presentation(); prs.slide_width = I(W); prs.slide_height = I(H)

    # ---------------- 1. title ------------------------------------------
    s = title_slide(prs,
        "Does the ultrasound image matter?",
        "Isolating perception from momentum in vision–language–action policies\n"
        "for robotic ultrasound — and what it takes to reach a real arm",
        "sonata-groot  ·  GR00T-H N1.7 on TUM SonATA + HKBU  ·  13 September 2026")
    note(s, "The question is not 'can we fine-tune a VLA on ultrasound'. It is whether the "
            "policy uses the ultrasound image at all, or just extrapolates its own motion — "
            "because in this domain extrapolation is nearly optimal and the metric rewards it.")

    # ---------------- 2. the goal ---------------------------------------
    s, y = content(prs, "The goal: a probe that scans by itself")
    _tb(s, 0.75, y, 6.4,
        3.4,
        "A UR7e arm, an ultrasound probe, a vascular phantom, operating in real time.\n\n"
        "Sonography is a good imitation-learning target: the task is repetitive, "
        "demonstrations are easy to collect, and a pretrained VLA supplies the prior.\n\n"
        "The near-term deliverable is not autonomy. It is a policy good enough to sit in "
        "the loop while a human collects 30–50 episodes — safely, and faster than pure "
        "teleoperation.", 15, INK, line=1.35)
    _rect(s, 7.5, y, 5.1, 3.4, PAPER)
    _tb(s, 7.8, y+0.25, 4.5, 0.4, "WHAT THAT BAR ACTUALLY REQUIRES", 11, TEAL, True)
    _tb(s, 7.8, y+0.75, 4.5, 2.5,
        "• Never move fast when uncertain\n"
        "• Hold still on command and by default\n"
        "• Degrade to the human instantly\n"
        "• Record everything, including overrides", 14, INK, line=1.5)
    _tb(s, 0.75, 5.4, 11.9, 0.8,
        "Accuracy is not the bar. \"Never bad\" is the bar — and the overrides a human makes "
        "are the most valuable frames in the dataset.", 14, TEAL, italic=True)
    note(s, "Frame the deliverable early: a collection assistant, not an autonomous scanner. "
            "This is why later we argue offline MAE is the wrong selection criterion.")

    # ---------------- 3. why it is hard ---------------------------------
    s, y = content(prs, "Why this is hard, in one number")
    stat_row(s, y, [("0.09%", "of the training corpus is\nthe deployment domain"),
                    ("6", "episodes of the target\nphantom, total"),
                    ("3", "imaging domains inside\none 'rig dataset'"),
                    ("55 ms", "control budget at 18 Hz;\nmeasured p95 is 484 ms")])
    pic(s, FIG+"data_situation.png", 0.9, y+1.75, h=3.15)
    _tb(s, 8.9, y+2.4, 3.7, 2.2,
        "Training is dominated by simulation and by a different robot. "
        "Any claim about our rig is a claim about 0.09% of what the model saw.",
        13, MUTED, line=1.4)
    note(s, "The log scale matters — 4,752 vs 6 is three orders of magnitude.")

    # ---------------- 4. section: method --------------------------------
    s = section(prs, "1", "Method",
        "What we train, what it predicts, and what we compare it against.\n"
        "The baselines are the part that decides whether any of it means anything.")

    # ---------------- 5. the model --------------------------------------
    s, y = content(prs, "GR00T-H N1.7: what we change and what we do not")
    _rect(s, 0.75, y, 5.7, 3.3, PAPER)
    _tb(s, 1.0, y+0.2, 5.2, 0.4, "FROZEN", 12, MUTED, True)
    _tb(s, 1.0, y+0.65, 5.2, 2.4,
        "• Vision–language backbone (SigLIP + Cosmos-Reason)\n"
        "• Language tower\n\n"
        "The backbone has never seen B-mode ultrasound. Whether that is the "
        "bottleneck is testable with one flag — and untested so far.",
        14, INK, line=1.45)
    _rect(s, 6.9, y, 5.7, 3.3, C(0xE6,0xF7,0xF5))
    _tb(s, 7.15, y+0.2, 5.2, 0.4, "TRAINED", 12, TEAL, True)
    _tb(s, 7.15, y+0.65, 5.2, 2.4,
        "• Per-embodiment projector (slot 7, SonATA)\n"
        "• Diffusion-transformer action expert\n\n"
        "25 embodiment slots exist; SonATA has one — but it is absent from the "
        "released training mix, so we train it from cold.",
        14, INK, line=1.45)
    _tb(s, 0.75, 5.5, 11.9, 0.9,
        "Consequence: we are not inheriting NVIDIA's trained ultrasound head. "
        "We are training that slot ourselves, on 287 arm episodes.", 15, WARN, True)
    note(s, "If asked why our numbers differ from Open-H's: they trained SonATA with three "
            "cameras and seven joint angles, and SonATA is not in the released mix at all.")

    # ---------------- 6. what it predicts -------------------------------
    s, y = content(prs, "What the policy predicts",
        "One ultrasound frame + a task string → a chunk of future probe motion")
    table(s, 0.75, y, 11.9, [
        ["", "TUM SonATA", "our rig"],
        ["observation", "1 × ultrasound frame (480×640)", "same"],
        ["state", "force/torque (6-D)", "force/torque + pose_delta"],
        ["action", "REL_XYZ_ROT6D displacement chunk", "same"],
        ["horizon", "50 steps @ 30 Hz = 1.67 s", "16 steps @ 18 Hz = 0.89 s"],
        ["units", "metres", "metres (HKBU is millimetres)"],
    ], [2.6, 4.9, 4.4], fs=13, rh=0.42)
    _tb(s, 0.75, y+2.9, 11.9, 1.4,
        "The policy predicts DISPLACEMENT, not absolute pose. Converting that to a robot "
        "command needs the probe's current pose — so eef_pose is required at deployment "
        "even for a \"vision-only\" policy. It is a reference frame, not an input.",
        14, INK, line=1.4)
    _tb(s, 0.75, 5.9, 11.9, 0.8,
        "A 1.67 s open-loop horizon is a long time for a probe. Error compounds across "
        "the chunk, and the late steps dominate every average.", 14, TEAL, italic=True)
    note(s, "The horizon explains most of the difference between our absolute numbers and "
            "anything reported on short-horizon tasks.")

    # ---------------- 7. baselines --------------------------------------
    s, y = content(prs, "The baselines decide what the result means")
    rows = [["baseline", "what it does", "what it sees", "role"],
            ["zero_delta", "predict no motion", "nothing", "EQUAL FOOTING — the real bar"],
            ["copy_last", "repeat the last motion", "pose history", "privileged"],
            ["constant_velocity", "extrapolate velocity", "pose history", "privileged"],
            ["oracle", "the recorded action", "the future", "ceiling"]]
    table(s, 0.75, y, 11.9, rows, [2.7, 3.4, 2.6, 3.2], fs=13, rh=0.42)
    _rect(s, 0.75, y+2.35, 11.9, 1.9, C(0xFF,0xF4,0xF2))
    _tb(s, 1.05, y+2.55, 11.3, 1.6,
        "A vision-only policy cannot see its own motion. copy_last can. Beating it is not "
        "required for the policy to be using the image — and losing to it is not evidence "
        "that the image is useless.\n"
        "On smooth sweeps, momentum is close to the physical ceiling. That is a property "
        "of the data, not a property of the method.", 14, INK, line=1.4)
    note(s, "This slide is the one to linger on. Most confusion about our numbers comes from "
            "reading copy_last as the target rather than as a privileged reference.")

    # ---------------- 8. pipeline ---------------------------------------
    s, y = content(prs, "The pipeline, end to end")
    pic(s, FIG+"pipeline.png", 0.6, y+0.2, w=12.1)
    note(s, "Every stage here has bitten us at least once — the preprocessing box in "
            "particular: duplicate episodes across splits, exclusive/inclusive range "
            "mismatch, and a millimetre/metre unit error that read as a diverged model.")

    # ---------------- 9. section: what we ran ---------------------------
    s = section(prs, "2", "What we ran, and what went wrong",
        "Eight experiments. Three produced the results we rely on; the rest are the "
        "reason we trust those three.")

    # ---------------- 10. experiment map --------------------------------
    s, y = content(prs, "Eight experiments at a glance")
    rows = [["", "what", "outcome", "why it matters"],
            ["E0", "16-experiment ablation plan", "NEVER RUN", "two of them are now the critical path"],
            ["E1", "HKBU fine-tune, state", "13,517× worse", "a unit bug, not a model"],
            ["E2", "TUM+HKBU co-train, US-only", "0.694× copy_last", "the best result we have"],
            ["E3", "zero-shot → rig", "670 mm", "not a unit fault; no anchor, OOD image"],
            ["E4", "rig fine-tune v1", "22.2 → 1.76 mm", "12.6× and still below the floor"],
            ["E5", "rig fine-tune v2", "0.797 mm", "mixture wrong: 87% off-target domain"],
            ["E6", "the state control", "STOPPED at 7.6k", "the cheapest unanswered question"],
            ["E7", "TUM-only, state arm", "0.974× copy_last", "40% worse; confounded two ways"],
            ["E8", "TUM + wrist camera", "just finished", "the experiment E0 planned"]]
    yy = table(s, 0.75, y, 11.9, rows, [0.85, 3.5, 2.6, 4.95], fs=12, rh=0.395)
    _rect(s, 0.75, yy+0.3, 11.9, 1.15, PAPER)
    _tb(s, 1.05, yy+0.5, 11.3, 0.9,
        "Three experiments produced results we rely on (E2, E5, E7). The other five are "
        "why we trust those three — four were defects in our own pipeline, and one was a "
        "plan we never executed.", 14, INK, line=1.35)
    note(s, "The through-line: most of our time went to infrastructure defects, and the "
            "modality question E0 identified on day one is only being answered now.")

    # ---------------- 11. E0 --------------------------------------------
    s, y = content(prs, "E0 — the ablation we planned and never ran",
        "16 experiments registered at the outset; 0 executed; archived 2026-09-11")
    _rect(s, 0.75, y, 5.8, 2.9, C(0xE6,0xF7,0xF5))
    _tb(s, 1.05, y+0.22, 5.2, 0.4, "THE MODALITY ABLATION", 12, TEAL, True)
    _tb(s, 1.05, y+0.7, 5.2, 2.1,
        "modality_tpv · modality_wrist · modality_us\n"
        "modality_tpv_wrist · modality_tpv_us\n"
        "modality_wrist_us   ← E8, sixteen days later\n\n"
        "temporal_context   ← the fix for our main flaw", 14, INK, line=1.5)
    _rect(s, 6.85, y, 5.75, 2.9, PAPER)
    _tb(s, 7.15, y+0.22, 5.2, 0.4, "WHY IT SLIPPED", 12, MUTED, True)
    _tb(s, 7.15, y+0.7, 5.2, 2.1,
        "Each time it came due, a defect or a scope change took priority: the unit bugs, "
        "the dataset rebuild, the decision to drop HKBU.\n\n"
        "We do not think the sequencing was wrong — those defects would have corrupted any "
        "ablation run before them.", 13.5, INK, line=1.45)
    _tb(s, 0.75, 5.65, 11.9, 1.0,
        "The cost: the deployment constraint that shaped everything — ultrasound-only, "
        "because the rig has no camera — went unexamined for the whole project. It explains "
        "most of the gap to the published Open-H results.", 14.5, WARN, True, line=1.35)
    note(s, "Be honest here rather than defensive. The ablation would have told us in week "
            "one what we measured in week three.")

    # ---------------- 12. E2 the good result ----------------------------
    s, y = content(prs, "E2 — the result the project rests on",
        "TUM+HKBU co-train, state_dropout = 1.0, so the policy provably cannot see proprioception")
    stat_row(s, y, [("0.694×", "copy_last, TUM val\n4,309 chunks"),
                    ("0.763×", "copy_last, HKBU val\n6,942 chunks"),
                    ("88.6%", "of TUM episodes beat\ncopy_last"),
                    ("93.2%", "of TUM episodes beat\nzero_delta")])
    _rect(s, 0.75, y+1.7, 11.9, 2.0, C(0xE6,0xF7,0xF5))
    _tb(s, 1.1, y+1.95, 11.3, 1.7,
        "A policy with NO proprioception beats a baseline that reads privileged pose history, "
        "by ~30%, on 6,942 held-out chunks.\n\n"
        "It cannot be using momentum — it has no access to its own recent motion. The only "
        "remaining sources are the ultrasound image and the language instruction, and "
        "language conditioning is never exercised in our splits.", 15, INK, line=1.4)
    _tb(s, 0.75, 6.1, 11.9, 0.7,
        "This is the answer to the title question: yes, the image matters.", 16, TEAL, True)
    note(s, "The stronger reading needs no comparison between arms — it stands on the "
            "vision-only arm alone beating a privileged baseline.")

    # ---------------- 13. failures: units --------------------------------
    s, y = content(prs, "E1 and E3 — two failures that were not the model")
    _rect(s, 0.75, y, 5.8, 3.0, PAPER)
    _tb(s, 1.05, y+0.22, 5.2, 0.4, "E1 · 13,517× WORSE THAN copy_last", 12, WARN, True)
    _tb(s, 1.05, y+0.75, 5.2, 2.1,
        "Read as a diverged model. It was a unit error: millimetre predictions "
        "differenced against metre references.\n\n"
        "HKBU is natively millimetric; TUM and the rig are metric. The scale was taken "
        "from the EVALUATED dataset, not the checkpoint's TRAINING dataset.\n\n"
        "Recurred three times across the project.", 13.5, INK, line=1.4)
    _rect(s, 6.85, y, 5.75, 3.0, PAPER)
    _tb(s, 7.15, y+0.22, 5.2, 0.4, "E3 · 670 mm ZERO-SHOT TRANSFER", 12, WARN, True)
    _tb(s, 7.15, y+0.75, 5.2, 2.1,
        "Our first instinct was another unit fault. It was not.\n\n"
        "The test that distinguishes them is cheap: a scalar unit error gives a CONSTANT "
        "ratio across phases and axes. Ours varied by phase, and the per-axis slopes "
        "differed.\n\n"
        "Real cause: no proprioceptive anchor in a new workspace, and an out-of-domain "
        "image.", 13.5, INK, line=1.4)
    _tb(s, 0.75, 5.8, 11.9, 0.9,
        "Lesson we now apply: before blaming units, check whether the ratio is constant. "
        "It costs one query and would have saved a day.", 14.5, TEAL, italic=True)
    note(s, "Own the misdiagnosis explicitly — the PI will trust the rest more.")

    # ---------------- 14. E5 mixture -------------------------------------
    s, y = content(prs, "E5 — the rig dataset was three datasets",
        "Sector-mask IoU: 0.99–1.00 within group, 0.58–0.77 across")
    rows = [["group", "episodes", "what it images", "force?", "share of train split"],
            ["clp-*", "6", "the vascular phantom (target)", "yes", "12.6%"],
            ["reboa-*", "4", "a different target + preset", "yes", "87.4%"],
            ["us_pose_*", "5", "1-D Y-only motion", "no", "excluded"]]
    table(s, 0.75, y, 11.9, rows, [2.1, 1.6, 4.4, 1.3, 2.5], fs=13, rh=0.42)
    _rect(s, 0.75, y+2.3, 11.9, 1.9, C(0xFF,0xF4,0xF2))
    _tb(s, 1.05, y+2.5, 11.3, 1.6,
        "We pass-matched on TOTAL frames. The quantity that mattered was passes over the "
        "TARGET domain.\n\n"
        "The fine-tune peaked after ~1 pass (2,000 steps) and then degraded — a run that "
        "was starved while appearing well-fed.", 14.5, INK, line=1.4)
    note(s, "This is why we now stratify by imaging domain and report the split explicitly.")

    # ---------------- 15. hygiene ----------------------------------------
    s, y = content(prs, "Defects that cost us results, not just time")
    rows = [["what", "consequence before the fix"],
            ["--config-dir never passed --embodiment-config", "every profile trained under the DEFAULT embodiment"],
            ["GrootHPolicy.predict() had wrong tensor shapes", "the robot-facing call had NEVER executed"],
            ["TUM split ranges exclusive, read as inclusive", "train/eval contamination"],
            ["100 groups of byte-identical episodes", "51 spanning train/val/test"],
            ["unseeded sampler", "identical weights differ ~0.5% — hides real effects"],
            ["save_total_limit rotation", "the best co-train AND best rig model deleted"]]
    table(s, 0.75, y, 11.9, rows, [5.9, 6.0], fs=12.5, rh=0.42)
    _tb(s, 0.75, y+3.1, 11.9, 1.2,
        "Two models that posted our best numbers no longer exist. That is why every result "
        "now lives in a separate 11 MB archive, and why checkpoints are scored before "
        "anything is deleted.", 14.5, WARN, True, line=1.35)
    note(s, "If asked 'why so much infrastructure work' — this slide is the answer.")

    # ---------------- 16. section: the finding ---------------------------
    s = section(prs, "3", "The finding",
        "The aggregate number was hiding the only failure that matters for a real probe.")

    # ---------------- 17. weighting --------------------------------------
    s, y = content(prs, "The headline metric ignores half the episodes")
    pic(s, FIG+"weighting.png", 0.75, y, h=3.0)
    _rect(s, 8.5, y+0.1, 4.1, 2.9, PAPER)
    _tb(s, 8.8, y+0.32, 3.6, 2.5,
        "TUM validation splits in two:\n\n"
        "22 SHORT episodes\nmedian 21.5 chunks\ninstructed by landmarks —\nwrist, elbow, forearm\n\n"
        "22 LONG episodes\nmedian 154.5 chunks\nvessel sweeps", 13.5, INK, line=1.45)
    _tb(s, 0.75, 5.25, 11.9, 1.3,
        "Chunk-weighted mean (what we report):  10.42 mm          "
        "Unweighted per-episode mean:  15.83 mm\n"
        "The same evaluation, 52% apart. Per-episode error correlates −0.745 with episode length.",
        15, INK, True, line=1.5)
    note(s, "The short episodes are a different task — navigating to a surface landmark, "
            "which is exactly what B-mode cannot see.")

    # ---------------- 18. distribution -----------------------------------
    s, y = content(prs, "One number, three different answers")
    pic(s, FIG+"distribution.png", 0.75, y, h=3.4)
    _tb(s, 9.35, y+0.5, 3.3, 3.0,
        "The mean is dragged by a handful of episodes.\n\n"
        "Red bars are episodes the policy LOSES to doing nothing.\n\n"
        "Selecting a checkpoint on the mean selects for the tail, not the typical episode.",
        13, MUTED, line=1.45)
    note(s, "This motivates reporting win rate, median, IQR and the worst episode by name.")

    # ---------------- 19. THE FLAW ----------------------------------------
    s, y = content(prs, "The flaw: it fails where the probe barely moves",
        "zero_delta's error on an episode IS that episode's displacement — so it labels motion, with no phase segmentation")
    pic(s, FIG+"lowmotion_flaw.png", 0.75, y, h=3.25)
    for i, (big, lab, col) in enumerate([
            ("7 of 44", "episodes lost to\ndoing nothing", WARN),
            ("18.05 mm", "median motion in the\nepisodes it LOST", INK),
            ("32.13 mm", "median motion in the\nepisodes it WON", TEAL)]):
        yy = y + 0.1 + i*1.08
        _rect(s, 8.5, yy, 4.1, 0.95, C(0xFF,0xF4,0xF2))
        _tb(s, 8.75, yy+0.1, 1.75, 0.45, big, 19, col, True, HEAD)
        _tb(s, 10.5, yy+0.14, 1.9, 0.7, lab, 11, MUTED, line=1.2)
    _tb(s, 0.75, 5.65, 11.9, 1.1,
        "Sign agreement falls with it, 0.829 → 0.726: on those episodes it also picks the "
        "direction wrong more often. That is the signature of a predictor with no "
        "information, falling back on the average of its training set.", 14.5, INK, line=1.4)
    note(s, "The three losses at ~29 mm show the effect is a tendency, not a clean "
            "threshold — say so if asked.")

    # ---------------- 20. it does not train away --------------------------
    s, y = content(prs, "More training does not fix it")
    pic(s, FIG+"plateau.png", 0.75, y, h=3.3)
    _tb(s, 8.55, y+0.05, 4.1, 0.35, "FROM STEP 6,000 ONWARD", 11, TEAL, True)
    for i, (big, lab, col) in enumerate([
            ("15.3 → 14.6", "aggregate keeps\nimproving (mm)", TEAL),
            ("4–5 of 22", "low-motion losses\nsit flat", WARN)]):
        yy = y + 0.5 + i*1.1
        _rect(s, 8.55, yy, 4.1, 0.95, PAPER)
        _tb(s, 8.8, yy+0.12, 2.1, 0.45, big, 17, col, True, HEAD)
        _tb(s, 10.85, yy+0.14, 1.6, 0.7, lab, 10.5, MUTED, line=1.2)
    _tb(s, 8.55, y+2.85, 4.1, 0.9,
        "That is what an OBSERVABILITY limit looks like. A capacity limit would keep "
        "improving.", 12.5, INK, line=1.35)
    note(s, "This is the strongest single piece of evidence for the observability argument, "
            "and it came out of the per-episode report, not the aggregate.")

    # ---------------- 21. why -------------------------------------------
    s, y = content(prs, "Why one frame cannot tell the probe to hold still")
    pic(s, FIG+"observability.png", 0.85, y+0.15, w=11.6)
    _tb(s, 0.75, y+3.3, 11.9, 1.5,
        "Confirmed on three datasets and two embodiments. On the rig the policy loses the "
        "HOLDING phase to zero_delta (0.455 vs 0.236 mm) while winning at sweeping, "
        "approach and contact onset — and the same signature appears on TUM in the "
        "co-train (r = −0.381) and the state arm (r = −0.351).", 14.5, INK, line=1.4)
    note(s, "One mechanism, measured two independent ways: by phase label, and by "
            "displacement partition with no phase labels at all.")

    # ---------------- 22. the fix ----------------------------------------
    s, y = content(prs, "Removing it: three layers, only one of them a fix")
    for i, (n, head, txt, col) in enumerate([
        ("1", "Make velocity observable  — THE FIX",
         "image_history T=2 (speckle decorrelates with motion) or pose_delta "
         "(backward difference of past poses; an onboard sensor at 500 Hz, and NOT the "
         "state leak — that leak is eef_pose read from the action column).", C(0xE6,0xF7,0xF5)),
        ("2", "Bound the consequence  — mitigation",
         "An accumulator deadband: compare each step to the last EMITTED position, so "
         "zero-mean jitter flattens to exactly still while a genuine 0.05 mm/step sweep "
         "survives quantised. A per-step filter would delete every sweep under 2.7 mm/s.", PAPER),
        ("3", "Stop hiding it  — mandatory regardless",
         "Stratify sampling by displacement, and report validation partitioned by "
         "displacement. This flaw is invisible in every headline number we have.", PAPER)]):
        yy = y + i*1.45
        _rect(s, 0.75, yy, 11.9, 1.25, col)
        c = _rect(s, 1.0, yy+0.28, 0.68, 0.68, TEAL, MSO_SHAPE.OVAL)
        _tb(s, 1.0, yy+0.41, 0.68, 0.4, n, 18, WHITE, True, HEAD, PP_ALIGN.CENTER)
        _tb(s, 1.95, yy+0.17, 10.4, 0.35, head, 15, INK, True)
        _tb(s, 1.95, yy+0.55, 10.4, 0.7, txt, 12.5, MUTED, line=1.3)
    _tb(s, 0.75, 6.45, 11.9, 0.6,
        "Falsifier: if image_history and pose_delta both fail to close the low-motion gap, "
        "velocity is not the missing variable and this argument is wrong.", 13.5, WARN, italic=True)
    note(s, "Layers 2 and 3 are already implemented and tested; layer 1 is the run we queued.")

    # ---------------- 23. section: the camera ----------------------------
    s = section(prs, "4", "Why a camera on the probe",
        "Three of the four measured failures are visible from the probe's own viewpoint "
        "and invisible in B-mode.")

    # ---------------- 24. four failures ----------------------------------
    s, y = content(prs, "Ultrasound is sufficient to model the scan, not the contact")
    rows = [["failure", "evidence", "visible in a wrist view?"],
            ["cannot tell it should be still", "0.455 vs 0.236 mm, holding phase", "YES — optical flow against skin"],
            ["cannot see contact coming", "20–30 mm commands at rest", "YES — gap, gel, skin deformation"],
            ["cannot locate a surface landmark", "'wrist', 'elbow' episodes", "YES — they are surface features"],
            ["does not transfer across machines", "670 mm zero-shot; IoU 0.58–0.77", "partly"]]
    table(s, 0.75, y, 11.9, rows, [4.0, 4.1, 3.8], fs=12.5, rh=0.46)
    _tb(s, 0.75, y+2.5, 11.9, 0.8,
        "Not 'ultrasound is bad'. The vision-only policy beats a privileged baseline by 30%. "
        "The failures are specific, and they share a structure: they are observability "
        "failures at the contact interface.", 14.5, TEAL, italic=True, line=1.35)
    _rect(s, 0.75, y+3.5, 11.9, 1.35, PAPER)
    _tb(s, 1.05, y+3.7, 11.3, 1.1,
        "Why WRIST and not third-person: tpv encodes the room — table, base placement, "
        "background, Franka rather than UR7e geometry. It looks most informative in training "
        "and transfers worst. The wrist view is in the probe frame, which is the frame the "
        "action is expressed in.", 13.5, INK, line=1.35)
    note(s, "Open-H used tpv + wrist + ultrasound + 7 joint angles. We removed all but "
            "ultrasound because our rig has no camera. This slide argues for putting one back.")

    # ---------------- 25. E8 setup ----------------------------------------
    s, y = content(prs, "E8 — the experiment E0 planned, sixteen days later",
        "TUM only. One variable: wrist_camera added to the streams.")
    rows = [["", "control (E7)", "treatment (E8)"],
            ["streams", "ultrasound", "wrist_camera + ultrasound"],
            ["state, horizon, LR, seed, steps", "identical", "identical"],
            ["batch × accumulation", "8 × 4", "4 × 8  (memory; effective batch 32 either way)"],
            ["already scored?", "yes — 14.624 mm, 0.974×", "just trained: 6 h 20 m"]]
    table(s, 0.75, y, 11.9, rows, [3.4, 3.5, 5.0], fs=12.5, rh=0.44)
    _rect(s, 0.75, y+2.45, 5.8, 1.9, PAPER)
    _tb(s, 1.05, y+2.65, 5.3, 1.6,
        "Why TUM only:\nHKBU has exactly ONE video key. It cannot carry this variable, so "
        "co-training it would change two things at once — which is what made E7 "
        "unattributable.", 13.5, INK, line=1.4)
    _rect(s, 6.85, y+2.45, 5.75, 1.9, C(0xFF,0xF4,0xF2))
    _tb(s, 7.15, y+2.65, 5.25, 1.6,
        "Training loss fell 45% (0.0514 → 0.0285).\n"
        "That is NOT the result — a second camera gives the model more to fit. "
        "Val decides.", 13.5, INK, line=1.4)
    note(s, "One variable per run. This is the discipline E7 violated and paid for.")

    # ---------------- 26. E8 result ---------------------------------------
    s, y = content(prs, "E8 — result",
        "Scored on the same 44 episodes / 4,309 chunks as the control")
    if R["e8_ready"]:
        e = R
        stat_row(s, y, [(e["headline"], "best checkpoint\nvs copy_last  (was 0.974x)"),
                        (e["win_zd"], "episodes beating\nzero_delta  (was 84.1%)"),
                        (e["lowmotion"], "episodes lost to\nzero_delta  (was 7/44)"),
                        ("9.361 mm", "trans MAE\n(was 14.624 mm)")])
        pic(s, FIG+"e8_vs_control.png", 0.75, y+1.6, h=2.6)
        _tb(s, 8.9, y+1.8, 3.7, 2.4,
            "Best result in the project — and with LESS data than the co-train it "
            "displaces: TUM alone, no HKBU.\n\n"
            "Worst episode 71.0 -> 35.7 mm.\n"
            "Still descending at 20k steps.", 13, INK, line=1.4)
    else:
        _rect(s, 0.75, y+0.3, 11.9, 2.6, PAPER)
        _tb(s, 1.1, y+0.6, 11.3, 2.2,
            "SCORING IN PROGRESS — ten checkpoints on full validation, ~3.5 h.\n\n"
            "This slide is generated from runs/eval; re-run scripts/make_ppt.py once "
            "scoring finishes and the numbers appear here automatically.\n\n"
            "The predictions on the next slide were registered BEFORE the run, in the "
            "profile banner.", 15, MUTED, line=1.45)
    note(s, "If the aggregate improves but the low-motion losses do not, the hypothesis is "
            "wrong and the wrist view is helping for some other reason.")

    # ---------------- 26b. held-out ---------------------------------------
    s, y = content(prs, "The held-out number",
        "TUM test split, 84 episodes / 9,383 chunks — read once, after selection was complete")
    table(s, 0.75, y, 11.9, [
        ["model", "trans", "x copy_last", "x zero_delta", "median", "win vs zd", "win vs cl"],
        ["E7 TUM-only (ultrasound only)", "13.556 mm", "0.901", "0.728", "17.28", "95.2%", "75.0%"],
        ["E8 TUM-only (wrist + ultrasound)", "9.699 mm", "0.645", "0.521", "12.83", "98.8%", "96.4%"],
    ], [3.6, 1.5, 1.6, 1.7, 1.2, 1.2, 1.1], fs=12.5, rh=0.46)
    stat_row(s, y+1.75, [("80 of 84", "episodes where E8 beats\nits control, paired"),
                         ("4.715 mm", "median per-episode\nimprovement"),
                         ("p = 8.3e-14", "Wilcoxon signed-rank\non the paired episodes"),
                         ("39.6 mm", "worst episode\n(control: 75.5 mm)")])
    _rect(s, 0.75, y+3.5, 11.9, 1.5, C(0xFF,0xF4,0xF2))
    _tb(s, 1.05, y+3.68, 11.3, 1.3,
        "\"Win\" = the policy's error on an episode is lower than the baseline's. It is a "
        "head-to-head count, NOT a match rate — 98.8% does not mean 98.8% correct. See the "
        "next slide for accuracy against ground truth.\n"
        "Two honest notes: E8 degrades val->test (0.623 -> 0.645x) while the control IMPROVES "
        "(0.974 -> 0.901x), so the val gap overstates the held-out gap. And oversized commands "
        "rise 0.4% -> 0.7% of chunks, the one number moving the wrong way.", 12.5, INK, line=1.3)
    note(s, "Selection was done on val; scoring both models on test is reporting, not "
            "selecting. The split is now spent for this pair.")

    # ---------------- 26c. accuracy ---------------------------------------
    s, y = content(prs, "How accurate is it, really?",
        "There is no single number — the policy predicts 1.67 s, so the error depends on how far ahead you ask")
    table(s, 0.75, y, 11.9, [
        ["lead time", "policy error", "probe actually moved", "error as % of motion"],
        ["0.03 s  (1 step)", "0.48 mm", "0.76 mm", "63%"],
        ["0.17 s  (5 steps)", "2.26 mm", "3.76 mm", "60%"],
        ["0.33 s  (10 steps)", "4.34 mm", "7.50 mm", "58%"],
        ["0.83 s  (25 steps)", "10.00 mm", "18.63 mm", "54%"],
        ["1.67 s  (50 steps)", "17.25 mm", "35.10 mm", "49%"],
    ], [3.1, 2.9, 3.2, 2.7], fs=13, rh=0.44)
    _tb(s, 0.75, y+2.85, 11.9, 0.5,
        "Rotation error 2.16°   ·   direction agreement 0.800 (sign right on 4 axes in 5)",
        14, MUTED)
    _rect(s, 0.75, y+3.45, 11.9, 1.55, PAPER)
    _tb(s, 1.05, y+3.65, 11.3, 1.3,
        "The error stays at 49–63% of the distance travelled at EVERY lead time. It is "
        "proportional, not compounding — the policy is not losing track over the horizon, it "
        "captures about half the motion throughout.\n"
        "17 mm at the end of a chunk is not usable. 0.48 mm at one step is. Nothing about the "
        "model changes between those rows — only the replanning rate, which is why the "
        "latency tail (p95 484 ms) is a first-order concern.", 12.5, INK, line=1.3)
    note(s, "If asked 'so how accurate is it' — this slide, not the win rate. The win rate "
            "says the margin is consistent; this says how close to ground truth we are.")

    # ---------------- 27. predictions -------------------------------------
    s, y = content(prs, "Pre-registered predictions",
        "Written into the profile banner before the run, so the result cannot be rationalised afterwards")
    preds = [("1", "episodes lost to zero_delta fall from 7/44 toward 0",
              "7 → 2 of 44   (low-motion half 5 → 2)", R.get("p1", "pending")),
             ("2", "corr(ratio, displacement) moves from −0.351 toward 0",
              "−0.351 → −0.367   (moved away)", R.get("p2", "pending")),
             ("3", "aggregate improves by LESS than the low-motion effect",
              "aggregate +36.0%,  failures +71.4%", R.get("p3", "pending"))]
    for i, (n, txt, got, status) in enumerate(preds):
        yy = y + i*1.22
        _rect(s, 0.75, yy, 11.9, 1.05, PAPER)
        _rect(s, 1.0, yy+0.2, 0.64, 0.64, TEAL, MSO_SHAPE.OVAL)
        _tb(s, 1.0, yy+0.31, 0.64, 0.4, n, 17, WHITE, True, HEAD, PP_ALIGN.CENTER)
        _tb(s, 1.9, yy+0.16, 7.2, 0.4, txt, 14, INK)
        _tb(s, 1.9, yy+0.58, 7.2, 0.4, got, 12, MUTED, italic=True)
        _tb(s, 9.6, yy+0.32, 2.8, 0.5, status, 15,
            TEAL if status.startswith("HELD") else (WARN if status.startswith("FAIL") else MUTED), True)
    _rect(s, 0.75, y+3.85, 11.9, 1.5, C(0xFF,0xF4,0xF2))
    _tb(s, 1.05, y+4.05, 11.3, 1.25,
        "Prediction 2 failed, and we report it as failed. On inspection it was the wrong "
        "test: the correlation measures a GRADIENT OF RELATIVE ADVANTAGE across all 44 "
        "episodes, not the failure mode. A policy winning 95.5% of episodes can still win "
        "by more on high-motion ones — which preserves the correlation while the actual "
        "failures disappear. Prediction 1 was the direct test.", 13, INK, line=1.35)
    note(s, "Pre-registration is cheap and it is the difference between a result and a story.")

    # ---------------- 28. limitations -------------------------------------
    s, y = content(prs, "What we cannot claim")
    rows = [["claim we do NOT make", "why"],
            ["the wrist camera helps", "inference from 4 observability failures — E8 is the first test"],
            ["proprioception adds nothing", "the matched control was never run (E6)"],
            ["our numbers compare to Open-H's", "they used 3 cameras + 7 joint angles; SonATA is not in the released mix"],
            ["the rig results reflect the method", "6 target-phantom episodes, and a mixture that was 87% off-target"],
            ["language conditioning works", "the held-out-instruction split is empty on HKBU and the rig"],
            ["any of this is closed-loop", "every number here is offline, against recorded actions"]]
    table(s, 0.75, y, 11.9, rows, [5.2, 6.7], fs=12.5, rh=0.44)
    _tb(s, 0.75, y+3.2, 11.9, 1.0,
        "Test split: scored ONCE, for E8 and its control only. 9.699 mm / 0.645x copy_last, "
        "E8 better on 80 of 84 episodes (p = 8.3e-14). It is now spent for this pair.",
        14.5, TEAL, True, line=1.35)
    note(s, "Volunteering the limitations first is usually faster than being asked.")

    # ---------------- 29. roadmap -----------------------------------------
    s, y = content(prs, "What happens next", "In order, with the reason each one is where it is")
    items = [("NOW", "E8 scoring + per-episode partition", "the wrist question, answered or not", TEAL),
             ("NEXT", "pose_delta in the TUM base", "the direct fix for the low-motion flaw; blocked behind E8 because the two are redundant — both supply velocity", SEA),
             ("THEN", "image history T=2", "belt and braces: covers the case where proprioception is untrusted", SEA),
             ("HW", "mount a wrist camera on the UR7e", "E8 is not deployable until it exists — the rig records us_image, tcp_pose, tcp_wrench only", MINT),
             ("DATA", "collect 30–50 phantom episodes", "the binding constraint throughout. ~1 h of robot time; the month is the pipeline", MINT)]
    for i, (tag, head, why, col) in enumerate(items):
        yy = y + i*0.88
        _rect(s, 0.75, yy, 1.15, 0.76, col)
        _tb(s, 0.75, yy+0.22, 1.15, 0.4, tag, 12, WHITE, True, align=PP_ALIGN.CENTER)
        _tb(s, 2.1, yy+0.03, 10.4, 0.34, head, 15, INK, True)
        _tb(s, 2.1, yy+0.38, 10.4, 0.42, why, 12.5, MUTED, line=1.25)
    _rect(s, 0.75, y+4.6, 11.9, 1.05, PAPER)
    _tb(s, 1.05, y+4.78, 11.3, 0.85,
        "Correction: the recorder timing gap we carried as an open defect is already FIXED — "
        "convert_rig_bags.py defaults --fill-gaps on, and measuring the timestamp column "
        "gives 0 gapped steps in both builds. It stayed 'open' for weeks because nobody "
        "re-measured after the code changed.", 13, TEAL, line=1.3)
    note(s, "The recorder fix is the highest-value item that needs no GPU.")

    # ---------------- 30. asks --------------------------------------------
    s = _blank(prs, dark=True)
    _tb(s, 0.9, 0.7, 11.5, 0.9, "Where I need your input", 34, WHITE, True, HEAD)
    asks = [("Is the collection-assistant bar the right target?",
             "It changes the metric: we would select on worst-case and win rate, not mean MAE."),
            ("Do we mount a wrist camera before the next collection?",
             "Recording an unused stream costs disk. Not recording it costs a re-collection."),
            ("Is the test split spent now, or held for the thesis?",
             "Selection is complete, so it can be read once. After that it is burned."),
            ("How much rig material stays in the write-up?",
             "The rig is no longer the target, but the transfer failure is one of our more informative results.")]
    for i, (q, why) in enumerate(asks):
        yy = 1.75 + i*1.24
        _rect(s, 0.9, yy, 11.5, 1.05, C(0x0D,0x3D,0x47))
        _tb(s, 1.2, yy+0.16, 10.9, 0.4, q, 16, WHITE, True)
        _tb(s, 1.2, yy+0.6, 10.9, 0.4, why, 13, C(0x9C,0xD8,0xDE), line=1.2)
    _tb(s, 0.9, 6.85, 11.5, 0.4,
        "Full record: paper/main.pdf (51 pp) · results archive: results/archive-2026-09-13/ALL_RESULTS.csv",
        11, C(0x7A,0xA5,0xAD), italic=True)
    note(s, "End on decisions, not on a summary — the PI's time is best spent on these four.")

    return prs, R


if __name__ == "__main__":
    prs, R = build()
    os.makedirs("presentation", exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT}  ({len(prs.slides._sldIdLst)} slides, e8_ready={R['e8_ready']})")
