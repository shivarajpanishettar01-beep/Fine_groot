# Capture protocol v2 — bifurcation-view detection benchmark

Version 2, 2026-12-08. UR7e + Telemed MPRO-L40S, vascular phantom.

This protocol replaces v1 (2026-12-07), which was written for an action policy. v1 is kept in
`archive/dual_head/CAPTURE_PROTOCOL_v1_policy.md`. This dataset feeds the detection paper in
`../AIR2027` (see its `AGENT_CONTEXT.md`). Each rule says why in *italics*, citing a number
measured on the existing data. Change a rule only if its reason no longer applies.

**What the data must make possible:** a per-frame detector of the **branch view**, meaning both branch lumens
visible and separate. It must be trained on some sessions and tested on others, and it must beat a detector that
only knows how long the episode has been running.

---

## 0. Why the capture has to change

The existing labelled data (10 episodes, Nov 2026) cannot test the method, and the reasons are measured.
`scripts/check_session.py` (in the detection repo) fails all four hard gates on it:

| Problem in the existing data | Measured | Consequence |
|---|---|---|
| Every episode is exactly 30 s | duration CV = 0.00 | Episode length can carry the label |
| The view always comes late, after lowering and a scan | onsets 13–25 s; P90–P10 spread 2.5 s; 0% in the first third | **Elapsed time alone predicts the branch view: AUROC 0.87 across sessions, 0.79 within S2.** Every image model lost to it, including LoRA GR00T-H (0.24) |
| S1 has one usable episode | 1 view episode in session 20261124 | The S1→S2 benchmark trains on a single episode |
| Half the frames are the probe in air | 50% and 64% of frames are `probe_lifted` | Few frames of the task itself |
| No one-branch views | 0 frames | The hardest negatives are missing |
| "Follow the branches" was used for one or two lumens | — | The positive label is not the anatomical claim |

**The design principle of v2:** when the view appears, and how long the episode lasts, must vary on purpose and
independently of each other. Then only the image can tell where the view is.

---

## 1. What "done" looks like

| | Target |
|---|---|
| Sessions | **6**, on **4 different days**. Block S1 = the 3 sessions on days 1–2. Block S2 = the 3 sessions on days 3–4. The blocks are fixed **before** capture starts |
| Episodes per session | 26 (section 3), plus discards. Recovery episodes are on hold (section 3) |
| Total | ~156 episodes, ~80 min of B-mode |
| Labels | every frame from a fixed phrase list (section 5), human-reviewed; 10% double-annotated |
| Gates | every session passes G1–G4 (section 7) the same day |

*The paper's design is S1→S2 and S2→S1. Making each side a block of 3 sessions keeps that design, but gives each
side ~90 episodes instead of 1 vs 8. The code reads the blocks from `data/splits/blocks.json`.*

---

## 2. Rig setup (once, before session 1)

| # | Setting | Why |
|---|---|---|
| R1 | **B-mode preset frozen and written down:** depth 40 mm, gain, 12 MHz, focus 16 mm, TGC, dynamic range. **Frame averaging 1 or 2** (it was 4) | *The detector reads only this image. Averaging 4 frames at 27 Hz smears ~150 ms and blurs the moment the lumens separate* |
| R2 | **Force mode on, one fixed setpoint** (e.g. 5 N) for every episode | *Pressure changes vessel shape and depth in the image; a fixed setpoint removes that variable* |
| R3 | **Speed ≤ 10 mm/s on the vector norm**, SpaceMouse preferred | *The keyboard gave 0 / 10 / 14.1 mm/s steps and episode 4 of the sample reached 30 mm/s. Fast motion blurs the lumens* |
| R4 | **15 N hard stop**; an episode above it is discarded. Use one basis: \|F\| | *The sample's episode 4 peaked at 15.3 N \|F\| while the recorder (probe axis) said OK* |
| R5 | **Topics:** `/micrus/bmode` (required), `/micrus/frame_info`, `/robot/tcp_pose`, `/robot/wrench`, `/teleop/twist`, `/wrist/d415/color/image_raw`. **Drop the TPV webcam.** Keep `/micrus/beamformed` only if you want RF later | *TPV was 39% of the 70 MB/s. The wrist camera is recorded for the record but is **never** a model input (it shows probe position, i.e. which vein, without anatomy)* |
| R6 | **Storage:** ≥ 50 GB free per planned session before you start | *~2 GB per 30 s episode without TPV* |
| R7 | **Test recording (20 s):** check the B-mode rate (~27 Hz), no gaps > 2× period, wrist–B-mode sync median < 20 ms | *Catches a broken stream before it costs a session* |

Key presses (A/B/R/F) and branch commands are **not needed** any more: the view windows come from the frame labels
(section 5). If the recorder still publishes `/episode/marks`, that's harmless, but nothing uses it.

---

## 3. Episodes: 6 active types (+ recovery on hold), 26 per session, in random order

**A session is one setup of the rig.** Between sessions: take the phantom out and put it back (±2 cm, a few
degrees), re-gel, remount the probe and redo the TCP check. *Detectors learned the session, not the anatomy:
frozen GR00T-H scores 0.91 between episodes of the same session but 0.15 on a new one.*

| Type | Per session | Start (in contact, after a ≤ 2 s lowering) | Script | What it gives the benchmark |
|---|---|---|---|---|
| **T-long** | 6 | on the trunk of vein 2 at the **FAR** mark | scan along to the split → hold both branches **2–6 s** (dwell from the sheet) → continue into one branch for 3–5 s → lift | late onsets (10–25 s) |
| **T-short** | 4 | on the trunk at the **NEAR** mark | reach the split → hold 2–6 s → lift | early onsets (2–6 s) |
| **T-first** | 4 | **with both branches already in view** | hold 2–6 s → scan back down the trunk to the MID mark → lift | onset at contact; positives *before* negatives |
| **T-revisit** | 4 | on the trunk at the MID mark | split → hold 2–4 s → back to about the NEAR mark → return to the split → hold 2–4 s → lift | two onsets per episode |
| **One-branch** | 3 | past the split, on branch A or B only | follow that branch outward for a few seconds; never show both → lift | the hardest negatives |
| **Wrong vein** | 5 | on vein 1 or vein 3 (alternate) | scan along it for a dwell-matched length (10–40 s, from the sheet) → lift | non-target episodes for the wrong-vein FP rate |
| ~~Recovery~~ **on hold** | 0 (was 4) | on vein 1 or vein 3 | realise, slide across to vein 2, find the split, hold 2–6 s → lift | wrong vein, then the view, in one episode |

- **Tape marks instead of distances.** Once, at setup, put three tape marks beside the trunk of vein 2: **FAR**
  (~40 mm before the split), **MID** (~20 mm) and **NEAR** (~8 mm). Measure them once with a ruler; after that the
  operator only picks a mark and never measures anything. *The exact start distance and the distance travelled are
  computed afterwards from `/robot/tcp_pose`: the start pose vs the pose at the first labelled view frame.*
- **Holds:** count them ("hold for a slow count of 4"). The real hold time comes from the frame labels.
- **Order:** random, printed on the session sheet with each episode's start mark and hold count (draw them from the
  ranges). *If T-first always came first, session time would carry the label.*
- **Length: no timer.** The operator stops recording when the script is done. Durations will spread from about
  8 s to 45 s, which is the point (gate G4). *Fixed 30 s / 40 s / 60 s lengths gave the clock the label.*
- **Lowering and lifting: ≤ 2 s each.** Start the recording just above the start pose, lower, work, lift, stop.
  *These frames are the probe-lifted hard negatives, but in the old data they were 50–64% of all frames.*
- **Discard** (and write why) if: force > 15 N, the image goes dark mid-episode (contact lost), a gel bubble hides
  the lumens, or the script was not followed. Re-record that row.

Per session: 18 episodes with a view, 8 without one (5 wrong-vein + 3 one-branch). Gate G3 still passes with this mix.

**Recovery is on hold (decided 2026-12-08).** The other types already give wrong-vein negatives and every onset
timing. What is lost is the wrong-vein → view transition inside one episode, i.e. the case "the detector must stay
silent on vein 1/3 and then fire once vein 2's split appears". Add the 4 per session back later (they slot into the
same sheet and the same phrases: `The probe stays on non bifurcated ...`, then `Slide sideways ...`, then the
vein-2 phrases).

---

## 4. Session checklist

- [ ] Session ID `det_s<NN>_<YYYYMMDD>`, and its block (S1 or S2), from the plan.
- [ ] Phantom re-placed (photo), fresh gel, probe remounted, TCP check passed, F/T zeroed in air.
- [ ] B-mode preset checked against R1 (frame averaging!).
- [ ] Force setpoint = the campaign value.
- [ ] ≥ 50 GB free; R7 test recording OK.
- [ ] Session sheet printed: 26 rows, random type order, start mark and hold count per row.
- [ ] Tape marks FAR / MID / NEAR still in place (re-check after re-placing the phantom).

---

## 5. Labels: a fixed phrase per frame, human-reviewed

Annotate in **usann** after the session. Every frame gets exactly one of these phrases, copied exactly. The parser
(`AIR2027/src/bifdet/data/labels.py`) refuses any other text.

| Phrase | Use it when | Phase | Branch-view label |
|---|---|---|---|
| `Lower the probe onto the phantom surface.` | probe not yet settled | probe_lifted | outside the task |
| `Lift the probe off the phantom.` | leaving contact | probe_lifted | outside the task |
| `Scan along bifurcated vein toward the branches in the transverse view.` | on the trunk moving toward the split, still **one** lumen | scan_along | negative |
| `Scan along bifurcated vein toward the trunk in the transverse view.` | on the trunk moving away from the split, **one** lumen (while both are still separate, use `Follow the branches of …`) | scan_along | negative |
| `Keep bifurcated vein centered in the transverse view.` | holding on the trunk, one lumen | scan_along | negative |
| `Follow one branch of bifurcated vein.` | past the split, **only one** branch lumen visible | one_branch | negative |
| `Follow the branches of bifurcated vein.` | **both** branch lumens visible **and separate**, probe moving | follow_branches | **positive** |
| `Keep both branches of bifurcated vein in view.` | **both** lumens visible **and separate**, holding | both_branches | **positive** |
| `The probe stays on non bifurcated vein instead of bifurcated vein .` | on vein 1 or vein 3 | wrong_vein | (vein task: negative) |
| `Slide sideways from non bifurcated vein toward bifurcated vein to bring it to the middle.` | crossing between veins | slide_across | outside the task |

**The positive rule, stated once:** *both branch lumens are visible in the same frame and are separated by tissue.*
Where they still touch (the split point itself), the frame is still "toward the branches". The phrase changes at the
**first frame** where its condition holds.

*With this vocabulary the source paper's rule ("branches of") and the anatomical claim become the same label,
because "Follow one branch" does not contain "branches of". So the primary-label question is settled by the
vocabulary, and the reproduction code needs no change.*

- **Image label (required for v2):** every frame also gets `branch_visible`, judged from the image alone: `1` = both
  branch lumens visible and separate, `0` = in contact and that is not true, `-1` = no contact or cannot be judged
  (`../AIR2027/RERUN_V2.md`, section 1). It decides the branch-view label; the phrase gives the phase and the vein.
- **Review:** model-assisted drafts are fine as a start, but a person checks every boundary. *The Nov 2026 drafts
  were never reviewed.*
- **Agreement:** a second person labels 3 random episodes per session (10%). Report Cohen's κ on the branch-view
  label per frame; it must be ≥ 0.8, or the definitions need tightening before the next session.
- **Label sheet** `labels_<session_id>.csv`, pre-filled by `scripts/make_session_sheets.py` (`capture_sheets/`) and completed **during** capture: `session_id, block, plan_row, episode (the recorder's number), type,
  start_mark (FAR / MID / NEAR / branch A / branch B / vein 1 / vein 3), hold_count, vein (for wrong vein / recovery), outcome (ok / discard), discard_reason, operator,
  description, notes`. `description` is the global description (section 5.1); `notes` is anything odd. Neither is
  ever an instruction or a label.

### 5.1 Global description, one per episode, written right after it

Fill in the template for the episode's type, straight after you stop recording. It is the human record of what was
done and seen. The frame labels (above) are made later in usann, and the description is what the annotator checks
them against. It is never a model input and never parsed into labels (the source paper's descriptions mixed
outcomes and typos into the instruction field).

Write what actually happened, not the plan. Use only words, and pick the bracketed choice that fits. **No
distances and no times are needed:** both come from the bag (robot pose) and the frame labels afterwards.

| Type | Template |
|---|---|
| T-long | `T-long: started on the trunk at the FAR mark. Scanned toward the branches until both were visible and separate, held them, then followed branch <A/B> and lifted. <anything odd>` |
| T-short | `T-short: started on the trunk at the NEAR mark. Both branches became visible and separate <quickly / after some searching>, held them, then lifted. <anything odd>` |
| T-first | `T-first: started with both branches already visible and separate, held them, then scanned back down the trunk to the MID mark (one lumen only) and lifted. <anything odd>` |
| T-revisit | `T-revisit: started at the MID mark. Reached both branches and held them, went back down the trunk, returned and held both branches again, then lifted. <anything odd>` |
| One-branch | `One-branch: started past the split on branch <A/B> only and followed it outward. The other branch <was never visible / showed at the edge of the image>. Lifted. <anything odd>` |
| Wrong vein | `Wrong vein: started on vein <1/3> and scanned along it. The bifurcated vein <was never visible / showed at the edge of the image>. Lifted. <anything odd>` |
| Recovery (on hold) | `Recovery: started on vein <1/3>, slid across to the bifurcated vein, reached both branches, held them, then lifted. <anything odd>` |

`<anything odd>` is the place for image problems (a gel bubble, shadow, the image going dark), a force spike, the
probe slipping, the view lost and found again, or "none". If something odd happened at a particular moment,
"near the start / middle / end" is enough for the annotator to find it.

---

## 6. Data flow

1. Record. Copy the bags to the SSD and check `check.txt`.
2. Annotate in usann with the phrase list, review, then export LeRobot with
   `observation.meta.step_description` (like `us_vein2_openh_submit`).
3. Write the episode → session map from the label sheets (`episode_sessions.json`, `{"episode_to_session":
   {...}}`), to `data/v2/labels/`, and the blocks to `data/v2/splits/blocks.json`.
4. In `../AIR2027`:
   ```bash
   export BIFDET_RUN=v2        # keeps the pilot's labels and results untouched
   python scripts/build_labels.py --dataset <export> --branch-labels <segments.csv>
   python scripts/check_session.py --session <session_id>
   ```

---

## 7. Quality gates (the same day, per session)

`scripts/check_session.py` exits non-zero if a hard gate fails.

| Gate | Pass if | The existing S2 session |
|---|---|---|
| **G1** time confound | time-only (elapsed s) scored leave-one-episode-out within the session: branch-view AUROC ≤ 0.65 | 0.79 FAIL |
| **G2** onset spread | view onsets: P90–P10 ≥ 15 s, and ≥ 25% in the first third of their episode | 2.5 s, 0% FAIL |
| **G3** episode mix | ≥ 6 episodes with a view, ≥ 4 without, ≥ 2 view-first | 3 / 5 / 0 FAIL |
| **G4** durations | coefficient of variation ≥ 0.2 | 0.00 FAIL |
| soft | lifted frames ≤ 25%; ≥ 30 positive frames per view episode; one-branch frames present | 50%, 63, 0 |

A session that fails G1–G4 is still kept, but the next session must fix the cause (usually the shuffle or the
dwell draws were not followed). Per episode, also check: force ≤ 15 N, no stream gaps, B-mode never dark mid-episode.

---

## 8. Checkpoints during the campaign

- **After session 2 (one per block):** run the pilot benchmark with time-only and frozen GR00T-H
  (`evaluate_frame.py`). Time-only must now be far below the 0.87 of the old data. If it isn't, the shuffle isn't
  working: fix it before recording more.
- **After all 6:** full benchmark: LoRA (3 seeds), Tables 1–4, figures.

---

## 9. What v1 asked for that is no longer needed

- Key marks A/B/R/F and the stop rule "key B ends the episode" (no stop head).
- Branch commands A / B / both and the fixed instruction sentences. The pooled image features cannot see the
  prompt, so the instruction is not a model input.
- DAgger and RL phases (there is no policy in this paper).
- Wrist-camera lighting variation (the wrist camera is not an input).
