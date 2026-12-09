# Capture protocol — bifurcation dataset v2 (UR7e + Telemed MPRO-L40S, vascular phantom)

Version 1, 2026-12-07. This protocol is for re-capturing the vein_2 bifurcation demonstrations. Every rule below
traces back to a problem measured in the first dataset (Nov 23–26, 179 episodes; see `AUDIT_REPORT.md`). That
reason is given in *italics* after each rule. Change a rule only if you know its reason no longer applies.

**The task:** starting in contact on the phantom, find the bifurcation of vein 2 and reach the commanded view: branch A, branch B, or both branches. Then hold it.

---

## 0. What "done" looks like

| | Target |
|---|---|
| Sessions | 10 (8 train + 2 test, the test pair chosen **before** capture starts) |
| Successful demos | ~120 branch A + ~120 branch B |
| Recovery demos | ~50 (start on the wrong vein or the wrong branch, then correct) |
| Failures | keep them all, eval only (~30 expected) |
| Episode length | ends on key B + 1 s hold. Typically 15–30 s, hard timeout 60 s |
| Total | ~300 episodes, ~2 h of data, 3–4 capture days |

After sessions 4 and 8, run the learning-curve check (section 8). It tells you whether more sessions help or the
limit is somewhere else.

---

## 1. One-time setup before the campaign (recorder and robot)

Do all of these before the first real session. Then make one test recording and check it (step R9).

| # | Change | Why |
|---|---|---|
| R1 | **Key presses must land in the bag.** Pressing key A (view onset), key B (view complete), key R (recovery start) or key F (failure onset) must each publish one timestamped message. Use `/episode/marks`, or `/episode/events` if you record with the vendored `usrig_episode` stack, where these keys already exist as `onset` / `recovery_start` / `view_reached`. | *`/episode/marks` has 0 messages in all 179 old bags, and `onset_t` is null in every `episode.json`. Without these times the stop head (hazard model) and the view head have no labels.* |
| R2 | **Key B ends the episode.** Recording stops 1.0 s after key B. A 60 s timeout, the same for every episode type: no key B by then = failure (section 4, Timing). | *Every old episode is ~447 frames (a fixed 30 s), so many end with idle frames after the task was done.* |
| R3 | **Cap the speed on the vector norm.** Limit the combined in-plane speed (\|v\| ≤ 10 mm/s), not each axis separately. Prefer the SpaceMouse (`spacemouse_teleop.py`) for continuous speeds, with the fine button for the last few mm. | *Keyboard commands were quantized to 0 / 10 / 14.1 mm/s. 14.1 mm/s is two axis keys at once (the check in `keyboard_teleop.py:70-84` is per axis), above the 10 mm/s limit. 2.6–6% of chunks were at 13–15 mm/s.* |
| R4 | **Force mode on for the whole episode, fixed setpoint** (e.g. 5 N; pick one value and never change it). The operator commands only in-plane motion and tilt. The probe axis is never commanded. | *This is how the policy runs on the robot (`robot_control.py` `PolicyRun`, `force_on=True`). In the old data the descent along the probe axis was ~45% of frames and the largest error term, and on the robot the policy can't command that axis anyway.* |
| R5 | **15 N hard stop** in `rig.yaml` (`limits.max_contact_force_n: 15`). Any episode where the force exceeded it is discarded, not just flagged. | *19 old episodes peaked above 15 N, some of them labelled success.* |
| R6 | **Fill every limit in `rig.yaml`.** Workspace box, tilt cone, speed / acceleration limits, deadman timeout, contact thresholds, and the `policy.*` block. | *The vendored `rig.yaml` has them all `null`. `robot_control` refuses to start that way, and closed-loop tests need them anyway.* |
| R7 | **Freeze the B-mode preset.** Depth 40 mm, gain, frequency 12 MHz, focus 16 mm, TGC: same as now, and written down. Set **frame averaging to 1 or 2** (it was 4). | *Averaging 4 frames at 27 Hz smooths across ~150 ms, a delay the timestamps don't show. The policy acts on an image that lags the pose.* |
| R8 | **Record the wrist D415 at 15 Hz**, as now. Keep the TPV webcam if you like (unused so far). | *The 15 Hz wrist camera sets the training grid. That's fine; just don't change it mid-campaign.* |
| R9 | **Test recording:** record one 20 s episode and press A, R, F and B once each. Then `ros2 bag info <bag>` must show 4 marks, plus `/teleop/twist`, `/robot/tcp_pose`, `/robot/wrench` and `/micrus/bmode` at the expected rates (27.4 / 50 / 15 Hz). | *Catches R1–R2 failures before they cost a whole session.* |
| R10 | **Storage budget.** Drop the TPV webcam (`/tpv/camera/color/image_raw`) or record it at 15 Hz, and keep `record_from_free_air` off. Check the data drive has at least 50 GB per planned session before you start. | *The 2026-12-07 sample recorded 70 MB/s (2.8 GB per 40 s episode); the unused 30 Hz TPV stream was 39 % of it. 300 episodes would be about 1 TB with it and about 650 GB without (`SAMPLE_CHECK_2026-12-08.md`).* |

Our side (code, not capture), done 2026-12-07:
- `convert_us_teleop.py` exports `/teleop/twist` as `observation.meta.teleop_twist`. It is in the probe frame
  (the twist's `frame_id` is `probe`) and held onto the grid.
- It exports the key marks into `episodes.jsonl` (`marks`: key, name, time, frame).
- It reads `labels_<session_id>.csv` from the session folder. The sheet's outcome and command win, and a wrong
  value is refused.
- Marks are parsed as a bare key (`A`) or JSON (`{"key": "A"}`). Pick one form for the recorder.

---

## 2. Campaign design

### 2.1 Sessions are the unit that matters

**A session is one setup of the rig.** Every session must change these, on purpose:

- **Phantom:** take it out and put it back (new position on the table, roughly ±2 cm and a few degrees).
- **Gel:** clean off and apply fresh.
- **Probe:** remount it and redo the TCP pen-mark test.
- **Lighting:** at least one session with different room lighting (the wrist camera sees it).
- **Day:** sessions on at least 4 different days.

*The old models beat copy-last on their own training sessions (1.03 vs 1.24 mm) but lost on a new session or a
new vein (vein_3: −0.83 mm x bias). They learn the setup, not the task. Varying the setup is how you fight that.*

**Choose the 2 test sessions before starting** (e.g. sessions 5 and 10). Never train on them, never look at them
while tuning. Spread across days.

### 2.2 Per-session plan (~29 episodes + failures, ~1 h)

| Block | Count | Start | Command |
|---|---|---|---|
| A | 12 | start-pose grid, positions 1–6, twice | "At the bifurcation of vein 2, take branch A." |
| B | 12 | same grid, same positions | "At the bifurcation of vein 2, take branch B." |
| Recovery | 5 | on the **wrong** target: vein 1 or vein 3 (2), or the wrong branch (3) | as above, A or B |
| (optional) Both | 0–4 | grid | "At the bifurcation of vein 2, show both branches." |

**Interleave A and B in a random order.** Print it from the session sheet; don't do all A then all B. *Otherwise
time of day and gel drying become confounded with the branch.*

### 2.3 Start-pose grid (adjust distances to your phantom)

Six start poses, all in contact on vein 2, upstream of the bifurcation:

| # | Along the vein from the bifurcation | Across (lateral offset) | Probe rotation about its axis |
|---|---|---|---|
| 1 | 40 mm | 0 | 0° |
| 2 | 40 mm | +8 mm | 0° |
| 3 | 40 mm | −8 mm | 0° |
| 4 | 25 mm | 0 | +10° |
| 5 | 25 mm | +8 mm | −10° |
| 6 | 25 mm | −8 mm | +10° |

Mark these on the phantom (or store them as robot poses) once, and drive to them with a scripted move. *Old starts
were wherever the operator began, so the policy never saw a controlled spread of starting errors.*

### 2.4 Instructions: a fixed list, nothing else

Only these sentences, copied exactly:

1. `At the bifurcation of vein 2, take branch A.`
2. `At the bifurcation of vein 2, take branch B.`
3. `At the bifurcation of vein 2, show both branches.`

*The old set had ~20 different instructions with 1–5 demos each, and an `instruction` field holding outcome notes
with typos. A model can't learn 20 commands from 5 demos each.*

---

## 3. Session checklist (before the first episode)

- [ ] Session ID written down: `bif2_s<NN>_<YYYYMMDD>`, and whether it is **train** or **test** (from the plan).
- [ ] Phantom re-placed; note the position change (photo from the TPV camera is enough).
- [ ] Fresh gel over the whole working area.
- [ ] Probe remounted; TCP pen-mark test passed.
- [ ] F/T sensor zeroed with the probe in the air.
- [ ] B-mode preset loaded and checked against R7 (depth, gain, frequency, focus, TGC, frame averaging).
- [ ] Wrist camera exposure looks normal; lens clean.
- [ ] Force-mode setpoint = the campaign value (R4).
- [ ] Disk: ≥ 100 GB free on the capture PC (~2 GB per 30 s episode).
- [ ] 20 s test recording passes R9.
- [ ] Session sheet printed, with the random A/B order and the start-pose numbers.

---

## 4. Episode procedure

1. **Move to the start pose** (scripted move to grid position *k*). Probe is in contact, force mode on, force
   settled at the setpoint.
2. **Set the command** for this row of the sheet (A / B / both).
3. **Start recording.** Wait **1 s still** before moving, so the episode begins with a clean hold.
4. **Scan.** In-plane motion and tilt only, ≤ 10 mm/s, smooth. Pausing to look is fine; it's real behaviour.
5. **Recovery episodes:** you start on the wrong target. Press **R** at the moment you realise it and begin
   correcting.
6. **Press A** when the target view first appears (view onset).
7. Adjust until the view is centred and stable.
8. **Press B** when the view is complete: the target branch (or both) centred, the vessel lumen clearly visible.
   Hold still. Recording stops 1 s later (R2).
9. **Failure:** if you lose the vessel and can't recover in reasonable time, press **F**, stop, and mark the outcome
   *failure*. Don't keep failures as successes.
10. Fill in the label row (section 5) **immediately**, before the next episode.

**Discard** (outcome `discard` with a reason) if: force > 15 N, contact lost (B-mode goes dark), a gel bubble
blocked the image, or a key was pressed by mistake. *Discards are dropped from training, so be honest.*

**Timing: no target durations.**
- Never aim for a length per episode type (e.g. "successes 30–45 s, recoveries 60 s"). Work at a natural pace;
  key B ends the episode whenever the view is complete.
- The 60 s timeout is the same for every type. An episode that reaches it without key B is a failure, kept
  for eval; the stop head treats it as censored, not as a success.
- Time-to-view (key A and key B minus the start) is logged automatically from the marks and reported as a
  metric. Recoveries taking longer is expected and fine.

*If length tracked the episode type, the stop head's clock term would predict "view complete" from elapsed time
alone, and the model could tell success from recovery without looking at the image. RUN3 already showed the
learned stop rate does not reliably beat a clock-only model. Waiting to hit a window also adds idle frames,
which favour copy-last.*

---

## 5. Label sheet (one row per episode, filled in during capture)

| Field | Allowed values | Notes |
|---|---|---|
| `session_id` | `bif2_s<NN>_<YYYYMMDD>` | |
| `split` | `train` / `test` | from the plan, never changed afterwards |
| `episode` | integer | |
| `command` | `A` / `B` / `both` | must match the sentence in 2.4 |
| `start_pose` | 1–6, or `wrong_vein1` / `wrong_vein3` / `wrong_branch` | |
| `start_condition` | `correct` / `recovery` | |
| `outcome` | `success` / `recovery_success` / `failure` / `discard` | |
| `discard_reason` | free text, only if discard | |
| `reached` | `A` / `B` / `both` / `none` | what was actually reached; can differ from `command` |
| `key_A_t`, `key_B_t`, `key_R_t`, `key_F_t` | seconds from start (auto from the bag) | check they exist |
| `max_force_N` | number (auto) | > 15 → discard |
| `operator` | initials | |
| `notes` | free text | the episode description: what happened, gel, image artefacts, anything odd. Never copied into the instruction |

Keep the sheet as a CSV next to the session folder: `labels_<session_id>.csv`.

---

## 6. Quality gates

**Per episode** (checked by script right after the session):

- Marks present: success has A and B; recovery also has R; failure has F.
- Force ≤ 15 N throughout; contact never lost after the start.
- No topic gaps > 2× the period (the existing `check.txt` does this).
- Commanded speed ≤ 10 mm/s on the vector norm.

**Per session:**

- ≥ 10 good A and ≥ 10 good B.
- Wrist–B-mode sync median under 20 ms (it was 16.8 ms before; check it hasn't drifted).

---

## 7. After each session

1. Copy the bags to the data SSD (`/media/user/Extreme SSD/us_teleop_v2/<session_id>/`) and check the copy (sizes,
   `check.txt` OK). The old SSD copies of vein_1/1124 episodes 32–33 were corrupt.
2. Run the quality gates (section 6) and fix the label CSV.
3. Convert with `scripts/convert_us_teleop.py`. Split by the plan's train/test session list, and set
   `action_alignment: next_pose` in the profile.

---

## 8. Learning-curve checkpoints (after sessions 4 and 8)

Train on 50% and on 100% of the train sessions captured so far. Score both on the test sessions with the corrected
eval. Compare with copy-last and constant-velocity, overall and in the hold phase.

- **Clear gain from 50% → 100%:** more sessions will help. Continue capturing.
- **Flat:** more of the same data won't help. Stop and change something else (inputs, recipe, or start DAgger).

---

## 9. Phase 2: DAgger (corrections on the robot), after a policy beats copy-last offline

1. Run the policy closed-loop from the same start grid, inside the safety limits.
2. When it drifts or heads the wrong way, the operator takes over with the teleop (the policy stops at once). The
   operator corrects, then hands back or finishes.
3. Only the operator's segments are training data. `robot_control` already labels each moment as `POLICY` or expert.
4. Retrain on old data plus corrections. 2–3 rounds of ~30 episodes each.

*This addresses what demos alone can't: the policy never sees the states its own mistakes lead to.*
RL (a residual on top of the policy, with the view head as reward) is only worth considering after DAgger, and
only for the final centring.
