# Label rule: is the bifurcation in view?

Draft of 2026-12-24, written after viewing the ultrasound video of pilot episodes 0, 2, 4, 6 and 8, and aligned with the
annotation tool ([US_ANN](https://github.com/shivarajpanishettar01-beep/US_ANN), branch `claude/stoic-faraday-e2gs5o`, which adds the vein 2 state step). Not yet approved. Fix it before any v2 frame is labelled, and do not change it after a score has been seen.

![Example frames](readme/label_states.png)

## 1. Give every frame one state

Label the ultrasound video, not the step description. Play the video forwards and backwards; do not judge isolated frames.

| `view_state` | What the image shows, at the level of the bright cap (top wall) | In US_ANN |
|---|---|---|
| `trunk` | One smooth cap on the bifurcated vein | stage `trunk`, one box `vein_2` |
| `split` | Two humps that are still joined: the cap runs from one into the other, or a bright V sits between them | stage `bifurcation`, one box `vein_2` |
| `branches` | Two complete caps with phantom material between them, or two separate dark circles | stage `branches`, boxes `branch_a` and `branch_b` |
| `other` | Probe in contact, but showing one branch only, another vein, or no vein | one branch box, `vein_1`, `vein_3`, `vein_4`, or no box |
| `unsure` | No contact, a frame that cannot be read, or two vessels that cannot be confirmed as the two branches | - |

## 2. Are these two vessels the two branches?

Two lumens are not enough, because the phantom has other veins beside the bifurcated one. In US_ANN the vein name comes
from the robot position and the depth, so two checked boxes `branch_a` and `branch_b` settle it. Without them, accept two
vessels as `branches` only if they can be followed, without losing either, to a frame in which they join. Otherwise use
`unsure`. A third vein in the image does not change the state.

## 3. Details that decide close cases

- Judge at the cap, not further down. A vein often shows a bright cap (its top wall) with a dark column below it, and the far
  wall is hidden. Whether two shadow columns touch does not matter.
- A vein can also show as a small dark circle without a dark column. The veins are filled with fluid (project owner,
  2026-12-24), so the look does not tell what is inside. The same vein can change between the two looks; this does not
  change its state.
- Both lumens must be inside the image. If one is cut by the edge or lost in shadow, use `other`.
- Direction does not matter. Moving toward the trunk with two separate lumens is still `branches`.
- At a change of state, choose the first frame in which the new state is clear.

## 4. From state to the detector's label

| `view_state` | `branch_visible` |
|---|---|
| `branches` | 1 |
| `split` | -1, not scored |
| `trunk`, `other` | 0 |
| `unsure` | -1, not scored |

A `trunk` frame is always scored as a negative, whatever the step description says (project owner, 2026-12-28): the image
already shows the bifurcated vein. An `other` frame is scored only if the description says that the probe is on the
bifurcated vein, because the state alone does not tell one branch from another vein.

**Decided on 2026-12-24 by the project owner: `split` is not scored.** A positive is then a frame with both checked branch
boxes, which a person has confirmed. US_ANN draws one `vein_2` box for both `trunk` and `split`. An automatic stage separates
them in the draft, and since 2026-12-28 the annotator can correct it.

**In replay**, `split` is handled on its own, because the bifurcation is already in the image:
- a detection during `split` is never a false alarm;
- if `split` leads straight into `branches`, the first detection in it counts as the true detection of that view;
- `split` does not count as search time.

This needs the `view_state` column in the label file. `unsure` frames get no such treatment.

## 5. Take the label from the checked state, not from the text

The pilot labels were read from the step instruction. In US_ANN (`usann/frame_desc.py`), when both branches are visible and
the probe slides toward the trunk, the instruction is "Scan along ... toward the trunk". Our phrase rule reads that as a
negative. This matches frames 475-662 of pilot episode 4. The instruction says what the robot should do; it is not a label
of what is visible.

For v2, use the exported `frame_states.<annotator>.jsonl`:
- US_ANN drafts the state (section 1) from the boxes. A person accepts or corrects it for every frame, and that value is the
  label. The first automatic value is kept beside it;
- the person's state and the boxes must agree. A difference of up to ten frames at a change is allowed, and the person's
  state is used;
- US_ANN asks for the state only on episodes with vein 2. An episode without any vein 2 box takes its state from the boxes,
  which a person must have checked within ten frames of every change;
- a state that nobody has checked is a draft and must not be used as a label.

`scripts/convert_us_ann.py` does this and writes the file below. It lists the frames and writes nothing if one of these
points fails, if the export is from an older US_ANN, or if its frames do not match the dataset in time. It has not been run
on a real export yet: test it on one first.

## 6. File and review

CSV, one row per run of equal state and source, every frame covered once, both ends included:
`episode,start_frame,end_frame,view_state,branch_visible,label_source`. `scripts/build_labels.py` needs `view_state` and
`branch_visible`. `label_source` is `accepted`, `corrected` or `boxes`; a file with `automated` rows is a draft and is refused.

- One person labels every episode. A second person labels 10% of the episodes without seeing the first labels.
- Report Cohen's kappa (`scripts/label_agreement.py`) on `view_state` and on `branch_visible` (target for `branch_visible`: at least 0.8).
- List the places worth a second look with `scripts/suspicious_frames.py`: a state of a few frames, trunk next to branches
  without a split, a short gap in the vein 2 boxes, a state that does not fit the boxes, and a place where the other scans of
  the session show something else. Do this before any score is seen. The list never changes a label; corrections are made
  in US_ANN. Its limits are proposed values.
- Settle disagreements by watching the video together, before any model is scored.

## 7. What the rule gives on the pilot (draft, to be checked by a person)

Read from still frames 3 to 30 frames apart, so the change points are approximate. Episodes 1, 3, 5, 7 and 9 were not
available and have not been viewed.

| Episode | Frames | State | Present label |
|---|---|---|---|
| 0 (S2) | 268-327 | trunk | negative |
| | 328-455 | split | negative |
| | 456-499 | trunk | negative |
| | 500-527 | split | negative |
| | 528-661 | branches | negative to 546, then positive |
| 2 (S2) | 268-651 | unsure: two vessels throughout, never seen to join | negative or left out, then positive from 589 |
| 4 (S1) | 398-648 | branches | positive to 474, then **negative** |
| | 649-743 | split | negative to 662, then positive |
| 6 (S2) | 485-766 | branches (one lumen is near the edge at the start) | negative, left out, then positive from 640 to 759 |
| | 767-794 | split | left out |
| | 795-890 | trunk | left out, then negative |
| 8 (S2) | 274-424 | trunk, sliding away from about 389 | negative to 388 |
| | 425-700 | other vein | outside the task |

In episode 4 the present negatives show clearly separate branches, while most of the second positive window shows the
branches joining. This could explain AUROC values below 0.5 in both directions. It is a hypothesis until the existing
scores are compared with reviewed labels.
