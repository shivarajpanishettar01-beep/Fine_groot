# Label rule: is the bifurcation in view?

Draft of 2026-12-24, written after viewing the ultrasound video of pilot episodes 0, 2, 4, 6 and 8, and aligned with the
annotation tool ([US_ANN](https://github.com/shivarajpanishettar01-beep/US_ANN), commit bb406a4). Not yet approved. Fix it before any v2 frame is labelled, and do not change it after a score has been seen.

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

**Decided on 2026-12-24 by the project owner: `split` is not scored.** A positive is then a frame with both checked branch
boxes, which a person has confirmed. US_ANN draws one `vein_2` box for both `trunk` and `split`; only an automatic stage
separates them, and the annotator cannot correct that stage.

**In replay**, `split` is handled on its own, because the bifurcation is already in the image:
- a detection during `split` is never a false alarm;
- if `split` leads straight into `branches`, the first detection in it counts as the true detection of that view;
- `split` does not count as search time.

This needs the `view_state` column in the label file. `unsure` frames get no such treatment.

## 5. Take the label from the boxes, not from the text

The pilot labels were read from the step instruction. In US_ANN (`usann/frame_desc.py`), when both branches are visible and
the probe slides toward the trunk, the instruction is "Scan along ... toward the trunk". Our phrase rule reads that as a
negative. This matches frames 475-662 of pilot episode 4. The instruction says what the robot should do; it is not a label
of what is visible.

For v2, use the exported `frame_states.<annotator>.jsonl` (boxes and `stage` for every frame):
- `branch_visible` = 1 when `branch_a` and `branch_b` are both visible in the checked boxes;
- `stage` is copied from the automatic draft and does not change when a person corrects the boxes. Where the two disagree,
  the checked boxes decide;
- boxes that nobody has checked are drafts and must not be used as labels.

`scripts/convert_us_ann.py` does this and writes the file below. It refuses an episode if a change of state was not looked
at by a person within ten frames, or if its frames do not match the dataset in time. It has not been run yet: test it on one
real export first.

## 6. File and review

CSV, one row per run of equal state, every frame covered once, both ends included:
`episode,start_frame,end_frame,view_state,branch_visible`. `scripts/build_labels.py` needs both of the last two columns.

- One person labels every episode. A second person labels 10% of the episodes without seeing the first labels.
- Report Cohen's kappa (`scripts/label_agreement.py`) on `view_state` and on `branch_visible` (target for `branch_visible`: at least 0.8).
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
