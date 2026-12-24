# Label rule: is the bifurcation in view?

Draft of 2026-12-24, written after viewing the ultrasound video of pilot episodes 0, 2, 4, 6 and 8. Not yet approved.
Fix it before any v2 frame is labelled, and do not change it after a score has been seen.

![Example frames](readme/label_states.png)

## 1. Give every frame one state

Label the ultrasound video, not the step description. Play the video forwards and backwards; do not judge isolated frames.

| `view_state` | What the image shows |
|---|---|
| `trunk` | One lumen on the bifurcated vein, under one unbroken bright top wall |
| `split` | The branches are joining: the top wall dips in the middle or has two arcs, or a wedge of tissue starts between the lumens, but no tissue band runs the full height |
| `branches` | The two branches as separate lumens, with a band of grey tissue between them from the top wall to the bottom wall |
| `other` | Probe in contact, but showing one branch only, another vein, or no vein |
| `unsure` | No contact, a frame that cannot be read, or two vessels that cannot be confirmed as the two branches |

## 2. Are these two vessels the two branches?

Two lumens are not enough, because the phantom has other veins beside the bifurcated one. Accept them as `branches` only if:

1. the same two lumens can be followed, without losing either, to a frame in which they join; or
2. the recorded probe position shows that the probe is over the branches.

If neither holds, use `unsure`. If a third vein is also visible, the frame is still `branches` when the two branches pass
this check.

## 3. Details that decide close cases

- Judge the gap between the lumens themselves. The dark column below a vessel is partly shadow.
- A lumen can look like a small dark oval or a tall dark column. This does not change its state.
- Both lumens must be inside the image. If one is cut by the edge or lost in shadow, use `other`.
- Direction does not matter. Moving toward the trunk with two separate lumens is still `branches`.
- At a change of state, choose the first frame in which the new state is clear.

## 4. From state to the detector's label

| `view_state` | `branch_visible` |
|---|---|
| `branches` | 1 |
| `split` | **open: 1 or 0** (see below) |
| `trunk`, `other` | 0 |
| `unsure` | -1, not scored |

**Open decision.** `split` is the bifurcation itself, so a robot that must find it should not be penalised for reporting
it there. That argues for 1, and the paper would then define a positive as "the vein is dividing or divided". The present
text of the paper ("both branches visible as separate lumens") gives 0. Because `view_state` is stored, either choice can
be derived without labelling again, but the choice has to be made before scoring.

## 5. File and review

CSV, one row per run of equal state, every frame covered once, both ends included:
`episode,start_frame,end_frame,view_state,branch_visible`. `scripts/build_labels.py` reads `branch_visible` and ignores
`view_state`.

- One person labels every episode. A second person labels 10% of the episodes without seeing the first labels.
- Report Cohen's kappa on `view_state` and on `branch_visible` (target for `branch_visible`: at least 0.8).
- Settle disagreements by watching the video together, before any model is scored.

## 6. What the rule gives on the pilot (draft, to be checked by a person)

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
