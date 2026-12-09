# Documentation index

Twenty-one documents accumulate over a project this long, and a flat list of
them is not a map. This orders them by **what you are trying to do**.

`STORY.md`, `README.md` and `HANDOFF.md` stay at the repository root:
the narrative, the install-and-run, and the current state. Everything else is
here.

---

## If you are new: read in this order

| # | file | what it answers |
|---|---|---|
| 1 | [`../STORY.md`](../STORY.md) | **what this project did and what it found**, in one page with every number sourced |
| 2 | [`../HANDOFF.md`](../HANDOFF.md) | what exists on disk right now, what is running, what to verify before acting |
| 3 | [`ULTRASOUND_FIRST.md`](ULTRASOUND_FIRST.md) | the diagnosis the whole project turns on: why one B-mode frame is not enough |
| 4 | [`../paper/main.pdf`](../paper/main.pdf) | the full record, 79 pp |

`HANDOFF.md` is reverse-chronological: newest state first, each dated section
a snapshot. Read the top one; older ones are the audit trail, not instructions.

---

## If you are about to trust a number

**Read these before quoting anything.** Each documents a failure that produced
a plausible number rather than a crash, and every one of them entered a
written record as a finding first.

| file | what it protects against |
|---|---|
| [`EVAL_PITFALLS.md`](EVAL_PITFALLS.md) | the seven ways an evaluation here has silently lied |
| [`AUDIT_AND_ROADMAP.md`](AUDIT_AND_ROADMAP.md) | the instrument audit: four failures, the pseudoreplication, the multiplicity |
| [`AUDIT.md`](AUDIT.md) | portable checklist for judging a run from its text artifacts alone |

The short version: the unit of analysis for a training-config claim is the
**run**, not the episode; no aggregate without an interval; and the noise floor
is **0.524 mm**, which is larger than most effects this project has reported.

---

## If you are running an experiment

| file | what it is |
|---|---|
| [`TRAINING.md`](TRAINING.md) | how to launch training, and what each knob does |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | what is planned, pre-registered predictions, scoring rules |
| [`PROJECT_REVIEW.md`](PROJECT_REVIEW.md) | the long-form record: every result, every dead end, and why |

**Pre-register predictions in the profile header before launching.** This is
not ceremony: the depth comparison received four different verdicts in two days
by choosing the slice after seeing the result.

---

## The experiment record, in the order it happened

| file | arm | outcome |
|---|---|---|
| [`REPORT_USONLY.md`](REPORT_USONLY.md) | E2 — ultrasound only, state provably masked | the image carries signal |
| [`ERROR_REDUCTION_REPORT.md`](ERROR_REDUCTION_REPORT.md) | — | where the error went and what moved it |
| [`V1_VISUAL_LAST4.md`](V1_VISUAL_LAST4.md) | V1 — 4 vision blocks | real against frozen, 1.4× the noise floor |
| [`V2_VISUAL_LAST8.md`](V2_VISUAL_LAST8.md) | V2 — 8 blocks | below the noise floor |
| [`V3_VISUAL_LAST12.md`](V3_VISUAL_LAST12.md) | V3 — 12 blocks | below the noise floor; predictions scored |
| [`PROJECT1_REPORT.md`](PROJECT1_REPORT.md) | — | project 1 write-up |
| [`OVERNIGHT_REPORT.md`](OVERNIGHT_REPORT.md) | — | overnight run reports |

The noise-floor control itself has no doc — its record is
[`../results/V1-visual-last4-seed43/RESULTS.md`](../results/V1-visual-last4-seed43/RESULTS.md).

---

## If you are working on the rig or capture

| file | what it is |
|---|---|
| [`DATA_COLLECTION.md`](DATA_COLLECTION.md) | the rig, the bags, and what a real collection run needs |
| [`CAPTURE_PIPELINE.md`](CAPTURE_PIPELINE.md) | rosbag → LeRobot → a new embodiment: the wave-1 capture path |
| [`CAPTURE_PROJECT_SPEC.md`](CAPTURE_PROJECT_SPEC.md) | build spec for `us-capture`, a standalone capture project |

**The binding constraint, unchanged since 2026-09-14:** the UR7e has no wrist
camera, and every good arm requires one. Nothing in `runs/` can execute a
forward pass on the target hardware until one is mounted.

---

## Working notes

| file | what it is |
|---|---|
| [`NOTES.md`](NOTES.md) | the running lab notebook |
| [`PAPER_NOTES.md`](PAPER_NOTES.md) | notes feeding `paper/` |
| [`ARCHIVED_TO_DRIVE_2026-09-21.md`](ARCHIVED_TO_DRIVE_2026-09-21.md) | what went to cold storage and when |
