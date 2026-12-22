# Before training on the v2 data

Written 2026-12-22 after checking the pilot labels against the ultrasound video. Work through it in order. Steps marked
**blocker** change the result; do not train before they are done.

## 1. Dataset

### 1.1 Label what is visible, not what the operator is doing (blocker)
The pilot labels come from step descriptions, and some do not match the image:
- Episode 4 (the only labelled S1 episode): 38 evenly spaced frames of its 188 negatives were viewed, and all 38 show two
  vessels. They are labelled "Scan along bifurcated vein toward the trunk".
- Episode 2 (S2): the image is almost identical just before and just after the label turns positive (correlation 0.998).

Add one column per frame, `branch_visible`, judged from the image alone:

| Value | Meaning |
|---|---|
| 1 | both branch lumens visible and separated by tissue |
| 0 | probe in contact, and the above is not true (one lumen, touching lumens, one branch, another vein) |
| -1 | no contact, or cannot be judged; not scored |

Keep the step description as well. It still says which vein the probe is on: the frame-level score uses only contact
frames on the bifurcated vein, and frames on other veins are used in training (hard negatives) and in replay.

Rules that caused the pilot errors, or would cause new ones:
- Moving back toward the trunk while both lumens are still separate is **1**. The phrase "toward the trunk" does not
  make a frame negative.
- "Scan along ... toward the branches" is **0** until the lumens separate, then **1**.
- Two vessels in the image are not enough: they must be the two branches, not a branch and a neighbouring vein.

### 1.2 Review
- One person checks every change point against the video. A second person labels 10% of the episodes without seeing the
  first labels. Report Cohen's kappa (protocol target: at least 0.8).
- Do this before any model is scored, and do not change labels after seeing scores.

### 1.3 Keep the data clean
- Do not mix the pilot episodes into the v2 blocks. The pilot stays a separate, earlier experiment.
- Give each recording session its own id, and keep each session in one block only.
- Put three sessions in each block, with similar numbers of episodes, and fix the blocks before training.
- Discard episodes with a force above 15 N, lost contact in the middle, or the script not followed.
- Record gain, focus, depth, dynamic range and frame averaging for every session.

### 1.4 No re-recording is needed if
every session passes the gates of `scripts/check_session.py` with the corrected labels. Record more only where a session
fails, or where a type (one branch only, view at the start, wrong vein) is missing.

## 2. Code

| # | File | Problem | Change |
|---|---|---|---|
| 1 **blocker** | `src/bifdet/data/labels.py` | Frames described as "toward the branches" are left out of the task (322 frames in the pilot). In v2 these are the frames just before the view, so the frame-level test would skip the approach, and a T-short episode would have no scored negative | Use `branch_visible` when the column exists. Keep the old phrase rule for the pilot |
| 2 **blocker** | `src/bifdet/utils/io.py` | Labels, splits, features and scores have fixed paths, so a v2 run overwrites the pilot results | Separate folders per dataset |
| 3 **blocker** | `scripts/run_exact_tests.py` | It enumerates 2^n swaps. Seven episodes give 128; about 78 test episodes would never finish | Random swaps (for example 100,000) above about 15 episodes |
| 4 **blocker** | `scripts/train_groot.py`, `scripts/train.py` | The seed is not in the feature file name, so three seeds overwrite one another | Add the seed to the name, and load it by seed |
| 5 | `scripts/cache_frames.py` | It reads the pilot path only and assumes one video file per episode | Take `--dataset`, and read the episode's file and time range from `meta/episodes` |
| 6 | `src/bifdet/data/labels.py` | "Follow one branch" and "follow the branches" share a phase, so the auxiliary loss treats a negative and a positive as the same class | Give one-branch frames their own phase |
| 7 | `src/bifdet/eval/protocol.py` | The threshold is calibrated by leaving out one episode, so it never sees a new session | Leave out one *session* of the training block |
| 8 | `configs/backbone/groot_lora.yaml` | 600 steps were set for one training episode | Choose the steps on a held-out session of the training block, then fix them for all seeds and both directions |
| 9 | `scripts/make_paper_assets.py` | Session names and sentences for one training episode are fixed in the code | Read the blocks; new captions for v2 |

`check_session.py` needs change 1 first: gate G1 is computed on the scored frames.

## 3. Runs

Fix this list before the first score is seen.

| Run | Seeds | Why |
|---|---|---|
| Time-only (position and elapsed seconds) | - | the control every row is compared with |
| Raw pixels, BIFURC-like | - | simple image baselines |
| GR00T-H frozen, B-mode only | - | what the features hold without training |
| GR00T-H LoRA | 3 | the main method |
| Raw-pixel CNN | 3 | a trained image baseline without a VLA |
| Full fine-tune, action fine-tune, ACT, Diffusion | as time allows | not in the main v2 table |

For each: train on block 1 and test on block 2, then the reverse.

Two extra tests answer the open questions of the paper:
1. **Session or training size:** train on the same number of episodes from the same block and from the other block, and
   test on the same frames.
2. **Label or model:** on the pilot, rescore the existing models with corrected labels for the test session only.
   The S1 models themselves cannot be repaired, because episode 4 has almost no true negatives.

## 4. Order of work

1. Send the v2 labels and ultrasound videos for a label check (three episodes of each type are enough to start).
2. Correct the labels, then run `check_session.py` on every session.
3. Make the code changes above and run `make test`.
4. Run time-only, raw pixels and frozen GR00T-H first. If time-only is still high (gate: 0.65 within a session), stop and
   look at the data before training LoRA.
5. Train LoRA and the CNN, evaluate frames and replay, then run the tests.
6. Copy back `results/` and `data/labels/`. The tables and figures are generated from them.
