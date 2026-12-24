# Before training on the v2 data

Written 2026-12-22 after checking the pilot labels against the ultrasound video. Work through it in order. Do not train
before the labels are corrected and the tests pass.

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

The changes below were written on 2026-12-22. **They have not been run yet, and neither have their tests.** Run `make test`
before anything else.

Set `BIFDET_RUN=v2` in the shell. Labels and splits are then read from `data/v2/`, results go to `results/v2/`, and the
pilot's files are not touched. Without it, every script works on the pilot as before.

| # | File | Change |
|---|---|---|
| 1 | `src/bifdet/data/labels.py`, `scripts/build_labels.py` | `branch_visible` decides the branch-view label, so "toward the branches" frames are scored. A v2 run without it is refused. The pilot keeps the phrase rule |
| 2 | `src/bifdet/utils/io.py` | Separate folders for each run. Scripts that describe the pilot refuse to run on v2 |
| 3 | `scripts/run_exact_tests.py` | Above 15 test episodes: 100,000 random swaps. New `--split` and `--seed` |
| 4 | `scripts/train_groot.py`, `scripts/train.py`, `scripts/train_policy.py` | The seed is in every feature and weight file name, and evaluation loads the seed it is asked for |
| 5 | `scripts/cache_frames.py` | `--dataset`, and videos that hold several episodes |
| 6 | `src/bifdet/data/labels.py` | "Follow one branch" has its own phase, `one_branch` |
| 7 | `src/bifdet/eval/protocol.py` | The threshold is calibrated by leaving out one session of the training block |
| 8 | `configs/backbone/groot_lora_v2.yaml` | The number of steps is empty on purpose, and training refuses to start until it is chosen |
| 9 | `scripts/make_v2_table.py` | Writes the main table (`paper/generated/tab_main.tex`). The figures and text of `make_paper_assets.py` stay pilot-only |

Known limits:
- LoRA and the CNN are trained on the whole training block, so in the calibration only the head is new to the left-out
  session. Their threshold can still be too optimistic.
- In replay, a detection on a frame marked `-1` counts as a false detection. Keep `-1` for frames that really cannot be judged.
- ACT, Diffusion, the action fine-tune and the wrist-camera rows are not set up for v2. `groot_full.yaml` still has the
  pilot's 600 steps.
- The first extra test of section 3 (session or training size) has no script yet.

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

`<GPU>` stands for `conda run --no-capture-output -n sonata-groot python`; plain `python` is the analysis environment.

**1. Files to prepare**
- `data/v2/labels/episode_sessions.json`: `{"episode_to_session": {"0": "<session>", ...}}`
- `data/v2/splits/blocks.json`: `{"S1": ["<session>", ...], "S2": ["<session>", ...]}`
- the image labels: a `branch_visible` column in the dataset, or a CSV with the columns
  `episode,start_frame,end_frame,branch_visible` (both ends included, every frame covered once)

**2. Labels and checks**
```bash
make test
export BIFDET_RUN=v2
python scripts/build_labels.py --dataset <export> --branch-labels <segments.csv>
python scripts/check_session.py --session <session>      # for every session
python scripts/build_splits.py
```
`build_labels.py` lists the episodes where the image label and the step description disagree. Look at them.

**3. Methods without training.** If time-only is still high (gate: 0.65 within a session), look at the data before going on.
```bash
<GPU> scripts/cache_frames.py --dataset <export>
<GPU> scripts/train_groot.py frozen
python scripts/score_bifurc_like.py
python scripts/evaluate_frame.py --tasks branch_view --methods time_only_frac time_only_elapsed pixels bifurc_like groot_frozen_bmode
```

**4. Number of LoRA steps**, for each direction from its own training block. Using one value from both blocks would let the
test block influence the choice. For S1, with each session left out in turn and a few values of N:
```bash
python scripts/mine_hard_negatives.py --splits s1_dev_<session>
<GPU> scripts/train_groot.py lora --tasks branch_view --splits s1_dev_<session> --steps <N>
python scripts/evaluate_frame.py --tasks branch_view --methods groot_lora --splits s1_dev_<session>__steps<N>
```
Do the same with `s2_dev_<session>`, then write both values into `configs/backbone/groot_lora_v2.yaml`.

**5. Final training**, for `--seed` 0, 1 and 2
```bash
python scripts/mine_hard_negatives.py                    # once
<GPU> scripts/train_groot.py lora --tasks branch_view --seed 0
<GPU> scripts/train.py --config configs/backbone/raw_cnn.yaml --tasks branch_view --seed 0
python scripts/evaluate_frame.py --tasks branch_view --methods groot_lora raw_cnn --seed 0
python scripts/evaluate_robot.py --methods groot_lora raw_cnn --seed 0
python scripts/run_exact_tests.py --split s1_to_s2 --seed 0
python scripts/run_exact_tests.py --split s2_to_s1 --seed 0
```

**6. Replay of the fixed methods, and the table**
```bash
python scripts/evaluate_robot.py --methods time_only_elapsed pixels bifurc_like groot_frozen_bmode
python scripts/make_v2_table.py
```
Then replace the table with empty cells in `paper/main.tex` by `\input{generated/tab_main}`.

The decision rule of the paper has three parts: LoRA above time-only with p < 0.05 in both directions, LoRA above BIFURC-like
in both directions, and false detections in no more than a fixed share of the non-target episodes (both directions
together). **That share is still open: choose it before the first score is seen.** Read the rule for each seed separately and
call it met only if it holds for all three.
