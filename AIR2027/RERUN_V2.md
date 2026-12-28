# Before training on the v2 data

Written 2026-12-22 after checking the pilot labels against the ultrasound video. Work through it in order. Do not train
before the labels are corrected and the tests pass.

## 1. Dataset

### 1.1 Label what is visible, not what the operator is doing (blocker)
The pilot labels come from step descriptions, and some do not match the image:
- Episode 4 (the only labelled S1 episode): 38 evenly spaced frames of its 188 negatives were viewed, and all 38 show two
  vessels. They are labelled "Scan along bifurcated vein toward the trunk".
- Episode 2 (S2): the image is almost identical just before and just after the label turns positive (correlation 0.998).

**The rule is in [docs/LABEL_RULE.md](docs/LABEL_RULE.md).** Every frame gets a state (`trunk`, `split`, `branches`, `other`,
`unsure`) from the ultrasound video, and `branch_visible` (1, 0 or -1) is derived from it. The label
comes from the vein 2 state that a person checked in US_ANN, not from the step description. Frames in
which the branches are still joining (`split`) are not scored (decided 2026-12-24).

Keep the step description as well. For `other` frames it still says which vein the probe is on: the frame-level score uses
only contact frames on the bifurcated vein. A `trunk` frame counts as one without the description. Frames on other veins
are used in training (hard negatives) and in replay.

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

The changes below were written on 2026-12-22 and 2026-12-24 (10 to 15). Their tests pass on
made-up data (2026-12-28), but **the scripts have not been run on a real scan yet**. Run `make test` before anything else.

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
| 10 | `scripts/convert_us_ann.py`, `scripts/label_agreement.py` | US_ANN export to branch labels, and Cohen's kappa of two annotators |
| 11 | `scripts/run_exact_tests.py` | On v2 the swap test uses ranks, because the raw scores of two methods have different ranges |
| 12 | `scripts/run_time_matched.py` | AUROC on pairs at the same moment of two episodes, where timing cannot help |
| 13 | `scripts/compare_blocks.py` | Same block against other block, same frames, same number of training sessions |
| 14 | `scripts/check_decision.py`, `configs/decision_v2.yaml` | Applies the paper's decision rule; refuses while a limit is empty |
| 15 | `src/bifdet/detection/rule.py`, `src/bifdet/eval/replay.py` | Detections while the branches are still joining are not false alarms |
| 16 | `scripts/suspicious_frames.py`, `src/bifdet/data/label_check.py` | Lists the frames of a US_ANN export that a person should look at again |

Known limits:
- LoRA and the CNN are trained on the whole training block, so in the calibration only the head is new to the left-out
  session. Their threshold can still be too optimistic.
- In replay, a detection on an `unsure` frame counts as a false detection, so keep `unsure` for frames that really cannot be
  judged. A detection on a `split` frame does not (docs/LABEL_RULE.md, section 4).
- ACT, Diffusion, the action fine-tune and the wrist-camera rows are not set up for v2. `groot_full.yaml` still has the
  pilot's 600 steps.
- Items 12 and 13 are not in the main table yet. Add them once there is something to show.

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
1. **Session or training size:** train on the same number of sessions from the same block and from the other block, and
   test on the same frames (step 7 below).
2. **Label or model:** on the pilot, rescore the existing models with corrected labels for the test session only.
   The S1 models themselves cannot be repaired, because episode 4 has almost no true negatives.

## 4. Order of work

`<GPU>` stands for `conda run --no-capture-output -n sonata-groot python`; plain `python` is the analysis environment.

**1. Files to prepare**
- `data/v2/labels/episode_sessions.json`: `{"episode_to_session": {"0": "<session>", ...}}`
- `data/v2/splits/blocks.json`: `{"S1": ["<session>", ...], "S2": ["<session>", ...]}`
- the image labels: a `branch_visible` column in the dataset, or a CSV with the columns
  `episode,start_frame,end_frame,view_state,branch_visible,label_source` (both ends included, every frame covered once)

**2. Labels and checks.**
```bash
make test
export BIFDET_RUN=v2
python scripts/suspicious_frames.py --export <us_ann export> --annotator <name>      # look at these in US_ANN first
python scripts/convert_us_ann.py --export <us_ann export> --dataset <export> --episodes <map> --annotator <name> \
    --out data/v2/labels/branch_segments.csv
python scripts/label_agreement.py data/v2/labels/branch_segments.csv <second annotator's file>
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
python scripts/check_decision.py
```
`paper/main.tex` is now the pilot-only AIR 2027 paper and has no v2 table. Use `\input{generated/tab_main}` in the follow-up paper.

**7. Is it the session, or the timing?** `compare_blocks.py --list` prints the splits to score. The LoRA splits end in
`__steps<N>`: train them with the name before that ending and `--steps <N>`, after mining their hard negatives.
```bash
python scripts/run_time_matched.py --split s1_to_s2 --seed 0
python scripts/run_time_matched.py --split s2_to_s1 --seed 0
python scripts/compare_blocks.py --list
python scripts/evaluate_frame.py --tasks branch_view --methods <method> --splits <its splits>
python scripts/compare_blocks.py --seed 0
```

The decision rule of the paper has four parts: LoRA above time-only with p < 0.05 in both directions; LoRA above
BIFURC-like, raw pixels and the raw-pixel CNN in both directions; a true detection in at least a fixed share of the target
episodes; and a false detection in at most a fixed share of the non-target episodes. **Both shares are still open: write
them into `configs/decision_v2.yaml` and commit them before the first score is seen.** The rule is met only if it holds for
all three seeds.
