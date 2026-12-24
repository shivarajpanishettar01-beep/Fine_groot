# AIR2027 — bifurcation-view detection benchmark (target venue: AIR 2027)

**Working title:** VLA-Based Bifurcation-View Detection in Ultrasound: A Controlled Session-Held-Out Benchmark.

This is the detection-only fork of the dual-head paper. It keeps the **view head** only. The stop head, hazard
model, commit rule, chunk selector and pause analysis are not ported. The parked dual-head work is in
`../sonata-groot/archive/dual_head/` and in the rss27 repos on the data SSD.

Since 2026-12-22 the paper covers one task, **branch view**: is the bifurcation in view? The code still computes vein
identity, because the faithfulness check reproduces it, but the paper mentions it only in one Discussion sentence.

The project rules (`AGENT_CONTEXT.md`, as given 2026-12-08) apply to everything here. In particular:
- session-held-out splits only;
- the threshold is chosen on the training session;
- the time-only control appears in every table;
- no invented numbers;
- every table and figure is generated from `results/`.

## Status (2026-12-08)

| Step | State |
|---|---|
| Labels, splits, detection rule, metrics, stats, tables, figures | built and tested (23 tests) |
| **Faithfulness check** (migration steps 4–5) | **PASS: 28 of 28 rows reproduce the source paper.** All GR00T rows and the time control are exact to 4 decimals: 0.88 vein / 0.18 branch / 0.87 time-only. Largest difference 0.0026 (`results/faithfulness.json`) |
| Time-only, pixels, frozen GR00T-H (3 camera choices), action-FT ×3 seeds, BIFURC-like, MLP head | scored, Table 1 / 3 cells filled |
| Raw-pixel CNN | trained on the training session, scored |
| LoRA GR00T-H (ours) | built: `scripts/train_groot.py lora` (GPU env); 1 seed, 600 steps per (task, split), ~11 min each |
| Frozen GR00T-H, B-mode only (`groot_frozen_bmode`) | the like-for-like frozen row for LoRA (same pipeline, every frame, so it also gets robot replay) |
| Full fine-tune GR00T-H (`groot_full`) | built: `scripts/train_groot.py full`; same pipeline/objective as LoRA, all vision + language-layer weights trainable (fp32 master) |
| ACT / Diffusion Policy encoders | built: LeRobot 0.6.0 models vendored in `src/bifdet/third_party/lerobot` (PyPI unreachable from the lab PC), trained by behaviour cloning on the negative control's data (`scripts/prepare_bc_data.py`, `scripts/train_policy.py`) |
| Robot-level replay (Table 2) | time-only, pixels, BIFURC-like done. GR00T rows need features for **every** frame; the cache covers only the 3,743 labelled task frames |

## Setup: two environments

| Env | Used for | Command prefix |
|---|---|---|
| `base` (`/home/user/anaconda3/bin/python`; Python 3.14, scikit-learn 1.9, pandas 3, scikit-image 0.26) | labels, heads, evaluation, stats, tables, figures. Same versions as the source paper's RUN4 analysis, which is why the reproduction is exact | `make <target>` |
| `sonata-groot` (torch 2.7, GR00T-H, PyAV) | frame decoding, GR00T feature extraction, CNN / LoRA training | `conda run -n sonata-groot python ...` |

The data SSD must be at `/media/user/Extreme SSD`. While it is mounted as `Extreme SSD1`, run commands with
`BIFDET_SSD_ROOT="/media/user/Extreme SSD1"`.

```bash
make labels splits faithfulness      # must print PASS before anything else is trusted
make eval_frame eval_robot ablations tables figures
make test
```

## Data

- **Labelled dataset:** `{ssd}/us_vein2_openh_submit` (LeRobot v3.0, 30 fps, 10 episodes, 8,927 frames, vein_2).
  It has a free-text step description per frame; `src/bifdet/data/labels.py` parses it.
- **Sessions:** S1 = `session_20261124`, episodes 4 and 7. S2 = `session_20261125`, episodes 0–3, 5, 6, 8 and 9.
  The episode-to-session map comes from the source paper's force-trace matching
  (`data/labels/episode_sessions.json`).
- **Cached GR00T features:** the source paper's RUN4 cache (`{ssd}/code/run4/.../results/view_head_vla/features`).
  - Base N1.7 backbone and the 3 RUN3 action-fine-tuned seeds.
  - Mean over image tokens: `emb_all`, `emb_cam0` (wrist) and `emb_cam1` (ultrasound).

### Task sizes on the existing data

| Task | S1 frames (pos) | S1 episodes | S2 frames (pos) | S2 episodes |
|---|---|---|---|---|
| branch view | 347 (159) | **1** (ep 4) | 1,919 (298) | 7 |

## Every Table 1 row on the existing data (2026-12-08, seed 0: a pilot)

All rows go through the same shared logistic head, threshold rule and splits. Cross-session branch-view AUROC:

| Row | S1→S2 | S2→S1 |
|---|---|---|
| Time-only control | **0.87** | 0.51 |
| Raw pixels | 0.30 | 0.66 |
| Raw-pixel CNN | 0.28 | 0.29 |
| Frozen GR00T-H (B-mode only) | 0.14 | 0.15 |
| LoRA GR00T-H (ours) | 0.24 | 0.14 |
| Full fine-tune GR00T-H | 0.13 | 0.10 |
| BIFURC-like | 0.48 | 0.45 |
| ACT encoder | 0.11 | 0.35 |
| Diffusion encoder | 0.33 | 0.43 |

**Branch view.** No image row beats the time-only control cross-session.
- LoRA vs time-only: exact p = 0.016, the smallest value seven test episodes allow; 0.11 after Holm correction.
- LoRA vs every other row: p ≥ 0.11, so not significant.

**S1 is a single episode,** so these numbers are a pilot.

## First LoRA result (2026-12-08, seed 0, existing data: a pilot)

| Branch view, S1→S2 | AUROC [95% CI] |
|---|---|
| Time-only control | **0.87** [0.76, 0.96] |
| Frozen GR00T-H, B-mode only | 0.14 [0.05, 0.29] |
| LoRA GR00T-H (ours) | 0.24 [0.10, 0.46] |

**Branch view.**
- LoRA vs the time-only control: ΔAUROC −0.63, exact permutation p = 0.016 (0.11 after Holm correction).
- LoRA vs frozen: ΔAUROC +0.11, p = 0.11.
- Within S2 (other episodes of the same session), LoRA features score 0.88, but only 0.19 on a new session.

**Robot replay, S1→S2.** LoRA detects 1 of 3 target episodes and fires on all 5 non-target episodes (2.6 FP/min).
Eight of its ten false detections are on the first frame of an episode: the S1 threshold (0.0004) does not transfer, and
specificity on S2 is 0.00 instead of 0.90. Seven of the eight image-based detectors fail in the same way.

**Fig 5 timelines.** These are not drawn for LoRA: no S1→S2 episode is a clean true detection, and the script
refuses to substitute one.

**Reading.** On this data the branch-view result is the NEGATIVE outcome of AGENT_CONTEXT.md. The training side
of S1→S2 is a single episode, so this is not yet a test of the method.

## Findings that change how the paper should be written

1. **S1 has one usable episode.** (Fixed for the new data by protocol v2. Splits now take blocks of several
   sessions per side: `data/splits/blocks.json`.)
   - Effect on S1→S2: the head is trained on a single episode. A leave-one-episode-out threshold is impossible,
     so θ falls back to in-sample scores, and the calibration file records `theta_source: in_sample`.
   - Effect on S2→S1: there is one test episode, so the bootstrap interval collapses to a point.
   - Every number on the existing data is therefore a pilot. The new capture needs ≥ 2 balanced sessions with many
     episodes each.
2. **The source paper's "branch view" positive is wider than "both lumens visible".**
   - Its rule matches the phrase "branches of". That covers "keep both branches of … in view" and also "follow the
     branches of bifurcated vein".
   - `branch_view` reproduces the paper. `branch_view_strict` uses "both branches of" only and is a Table 3 row.
   - Settled for the new data by protocol v2's vocabulary: "Follow the branches" only when both lumens are visible and
     separate, "Follow one branch" otherwise. With that, the paper's rule is the anatomical label.
3. **The source paper's features include the wrist camera.**
   - Its φ is the mean over wrist **and** ultrasound tokens. The wrist camera sees the phantom from outside, so it
     can carry probe position (and so vein identity) without any anatomy.
   - The main rows here use ultrasound tokens only (`*_us`). Ultrasound-only frozen features score *higher* on vein
     identity S1→S2 (0.88 vs 0.82 with both cameras), while the wrist tokens alone score 0.69.
4. **The time control.**
   - The paper's control is position in the episode (frame / last frame). It is not causal, because it uses the
     episode length.
   - Both clocks are reported: `time_only_frac` (the paper's, Table 1) and `time_only_elapsed` (causal, used for
     replay). On this data they give the same AUROC, because every episode is about 30 s long.
5. **Language cannot change the pooled image-token features.**
   - Image tokens come before the text, and attention is causal; measured cosine is 1.0 (sonata-groot, 2026-12-07).
   - "Language on/off" is therefore an ablation of LoRA only, never of the frozen rows.
6. **Within-session vs new-session (Fig 6).**
   - On branch view, frozen GR00T-H scores 0.90 AUROC between episodes of the same session but 0.25 on a new
     session. Raw pixels go from 0.95 to 0.48.
   - This is the main pilot result: what the features learn does not transfer across sessions.
   - In every branch-view row so far, the time-only control (0.87 S1→S2) is the best.

## Deviations from the spec, and why

| Spec | Here | Why |
|---|---|---|
| `src/data`, `src/backbones`, … | `src/bifdet/data`, `src/bifdet/backbones`, … | A top-level package named `data` collides with the repo's `data/` folder and with other packages; same sub-layout |
| `groot_frozen` = "fine-tuned weights, frozen" | `groot_frozen` = **base** N1.7 backbone; `groot_action_ft` = the fine-tuned (action) checkpoint | The only fine-tuned checkpoints are action fine-tunes, which would make frozen and action_ft identical. The paper's 0.88 / 0.18 come from `action_ft` (`ft_s*`), not from the base model (0.82 / 0.36) |
| "reproduce 0.88 / 0.18 with groot_frozen" | reproduced with `groot_action_ft`, mean of 3 seeds, wrist + ultrasound tokens | Same reason |
| Threshold "selected on the training session" | leave-one-episode-out scores inside the training session; in-sample when it has only 1 episode | In-sample scores of a 2048-d logistic head are close to perfectly separated, which makes θ meaningless |
| Table 1 row list | adds the source paper's raw-pixel row and the causal time-only row | Reproduction and the online clock |
| Temporal head | `WindowMeanHead` (sklearn) on cached features; `GRUHead` (torch) for LoRA | The CPU env has no torch |
| ACT / diffusion rows | LeRobot 0.6.0 ACT / DiffusionModel nn.Modules vendored unchanged (Apache-2.0), with config shims; chunk / horizon 16 instead of 100 / 64 | LeRobot could not be installed (no PyPI access); horizon matched to GR00T-H's 16 |

## LoRA GR00T-H (ours): what it is

- **Weights:** the base GR00T-H N1.7 backbone loaded into the B1 pipeline, i.e. the frozen row's weights.
  Adapters go on the language-model self-attention (q/k/v/o, all 16 kept layers) and on the vision-block attention
  (qkv/proj). That is 6.0 M trainable parameters (0.4%), rank 16, alpha 32.
- **Input: the B-mode frame only.** The pipeline's wrist slot gets a black frame. In the language model the
  ultrasound tokens follow the wrist tokens and attend to them, so a real wrist image would leak probe position into
  "ultrasound" features. The source paper's cache (`groot_frozen_us`, `*_all`) had the real wrist image in context.
- **Feature:** backbone output (layer 16), mean over the 64 ultrasound image tokens, 2048-d.
- **Objective:**
  - loss = focal loss on the branch label + 0.5 × cross-entropy on the 6 phases;
  - class-balanced sampling;
  - for branch view, mined hard negatives weighted ×3. They are out-of-task training-session frames in the four hard
    categories, ranked by the real frozen-B-mode baseline's scores (`scripts/mine_hard_negatives.py`);
  - ultrasound augmentation;
  - 600 steps, batch 16 plus 8 phase-only frames, AdamW with one-cycle LR (adapters 1e-4, heads 1e-3).
- **Evaluation:** the training heads are dropped. Features are exported for every frame, and the shared logistic
  head + protocol scores them like every other row.
- **Language:** pooled image tokens precede the text, so the prompt cannot change them even with LoRA. "Language
  on/off" is therefore not an ablation in this design. Pooling text tokens would be a different model.

```bash
conda run -n sonata-groot python scripts/train_groot.py frozen       # groot_frozen_bmode, every frame
python scripts/mine_hard_negatives.py                                # analysis env
conda run -n sonata-groot python scripts/train_groot.py lora         # 4 runs, ~45 min
python scripts/evaluate_frame.py --methods groot_frozen_bmode groot_lora
python scripts/evaluate_robot.py --methods groot_frozen_bmode groot_lora
python scripts/run_stats.py --ours groot_lora && make tables figures
```

## Policy-encoder rows (ACT, Diffusion Policy)

- **Same task as the negative control.** Both are trained by behaviour cloning on the us_teleop_bif training split
  that trained the action-fine-tuned GR00T-H: 121 episodes, 54k frames, with vein_2/session_20261125 held out.
- **Inputs:** the B-mode frame (grey, 224×224, ImageNet normalisation) and a 12-d state (per-step motion +
  force/torque).
- **Output:** the next 16 per-step motions.
- **Backbones:** ImageNet ResNet18, as in LeRobot.
- **ACT:** 20k steps, batch 32, lr 1e-4 (backbone 1e-5), with LeRobot's loss (L1 + 10·KL).
  - Pooled feature: the layer-4 spatial mean, 512-d. ACT has no pooled image vector of its own, so this is the
    spec's mean-pooled last layer.
- **Diffusion Policy:** 20k steps, batch 64, lr 1e-4, DDPM epsilon loss, 2 observation steps, crop 208.
  - Pooled feature: the policy's own image embedding (spatial-softmax keypoints → linear), 64-d.
- **No detection labels in training.** The encoders are trained once, without labels or test frames. The shared
  logistic head is fit per split, as for every row.

## BIFURC-like baseline (parameters, for reproduction)

`src/bifdet/baselines/bifurc_like.py`. The frame is resized to 256×256, then:
1. median filter, 5 px;
2. percentile stretch, 1–99%;
3. Otsu lumen threshold within depth band 0.10–0.90 of the height;
4. opening and closing with a disk of radius 3, then removal of components under 120 px;
5. skeletonize;
6. branch points = skeleton pixels with ≥ 3 neighbours.

Score = 0.7 × [≥ 2 lumens of ≥ 120 px with their centroid in the central 25–75% of the width] + 0.3 × [a
branch point in that ROI].

**Known issue.** On real frames the branch-point term fires on 99.6% of frames (speckle skeletons), so the score
reduces to the two-lumen term. The parameters were not tuned. Tuning them on the training session only is
allowed, and it must happen before this row is called a fair external comparison.

## Layout

```
configs/      base, backbone/, head/, task/, split/, paths.yaml
data/labels/  frames.parquet, frames_s1/s2.parquet, episodes.json, episode_sessions.json
data/splits/  <split>_{train,test}.json
reference/    the source paper's summary JSONs (numbers the faithfulness check must reproduce)
src/bifdet/   data/ backbones/ heads/ detection/ train/ eval/ baselines/ utils/ methods.py
scripts/      build_labels, build_splits, check_faithfulness, cache_frames, score_bifurc_like, train,
              export_live_detector, run_live, summarise_live (docs/LIVE_DETECTION.md; not run yet),
              evaluate_frame, evaluate_robot, run_ablations, run_stats, make_table1-4, make_fig_*
figures/      fig_architecture.tex, fig_detection_rule.tex (TikZ; needs pdflatex, not installed here)
results/      scores/ calibration/ metrics/ robot/ stats/ features/ frames/ tables/ figures/
```

**Forbidden-term grep (`make grep`).** The only hits are the LeRobot folder name `chunk-000` and sklearn's
`early_stopping=False` argument. No stop-head code exists here.

## Next

1. More LoRA seeds (only seed 0 so far).
2. Extract GR00T features for every frame, not only the task frames, so the GR00T rows get robot-level replay.
3. Tune the BIFURC-like parameters on the training session.
4. The new capture: `../sonata-groot/CAPTURE_PROTOCOL.md` v2. It specifies 6 sessions in 2 blocks and 7 episode
   types that break the timing confound, plus the fixed phrase list (tested in `tests/test_labels.py`). Gate each
   session with `scripts/check_session.py`, and put the blocks in `data/splits/blocks.json`.
