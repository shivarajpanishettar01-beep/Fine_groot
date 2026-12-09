# Project review — sonata-groot, 2026-09-10

A full account of where the project stands, what was measured, what is wrong,
and what to keep, remove and change before the next round of work. Written so
that changes are made against a record rather than from memory.

Everything below is measured on this workstation (RTX PRO 5000 Blackwell, 48 GB)
between 2026-09-09 and 2026-09-10 unless marked otherwise. Numbers are quoted
from the saved `runs/eval/**/val.json` files, not from console scrollback.

Companion documents: [docs/TRAINING.md](docs/TRAINING.md) (the runbook),
[docs/NOTES.md](docs/NOTES.md) (what was measured on the laptop),
[runs/eval/RESULTS_hkbu_state.md](runs/eval/RESULTS_hkbu_state.md) (HKBU tables).

---

## 0. The short version

The mechanism works. The measurement does not measure the task, one control
experiment was never run, and the deployment domain has six episodes. In order
of how much each undermines the project:

1. **The headline metric is an extrapolation benchmark.** Open-loop chunk MAE
   against the operator's next 0.5–0.9 s, from one frame. On smooth
   teleoperation, momentum (`copy_last`) is near the physical ceiling of that
   metric. A good scanning policy can lose on it; a momentum extrapolator can
   win on it. Language conditioning has never been tested (held-out-instruction
   split is empty on HKBU and rig).
2. **Nobody knows whether the ultrasound image contributes anything.** Every
   trained model has `pose_delta` visible. The vision-only control
   (`configs/cotrain_tum_hkbu.yaml`, `configs/profiles/hkbu`) exists and has
   never been run.
3. **The target domain is 0.09% of the data and the rig's head is a simulation
   head.** 4,752 HKBU (sim) + 1,629 TUM (real, other robot) + 6 rig (the
   robot you deploy on). The rig inherits `NEW_EMBODIMENT`, which is HKBU's.
4. **The recipe being run is not the recipe in the write-up.** Two Table S2
   augmentations do not exist in GR00T-H and were silently dropped; horizon and
   state dropout deviate; several dataset defects were live until this week.
5. **Hygiene has already cost results.** Uncommitted tree throughout (every
   checkpoint stamped `-dirty`), the best rig checkpoint deleted by directory
   reuse, no `console.log`/`runconfig.json` on the cotrain path, val of 2
   episodes and test of 1 on the rig.

What is *not* wrong: GR00T-H as the backbone, the co-training, the transfer +
adaptation mechanism (22.2 mm → 1.76 mm on the rig, no projector reinit), the
evaluation harness, the unit contract, the real-time inference path (fixed this
week), and the rig data pipeline.

---

## 1. Inventory: what exists

### 1.1 Environment

| item | state |
|---|---|
| conda env | `sonata-groot`, Python 3.10.21, ffmpeg 9 (libdav1d) |
| torch | 2.7.1+cu128 (Blackwell sm_120 needs cu128; the default cu126 wheel has no sm_120 kernels) |
| GR00T-H | fresh clone at `GR00T-H/`, commit `d8369db7`, `pip install -e .`, flash-attn 2.7.4.post1 |
| `check_env.py` | ready through tier 3; 3 expected warnings (`HF_TOKEN`, `+cu128` tag, SonATA absent from released mix) |
| tests | 290 pass (`pytest -m ""`), including `needs_data` |
| git | **dirty, never committed.** ~80 uncommitted paths after cleanup. Commit is the next action. |

### 1.2 Datasets

| dataset | role | episodes (train/val/test) | fps | native unit | `pose_unit_scale` | state of repair |
|---|---|---|---|---|---|---|
| TUM `sonata_all` | real, Franka, 3 cams, all phantoms | 1,629 / 222 / 444 | 30 | metres | 1.0 | dedup applied (100 groups, 51 cross-split, `info.json.predup`); `--fix-splits` applied (`info.json.orig`); episodes 0,1 dropped from train — ultrasound video missing (`info.json.prevideo`) |
| HKBU `hkbu_all` | **simulated** liver | 4,752 / 1,056 / 924 | 20 | millimetres | 0.001 | `--fix-splits` applied; no duplicates; all 6,732 videos present |
| rig `rig_force_18hz` | **real UR7e, vascular phantom** — the deployment target | 3 / 2 / 1 | 18 | metres | 1.0 | converted from the 6 `tcp_wrench` bags at 18 Hz (5,656 frames; 5,967 real US frames, so net downsample except `clp-0vid` at 14.9 Hz, ~17% dup in that one); `--fix-splits` applied; stats at horizon 16 under `embodiment_rig` |
| rig, unused | 3 bags without `tcp_wrench` | — | 13.5–14.9 | — | — | `poses_images_bag_planar_vess2_v0`, `us_pose_bag_1`, `us_pose_bag_2`: 3,930 real US frames, excluded because force is an input |

The older `rig_force` (20 Hz, 6,318 frames) is superseded by `rig_force_18hz` and
should not be used: 20 Hz was never the true rate and ~6% of its frames are
duplicates.

### 1.3 Trained models

| run | data | steps | notes | size |
|---|---|---|---|---|
| `runs/hkbu_state` | HKBU, `pose_delta` visible, horizon 16 | 20,000 | root = checkpoint-20000; checkpoint dirs deleted (redundant) | 11 GB |
| `runs/cotrain-tum-hkbu-usonly-state` | TUM (`TUM_SONATA_FRANKA`, h50, `force_torque`) + HKBU (`NEW_EMBODIMENT`, h16, `pose_delta`), mix 1.0/1.0 | 40,000 | epoch 0.95; loss 1.55 → 0.043; checkpoints 34k/36k/38k/40k; no `console.log` | 98 GB |
| `runs/rig18-finetune-2k` | rig, from cotrain ckpt-40000, state `force_torque`+`pose_delta` | 2,000 | **current best rig model, 1.762 mm.** Retrained 2026-09-10 after the original was deleted by directory reuse; reproduced bit-for-bit (seed 42). `checkpoint-2000` kept as the loadable-for-training form; 500/1000/1500 deleted (evals kept) | 33 GB |
| ~~`runs/rig18-finetune` (10k)~~ | same | 10,000 | overfit; plateau ~2.0 mm from 8,500. **Deleted** after the 2k retrain reproduced; its evals remain in `runs/eval/rig18-checkpoint-{8500,9000,9500,10000}-val` | — |

### 1.4 Evaluations on disk

`runs/eval/`: HKBU full-val (3 runs), HKBU K-sweep (K=1/2/4, 60 episodes),
rig baselines (all splits), rig raw transfer (all splits), rig fine-tune
checkpoints (all of both runs, val). Summary tables in
`runs/eval/RESULTS_hkbu_state.md`.

---

## 2. Measured results

All ratios are relative to `copy_last` (1.000); lower is better. `*` marks
baselines that use proprioceptive pose history. **In the `_state` arms the model
also has `pose_delta`, so `copy_last` IS the equal-footing comparison there** —
the evaluator's footnote saying otherwise is written for the vision-only arm.

### 2.1 HKBU, `hkbu_state`, full val (1,056 episodes, 6,942 chunks, K=1)

| method | transMAE mm | rotMAE ° | endpoint mm | sign | ratios t / r / e |
|---|---|---|---|---|---|
| zero_delta | 20.16 | 14.28 | 34.80 | 0.000 | 1.853 / 1.018 / 1.536 |
| copy_last * | 10.88 | 14.03 | 22.66 | 0.777 | 1.000 |
| constant_velocity * | 10.51 | 13.42 | 21.89 | 0.807 | 0.966 / 0.957 / 0.966 |
| **groot_h (ckpt 20000)** | **8.36** | **10.03** | **13.24** | **0.977** | **0.768 / 0.715 / 0.584** |
| groot_h (ckpt 18000) | 8.38 | 9.90 | 13.29 | 0.977 | 0.770 / 0.706 / 0.586 |

- 18000 vs 20000 is a tie (all deltas ≤ 0.9%, inside the ±0.5% unseeded noise
  floor). Training had plateaued by 18k.
- Per-axis slope 1.060 / 1.003 / 0.944, Pearson r 0.945 / 0.945 / 0.839,
  `mag_ratio` 1.135, direction cosine 0.935. Better calibrated than the
  baselines (`copy_last` slopes 0.87 / 0.89 / 0.83).
- **Per horizon step** — the most informative block:

  | step | zero_delta | copy_last | groot_h |
  |---|---|---|---|
  | 1 | 2.77 | 1.01 | **3.28** |
  | 8 | 19.95 | 9.57 | 8.08 |
  | 16 | 34.80 | 22.66 | 13.24 |

  At step 1 the model is worse than predicting no motion. It crosses over near
  step 8 and is 42% better than momentum by step 16. Averaging K=4 draws moved
  step 1 only 5% (3.232 → 3.068), so this is **systematic bias, not sampler
  noise**. Unresolved. Suspect the REL_XYZ_ROT6D reference anchoring in
  `unapply_action`.
- Inference: median 93.3 ms, p95 95.5 ms over 6,942 calls (first call ~780 ms).

### 2.2 Sample averaging, HKBU val subset (60 episodes, 424 chunks, seed 0)

| K | transMAE ratio | rotMAE | endpoint | step-1 mm | median ms |
|---|---|---|---|---|---|
| 1 | 0.849 | 0.599 | 0.671 | 3.232 | 92.9 |
| 2 | 0.831 | 0.587 | 0.660 | 3.135 | 185.2 |
| 4 | 0.814 | 0.580 | 0.653 | 3.068 | 364.3 |

~2% per doubling of K, √K behaviour. This subset is NOT representative of full
val (slopes 1.17 / 1.28 / 0.62 vs 1.06 / 1.00 / 0.94); the K-to-K differences
are valid, the absolutes are not. Recommendation: K=2 on the robot (4.8×
headroom in an 890 ms chunk at 18 Hz), K=4 offline.

### 2.3 Co-training, TUM + HKBU, 40k steps

Loss by window: 0.708 (0–2k) → 0.075 (9–11k) → 0.058 (19–21k) → 0.049
(29–31k) → 0.044 (38–40k). Still drifting down at the end, unlike HKBU-only.
Both heads present with correct horizons and state keys
(`experiment_cfg/dataset_statistics.json`). Not yet evaluated on HKBU or TUM val.

### 2.4 Rig baselines, `rig_force_18hz`

| split | episodes / chunks | zero_delta | copy_last | constant_velocity |
|---|---|---|---|---|
| train | 3 / 503 | 1.384 | 0.661 (sign 0.939) | 0.626 |
| val | 2 / 356 | 1.348 | 0.496 (sign 0.940) | 0.431 |
| test | 1 / 256 | 1.157 | 0.372 (sign 0.958) | 0.216 |

Per phase (train): `copy_last` is **0.66 mm during sweeping but 5.78 mm at
contact_onset** (n=21) and 1.60 mm at approach (n=36); `zero_delta` 10.9 mm at
contact_onset. Momentum is near-optimal on sweeps and collapses at transitions.
The overall number is dominated by sweeping.

Rotation baselines are essentially zero (0.004–0.026°): the rig does not rotate
the probe.

### 2.5 Rig: raw transfer of the cotrain checkpoint (no rig training)

`--model-unit-scale 0.001`, HKBU head:

| split | transMAE mm | rotMAE ° | endpoint mm | sign | vs copy_last |
|---|---|---|---|---|---|
| train | 20.1 | 11.4 | 30.9 | 0.409 | 30.4× |
| val | 22.2 | 11.6 | 35.0 | 0.366 | 44.8× |
| test | 18.7 | 10.2 | 28.8 | 0.438 | 50.3× |

**Caveat, discovered while writing this:** the output unit was corrected but
the *input state* unit was not. The rig's `pose_delta` (std 2.7e-05 m) went
through the checkpoint's HKBU normaliser (std 1.9 mm) and came out ≈ 0; its
`eef_pose` (≈ −0.52, −0.05, 0.46 m) was normalised against HKBU's mean (90, 52,
132 mm). So the head saw "no motion" and an out-of-range reference. This number
is closer to a *vision-only zero-shot* result than a fair transfer test. A fair
one needs rig state scaled into the checkpoint's training unit before the
forward pass. **Open item.**

### 2.6 Rig: fine-tune from the cotrain checkpoint, val (2 episodes, 356 chunks)

| checkpoint | run | transMAE mm | rotMAE ° | endpoint mm | sign | vs copy_last |
|---|---|---|---|---|---|---|
| copy_last | — | 0.496 | 0.026 | 1.100 | 0.940 | 1.00× |
| zero_delta | — | 1.348 | 0.004 | 2.648 | 0.000 | 2.72× |
| **2000** | first (2k) | **1.762** | 1.041 | **4.757** | 0.888 | **3.56×** |
| 1500 | first | 1.967 | 1.146 | 5.489 | 0.879 | 3.97× |
| 9500 | second (10k) | 1.989 | 0.774 | 6.371 | 0.890 | 4.01× |
| 10000 | second | 1.997 | 0.768 | 6.392 | 0.891 | 4.03× |
| 9000 | second | 2.057 | 0.783 | 6.516 | 0.889 | 4.15× |
| 1000 | first | 2.106 | 1.424 | 5.601 | 0.883 | 4.25× |
| 8500 | second | 2.134 | 0.829 | 6.790 | 0.890 | 4.31× |
| 500 | first | 2.556 | 2.520 | 5.958 | 0.877 | 5.16× |

- Adaptation works: 22.2 → 1.76 mm (12.6×), sign 0.37 → 0.89, **no weight
  loading warnings** — adding `force_torque` (6 → 12 state dims) added a
  projector rather than reinitialising `pose_delta`'s.
- Sweet spot is early: ~2k steps ≈ 6 passes over 3 episodes. The 10k run
  overfit and plateaued at ~2.0 mm from 8,500.
- Longer training trades axes: better rotation (0.77° vs 1.04°), worse
  translation and endpoint.
- **No checkpoint clears the floor.** Best is 1.3× worse than `zero_delta`,
  3.6× worse than `copy_last`. Rotation is 30–40× worse than baseline on every
  checkpoint.
- The 2,000-step weights were deleted when the 10k run reused
  `runs/rig18-finetune` (`save_total_limit: 4` rotated them out). Retrain to
  recover (~12 min, seed 42).

---

## 3. Defects found this week

### 3.1 Fixed

| where | what | consequence before the fix |
|---|---|---|
| `src/sonata_groot/dataset.py` | ffmpeg 8+ removed `-vsync`; now `-fps_mode passthrough` | every video decode failed on the conda-forge ffmpeg |
| `scripts/run_train.py`, `src/sonata_groot/train.py` | `--config-dir` profiles never passed `--embodiment-config` to the entry point | **every profile computed stats and trained under the DEFAULT embodiment** (3 streams, horizon 50). Failed loudly on ultrasound-only profiles; would have been silent on a matching one |
| `src/sonata_groot/train.py` | `seed` emitted under `training`; GR00T-H reads `data.seed` | `TypeError` at launch |
| `src/sonata_groot/train.py` | `multi_view_dropout_prob` and `coarse_dropout_transforms` emitted; neither exists in GR00T-H | one crashed at launch; the other was **silently ignored** — the run trained without the augmentation while reporting recipe compliance. Both now recorded as deviations |
| `src/sonata_groot/evaluate.py` | model output not converted with `pose_unit_scale` | HKBU evaluation differenced millimetre predictions against metre references: 13,517× worse than `copy_last`, read as a diverged model |
| `src/sonata_groot/evaluate.py` | unit factor taken from the *evaluated* dataset, not the checkpoint's *training* dataset | correct for same-dataset eval, 1000× wrong for transfer. Now `--model-unit-scale` |
| `src/sonata_groot/policy.py` | live path built video `(1,H,W,C)`, state `(1,D)` float64; GR00T-H requires `(B,T,H,W,C)`, `(B,T,D)` float32 | **`GrootHPolicy.predict()` — the robot-facing call — had never executed.** A test pinned the wrong shapes |
| `src/sonata_groot/policy.py`, `contract.py` | `predict()` returned native units while `ACTION_SPEC` promised metres | pinned: `pose_unit_scale` applied, read from `dataset_config`, exposed in `contract()` and `policy_contract.py --dataset-config` |
| `scripts/policy_contract.py` | synthetic `eef_pose` was a zero quaternion | scipy zero-norm error in the benchmark |
| `scripts/verify_dataset.py` | 30 fps hardcoded twice | rejected every non-TUM profile before reaching `--fix-splits` |
| `scripts/run_cotrain.py` | no `--execute` (docstring claimed one) | commands had to be copied by hand |
| datasets | TUM exclusive split ranges, 100 duplicate groups, 2 missing ultrasound videos; HKBU and rig exclusive ranges | train/eval contamination; the cotrain crashed at step 2,368 |
| inference | unseeded sampler | identical weights evaluated twice differ by ~0.5% — enough to hide real effects. Now `--seed`, plus `--action-samples` averaging with a proper SO(3) mean |

### 3.2 Still open

- ~~**Rig timeline is not uniform.**~~ **RESOLVED, verified 2026-09-14.**
  The original converter dropped grid points with no ultrasound frame within
  half an interval, leaving 6.8% of steps gapped and 16-step chunks spanning
  0.889-1.222 s. `rig.py` gained `fill_gaps` (keep every grid point, reuse the
  nearest real frame) and `convert_rig_bags.py` defaults it to true, so the
  rebuild inherited the fix. Measured directly on the `timestamp` column:
  **0/6,047 gapped steps in `rig_force_18hz`, 0/18,834 in `rig_force_18hz_v2`** --
  every interval exactly 1/18 s. This entry stayed open for weeks after the code
  was fixed because nobody re-measured.

- **Step-1 systematic bias** (§2.1). Not sampler noise. Unexplained.
- ~~Raw-transfer input-unit mismatch~~ **fixed 2026-09-10**: `GrootPredictor`
  now divides translational state (`eef_pose`, `pose_delta` xyz) by
  `model_unit_scale` on the way in. The 22.2 mm figure in §2.5 predates this;
  re-run `rig_transfer.sh` for the fair number.
- ~~`verify_dataset.py` TUM-specific~~ **fixed**: acquisition params skipped
  where the column is absent, codec reported rather than asserted. Passes on
  TUM and HKBU; fails on the rig for the real reason above.
- ~~`train_profile.sh` dedup gate~~ **fixed**: "0 to drop" counts as done.
- ~~Cotrain path provenance~~ **fixed**: `run_cotrain.py --execute` now tees
  `console.log`, writes `env_snapshot.txt` and one `runconfig_<tag>.json` per
  embodiment, and refuses to train into a directory that already holds
  checkpoints.
- ~~docs/TRAINING.md §7b~~ **corrected** in place.
- ~~Laptop paths~~ **fixed**: every dataset config uses the portable
  `../data/openh` (resolves from the repo root; `SONATA_ROOT` still overrides).
  Verified to resolve with no environment variable set.
- ~~Evaluator 30 Hz labels~~ **fixed**: fps read from `info.json`, printed
  in the header, used for `ahead/s` and `horizon_seconds`.
- ~~Evaluator footnote~~ **fixed**: conditional on the model's
  `state_dropout_prob`; names `copy_last` as the bar when state is visible.

---

## 4. Audit findings, in detail

### 4.1 The metric cannot show success

The task is "scan a vessel with an ultrasound probe on a UR7e". The metric is
"given one frame and the current proprioception, predict the operator's next
16–50 poses". On data where the operator moves smoothly, those 16 poses are
nearly a linear extrapolation of the last few, so `copy_last` scores near the
ceiling *by construction*. On the rig it is 0.50 mm on val overall and 0.66 mm
during sweeping — there is nothing left for a model to add there. But it is
5.8 mm at contact onset and 1.6 mm during approach, where a policy that reads
the image could genuinely win, and those phases are a small minority of chunks
and vanish in the overall number.

Consequences already visible:
- The HKBU result (0.768) cannot be attributed to the image (§4.2).
- The rig result (3.56× worse than momentum) is read as failure, when the
  interesting question — does it beat momentum at transitions — has not been
  asked.
- Language conditioning has never been evaluated: the held-out-instruction
  split is empty on HKBU and rig, and the evaluator says so and moves on.
- The step-1 bias (§2.1) shows the model is worse than doing nothing at the
  moment a controller would act on it, and nothing in the headline reflects it.

### 4.2 The image's contribution is unmeasured

docs/TRAINING.md sets up a control (`hkbu`, `cotrain_tum_hkbu.yaml`: state masked)
and a treatment (`hkbu_state`, `cotrain_tum_hkbu_state.yaml`: `pose_delta` or
`force_torque` visible) precisely so that the contribution of proprioception is
*measured rather than assumed*. Only the treatment has been run, twice. With
`pose_delta` visible the model has the same momentum signal `copy_last` uses,
and its 0.977 sign agreement may be entirely that. Every result in this document
inherits this ambiguity.

### 4.3 The deployment domain is starved and its head is a simulation head

Data by episode: HKBU 4,752 (sim), TUM 1,629 (real, Franka, three cameras,
other phantoms), rig 6. The cotrain samples HKBU and TUM at `mix_ratio` 1.0
each, so ~75% of gradient steps are simulation. The rig shares tag
`NEW_EMBODIMENT` with HKBU and therefore inherits HKBU's action head — the
simulation head. TUM's real-ultrasound experience reaches the rig only through
the shared backbone and diffusion trunk. The rig test split is one episode.

Three of nine rig bags (3,930 real frames, +66%) are excluded because force was
chosen as an input and they lack `tcp_wrench`.

### 4.4 The recipe being run is not Table S2

Deviations now recorded in every `runconfig.json`: `action_horizon` 16 (vs 50),
`state_dropout_prob` 0.0 (vs 1.0), `initialization` (fine-tuning GR00T-H rather
than producing it), `coarse_pixel_dropout` and `multi_view_dropout` (**not
expressible in GR00T-H d8369db** — no such parameters). Also: HKBU's
`state.eef_pose` is read from the action column (the documented "state leak");
TUM's is too. Every run is now honestly stamped; the mental model of "we are
reproducing the paper recipe" is not.

### 4.5 Hygiene that has already cost results

- Never committed. Every checkpoint carries `sonata_groot_commit: …-dirty`.
  Two runs on different code would be indistinguishable in the record.
- `runs/rig18-finetune` reused for the 10k run; `save_total_limit: 4` deleted
  the 2,000-step checkpoint — the best rig model measured.
- The cotrain path records no console log; the loss curve exists only in
  `trainer_state.json` inside surviving checkpoints.
- Rig val = 2 episodes, test = 1. Checkpoint selection is noise between
  adjacent checkpoints; test numbers are anecdote.
- The unit bug occurred twice (evaluation, then transfer). The live-inference
  path was broken from the start and only discovered by trying to run it.

### 4.6 Judgement errors in this review process

Recorded so they are not repeated: a 75-chunk sample was reported as a result
(6% vs the true 23%); "undertrained" was inferred from four monotone points and
the run overfit; the fine-tune script reused the output directory; the
vision-only control was allowed to slip past the cotrain.

---

## 5. Keep / remove / change

### 5.1 Keep

| item | why |
|---|---|
| GR00T-H backbone, commit `d8369db7`, the cu128 environment | works; transfer mechanism proven |
| `runs/cotrain-tum-hkbu-usonly-state/checkpoint-40000` | the base for every rig fine-tune |
| `src/sonata_groot/evaluate.py` and the baselines | same-frame comparison, phase breakdown, seeding, averaging — rigorous |
| `pose_unit_scale` contract, `--model-unit-scale`, `policy_contract.py --dataset-config` | load-bearing for safety |
| the live-inference fixes in `policy.py` | the robot path |
| `rig_force_18hz`, `configs/profiles/rig18` | the deployment dataset, at the true rate |
| the 2k fine-tune recipe (`max_steps` ≈ 6 passes, `save_total_limit: 4`) | measured sweet spot |
| chunked execution, K=2, seed, warm-up call | measured real-time budget |
| `scripts/eval_checkpoint.sh`, `rig_transfer.sh`, `rig_finetune.sh`, `cotrain.sh` | reproducible entry points (fix the output-dir reuse in `rig_finetune.sh` first) |
| TUM as the real-data anchor | the only real ultrasound data at scale |

### 5.2 Remove

| item | where | why |
|---|---|---|
| overall chunk-MAE as the headline | reporting | momentum benchmark; report `approach` and `contact_onset` separately, `sweeping` as sanity |
| `state_dropout_prob: 0.0` as the default for rig and HKBU | `configs/embodiment_hkbu_state.yaml`, `configs/embodiment_rig.yaml`, `configs/profiles/*/embodiment.yaml` | the momentum crutch; use 0.3–0.5 |
| `mix_ratio: 1.0 / 1.0` | `configs/cotrain_tum_hkbu_state.yaml` | real data outvoted 3:1 by sim |
| `coarse_pixel_dropout`, `multi_view_dropout` | `configs/train.yaml` | not expressible in GR00T-H; leaving them set misleads. Keep the deviation record in `train.recipe_deviations` |
| rotation output on the rig | inference clamp now; loss mask in fine-tune later | 30–40× baseline error on an axis the rig does not use |
| `runs/rig18-finetune` (the 10k run) | disk | overfit; 92 GB |
| `runs/hkbu_state-val-smoke` | `runs/eval/` | pre-fix artefact (kept annotated in `RESULTS_hkbu_state.md`; the directory can go) |
| `rig_force` (20 Hz) | `data/openh/Ultrasound/` | superseded by `rig_force_18hz`; invented frames |
| `observation_timesteps: 1` | `contract.py`, embodiment configs | see §6.1 — the single most important change |
| the `/home/shiv/...` roots | every `configs/profiles/*/dataset.yaml`, `configs/dataset_*.yaml` | a forgotten `SONATA_ROOT` fails on a path that never existed here |

### 5.3 Change (non-architectural)

| item | change |
|---|---|
| `scripts/rig_finetune.sh` | refuse to write into an output dir that already has checkpoints, or require `--output-dir` |
| `scripts/run_cotrain.py --execute` | tee console, write `runconfig.json` and `env_snapshot.txt` like `run_train.py` |
| evaluator header / `ahead/s` | read fps from `info.json` |
| evaluator `*` footnote | condition on `state_dropout_prob` |
| docs/TRAINING.md §7b | correct the statement about rig stats at inference |
| `verify_dataset.py` | generalise or clearly scope to TUM |
| `train_profile.sh` | dedup gate: accept "no duplicates" as done |
| `rig_transfer.sh` | scale rig state into the checkpoint's unit (§2.5) before calling it a transfer test |
| git | commit; every run stamped clean |

---

## 6. Architectural changes

In order of expected impact. The first two attack §4.1–4.2 directly.

### 6.1 Image history: T = 3–4 frames instead of 1

With one frame the model *cannot* infer motion from images. Its only velocity
signal is `pose_delta`, so the cheapest way to lower the loss is to extrapolate
it — which is what `copy_last` does, and why the two are hard to separate. With
3–4 frames (0.17–0.22 s at 18 Hz) motion is visible in the ultrasound itself
and `pose_delta` stops being load-bearing.

- GR00T-H already takes `(B, T, H, W, C)`; `build_observation_dict` already
  normalises `(T, H, W, C)` input. `OBSERVATION_SPEC.temporal.observation_timesteps`
  is the contract field to change.
- The repo's experiment registry has a `temporal_context` candidate that was
  never executed.
- Combine with state dropout (§6.5). Together they force the model to read the
  image.

### 6.2 Adapt the vision tower

`tune_visual: false` freezes Cosmos-Reason2's encoder, which was pretrained on
natural images and surgical video and has never seen ultrasound. Table S2 froze
it for a domain that resembled its pretraining; ultrasound does not. With 8k+
ultrasound episodes, adapting it is justified and is the largest single lever on
"does the image contribute".

- Try `tune_visual: true` on the cotrain; if memory does not allow (36 of 48 GB
  used with gradient checkpointing on), LoRA on the vision tower.
- This is a recorded deviation from Table S2; note it.

### 6.3 Force in a controller, not only in the policy

Standard robotic-ultrasound architecture: the policy outputs pose deltas; an
admittance/force loop holds contact force in a band. Three rig episodes cannot
teach force regulation, and a learned policy should not be the safety layer.
Keeping `force_torque` as a policy *input* is fine (it works — §2.6); the
controller is in addition, outside the policy, and it also makes the three
force-less rig bags usable for pose-only pretraining.

### 6.4 Receding-horizon execution with temporal ensembling

Execute the first ~8 steps of each 16-step chunk, re-plan, and average the
overlap with the previous chunk (ACT-style). This directly absorbs the step-1
boundary bias (§2.1) — chunk k+1's weak early steps are blended with chunk k's
strong late steps — and halves how long the robot commits to one prediction.
Deployment-only; no retraining. Fits the budget: re-planning every 8 steps at
18 Hz is every 444 ms against 185 ms inference at K=2.

### 6.5 State dropout 0.3–0.5

`state_dropout_prob_per_embodiment` is native to GR00T-H. With `pose_delta`
masked a third of the time the model must survive on the image. Cheap, and the
most direct fix for §4.2 short of removing state entirely.

### 6.6 Rotation: reduce the action space for the rig

The rig does not rotate the probe (baseline rotation error 0.004–0.026°). The
model injects 0.8–2.5° of rotation on every chunk. First clamp at inference and
measure how much endpoint error disappears; then mask the rotation loss in the
rig fine-tune. Only if both fail, consider a translation-only action config for
the rig embodiment.

### 6.7 Later: a dedicated rig embodiment tag

Once there are 30+ rig episodes, give the rig its own tag initialised from the
HKBU head. Today it shares `NEW_EMBODIMENT` with simulation, which is what
makes transfer possible but also means the rig can never have a head that is not
"HKBU's plus a fine-tune".

### 6.8 Optional: a vessel-centroid detector on the ultrasound frame

Lightweight, gives the task metric that is missing (is the vessel centred, did
it stay centred), and doubles as an auxiliary signal if the policy still ignores
the image after §6.1–6.2.

---

## 7. Staged plan with gates

**Stage 0 — decide the direction (2 days, GPU ~7 h).**
Run the vision-only control (`./scripts/cotrain.sh configs/cotrain_tum_hkbu.yaml`
with the same overrides). Re-read the rig result by phase. Retrain the 2k rig
checkpoint into a new directory. Commit.
*Gate:* if vision-only ≈ `copy_last` on HKBU val while state-arm is 0.77, the
image is not contributing — go to §6.1/6.2/6.5 before any data collection.

**Stage 1 — make the model use the image (config, ~1 h per run).**
State dropout 0.3–0.5 on the rig profile. Rotation clamp at inference. Then
§6.1 (T=4) on the cotrain if Stage 0 says the image is weak.
*Gate:* per-phase rig val at `approach` / `contact_onset` beats `copy_last`.

**Stage 2 — data (1–2 weeks of rig time).**
30–50 force-instrumented UR7e episodes at 18 Hz, content weighted towards what
momentum cannot do: starts from rest at varied positions and angles, contact
onset / lift-off / re-contact, deliberate corrections, pauses, direction
changes, several phantom placements. Hold out ≥ 5 for test. Fifty smooth sweeps
would be nearly worthless.

**Stage 3 — training for the target.**
Rebalance the cotrain (TUM > HKBU; add rig at high weight once ≥ 30 episodes).
Fine-tune steps scale with data (~6 passes). Force controller outside the policy.

**Stage 4 — deployment, in this order.**
Shadow mode (policy live, logs against the operator, controls nothing) →
assisted (policy commands, force controller bounds contact, operator override,
watchdog: inference > 500 ms → hold) → autonomous only once per-phase offline
metrics beat `copy_last` where momentum fails and shadow-mode agreement is high.
K=2, seeded, warm-up call, receding-horizon execution.

**What to stop expecting:** beating `copy_last` on smooth sweeps. It is the
physical ceiling there. The achievable and meaningful claim is: beats momentum
where momentum fails, matches it where momentum is right.

---

## 8. Corrections to statements made during this work

- "6% better than `copy_last`" (from 75 chunks) → **23%** on full val.
- "overshoots x/y by 20%, undershoots z by 28%" (75 chunks) → slopes on full val
  are 1.06 / 1.00 / 0.94.
- "the step-1 error is sampler noise" → **disproven**; K=4 moved it 5%.
- "the rig fine-tune is undertrained" → **wrong**; 10k overfit, 2k is the sweet spot.
- "20 checkpoints to choose from" → `save_total_limit` was 2 (now 4).
- "683 mm raw transfer" (first pass, console) → the recorded second pass is
  **22.2 mm** val; and that number carries the input-unit caveat of §2.5.
- docs/TRAINING.md's claim that the rig's own stats are used at inference → wrong.

---

## 8b. Cleanup applied 2026-09-10

Deleted: `runs/eval/hkbu_state-val-smoke` (pre-fix artefact), `runs/rig18-prep`,
`runs/sonata-vision-only` (dry-run artefacts), `runs/eval/rig18-ft*-val`
(duplicates of `rig18-checkpoint-*-val`), `data/openh/Ultrasound/rig_force`
(20 Hz, superseded), `configs/profiles/rig` (superseded by `rig18`;
`configs/dataset_rig.yaml` repointed to `rig_force_18hz`), the two dead recipe
knobs in `configs/train.yaml`, and — after the 2k retrain reproduced —
`runs/rig18-finetune` (the 10k run).

Changed: `configs/cotrain_tum_hkbu.yaml` given the same `max_steps`/`save_total_limit`
as the treatment arm so the vision-only control is comparable;
`configs/profiles/rig18/train.yaml` back to the measured 2k sweet spot;
`scripts/rig_finetune.sh` requires a new output directory; `train.recipe_deviations`
records the two inexpressible augmentations unconditionally.

Not changed (these are Stage 1 experiments, not cleanup): `state_dropout_prob`,
`mix_ratio`, `observation_timesteps`, `tune_visual`, rotation masking.

## 8c. VLM vision-layer unfreezing (V1, last-4) — 2026-09-18

**Full record: `docs/V1_VISUAL_LAST4.md`. Paper: chapter "Visual-backbone
adaptation depth". Archived results: `results/V1-visual-last4/`.**

Every result before this one was obtained with the vision-language backbone
entirely frozen — the published Open-H recipe, and an untested assumption: that
a vision tower which has never seen an ultrasound image produces features good
enough for an ultrasound policy. V1 tests it at the smallest defensible
increment: the final **4 of 24** Qwen3-VL visual transformer blocks adapt,
nothing else changes.

### What was added

GR00T-H's vision trainability is one boolean — `tune_visual` trains all 407 M
parameters of the tower or none. The language side has `tune_top_llm_layers`;
the vision side had no equivalent. `src/sonata_groot/visual_freeze.py` adds it:
after the model is built and before the optimizer exists, the tower is frozen
in full and the last N blocks are unfrozen. Discovered on the loaded model, not
assumed — `backbone.model.model.visual`, `ModuleList[24]` of
`Qwen3VLVisionBlock`, 407.0 M parameters, 12.6 M per block, 12 tensors each.
Blocks 20–23 are 50.4 M; 356.6 M stay frozen.

`patch_embed`, `pos_embed`, `merger` and the three deepstack mergers stay
frozen. Qwen3-VL taps blocks 5, 11 and 17 for deepstack, all frozen, so three
of the four feature paths into the LLM are bit-identical to the control and
only the block-23 output moves.

### The defect that would have produced a confident null

**The first attempt trained nothing in the vision tower while every indicator
said otherwise** — `requires_grad` true on all 48 tensors, all 48 in the
optimizer, loss falling normally. `Qwen3VLVisionBlock` inherits
`GradientCheckpointingLayer`, so `gradient_checkpointing: true` wraps every
block in `torch.utils.checkpoint` with `use_reentrant=True` (HuggingFace's
default; GR00T-H never overrides it). Reentrant checkpointing builds a backward
graph only when an **input tensor** requires grad — and the tower's input is
`pixel_values`, which never does. One `UserWarning` was the entire symptom.

Fixed by disabling checkpointing on exactly the blocks that train; the frozen
20 stay checkpointed, since backward never enters them. Reproduced and pinned
in `tests/test_visual_freeze.py`.

**The general lesson: `requires_grad` and optimizer membership are each
necessary and neither is sufficient.** Only a non-zero gradient shows the graph
reaches a parameter. Any scheme that unfreezes a middle slice of a
checkpointed network has this failure mode. Every run now writes
`diagnostics/gradient_check.json`, and `after_training_visual.sh` refuses to read a
single score until it passes.

### Protocol

`configs/profiles/v1_visual_last4` is `tum_wrist_us` (E8) with one field
changed. dataset/embodiment/eval yaml byte-identical; split sha256s match the
control's. Seed 42, 20,000 steps, lr 3e-5, batch 4 x 8 = 32. **No discriminative
learning rate** — the mechanism exists (`lr_scale`) but a ratio picked without
measuring it is a second variable in a one-variable experiment.

Selection on **val only**; test read **once**, for the selected checkpoint,
as reporting.

Measured: 35.0 GiB reserved of 47.3, 1.36 s/step against E8's 1.14 (+19%),
~7.6 h for 20,000 steps.

### Retention

Top **2** by validation translation MAE are kept; the other eight are deleted —
but only after `scripts/v1_collect_results.py` has archived every checkpoint's
full `val.json`, the per-episode CSV, the phase breakdown and the ground-truth
baselines into `results/V1-visual-last4/`. The prune step refuses to run if
that archive is missing. "We kept the best one" is not a result without the
nine numbers it beat.

### Ground truth

Every number is error against the recorded action. `oracle` is the ground truth
replayed through the same metric and reads 0.000 mm by construction — the
pipeline's own proof the comparison is wired to the labels and not to itself.
`copy_last`, `zero_delta` and `constant_velocity` are the no-model bars, and
`constant_velocity` uses no image at all.

### Result

Completed 2026-09-19. 20,000 steps in 7 h 50 m, peak 35.0 GiB, gradient check
PASS. Selected `checkpoint-18000` on val.

| | val | test |
|---|---|---|
| E8 frozen vision | 9.361 mm (0.623x) | 9.699 mm (0.645x) |
| **V1 blocks 20-23** | **9.443 mm (0.629x)** | **9.253 mm (0.615x)** |

**Held-out error falls 4.6%.** Paired per-episode: val 30/44 better, median
+0.374 mm, p = 0.0102; **test 62/84 better, median +0.459 mm, p = 8.1e-08**. On
test both weightings agree (9.253 vs 9.699 mm, 0.586x vs 0.615x copy_last;
in-plane 17.629 vs 18.581, contact 11.009 vs 11.768 — the gain is not one axis
carrying the other). The only number favouring E8 is the chunk-weighted val
aggregate (+0.082 mm), the same long-episode weighting artefact E9 showed.

Qualifications: single run at a single seed, so the ~0.5% noise floor is
inherited rather than measured here; and **the effect was invisible to the
chunk-weighted val metric the checkpoint was selected by** — reading only that
aggregate files a real 4.6% improvement as a null, which is what the first pass
of this report did. Per-episode pairing is the default view from here.

All three pre-registered predictions scored in `docs/V1_VISUAL_LAST4.md` §0:
1 held on magnitude and failed on detectability, 2 held weakly, 3 held.


An earlier launch at 21:42 on 2026-09-18 was killed by SIGTERM at step ~175 with
no checkpoints written; preserved at
`runs/V1-visual-last4-killed-20260918-2147` for its gradient check.

**Two bugs found while running the chain, both now fixed:**

`--eval-suffix -val` has NEVER worked. argparse reads a value beginning with `-`
as another option, so every documented invocation of `prune_checkpoints.py` in
this repository -- its own docstring, `train_profile.sh`'s closing hint,
`docs/TRAINING.md` -- would have failed with `expected one argument`. All are
now the `=` form. And `_scores_from_eval_root` looks for
`<eval_root>/checkpoint-<step><suffix>/val.json`, which does not match eval
directories named `<profile>-checkpoint-<step>-val/<model>/val.json`; it found
no scores and correctly kept every checkpoint rather than guessing. V1's prune
was driven by `--scores-json` from the archive instead.

## 9. Command reference

```bash
cd /home/user/workspace/shiv/fine_Gr00t/sonata-groot
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
export GROOT_H_ROOT=$PWD/GR00T-H

python scripts/check_env.py                                   # tiers 1-3
python -m pytest -m ""                                        # 290 tests

./scripts/cotrain.sh                                          # state arm, 40k
./scripts/cotrain.sh configs/cotrain_tum_hkbu.yaml            # vision-only control
./scripts/eval_checkpoint.sh 40000 hkbu_state --seed 0 --action-samples 1
./scripts/rig_transfer.sh                                     # cotrain -> rig (see §2.5 caveat)
./scripts/rig_finetune.sh runs/rig18-finetune-2k              # ALWAYS a new dir
SKIP_TRAIN=1 ./scripts/rig_finetune.sh runs/rig18-finetune-2k # re-score

python scripts/run_eval.py --config-dir configs/profiles/rig18 --baselines-only --splits train val test
python scripts/policy_contract.py --model <ckpt> --embodiment-config <yaml> --dataset-config <yaml> --benchmark 40
```

Deployment contract (`GrootHPolicy.contract()`): `(16, 6)` absolute xyz + Euler,
metres and radians, robot base frame; `pose_unit_scale` 1.0 for a rig-trained
head, 0.001 for an HKBU-trained one; 18 Hz frames; K=2 ≈ 185 ms median.
