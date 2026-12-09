# AUDIT_REPORT — GR00T-H ultrasound fine-tune (sonata-groot)

Audit date 2026-12-07. Read-only. Scripts are in `/tmp/audit/`. The only file written to the repo is this report.
Paths are relative to `fine_Gr00t/sonata-groot/` unless they start with `ann/` (= `/home/user/workspace/shiv/ann/`).

**Access limit.** The drive mounted at `/media/user/Extreme SSD` (UUID 327C-6F2C, 932 GB) is not the drive that holds
the project data. It has no `lerobot/`, `us_teleop/` or `sonata-groot-runs/` directory (K#3). So `data/lerobot`,
`runs/usv12_*` and `runs/prelim_bif_*` are dangling symlinks, and the rss27 repo cannot be read. Everything below comes
from what is on the NVMe:
- the saved eval prediction arrays (`runs/eval/*/arrays.npz`);
- one complete prelim checkpoint (`runs/prelim_B1_s43`);
- the raw MCAP bags in `ann/runtime/home/raw/sessions` (179 episodes);
- the source code.

---

## A. Summary

1. **BLOCKING: training and eval are off by one step.** The action column is already `state[t+1]` and training reads
   action rows t+1..t+16, so the model learns `state[t+2..t+17]`. The eval scores it against `state[t+1..t+16]`. The
   policy's step-1 output is 2.7× closer to target step 2 than to step 1 (0.183 vs 0.489 mm), and this holds in all 20
   runs that have pose_delta. The normalization stats confirm a 2-step displacement.
2. **"1.50 mm vs 1.10 mm" compares two different test sets.**
   - 1.501 mm is arm B on the vein_1+2 test split, where copy-last is 1.073 mm.
   - 1.097 mm is copy-last on vein_3 held-out, where arm B is 2.448 mm.
3. **With the offset corrected, the vein_1+2 gap shrinks from 0.43 to 0.12 mm** (arm B 1.260 vs copy-last 1.140 mm, on
   targets t+2..t+16). The policy then wins contact onset (0.879 vs 1.200 mm). It still loses holding (1.307 vs 0.821 mm)
   and the y axis (0.529 vs 0.394 mm).
4. **On vein_3 the offset is not the cause.** The policy is 2.299 vs 1.165 mm even after correction, with a −0.83 mm
   signed x bias. That is a cross-vein generalization failure. Rotation error is 1.25–1.36° vs 0.13° for copy-last in
   every run.
5. **Not yet available for closed loop or the dual heads:**
   - No ROS node publishes `/policy/target_pose`.
   - In the vendored robot config every limit is `null`, and the controller refuses to start in that state.
   - Key presses are not recorded: `/episode/marks` has 0 messages in all 179 bags.
   - The view head, stop head and hazard loss live in the rss27 repo on the unmounted SSD: NOT INSPECTED.

---

## B. Inventory and environment

| Item | Value | Evidence |
|---|---|---|
| Main repo | `fine_Gr00t/sonata-groot` (git; HEAD 74c23f4, working tree dirty: HANDOFF.md, scripts/queue_prelim.sh modified, 7 profile dirs + 15 scripts untracked) | K#2 |
| GR00T-H fork | `sonata-groot/GR00T-H`, commit d8369db7c85a ("Add GR00T-H N1.7 support"), clean, editable install | K#25; env_snapshot `-e git+…GR00T-H.git@d8369db…` |
| Base model / VLM | `nvidia/GR00T-H-N1.7`; backbone `nvidia/Cosmos-Reason2-2B` (Qwen) | runs/prelim_B1_s43/checkpoint-10000/processor_config.json `model_name` |
| LeRobot | Dataset format LeRobot **v2.1** written by our own converter. No `lerobot` pip package in env_snapshot | `src/sonata_groot/us_teleop.py:291`; K#20 |
| ROS 2 packages | Vendored `ann/runtime/vendor/OpenH_git` @ 3d621f7: usrig_bringup, _common, _dashboard, _demo_gui, _episode (recorder), _freedrive, _interfaces, _presets, _qc, _robot (robot_control, safety, ur_rtde backends), _robot_cpp, _teleop | K#29 |
| micrus/Telemed node | Topics `/micrus/bmode`, `/micrus/beamformed`, `/micrus/frame_info` are present in the bags. Node source NOT INSPECTED (not found in the inspected trees) | check.txt |
| Python / torch / CUDA | Python 3.10.21 (conda env `sonata-groot`), torch 2.7.1+cu128, torchvision 0.22.1+cu128, transformers 4.57.3, peft 0.17.1, flash_attn 2.7.4.post1, deepspeed 0.17.6, rosbags 0.11.5, numpy 1.26.4 | `runs/eval/usv12_B_s42-final/checkpoint-10000/env_snapshot.txt` |
| GPU | NVIDIA RTX PRO 5000 Blackwell, 48,935 MiB, driver 595.112.07. Idle at audit time | K#21 |
| Convert | `python scripts/convert_us_teleop.py --session <bag dirs…> --train vein_1/session_20261123 --train vein_2/session_20261124 --out <lerobot>/us_teleop_v12 --workers 12` | `scripts/convert_us_teleop.py:4-7` |
| Fine-tune | `conda run -n sonata-groot python scripts/run_train.py --config-dir configs/profiles/<P> --output-dir runs/<P> --skip-prepare --allow-dirty` → `torchrun … scripts/groot_entrypoint.py train --config runs/<P>/train_config.yaml --embodiment-config …` | `scripts/queue_usv12.sh:32`; `runs/prelim_B1_s43/launch_command.txt` |
| Offline eval | `python scripts/run_eval.py --config-dir configs/profiles/<P> --model <ckpt> --splits test failure --seed 0 --output-dir runs/eval/<P>-final`; baselines with `--baselines-only` | `scripts/queue_usv12.sh:19,45` |
| vein_3 eval | `run_eval.py --config-dir configs/profiles/usv3_eval_<ARM> …` | `scripts/post_usv12.sh:33` |
| Inference (robot) | None found. The robot side accepts `/policy/target_pose` (`usrig_robot/robot_control.py:386`). No publisher exists outside a sim test (`usrig_robot/test/test_control_sim.py:972`) | K#31 |

---

## C. Dataset facts

**Source.** Raw ROS 2 MCAP bags, local copy at `ann/runtime/home/raw/sessions/<vein>_<date>/ep_*`. Discards are not
included there. Rates come from each bag's `check.txt` (K#33).

**Conversion.** Bags are converted to LeRobot v2.1 on a 15 Hz grid:
- `us_teleop_v12`: 119 episodes, 53,137 frames.
- `us_teleop_v3_heldout`: 60 episodes, 26,787 frames.
- `us_teleop_prelim`: 179 episodes, 79,924 frames.

Frame counts are from the `results/us_teleop_v12/convert*.log` files (K#13).

| Session | Raw ep (S/F/R/discard) | Converted ep | Frames @15 Hz | Hours | B-mode | Pose / wrench / joints / twist | Wrist D415 | TPV | Recoveries | Key presses |
|---|---|---|---|---|---|---|---|---|---|---|
| vein_1/1123 | 33 (14/6/7/6) | 27 | 12,053 | 0.223 | 27.41 Hz | 50.00 Hz | 14.88 Hz | 30.03 Hz | 7 | **N** (0 msgs) |
| vein_1/1124 | 33 (20/7/6/0) | 33 | 14,747 | 0.273 | 27.41 | 50.00 | 14.88 | 30.03 | 6 | **N** |
| vein_2/1124 | 35 (21/6/5/3) | 32 | 14,289 | 0.265 | 27.41 | 50.00 | 14.88 | 30.03 | 5 | **N** |
| vein_2/1125 | 28 (16/3/8/1) | 27 | 12,048 | 0.223 | 27.41 | 50.00 | 14.88 | 30.03 | 8 | **N** |
| vein_3/1125 | 33 (19/9/4/1) | 32 | 14,289 | 0.265 | 27.41 | 50.00 | 14.88 | 30.03 | 4 | **N** |
| vein_3/1126 | 28 (19/3/6/0) | 28 | 12,498 | 0.231 | 27.41 | 50.00 | 14.88 | 30.03 | 6 | **N** |
| **Total** | 190 | 179 | 79,924 | 1.48 | | | | | 36 | |

**Notes on the table**
- **Outcome counts.** Raw outcomes are from `results/us_teleop_baselines/per_episode.jsonl` (K#12).
- **vein_1/1124.** Two of its episodes (032 and 033) did not read from the SSD. Per `MODEL_LOCATIONS.md`, intact copies
  were taken from `ann/`.
- **Recoveries.** These are the "recovery" episodes. Their onset and recovery times are not labelled:
  `onset_t`, `recovery_start_t` and `marks` are null or empty in all 179 `episode.json` files (K#33).
- **Sync method.** Every stream uses its header stamp (`us_teleop.py:12-15`). On the 15 Hz grid, pose is SLERP'd, the
  wrench is interpolated linearly, and each image takes its nearest frame (`us_teleop.py:146-166`).
- **Stamp-to-bag latency** (median, from `check.txt`):

  | Stream | Latency |
  |---|---|
  | B-mode | 4.7 ms |
  | Pose / wrench | 0.2 ms |
  | Teleop twist | 0.1 ms |
  | TPV | 36 ms |
  | Wrist camera | 69 ms |

- **Wrist-to-B-mode offset.** The median of per-episode medians is 16.8–16.9 ms. The worst per-episode p95 is 32.2 ms
  and the worst maximum is 136.3 ms (K#33).
- **Gaps.** There are no gaps longer than 2× the period. The worst maximum gap is 40.8 ms for B-mode and 24.8 ms for
  pose.
- **B-mode–to-force offset.** No separate measurement was made beyond the stamp latencies above: UNKNOWN.
- **B-mode processing.** `frame_averaging: 4` is on (check.txt `processing` block). This temporal smoothing is not part
  of the stamp.
- **Teleop command to measured motion.** On three bags, the cross-correlation of speed magnitudes peaks at a lag of
  16–34 ms (r = 0.90–0.92) (K#34). The commanded twist is not stored in the LeRobot export: the columns are
  `observation.state`, `action`, `observation.state_delta`, `observation.meta.force_torque` and videos
  (`us_teleop.py:207-214`).

---

## D. Action space and alignment

**Definition**
- **Stored action.** `action[t] = observation.state[t+1]`, the *measured* TCP pose, not the commanded twist
  (`src/sonata_groot/us_teleop.py:203-204`).
- **Layout.** 7 dims `x, y, z, qx, qy, qz, qw` (`us_teleop.py:298-300`).
- **Units and frame.** Metres, frame "base" (`us_teleop.py:311`).
- **Model action.** `REL_XYZ_ROT6D` on key `eef_pose`, horizon 16 (`src/sonata_groot/embodiment.py:249-256`;
  `processor_config.json` new_embodiment). The model outputs 9 dims: Δxyz relative to the reference pose (m), plus
  rot6d of `R_ref^T R_k` (`src/sonata_groot/actions.py:500-512`).
- **Padding.** The processor pads to `max_action_dim` 132 and `max_action_horizon` 50 (processor kwargs). The padded
  entries are masked inside GR00T-H; that masking was NOT INSPECTED.
- **Rotation.** rot6d is not normalized. Only translation gets `temporal_meanstd`
  (`results/us_teleop_v12/PRELIM_RESULTS.md:47-51`).

**Normalization**
- **Where the stats come from.** `meta/stats.json` and `meta/temporal_stats.json` are computed with
  `--include-splits train` (`src/sonata_groot/train.py:164-169`).
- **Train vs inference.** The same file is saved in the checkpoint and loaded at inference
  (`checkpoint-10000/statistics.json`).
- **Which stats were printed.** The us_teleop_v12 stats are on the unmounted SSD and were NOT INSPECTED. The stats below
  are from `runs/prelim_B1_s43/checkpoint-10000/statistics.json` (dataset `us_teleop_prelim`, train split):

| Key | Mean | Std |
|---|---|---|
| state.pose_delta (m, rad per 15 Hz step) | [−1e-05, −0.0, −4e-05, 0.0, −3e-05, −0.0] | [0.00017, 0.00024, 0.00045, 0.00039, 0.00082, 4e-05] |
| state.force_torque (N, Nm) | [−0.176, 0.153, 2.976, 0.024, −0.004, 0.021] | [1.411, 1.901, 3.764, 0.273, 0.181, 0.079] |
| action.eef_pose row 0 (m) | [−2e-05, −1e-05, −8e-05] | [0.00033, 0.00047, 0.00091] |
| action.eef_pose row 7 (m) | [−8e-05, −5e-05, −0.00031] | [0.00139, 0.00200, 0.00409] |
| action.eef_pose row 15 (m) | [−0.00016, −9e-05, −0.00044] | [0.00244, 0.00358, 0.00771] |
| state.eef_pose (pass-through, quaternion) | qx mean −0.364, std 0.689, min −0.99993, max 0.99989 | Sign flips (q / −q) are present. They do not affect `R_ref^T R_k` |

**Obs–action offset: found, one grid step (66.7 ms).**

*Mechanism*
- **Training.** Training reads action rows `t+1..t+16`, because `delta_indices = range(1, H+1)`
  (`src/sonata_groot/embodiment.py:250`). GR00T loads row `step_index + delta`
  (`GR00T-H/gr00t/data/dataset/sharded_single_step_dataset.py:91`). Since `action[t] = state[t+1]`, the training target
  is `state[t+2..t+17]`, relative to `state[t]`.
- **Why the convention is wrong here.** The `range(1, H+1)` convention was copied from SonATA, where the action column
  *is* the current pose (`src/sonata_groot/actions.py:89-92`, `modality.py:58-62`).
- **Eval.** The eval target is `absolute_pose[t+1..t+H]` from `observation.state` (`actions.py:521-552`,
  `dataset.py:1187`). The model output is treated as steps `t+1..t+H` (`evaluate.py:447-449`).

*Evidence 1: the policy's step 1 matches target step 2* (K#16)

| Runs | Step-1 error vs target step 1 | Step-1 error vs target step 2 |
|---|---|---|
| usv12 A/B/C (vein_1+2 test) | 0.485–0.549 mm | 0.178–0.218 mm |
| prelim B1/B2 | 0.528–0.542 mm | 0.196–0.223 mm |
| bif / bif_lang | 0.479–0.504 mm | 0.158–0.172 mm |
| B3 (no pose_delta input) | 0.658–0.669 mm | 0.570–0.581 mm |

*Evidence 2: the training normalization spread equals the eval spread one step later* (K#17)

| | x std (mm) | z std (mm) |
|---|---|---|
| Train temporal row 0 | 0.333 | 0.911 |
| Eval target step 2 | 0.335 | 0.911 |
| Eval target step 1 | 0.169 | 0.456 |
| Train temporal row 1 | 0.493 | 1.366 |
| Eval target step 3 | 0.500 | 1.367 |

A row-0 std that is 2.0× the per-step pose_delta std (0.168 mm in x) is what a two-step displacement looks like.

*Why existing checks did not catch it.* The oracle row cannot detect this: it returns `sample.target` unchanged
(`src/sonata_groot/baselines.py:150-162`; the caveat is stated at `evaluate.py:463-470`).

**Teleop and pause statistics**
- **Commanded twist is zero 24–34% of the time** per session (mean `1 − twist_active`: 0.343, 0.322, 0.294, 0.317,
  0.265, 0.238). Source: `scan_baselines.py:61` over `per_episode.jsonl` (K#12). In three bags, 29–42% of twist samples
  are zero (K#34).
- **Chunk starts on vein_1+2 test (n = 4,334)** (K#19):
  - 19.7% have speed below 0.5 mm/s.
  - 1.1% are below 0.1 mm/s.
  - 10% are stationary over the whole chunk (displacement at step 16 under 0.2 mm).
  - 50.0% are at 9–11 mm/s.
  - 2.6% are at 13–15 mm/s, which is above the 10 mm/s limit. On vein_3 the share is 6.0%.
- **The "copy-last" in the reported tables is not a hold baseline.** It repeats the last per-step motion, i.e. constant
  velocity with window 1 (`baselines.py:115-128`). Holding still is `zero_delta`. `results/us_teleop_baselines/`
  (`scan_baselines.py`) uses the name "copy_last" for the hold baseline, so on the same data one "copy_last" scores
  3.65 mm and the other 1.07 mm (`summary_vein12.json` vs `report.txt`).
- **Why repeat-last-motion is strong here.**
  - Command-to-motion lag is under one grid step (16–34 ms).
  - Commands are quantized at 0 / 10 / 14.1 mm/s.
  - Step-1 copy-last error is 0.067 mm (report.txt "per horizon step").

**Language**
- **Wording.** One fixed sentence per vein, "Scan vein N with the ultrasound probe." (`us_teleop.py:61-64`).
  `language_key: task` reads `episodes.jsonl` `tasks` (`modality.py:13-25`).
- **The `instruction` field holds outcome descriptions, not commands.** Example: "Sucessfully captured the vein_A of the
  bifurcated vein from the vein_2" (`ann/…/vein_2_20261125/ep_0001/episode.json`).
- **Annotation export.** The ann export `lerobot_vein2_lang25_v30` has `annotation.human.action.task_description`,
  `step_description`, `train_mask`, `step_index`, `status` and `checked`. It has **no vein-identity or both-branches
  mask column** (K#36).

**Splits**
- **Split rule.** Train vs test is decided by session (`us_teleop.py:242-266`).
- **Leak in usv12.** The `us_teleop_v12` info.json has `train "0:47"`. GR00T parses it inclusively
  (`GR00T-H/gr00t/data/split_utils.py:91`), so test episode 47 was trained on. The eval uses train 0..46 and test
  47..96 (`runconfig.json split_hashes`). `PRELIM_RESULTS.md:57-61` puts the effect at under 0.01 mm.
- **Prelim fixed it.** The prelim dataset uses an inclusive `"0:119"` (`convert_prelim.log:186`).
- **Both veins in both splits.** The two veins appear in train and test (`configs/profiles/usv12_B_s42/dataset.yaml:21`).

---

## E. Training config

| Field | usv12_B_s42 (prelim_B1_s43 identical except seed and dataset) | Evidence |
|---|---|---|
| Embodiment tag | `NEW_EMBODIMENT`, base `nvidia/GR00T-H-N1.7` | `configs/profiles/usv12_B_s42/embodiment.yaml:2-3` |
| Video | `wrist_camera`, `ultrasound`; delta [0] (history 1) | embodiment.yaml:12-14; processor_config |
| State to model | `force_torque`, `pose_delta` (mean-std). `eef_pose` is pass-through only | processor_config new_embodiment |
| Action horizon (chunk) | 16 = 1.07 s at 15 Hz. delta_indices 1..16 (see D) | embodiment.yaml:16; `embodiment.py:250` |
| Execution horizon | Not defined for training or offline eval: open-loop full chunk. Closed-loop k: UNKNOWN (no node) | — |
| Image size / crop | resize 236×414, crop 224×392 | train.yaml:8-9 |
| Augmentation | `random_rotation_angle: 5` on every video key, B-mode included. Colour jitter b 0.12, c 0.15, s 0.15, h 0.02 | train.yaml:10-15; `GR00T-H/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py:245,256` |
| Frozen / trained | LLM frozen; last 4 of 24 vision blocks trained; projector trained; DiT action head trained | train.yaml:3-6,40-44; runconfig `recipe_deviations.visual_adaptation` |
| Steps / batch / LR | 10,000 steps; batch 4 × accumulation 8 = 32; AdamW, lr 3e-5, wd 1e-5, cosine, warmup 5%, clip 1.0 | train.yaml:16-27 |
| Loss | `loss_axes` in-plane 1.0, contact 1.0, rotation 1.0, contact_axis 2 | train.yaml:45-50 |
| Seed | 42 (A, B, C), 43 (A); prelim 42/43/44 | train.yaml:31 |
| Checkpoint rule | Final checkpoint (10,000) scored. No validation split | train.yaml:29; dataset.yaml:5 |
| State dropout | 0.0 (published recipe 1.0) | runconfig recipe_deviations |

**Mismatches with the data**
1. **Action index offset of one step** (D). This is the only mismatch where training and eval disagree on what a chunk
   means.
2. **The ±5° image rotation is applied to B-mode and wrist frames without rotating the action label.** Whether this
   hurts is UNKNOWN: no no-rotation control exists for us_teleop. Profiles `tum_usonly_state_norot` and `e10_wrist_us_norot`
   exist for TUM only.
3. **Rotation targets are not normalized.** rot6d passes through raw, while translation uses `temporal_meanstd`. The
   observed rotation error is 1.25–1.36° vs 0.12° for copy-last (`PRELIM_RESULTS.md:47-51`; report.txt).
4. **Dims, order and units otherwise match.** `eef_pose` is 7 wide with quat xyzw in both data and config
   (processor_config `input_quat_order: xyzw`). The us_teleop_v12 `modality.json` itself is on the unmounted SSD and was
   NOT INSPECTED. Its column mapping is inferred from the 7-dim `state.eef_pose` stats and from
   `modality.py:111-120` (`RIG_STATE_GROUPS`).

---

## F. Offline eval recomputed

**How the reported numbers are computed**
- **Data.** Stride 5, horizon 16, `chunk_end_policy: drop`, from `eval.yaml` and `report.txt`.
- **Translation error.** The Euclidean norm of the per-step xyz error in mm, averaged over all 16 steps and all chunks.
  This is denormalized space, not normalized.
- **Rotation error.** Geodesic angle in degrees.
- **Recompute.** Taken from the saved `arrays.npz` (K#15, K#18). The as-reported column reproduces `report.txt` exactly
  (1.5007, 1.0728, 3.7042).
- **"Corrected"** scores every method on the same future poses `state[t+2..t+16]` (15 steps):
  - policy uses `pred[:, 0:15]`;
  - baselines use `pred[:, 1:16]`.

**Naming**
- **zero-velocity** = repo `zero_delta` (hold the current pose).
- **copy-last** = repo `copy_last` (repeat the last step's motion).

| Method | Split | Translation as reported (mm, t+1..16) | Rotation as reported (°) | Translation corrected (mm, t+2..16) | x | y | z | Rotation corrected (°) |
|---|---|---|---|---|---|---|---|---|
| zero-velocity | v12 test (50 ep, 4,334 ch) | 3.704 | 0.164 | 3.922 | 0.823 | 0.667 | 3.135 | 0.174 |
| copy-last | v12 test | **1.073** | 0.119 | **1.140** | 0.491 | 0.394 | 0.540 | 0.126 |
| constant-velocity (w = 4) | v12 test | 1.089 | 0.117 | 1.156 | 0.465 | 0.377 | 0.537 | 0.124 |
| policy arm A s42 | v12 test | 1.656 | 1.280 | 1.389 | 0.548 | 0.628 | 0.574 | 1.284 |
| policy arm B s42 | v12 test | **1.501** | 1.253 | **1.260** | 0.512 | 0.529 | 0.530 | 1.252 |
| policy arm C s42 | v12 test | 1.531 | 1.362 | 1.292 | 0.492 | 0.609 | 0.504 | 1.361 |
| zero-velocity | vein_3 held-out (48 ep, 4,153 ch) | 4.190 | 0.058 | 4.436 | 0.579 | 1.381 | 3.109 | 0.061 |
| copy-last | vein_3 | **1.097** | 0.060 | 1.165 | 0.419 | 0.506 | 0.499 | 0.063 |
| constant-velocity | vein_3 | 1.126 | 0.046 | 1.195 | 0.386 | 0.510 | 0.490 | 0.049 |
| policy arm B s42 | vein_3 | 2.448 | 1.319 | 2.299 | 1.200 | 1.077 | 0.577 | 1.315 |
| zero-velocity | v12 failure (1,902 ch) | 3.784 | 0.170 | 4.006 | 0.970 | 0.928 | 2.868 | 0.179 |
| copy-last | v12 failure | 1.157 | 0.108 | 1.229 | 0.556 | 0.485 | 0.486 | 0.114 |
| policy arm B s42 | v12 failure | 2.034 | 1.292 | 1.833 | 0.795 | 0.694 | 0.813 | 1.293 |

**Per-dimension MAE as reported** (aligned t+1..16, mm, x / y / z; K#15)

| Method | v12 test | vein_3 |
|---|---|---|
| Policy B | 0.538 / 0.551 / 0.797 | 1.270 / 1.033 / 0.803 |
| copy-last | 0.462 / 0.371 / 0.508 | 0.395 / 0.476 / 0.470 |
| zero-velocity | 0.777 / 0.630 / 2.961 | — |

**Policy B signed bias**
- v12 test: [−0.044, +0.123, −0.014] mm.
- vein_3: **[−0.825, −0.072, −0.269] mm**.

**By phase, corrected** (arm B, v12 test; translation mm)

| Phase | n | zero-velocity | copy-last | Policy |
|---|---|---|---|---|
| Approach | 1,616 | 5.563 | 0.914 | 1.028 |
| Contact onset | 304 | 4.419 | 1.200 | **0.879** |
| Sweeping | 1,556 | 3.883 | 1.538 | 1.549 |
| Holding | 858 | **0.725** | 0.821 | 1.307 |

**Train-session episodes.** The policy beats copy-last on its own training sessions, 1.03 vs 1.24 mm
(`PRELIM_RESULTS.md:33-37`; 12 episodes, stride 10, uncorrected). This was not recomputed: the train-split arrays are
not saved locally.

---

## G. Inference and safety path

```
 bags/live:  /micrus/bmode 27.4Hz  /wrist/d415/color/image_raw 14.9Hz  /robot/tcp_pose,/robot/wrench 50Hz
                         │
                         ▼
   [policy node]  ── NOT FOUND (no publisher of /policy/target_pose outside
                     usrig_robot/test/test_control_sim.py:972). Offline only:
                     src/sonata_groot/policy.py, runtime.py (ChunkExecutor /
                     RecedingHorizonExecutor), safety.py (apply_envelope)
                         │  PoseStamped (probe-tip pose, base frame)  QoS depth 10
                         ▼
   usrig_robot/robot_control.py  (:386 sub /policy/target_pose; PolicyRun :115-130)
     ├─ refuses to start while any rig.yaml limit is null (:7, :1039 POLICY_REQUIRED)
     ├─ policy.input_timeout_s → zero velocity (:149)
     ├─ policy.max_target_jump_mm / _deg → target refused (:1051-1052)
     ├─ servo toward latest target, probe axis force-regulated (force_on=True :130;
     │   docstring :119-121 "never presses it")
     ├─ safety.filter_command: |v| clamped to v_max (safety.py:209-220)
     ├─ safety.hard_violations: |F| > max_contact_force_n → FAULT (safety.py:161-165);
     │   measured |v| > v_max × 1.2 → FAULT (safety.py:166-169)
     ├─ contact lost: probe-axis force < contact_lost_n for contact_lost_s → stop force mode, hold (:646-671)
     └─ /robot/protective_stop service (:400, :1022) ; pendant e-stop
                         ▼
   usrig_robot/backends.py  ur_rtde force mode (force_mode_limits from rig.yaml :82)  → UR7e
```

| Item | Finding | Evidence |
|---|---|---|
| 15 N force limit | Robot side: `limits.max_contact_force_n`. **null** in the vendored `rig.yaml`. The deployed value is UNKNOWN. VLA side: `sonata_groot/safety.py` `force_stop_n` default **10.0 N**, offline only. The rss27 `safety.yaml` (15 N, 10 mm/s) is on the unmounted SSD: NOT INSPECTED | `ann/runtime/vendor/OpenH_git/src/usrig_bringup/config/rig.yaml:38`; `src/sonata_groot/safety.py:64` |
| 10 mm/s speed limit | Robot side: `limits.max_linear_speed_mm_s` and `policy.max_linear_speed_mm_s`, both **null** in the vendored config. The training demos themselves reach 13–15 mm/s on 2.6% (v12 test) and 6.0% (vein_3) of chunk starts | rig.yaml:50,78; K#19 |
| Chunk contact-force check before execution | None. The robot side checks the measured wrench, not a predicted force. The policy outputs no force | safety.py:161-165 |
| Chunk execution | Offline eval scores the whole 16-step chunk open loop. On the robot, how a chunk is executed (all steps vs first k, interpolation) is UNKNOWN: no node exists | — |
| Lost B-mode frame | No handling found. robot_control does not subscribe to `/micrus/*` (grep `bmode|micrus` in robot_control.py: no match) | K#38 |
| Latency | GR00T-H `get_action`, 1 sample: median 100.3 ms, p95 104.0 ms, max 860.9 ms, against a grid step of 66.7 ms | `runs/eval/usv12_B_s42-final/checkpoint-10000/latency_groot_h.json` |
| K-chunk sampling + safe selector | K draws exist offline only: `scripts/export_k_draws.py` (K = 8) and `scripts/measure_batched_latency.py`. The selector ("stillest safe of K = 8") is in the rss27 repo: NOT INSPECTED. On-robot: executes nothing (no node) | — |
| Base z vs force regulation | The offline metric counts base-z error (z is the largest zero-velocity error term, 3.1 mm). On the robot, the probe axis is force-regulated and ignores the policy along it (robot_control.py:119-121). What this means for offline scoring is UNKNOWN | — |

---

## H. Dual-head readiness

| Component | Status | Evidence |
|---|---|---|
| φ = mean-pooled image tokens from the model | **Exists (offline script).** Forward hook on `Qwen3Backbone` → `backbone_features[image_mask].mean(0)`, overall and per camera | `scripts/export_view_features.py:137-144`; `scripts/export_pilot_embeddings.py:85-86` |
| Frozen-base φ | **Exists.** `--base-backbone` loads the pre-fine-tune backbone weights | `scripts/export_view_features.py:19-21,75-77` |
| View head (vein identity, both-branches) | Not in sonata-groot (grep `view_head` returns nothing). rss27 RUN4 code is on the unmounted SSD: **NOT INSPECTED** | K#30 |
| Stop head (hazard: observation + clock term, commit when 1 − S_k > q) | Not in sonata-groot (grep `stop_head|hazard|survival` has no code hit; the one match is the word "hazard" in a docstring at `decode_roundtrip.py:30`). rss27: **NOT INSPECTED** | K#30 |
| Features κ, s, f | **Missing** in the inspected trees. rss27: NOT INSPECTED | — |
| Hazard / survival / censoring loss | **Missing** in the inspected trees. rss27: NOT INSPECTED | — |
| Transition rate π_k | Reported as computed in rss27 RUN3 (`reports/WORKSTATION_RUN3.md`, per memory). **NOT INSPECTED** | — |
| Labels for both heads | **Missing in the raw data.** `/episode/marks` has 0 messages and `onset_t` is null in 179/179 bags. The ann export has no vein or both-branches mask column | K#33, K#36 |

---

## I. Blockers ranked

**BLOCKING**

1. **The action target is shifted by one step between training and evaluation (and inference).**
   - *Evidence.* `us_teleop.py:203` (`action = roll(state, −1)`); `embodiment.py:250` (`delta_indices 1..H`);
     `sharded_single_step_dataset.py:91`; `actions.py:521-552` (eval target `t+1..t+H`).
   - *Measured.* Step-1 error drops from 0.489 to 0.183 mm when compared with target step 2 (arm B), with the same
     pattern in 20 of 20 runs (K#16). The normalization row 0 std equals the eval step-2 std (K#17).
   - *Effect.* Correcting it moves arm B from 1.501 to 1.260 mm against copy-last 1.140 mm. That explains about 72% of
     the reported gap.
   - *Most likely fix.* Make `delta_indices` 0..H−1 for datasets where `action[t] = state[t+1]` (the HKBU, rig and
     us_teleop schema), or write `action[t] = state[t]`. Then retrain. Add a test that pushes a known trajectory through
     the GR00T loader, not through `OracleChunk`.
2. **The headline comparison uses two different splits.**
   - *Evidence.* `runs/eval/usv12_B_s42-final/checkpoint-10000/report.txt` (policy 1.5007, copy-last 1.0728) vs
     `runs/eval/usv3-baselines/baselines/report.txt` (copy-last 1.0966). On vein_3 the policy is 2.4483
     (`usv12_B_s42-vein3/…/report.txt`).
   - *Fix.* Always report method × split from a single eval run.
3. **Every robot limit is null and no policy node exists, so closed-loop runs cannot start.**
   - *Evidence.* `rig.yaml:38-58,74-79`; `robot_control.py:7,1039`; no `/policy/target_pose` publisher (K#31).
   - *Fix.* Fill `rig.yaml` limits (15 N, 10 mm/s, timeouts, jump caps) and write the policy node. Only the user can
     supply the values.

**MAJOR**

4. **Cross-vein generalization fails.**
   - *Evidence.* vein_3: policy B 2.299 mm corrected vs copy-last 1.165, with a signed x bias of −0.825 mm (K#15, K#18).
     On train sessions the policy beats copy-last, 1.03 vs 1.24 mm (`PRELIM_RESULTS.md:33-37`).
   - *Likely fix.* More sessions per vein, and a validation split for checkpoint selection. Evidence for which fix works:
     none yet.
5. **The policy moves while holding.**
   - *Evidence.* Holding phase, corrected: policy 1.307 mm vs zero-velocity 0.725 and copy-last 0.821 (K#18). About 20%
     of chunk starts are near-still (K#19), and the commanded twist is zero 24–34% of the time (K#12).
   - *Likely fix.* Not established by evidence here. `src/sonata_groot/runtime.py:60` `hold_deadband` exists but was not
     evaluated on us_teleop.
6. **Rotation error is about 10× copy-last.**
   - *Evidence.* 1.25–1.36° vs 0.12° in all runs (report.txt). rot6d is not normalized (`PRELIM_RESULTS.md:47-51`).
   - *Likely fix.* Normalize rot6d per timestep, or emit zero rotation. Untested.
7. **The training data is not the command, and part of it exceeds the 10 mm/s limit.**
   - *Evidence.* The action label is the measured next pose (`us_teleop.py:203`); `/teleop/twist` is not exported
     (`us_teleop.py:207-214`). 2.6% (v12 test) and 6.0% (vein_3) of chunk starts are at 13–15 mm/s (K#19).
8. **No key-press, onset, recovery or view labels exist.**
   - *Evidence.* `/episode/marks` 0 msgs and `onset_t` null in 179/179 bags (K#33). The ann export has no vein or
     both-branches mask (K#36). This blocks training the stop head and the view head.
9. **±5° rotation augmentation is applied to B-mode without rotating the label.**
   - *Evidence.* train.yaml:10; `processing_gr00t_n1d7.py:245,256`. Effect on us_teleop: UNKNOWN (no control run).
10. **Inference latency exceeds the grid step.**
    - *Evidence.* Median 100.3 ms vs 66.7 ms, max 860.9 ms (`latency_groot_h.json`).

**MINOR**

11. **Split range leak in `us_teleop_v12`.** `train "0:47"` is read inclusively, so test episode 47 was trained on
    (`convert.log:126`; `split_utils.py:91`; `runconfig.json split_hashes` train last = 46). The effect was put at under
    0.01 mm (`PRELIM_RESULTS.md:57-61`).
12. **Wrong `horizon_seconds` in eval metadata.** `manifest.json` says 0.533 s because `results.py:281,360` uses the
    30 Hz default FPS. The true value is 1.067 s.
13. **"copy_last" has two meanings.** `baselines.py:115` uses it for repeat-last-motion; `scan_baselines.py` uses it for
    hold (`summary_vein12.json`, 3.65 mm).
14. **Quaternion sign flips in `state.eef_pose`.** qx ranges from −0.99993 to 0.99989 with std 0.689 (statistics.json).
    The relative action is invariant to sign. Any consumer that uses the raw quaternion is not.
15. **B-mode `frame_averaging: 4` is on during recording** (check.txt). It adds temporal smoothing that the stamp does
    not reflect.
16. **Runs cannot be reproduced exactly.** Training ran with `--allow-dirty` (`sonata_groot_commit
    5fd9fe3…-dirty`). Optimizer, scheduler and RNG state were deleted after training (`queue_usv12.sh:38`).

---

## J. Open questions for you

1. Which copy-last did you mean as the target: repeat-last-motion (1.073 mm on v12 test) or hold-last-pose (3.704 mm)?
   And which split is the reference, vein_1+2 test or vein_3 held-out?
2. At deployment, should chunk step k be executed at t+k (the eval's assumption) or at t+k+1 (what the model learned)?
   Should the fix go in the data (`action = state`) or in `delta_indices`?
3. What are the deployed `rig.yaml` values (limits.*, policy.*)? Is there a deployed copy other than the vendored one
   with nulls?
4. Should the 10 mm/s limit apply to the vector norm? The teleop diagonal produces 14.1 mm/s.
5. Which keys are A (view onset) and B (view complete), and which node should publish them? `/episode/marks` exists but
   is empty.
6. Where do the vein-identity and both-branches labels live? Not in `lerobot_vein2_lang25_v30` and not in `episode.json`.
7. Please remount the SSD that holds `lerobot/`, `us_teleop/`, `sonata-groot-runs/` and `code/rss27-intent-main`. This
   is needed to inspect the usv12 stats and modality.json, the view and stop head code, `safety.yaml` and the K-draw
   selector.
8. In what frame is `/teleop/twist`? Per-axis correlation with base-frame TCP velocity is low, while the
   speed-magnitude correlation is 0.90–0.92 (K#34).

---

## K. Commands run

| # | Command (abridged) | Result |
|---|---|---|
| 1 | `ls -la fine_Gr00t; cat memory/*.md` | Layout: checkpoint-archive, data→SSD symlink, sonata-groot |
| 2 | `git log --oneline \| head; git status --short` (sonata-groot) | HEAD 74c23f4; 2 modified, 22 untracked |
| 3 | `ls "/media/user/Extreme SSD"` | Only `workspace/` (harshit), media and pdfs. No lerobot / us_teleop / sonata-groot-runs |
| 4 | `readlink runs/usv12_A_s42 …; lsblk` | Symlinks dangling; sdb1 "Extreme SSD" UUID 327C-6F2C |
| 5 | `find / -xdev -name info.json -path "*meta*"` | Local LeRobot sets: only ann exports and GR00T demo_data |
| 6 | `ls ann/runtime/home/{exports,raw/sessions}` | 6 raw sessions (53 GB for vein_2/1125); exports lang25 v21/v30, vla_sample25 |
| 7 | `cat results/us_teleop_v12/PRELIM_RESULTS.md` | Arm table: B 1.501 vs copy_last 1.073; leak note |
| 8 | `python -c … summary_vein12.json` | scan_baselines "copy_last" (= hold) 3.65–3.79 mm |
| 9 | `ls runs/eval \| grep usv\|prelim…` | 20 model-eval dirs + baselines dirs |
| 10 | `cat …usv12_B_s42-final/…/report.txt; usv3-baselines/report.txt; usv12_B_s42-vein3/report.txt` | 1.5007 / 1.0728 (v12); 1.0966 copy-last and 2.4483 policy (vein_3) |
| 11 | `head chunks.csv; runconfig.json; manifest.json; np.load(arrays.npz)` | arrays: target / pred_* (N,16,9); horizon_seconds 0.533 |
| 12 | `python aggregate per_episode.jsonl` | Per-session outcomes; twist_active 0.657–0.762; F_max > 15 N counts 7/2/1/0/4/5 |
| 13 | `python parse convert*.log` | Frames and hours per session (table C) |
| 14 | `sed baselines.py; grep us_teleop.py; sed modality.py; sed train.py:120-200` | Definitions in D; `action = roll(state, −1)` |
| 15 | `python /tmp/audit/shift_test.py <B test> <B vein3>` | Step 1 vs t1 0.489, vs t2 0.183; per-dim; phase |
| 16 | `python /tmp/audit/shift_all.py <20 run dirs>` | Shift pattern in 20/20 runs with pose_delta; B3 weaker |
| 17 | `python compare statistics.json std vs eval target std` | Train row k equals eval step k+1 (x, z) |
| 18 | `python /tmp/audit/corrected.py <5 dirs>` | Corrected table F |
| 19 | `python speed histogram from targets` | 19.7% < 0.5 mm/s; 50% at 9–11; 2.6% / 6.0% at 13–15 mm/s |
| 20 | `head env_snapshot.txt; grep torch\|transformers…` | Versions in B |
| 21 | `nvidia-smi --query-gpu…; --query-compute-apps` | RTX PRO 5000 Blackwell 48,935 MiB; no processes |
| 22 | `sed GR00T-H/…/sharded_single_step_dataset.py:80-100` | `indices_to_load = step_index + delta` |
| 23 | `sed GR00T-H/gr00t/data/split_utils.py:50-95` | Inclusive ranges (`range(start, end + 1)`) |
| 24 | `cat processor_config.json (new_embodiment); statistics.json` | REL_XYZ_ROT6D, temporal_meanstd, delta 1..16; stats in D |
| 25 | `git -C GR00T-H rev-parse HEAD; status` | d8369db…, clean |
| 26 | `cat configs/profiles/usv12_B_s42/*` | Table E |
| 27 | `cat runs/prelim_B1_s43/runconfig.json; launch_command.txt` | recipe_deviations; torchrun command |
| 28 | `grep delta_indices src/…; sed actions.py; evaluate.py:440-470` | Eval target t+1..t+H; oracle caveat |
| 29 | `ls OpenH_git/src; git log -1` | 12 usrig packages @ 3d621f7 |
| 30 | `grep -rln "view_head\|stop_head\|hazard\|survival\|pi_k\|censor"` | No code hit in sonata-groot (docstring word only) |
| 31 | `grep -rn "policy/target_pose"` | Subscriber in robot_control.py:386; publisher only in a sim test |
| 32 | `sed safety.py:40-200; rig.yaml:30-90; robot_control.py:1-30,110-135` | Limits structure; all null; PolicyRun |
| 33 | `python aggregate check.txt/metadata.yaml/episode.json (179 ep)` | Rates, latency, sync; `/episode/marks` 0 msgs; onset_t 0/179 |
| 34 | `conda run -n sonata-groot python -I /tmp/audit/cmd_lag.py 3 bags` (twice; first version per-axis) | Speed-magnitude lag 16 / 24 / 34 ms (r 0.90–0.92); twist zero 29–42% |
| 35 | `sed export_view_features.py, export_pilot_embeddings.py, export_k_draws.py, measure_batched_latency.py` | φ hook lines; K = 8 offline export |
| 36 | `python info.json of ann lerobot_vein2_lang25_v30` | Annotation columns; no vein or both-branches mask |
| 37 | `cat latency_groot_h.json; grep runtime.py/safety.py` | 100.3 ms median; force_stop_n 10.0 |
| 38 | `grep -n "bmode\|micrus" robot_control.py` | No match |
| 39 | `grep horizon_seconds src/…` | results.py:281,360 use 30 Hz default |
