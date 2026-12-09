# src/sonata_groot/ — the library

The scripts in `scripts/` are thin wrappers around these modules.

**Rule: no module imports torch, transformers or other GPU libraries at import time.** GPU imports live inside
functions, so the test suite runs on a CPU-only laptop. `tests/test_imports.py` enforces this.

Module docstrings are long on purpose: they record *why* each decision was made, with the measurement behind
it. Read them before changing a module.

## Data

| Module | What it does |
|---|---|
| `us_teleop.py` | UR7e teleop bags → LeRobot v2.1. Topics, 15 Hz grid on header stamps, SLERP pose, nearest image frame, `action[t] = state[t+1]`, split by session. Also exports the commanded twist (`observation.meta.teleop_twist`, held, not interpolated), the key marks (`marks` in `episodes.jsonl`: A/B/R/F = view_onset / view_complete / recovery_start / failure_onset, with time and frame), and the session label sheet (`load_labels`). |
| `rig.py` | Shared helpers for UR bags (pose SLERP, video keys, force column). `us_teleop.py` uses it. |
| `dataset.py` | Local LeRobot reader. Split ranges, episode metadata, and `iter_samples()`, which yields the eval chunks (reference pose at t, target poses t+1..t+H). |
| `derived_state.py` | `observation.state_delta` = per-step pose change, i.e. probe velocity. Fed to the model as `pose_delta`. |
| `modality.py` | Writes and checks `meta/modality.json`. It maps parquet columns to GR00T-H keys and explains how language reaches the model (only `task` or `sub_task` from `episodes.jsonl`). |
| `dedup.py` | Finds duplicate trajectories across splits. |
| `hkbu.py`, `writer.py` | Kept only as **test support**. `tests/test_derived_state.py` and the `test_writer` fixtures build synthetic datasets with them. Not used by the bifurcation pipeline. |

## Actions and normalization

| Module | What it does |
|---|---|
| `action_alignment.py` | **Read this first.** Which `action` row holds the pose at t+1: `current_pose` (delta indices 1..H) vs `next_pose` (0..H−1). `detect_alignment()` reads the parquet; `check_alignment()` is the guard `run_train.py` calls. |
| `actions.py` | Reference-relative chunks: Δxyz plus a 6D rotation of `R_ref^T R_k`. `to_relative_chunk()` defines the eval ground truth. |
| `normalize.py` | Per-timestep (temporal) mean/std of action chunks. Translation only; rot6d is not normalized. |
| `decode_roundtrip.py` | Pushes ground truth through GR00T-H's real `StateActionProcessor` to check the encode and decode are lossless. |
| `embodiment.py` | `EmbodimentConfig` (mirrors `embodiment.yaml`) and `build_modality_config()`, which registers our streams, state keys, horizon and `action_alignment` with GR00T-H. |

## Training

| Module | What it does |
|---|---|
| `train.py` | Thin wrapper around GR00T-H's launcher. Builds the train config, generates stats, records recipe deviations. |
| `visual_freeze.py` | Freezes the vision tower except its last N blocks (the "V1 recipe": last 4 of 24). |
| `loss_axes.py` | Weights the flow-matching loss per axis (in-plane / contact / rotation). |
| `us_augment.py` | Ultrasound-specific image augmentation (speckle, TGC, shadow). Off by default. |
| `runconfig.py` | The `runconfig.json` written beside every checkpoint: configs, commits, split hashes, environment. Cross-checks the config files. |
| `checkpoint_mirror.py` | Copies checkpoints out of the run directory as they are written. |

## Evaluation

| Module | What it does |
|---|---|
| `evaluate.py` | Scores baselines and the model over the same chunks, writes tables and arrays. Warns when the checkpoint's action alignment does not match the data. |
| `baselines.py` | `zero_delta` (hold still), `copy_last` (repeat the last step's motion), `constant_velocity` (mean of the last 4 steps), `oracle` (wiring check, always 0). |
| `metrics.py`, `results.py`, `error_analysis.py`, `chunk_audit.py`, `visualization.py`, `trajectory.py` | Error measures, per-episode storage, breakdowns, the per-chunk audit, figures, and base-frame trajectories. |
| `policy.py` | Standalone GR00T-H policy: load a checkpoint, call it with raw arrays, get back a (H, 9) chunk. |
| `image_swap.py`, `perturbation.py` | The image-swap ablation, and the shifted-state "does it come back" test. |

## Closed-loop safety (for the robot tests)

| Module | What it does |
|---|---|
| `safety.py` | Action envelope applied outside the policy: force stop, per-step rate, per-chunk travel cap. |
| `runtime.py` | `ChunkExecutor` and `RecedingHorizonExecutor` (how a chunk is executed over time), hold deadband, overrun watchdog. |
| `confidence.py` | B-mode signal confidence and the coupling gate built on it, relative to a baseline. |
| `contact_detect.py` | Air vs skin from the B-mode image alone. |
| `contract.py` | The frozen observation/action interface between an offline checkpoint and the live robot. |
