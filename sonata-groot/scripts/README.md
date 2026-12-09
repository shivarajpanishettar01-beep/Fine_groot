# scripts/

These are the command-line entry points. Run them from the repo root with the `sonata-groot` conda env active, for
example `python scripts/run_eval.py ...`. `_bootstrap.py` puts `src/` on the path, so they work without
`pip install -e .`. Every script also prints its own `--help`.

Scripts for TUM, HKBU, the rig pilot, the papers and the slides are in `archive/scripts/`.

## 1. Data: bags → LeRobot dataset

| Script | What it does | Example |
|---|---|---|
| `convert_us_teleop.py` | Reads the UR7e teleop MCAP bags and writes LeRobot v2.1. Uses a 15 Hz grid on header stamps. Pose is SLERP'd, wrench interpolated linearly, each image takes its nearest frame. Writes `action[t] = state[t+1]`. Splits by session. Also exports the commanded `/teleop/twist` (probe frame, held onto the grid) as `observation.meta.teleop_twist`, plus the key marks per episode. If the session folder has a v1 `labels_<session>.csv` (policy protocol, `archive/dual_head/`), its outcome and command are used; a v2 detection sheet (`type` column) is skipped. | `python scripts/convert_us_teleop.py --session "<bag dir>" ... --train vein_1/session_20261123 --out <lerobot>/us_teleop_prelim --workers 12` |
| `resplit_us_teleop.py` | Re-splits an existing dataset by session, without re-reading the bags. This is how `us_teleop_bif` was made (holds out vein_2/session_20261125). | `python scripts/resplit_us_teleop.py --src ../data/lerobot/us_teleop_prelim --train vein_1/session_20261123 ... --out ../data/lerobot/us_teleop_bif` |
| `relabel_tasks_us_teleop.py` | Copies a dataset and replaces each episode's language with its annotated task from the usann annotation tool. This is how `us_teleop_bif_lang` was made. | `python scripts/relabel_tasks_us_teleop.py --src ../data/lerobot/us_teleop_bif --ann-root /home/user/workspace/shiv/ann/runtime/home/work --out ../data/lerobot/us_teleop_bif_lang` |
| `verify_dataset.py` | Integrity checks on a dataset. `--fix-splits` rewrites split ranges into the inclusive form GR00T-H expects. | `python scripts/verify_dataset.py` |

## 1b. Capture planning

| Script | What it does |
|---|---|
| `make_session_sheets.py` | The printable plan for CAPTURE_PROTOCOL.md v2: 6 sessions × 26 episodes in a seeded random order, with start marks and hold counts, and a pre-filled `labels_<session>.csv` per session. Output: `capture_sheets/` |

## 2. Training

| Script | What it does |
|---|---|
| `queue_bif2.sh` | **For the new dataset.** Trains and scores `bif2_s42/43/44` on `us_teleop_bif2`. The first run creates the stats from the train split. Launch with `setsid nohup ./scripts/queue_bif2.sh > runs/bif2_queue.log 2>&1 &`. |
| `queue_bif_np.sh` | For the existing data. Trains and scores `bif_lang_np_s42/43/44` one at a time. It keeps only the final checkpoint and scores `test` and `failure`. A run that has finished is skipped on re-run. Launch with `setsid nohup ./scripts/queue_bif_np.sh > runs/bif_np_queue.log 2>&1 &`. |
| `run_train.py` | Trains one profile: `--config-dir configs/profiles/<P> --output-dir runs/<P>`. It checks the profile's `action_alignment` against the parquet, writes `runconfig.json` and the environment snapshot, then calls GR00T-H's launcher. `--dry-run` prints the config and command only. `--force-stats` regenerates the normalization stats. |
| `groot_entrypoint.py` | In-process entry point into GR00T-H, used by `run_train.py`. Modes: `stats`, `temporal-stats`, `train`. It registers our modality config first, so stats and training use our horizon and alignment. |
| `disk_guard.sh`, `disk_status.sh` | Moves finished runs to the SSD when NVMe free space drops below 60 GB, and gives a one-screen disk view. **The SSD must be mounted at `/media/user/Extreme SSD`.** |
| `queue_bif.sh`, `queue_run4.sh` | The RUN3 and RUN4 queues (`prelim_bif_B1_*`, `prelim_bif_lang_B1_*`). Kept as a record. These runs are **pre-fix**: one step ahead. |

## 3. Evaluation

| Script | What it does | Example |
|---|---|---|
| `run_eval.py` | Open-loop scoring of baselines (zero_delta, copy_last, constant_velocity, oracle) and an optional checkpoint, over the same chunks. Writes `report.txt`, per-chunk `chunks.csv` and `arrays.npz`. | `python scripts/run_eval.py --config-dir configs/profiles/bif_lang_np_s42 --model runs/bif_lang_np_s42/checkpoint-10000 --splits test failure --seed 0 --output-dir runs/eval/bif_lang_np_s42-final` |
| `audit_chunks.py` | Per-chunk audit after every eval: worst chunks and seed agreement. | `python scripts/audit_chunks.py --run runs/eval/<name> --split test` |
| `analyze_errors.py`, `episode_report.py`, `compare_episodes.py`, `run_viz.py` | Error breakdowns, per-episode reports, paired A/B comparison of two runs, and figures from a saved eval. | see each `--help` |
| `eval_image_swap.py` | Ablation: swap the images with another frame's. If the output barely changes, the policy is not using the images. | `--config-dir ... --model ... --split test --stride 25 --out runs/eval/<P>-imageswap` |
| `eval_perturbation.py` | Shifts one input the model sees and checks whether the chunk comes back. **Always pass `--state-key`**: the default `eef_pose` never reaches the model, so the test does nothing. | `--state-key pose_delta --offset-mm 0.667` or `--state-key force_torque --offset-mm 3` |
| `check_decode_roundtrip_quat.py` | CPU check that ground truth survives GR00T-H's encode and decode (quaternion datasets). | `--checkpoint runs/<P>/checkpoint-10000 --config-dir configs/profiles/<P> --split test --chunks 200` |
| `eval_contact_detect.py` | Can the B-mode image alone tell air from contact? Force supplies the labels. | see `--help` |

## 4. Features for the detection repo

| Script | What it does |
|---|---|
| `export_view_features.py` | φ = the GR00T-H backbone output averaged over the image tokens. Uses the fine-tuned model, or the base one with `--base-backbone`. Writes an `.npz` that `../bifurcation-detection` reads. |

The dual-head scripts (K draws, pilot embeddings, the RUN3/RUN4 orchestration) moved to `archive/dual_head/` on
2026-12-08 when the project pivoted to detection only.

## 5. Before the robot

| Script | What it does |
|---|---|
| `policy_contract.py` | Loads a checkpoint on its own, prints the observation and action it expects, and times it. |
| `eval_trajectory.py` | Replays a recorded eval through the real controller guards (`sonata_groot.runtime` / `safety`). |
| `check_env.py` | Environment preflight (`--tier 1` = pure logic only). |
