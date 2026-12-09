# sonata-groot — GR00T-H fine-tuning for vein-bifurcation scanning (UR7e + Telemed phantom)

This repo fine-tunes NVIDIA **GR00T-H** (a vision-language-action model) on teleoperated
ultrasound demonstrations recorded on the **UR7e** with the Telemed probe on the vascular phantom.

**Pivot 2026-12-08: detection only.** The paper is now bifurcation-view *detection* (view head only), in the sibling repo `../bifurcation-detection/`. The stop head and the dual-head work are parked in `archive/dual_head/`. This repo still holds the data converter, the GR00T-H fine-tuning and the feature export that the detection repo uses.

**Earlier focus: the bifurcated vein (vein_2).** The goal is a policy that finds the bifurcation and takes
branch A or branch B when asked. The best checkpoint will then be tested closed-loop on the robot.

Everything that is not part of this bifurcation work is in [`archive/`](archive/README.md): the TUM SonATA
study, HKBU, the September rig pilot, the usv12/prelim vein runs, the papers and the slides. Nothing there
was deleted.

---

## Folder map

| Folder | What is in it | README |
|---|---|---|
| `src/sonata_groot/` | The Python library: data conversion, action encoding, training wrapper, evaluation, safety | [src/sonata_groot/README.md](src/sonata_groot/README.md) |
| `scripts/` | Command-line entry points: convert, train, evaluate, export features, queue runs | [scripts/README.md](scripts/README.md) |
| `configs/` | Default configs plus one folder per training run ("profile") | [configs/README.md](configs/README.md) |
| `configs/profiles/` | The bifurcation profiles (the new corrected ones plus the RUN3/RUN4 ones) | [configs/profiles/README.md](configs/profiles/README.md) |
| `tests/` | pytest suite (CPU only; real-data tests are opt-in) | [tests/README.md](tests/README.md) |
| `archive/` | Everything not used for the bifurcation work, in its original layout | [archive/README.md](archive/README.md) |
| `CAPTURE_PROTOCOL.md` | **v2 (2026-12-08), for the detection paper:** rig settings, 6 sessions in 2 blocks, 7 episode types that break the timing confound, the fixed label phrases, quality gates. v1 (policy) is in `archive/dual_head/` | — |
| `SAMPLE_CHECK_2026-12-08.md` | The 4-episode sample session (`bifurcated_vein/session_20261207`) checked against the protocol: what works, recording problems to fix before capture | — |
| `capture_sheets/` | Printable capture plan (`capture_plan.pdf`: overview + 2 pages per session) and pre-filled label sheets `labels_det_s01..06.csv`, made by `scripts/make_session_sheets.py` (fixed seeds) | — |
| `DRY_RUN_2026-12-07.md` | End-to-end dry run of the whole pipeline on a stand-in dataset: what works, the flaws fixed, and the to-do list before the new data | — |
| `AUDIT_REPORT.md` | Read-only audit of 2026-12-07: data, alignment, eval, safety, dual-head readiness | — |
| `GR00T-H/` | NVIDIA's GR00T-H, cloned in-tree at commit `d8369db` (not part of this repo) | — |
| `runs/` | Training outputs, checkpoints and eval results (not part of this repo; large) | — |

---

## Setup

```bash
conda env create -f environment.yml      # Python 3.10 exactly (GR00T-H requires it)
conda activate sonata-groot
pip install -r requirements.txt && pip install -e .
git clone https://github.com/NVIDIA-Medtech/GR00T-H.git && (cd GR00T-H && git checkout d8369db && pip install -e .)
pip install ninja && MAX_JOBS=4 pip install flash-attn==2.7.4.post1 --no-build-isolation
python scripts/check_env.py              # preflight
```

If torch or flash-attn end up at the wrong version, follow the fixes in
`archive/README_TUM_PROJECT.md` (search for "force-reinstall"). The fixes are: torch 2.7.1 from the
cu128 index, then flash-attn with `--no-deps`, then restore numpy 1.26.4 and einops 0.8.1.

These versions were used for every run so far (`runs/eval/*/env_snapshot.txt`):

- torch 2.7.1+cu128;
- transformers 4.57.3;
- flash_attn 2.7.4.post1;
- an RTX PRO 5000 Blackwell GPU with 48 GB.

## Where the data and models live

- **Raw ROS 2 bags:** `/media/user/Extreme SSD/us_teleop/vein_{1,2,3}/session_*`. There is also a local copy in
  `/home/user/workspace/shiv/ann/runtime/home/raw/sessions`.
- **LeRobot datasets:** `/media/user/Extreme SSD/lerobot/`, reached through the symlink `../data/lerobot`. The
  bifurcation dataset is `us_teleop_bif_lang`.
- **Checkpoints:** `runs/<name>`. Finished ones are moved to `/media/user/Extreme SSD/sonata-groot-runs/` and
  symlinked back by `scripts/disk_guard.sh`.
- **The data SSD must be mounted at exactly `/media/user/Extreme SSD`.** If another drive with the same label
  is plugged in first, the data SSD mounts as `Extreme SSD1`. The symlinks then break, and the disk guard
  would move checkpoints to the wrong drive.

---

## The bifurcation pipeline, in order

| Step | Command | Output |
|---|---|---|
| 1. Bags → LeRobot (15 Hz grid, header-stamp clock) | `scripts/convert_us_teleop.py` | `us_teleop_prelim` |
| 2. Re-split by session (hold out vein_2/session_20261125) | `scripts/resplit_us_teleop.py` | `us_teleop_bif` |
| 3. Replace the language with the annotated task ("At the bifurcation of vein 2, take branch A.") | `scripts/relabel_tasks_us_teleop.py` | `us_teleop_bif_lang` |
| 4. Normalization stats (train split only) | `scripts/groot_entrypoint.py stats` and `temporal-stats` (or `run_train.py --force-stats`) | `meta/stats.json`, `meta/temporal_stats.json` |
| 5. Train 3 seeds, then score each | `scripts/queue_bif_np.sh` (calls `run_train.py`, then `run_eval.py`) | `runs/bif_lang_np_s{42,43,44}`, `runs/eval/*-final` |
| 6. Check the eval | `scripts/audit_chunks.py`, `eval_image_swap.py`, `eval_perturbation.py` | per-chunk audit, ablations |
| 7. Detection features (φ) | `scripts/export_view_features.py` | `.npz` for `../bifurcation-detection` |
| 8. Before the robot | `scripts/policy_contract.py`, `eval_trajectory.py` | input/output spec, replay through the controller |

To launch the corrected bifurcation training:

```bash
setsid nohup ./scripts/queue_bif_np.sh > runs/bif_np_queue.log 2>&1 &
```

## Status (2026-12-07)

- **One-step action offset fixed.** All us_teleop datasets store `action[t] = state[t+1]`. Every model trained
  before 2026-12-07, including RUN3 (`prelim_bif_B1_*`) and RUN4 (`prelim_bif_lang_B1_*`), learned poses one
  15 Hz step (67 ms) ahead of what the eval scores.
- **How the fix works.** Profiles now set `action_alignment: next_pose`. `run_train.py` refuses a profile that
  disagrees with the parquet, and `run_eval.py` warns when it scores a pre-fix checkpoint. Details:
  `AUDIT_REPORT.md` section D, and `src/sonata_groot/action_alignment.py`.
- **Stats regenerated.** `us_teleop_bif_lang` stats were regenerated for the fix. The old files are kept as
  `meta/*.pre_alignment_fix`.
- **Ready but not launched.** The profiles `bif_lang_np_s42/43/44` and `scripts/queue_bif_np.sh` are ready.
- **Comparison bar.** On the held-out session, copy-last scores 1.10 mm (repeat the last step's motion; from
  `runs/eval/prelim-bif-baselines-test`). A model only beats it if it scores lower on the corrected eval.
- **Not available yet for the robot.** There is no ROS node that publishes `/policy/target_pose`. The vendored
  robot `rig.yaml` has every limit set to null. Key presses (`/episode/marks`) were never recorded. See
  `AUDIT_REPORT.md` sections G–J.

## Tests

```bash
./run_tests.sh                                                       # CPU, ~25 s
US_LEROBOT_ROOT=/media/user/Extreme\ SSD/lerobot ./run_tests.sh -m needs_data   # checks against the real datasets
```
