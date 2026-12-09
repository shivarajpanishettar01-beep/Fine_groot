# archive/

Everything that is not part of the bifurcation work was moved here on 2026-12-07. Nothing was deleted.

**Layout.** The folders keep their original layout: `archive/scripts/x.py` was `scripts/x.py`, and
`archive/configs/profiles/p/` was `configs/profiles/p/`. `MOVED.txt` lists all 137 moves, one per line.

**Restoring something.** Move it back to its original path. Archived scripts expect to be run from the repo
root at their old location, and many `cd "$(dirname "$0")/.."` first.

**Pre-fix warning.** Every model and number in here was produced before the 2026-12-07 action-alignment fix.
All us_teleop and rig models are one 15 Hz step ahead of their eval targets (see `../AUDIT_REPORT.md`).

| Folder / file | What it is |
|---|---|
| `README_TUM_PROJECT.md` | The old top-level README. Covers the TUM SonATA study, full environment setup, and torch/flash-attn troubleshooting. |
| `HANDOFF.md`, `STORY.md` | Running lab notebook and narrative of the project, Aug–Nov 2026: TUM → HKBU → rig pilot → us_teleop. |
| `docs/` | Design notes and reports from the TUM/rig phase: `PROJECT_REVIEW.md`, `ULTRASOUND_FIRST.md` (holding-phase diagnosis), `EVAL_PITFALLS.md`, `TRAINING.md`, the V1–V3 visual-adaptation reports, capture specs. |
| `configs/` | TUM, HKBU, rig and cotrain default configs, plus `configs/experiments/`. |
| `configs/profiles/` | Every non-bifurcation profile, grouped below. |
| `scripts/` | 59 scripts, grouped below. |
| `src/sonata_groot/` | `checkpoints.py` (keep-best-by-val pruning), `data_quality.py`, `experiments.py` (experiment registry and selection rule), `foldstats.py` (leave-one-episode-out stats). Nothing in the bifurcation pipeline imports them. |
| `tests/` | Tests of the archived modules, plus `test_hkbu.py`. Its `_write_case` helper was copied to `../tests/_hkbu_fixture.py`. |
| `results/` | TUM-era result tables, the V1/V2/V3 and E8/E9 comparisons, the `us_teleop_baselines` scan (`scan_baselines.py`; there "copy_last" means *hold*), and `us_teleop_v12/PRELIM_RESULTS.md`. |
| `experiments/` | Experiment registry JSONs and the V1 comparison. |
| `checkpoints/best/` | Spec files of the September best checkpoints (no weights). |
| `paper/`, `paper-rss/` | LaTeX drafts (TUM study; RSS draft). |
| `presentation/` | PI slide deck (pptx/pdf) and slide images. |
| `run_visiononly.sh` | TUM vision-only launcher. |

## Archived profiles

| Group | Profiles | What they were |
|---|---|---|
| TUM SonATA | `tum_*`, `v1_visual_last4*`, `v2_visual_last8`, `v3_visual_last12`, `e9_wrist_us_stagenorm`, `e10_wrist_us_norot` | Fine-tuning on the public TUM data; visual-adaptation depth series |
| HKBU / LOEO | `hkbu`, `hkbu_state`, `loeo-*` | HKBU sim data (dropped 2026-09-12), leave-one-episode-out |
| Rig pilot | `rig*`, `rig18v2*` | September UR rig pilot (`rig_force_18hz_v2`) |
| us_teleop vein 1+2 | `usv12_{A,B,C}_s4*`, `usv3_eval_*` | First real-teleop runs (arms A/B/C), vein_3 held-out eval |
| rss27 prelim | `prelim_B{1,2,3}_s*`, `_probe_B2` | Held out vein_3/1126, not the bifurcation |

## Archived scripts, by purpose

- **TUM / HKBU / cotrain:**
  - `run_cotrain.py`, `cotrain.sh`, `consolidate_hkbu.py`, `download_openh.py`;
  - `run_zeroshot.py`, `report_usonly.py`, `validate_usonly.sh`, `smoke_hist4.sh`;
  - `train_visual.sh`, `after_training*.sh`, `resume_e8.sh`, `score_e9_vs_e8.sh`, `prune_e9_after_scoring.sh`;
  - `stop_seed43_after_20000.sh`, `queue_after_v3.sh`, `queue_depth_chapter.sh`.
- **Rig pilot:**
  - `convert_rig_bags.py`, `rig_finetune.sh`, `rig_transfer.sh`, `run_loeo.sh`, `aggregate_loeo.py`;
  - `fit_stage_stats.py`, `measure_clip_damage.py`, `eval_near_field_blend.py`, `select_by_executor.py`.
- **Checkpoint selection on a val split** (the bifurcation split has none):
  - `compare_checkpoints.py`, `score_checkpoints.sh`, `eval_checkpoint.sh`;
  - `_best_checkpoint.py`, `_best_e9.py`, `prune_checkpoints.py`;
  - `package_checkpoint.py`, `compare_experiments.py`.
- **Papers and slides:**
  - `make_paper_*`, `make_v{1,2,3}_*`, `make_seed_tables.py`, `make_e9_report.py`, `make_full_phantom_tables.py`;
  - `make_ppt*.py`, `e8_summary.py`, `v1_collect_results.py`, `verify_arms_from_arrays.py`.
- **usv12 / prelim queues:** `queue_usv12.sh`, `post_usv12.sh`, `watch_usv12.sh`, `queue_prelim.sh`, `post_prelim.sh`.
- **Other:**
  - `train_profile.sh`, `analyze_data_quality.py`, `check_decode_roundtrip.py` (Euler/TUM version);
  - `check_ground_truth_episodes.py`, `inspect_vision_blocks.py`.

`train_profile.sh` and `check_ground_truth_episodes.py` may still be useful. Move them back if you need them.
