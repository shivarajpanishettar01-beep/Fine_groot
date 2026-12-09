# configs/profiles/ — the bifurcation runs

All runs share the same split, held out by session. The episode ranges are inclusive, which is how GR00T-H
reads them.

| Split | Episodes | Range |
|---|---|---|
| train | 121 (5 sessions: vein_1 1123/1124, vein_2 1124, vein_3 1125/1126) | 0:120 |
| test | 24 (vein_2/session_20261125, the bifurcated vein) | 121:144 |
| failure | 34 | 145:178 |

All runs also share the same recipe, "arm B / B1":
- inputs: B-mode + wrist D415 + `pose_delta` + force/torque;
- trainable parts: last 4 of 24 vision blocks, plus the projector and the action head (DiT);
- schedule: 10k steps, effective batch 32, lr 3e-5;
- horizon: 16 steps = 1.07 s at 15 Hz;
- scoring: the final checkpoint is scored (there is no validation split).

| Profile | Dataset | Language | Alignment | Status |
|---|---|---|---|---|
| `bif2_s42`, `_s43`, `_s44` | `us_teleop_bif2` (policy capture per protocol v1, now `archive/dual_head/CAPTURE_PROTOCOL_v1_policy.md`; parked since the 2026-12-08 detection pivot) | the label sheet's command: A / B / both, 3 fixed sentences | **`next_pose`** | **For the new data.** The split comes from the planned train/test sessions, not the table above. Run with `scripts/queue_bif2.sh`. Dry-run checked 2026-12-07. |
| `bif_lang_np_s42`, `_s43`, `_s44` | `us_teleop_bif_lang` | annotated task, e.g. "At the bifurcation of vein 2, take branch A." | **`next_pose` (corrected)** | **Current.** Ready, not trained yet. Run with `scripts/queue_bif_np.sh`. |
| `prelim_bif_lang_B1_s42`, `_s43`, `_s44` | `us_teleop_bif_lang` | annotated task | none (pre-fix: one step ahead) | RUN4 (2026-12-04). Kept to re-score and compare. Checkpoints: `runs/prelim_bif_lang_B1_*`. |
| `prelim_bif_B1_s42`, `_s43`, `_s44` | `us_teleop_bif` | one fixed sentence per vein | none (pre-fix) | RUN3 (2026-12-03). Checkpoints: `runs/prelim_bif_B1_*`. |

**Seeds.** The three seeds of a profile differ only in `train.yaml: seed` and `output_dir`.

**The only change from RUN4.** `bif_lang_np_*` differs from `prelim_bif_lang_B1_*` only in
`action_alignment: next_pose`. Any difference between them is the effect of the alignment fix.

**RUN3/RUN4 numbers.** Their reported open-loop errors come from models one step ahead of their targets.
`run_eval.py` now prints an `ALIGNMENT MISMATCH` warning for them. Corrected scores: `AUDIT_REPORT.md`
section F.

**New profiles.** Copy a `bif_lang_np_*` folder, then change `seed` and `output_dir` in `train.yaml`. Keep
`action_alignment: next_pose`.
