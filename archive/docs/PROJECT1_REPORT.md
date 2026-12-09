# Project 1 — audit, fixes, and validation report

Offline GR00T-H evaluation on the TUM SonATA robotic-ultrasound subset of
Open-H. This report records what the codebase actually does, what was verified
and on which machine, the one gap that was closed, and the exact
observation/action contract Project 2 inherits.

**Verification legend.** Each claim is tagged:

- **VERIFIED (here)** — executed on this machine (a laptop: Python base 3.13,
  a 4 GB MX250, no GR00T-H) and observed to pass.
- **VERIFIED (workstation)** — the artifact on disk was produced on the GPU
  workstation with intact provenance (git + gr00t commit, model hash, and the
  oracle-row wiring check), but was *not* re-run here.
- **NOT VERIFIED** — cannot run on this machine; needs the 48 GB GPU + GR00T-H.

The single most important environmental fact: **this machine cannot run the
GR00T-H model.** Tiers 1 (pure logic) and 2 (dataset) were run and pass here;
tier 3 (model load, zero-shot, fine-tune, model eval) requires the workstation.
Nothing below invents a tier-3 result.

---

## 1. Original architecture (what the project does)

`sonata-groot` is a vision-only **offline** study: given only the frames the
cameras saw, how closely does GR00T-H reproduce the operator's recorded probe
motion? No robot, no simulator. It is a clean, doc-heavy research pipeline —
not a broken repo. The audit found the correctness concerns in the master
prompt (temporal alignment, split leakage, normalization, action
representation, checkpoint provenance) already addressed by construction. The
data flow:

```
Open-H SonATA (LeRobot v2.1, local disk)
   │  dataset.py   — resolve streams by feature key, phantom/freq filters,
   │                 detect split convention, read absolute pose = action[0:6]
   ▼
EvalSample (per chunk start t)
   │  actions.py   — reference-relative chunk: ref = pose[t],
   │                 targets = pose[t+1 .. t+H], as REL_XYZ_ROT6D (H×9)
   ▼
Predictors (one pass, shared samples)
   │  baselines.py — zero_delta, copy_last*, constant_velocity*, oracle
   │  evaluate.py  — GrootPredictor wraps Gr00tPolicy.get_action
   ▼
metrics.py — mm & deg, per phase, per horizon step, sign agreement
   ▼
results.py — per-episode arrays.npz + CSVs ;  runconfig.py — frozen provenance
```

`*` baselines read proprioceptive pose history the vision-only model never
sees; `zero_delta` is the only equal-footing baseline.

## 2. Problems found

The pipeline was already sound. Findings, in order of materiality:

1. **No visualization layer (gap vs. master prompt §15).** `requirements.txt`
   pinned `matplotlib==3.10.1` but no module used it. The rich per-episode
   `arrays.npz` the run already writes had no renderer. **Fixed** (§3).
2. **No base-vs-fine-tuned pair, by design not by omission.** SonATA's action
   head is untrained (absent from Open-H's post-training mix, Table S3), so the
   base checkpoint refuses `NEW_EMBODIMENT` and there is no zero-shot number to
   obtain. The correct floor is the trivial baselines, which are present. This
   is a documented property, not a missing experiment (NOTES §0.2). No change.
3. **The eval run's `runconfig.json:model` block is empty `{}`** for
   `checkpoint-17000-all`; the model hash lived in each split's `manifest.json`
   instead. Cosmetic — provenance is intact — noted for the record, not changed.
4. **Environment portability.** Nothing was ever run on the authoring machine;
   this audit is the first execution of the light stack. It works (§8).

## 3. Changes made

Additive only. No existing module was rewritten; the repo's organization is
clean and was preserved.

| File | Why |
|---|---|
| `src/sonata_groot/visualization.py` (new) | The §15 gap. Renders 5 figure types purely from the saved result tree — no dataset, GPU, or GR00T-H. Reuses `metrics`/`actions` so a plotted error equals the tabled error. Matplotlib imported lazily on the Agg backend, so `test_imports` stays green. |
| `scripts/run_viz.py` (new) | CLI to render figures from a finished run after the fact. |
| `tests/test_visualization.py` (new) | Renders every figure from a real recorded run (synthetic dataset → `evaluate_all_splits` → recorder), asserts non-empty output, and pins that plotted per-chunk error equals `chunks.csv`. |
| `scripts/run_eval.py` | Added `--figures` to render the standard set at the end of an eval (lazy import; never fatal). |
| `README.md` | Documented the module, the `run_viz.py` step, and `--figures`. |

## 4. Final architecture

Unchanged from §1 except the terminal branch:

```
… results.py (arrays.npz + CSVs) ──▶ visualization.py ──▶ figures/<split>/*.png
                                       (offline, from artifacts only)
```

## 5. Observation specification (what GR00T-H receives)

Per evaluation step at frame index `t` of one episode:

| Group | Key(s) | Shape / dtype | Notes |
|---|---|---|---|
| **video** | `tpv_camera`, `wrist_camera`, `ultrasound` (this order) | 480×640×3 `uint8` RGB per stream, decoded at frame `t` | GR00T-H resizes then crops to **224×392** internally (train.yaml). SonATA video is **AV1** — needs an ffmpeg/decoder built with libdav1d. |
| **state** | `state.eef_pose` (`delta_indices=[0]`) | 6-vec at `t`, read from `action[0:6]` | **Masked out** at inference: `state_dropout_prob = 1.0` replaces it with a learned token (matches Table S2 "State dropout 100%"). Still required as the REL reference frame. This is the vision-only setting. |
| **language** | `task` | one instruction string | Resolved episodes.jsonl → tasks.jsonl. `sub_task` supported but SonATA ships no per-frame spans. |
| **temporal** | — | single timestep `t` | No history window reaches the model; only the privileged baselines read history. |

Coordinate/units: translation metres, rotation radians, robot base frame,
extrinsic-xyz Euler. The model never sees the absolute base-frame pose (not
recoverable from vision). **VERIFIED (here)** via `verify_dataset.py` modality
map: `state.eef_pose → action[0:6]`, three `observation.images.*` streams,
480×640 AV1.

## 6. Action specification (what GR00T-H produces)

- **Native model space:** `REL_XYZ_ROT6D` — per step, 3 translation components
  relative to the reference pose at `t` plus a **6D rotation** (first two
  columns of the rotation matrix). **Horizon 50** steps (`delta_indices =
  range(1,51)`) = predicts `t+1 … t+50` = **1.67 s** at 30 Hz. Width 9.
- **After `StateActionProcessor.unapply_action`:** denormalized and converted
  back to **absolute (H, 6)** `xyz + roll/pitch/yaw`, the same layout as
  SonATA's `action` column. The project re-expresses these to reference-relative
  (H, 9) against `pose[t]` for comparison.
- **Normalization:** temporal z-score (`normalize.py`: per-timestep mean/std,
  clip to [−5, 5]); stats in `meta/temporal_stats.json`.
- **Ordering / units:** `[x, y, z, R6…]`; metres and radians; reported as mm and
  geodesic degrees. Translational and rotational dims are **never** pooled into
  one MSE (`metrics.py`).

Temporal contract (**VERIFIED (here)** by construction + tests): observation at
`t` ↔ action for `t+1 … t+H`. `valid_chunk_starts` and `to_relative_chunk`
agree with no off-by-one; the `oracle` predictor (returns ground truth) scores
**exactly 0.000**, which is the alignment wiring check.

## 7. Training configuration (fine-tune that produced the checkpoint)

**VERIFIED (workstation)** from `configs/train.yaml` + the run's `runconfig.json`.
Backbone frozen (`tune_llm=false`, `tune_visual=false`); **projector + action
DiT trained** (≈48% of 2.94 B params). lr 3e-5 cosine, 5% warmup, weight decay
1e-5, grad clip 1.0; global batch 8 × 4 accum = **32**; image crop 224×392;
augmentations (5° rotation, colour jitter, coarse pixel dropout 0.5, multi-view
dropout 0.25); **20 000 steps**, save every 1000. Single GPU, gradient
checkpointing. State dropout 1.0 (vision-only). Split leakage fixed via
`verify_dataset.py --fix-splits` (already applied to this dataset copy —
`meta/info.json.orig` backup present, splits now a clean partition
0:1676 / 1677:1914 / 1915:2396).

## 8. Evaluation results

### Verified on this machine

- **Tier-1 tests: 181 passed** (conversion, chunking, metrics, baselines,
  writer round-trip, per-episode storage, normalization). **VERIFIED (here).**
- **Tier-2 real-data tests: 19 passed** against the local 12 GB dataset (AV1
  decode, parquet-row = video-frame counts, 50-episode delta/absolute
  round-trip on real trajectories, structural assertions). **VERIFIED (here).**
- **`verify_dataset.py`: all checks passed** — filters, split partition, Euler
  wraparound rate, probe motion/force, frame-count integrity, and the modality
  map (surfacing the documented state-leak: `state.eef_pose` reads the `action`
  column). **VERIFIED (here).**
- **Visualization: 9 figures rendered** from the real `checkpoint-17000-all`
  arrays; plotted errors match `report.txt` exactly (e.g. per-step groot_h
  0.68 mm → 16.55 mm at step 50). **VERIFIED (here).**

Total: **200 tests pass** (`pytest -m ""`).

### Base GR00T-H (zero-shot)

**NOT AVAILABLE — and this is a finding, not an omission.** SonATA's action head
is untrained, so the base checkpoint rejects `NEW_EMBODIMENT`; there is no
zero-shot action to score. The floor is the trivial baselines below.

### Fine-tuned GR00T-H — `checkpoint-17000-all`, test split (all phantoms)

**VERIFIED (workstation)**, produced 2026-08-31, gr00t commit `d8369db`, oracle
row **0.000** (wiring OK). 482 episodes, 20 941 chunks, horizon 50.

| method | trans MAE / mm | rot MAE / deg | endpoint / mm | sign |
|---|---:|---:|---:|---:|
| zero_delta | 30.66 | 8.92 | 54.23 | 0.000 |
| copy_last * | 26.25 | 7.06 | 58.81 | 0.805 |
| constant_velocity * | 27.01 | 7.27 | 59.65 | 0.804 |
| oracle | 0.00 | 0.00 | 0.00 | 1.000 |
| **groot_h** | **10.70** | **3.35** | **16.55** | **0.825** |

The fine-tuned model beats every baseline — including the privileged ones — on
translation, rotation, endpoint, and directional sign. The per-step figure
confirms it is genuine control, not momentum: groot_h is marginally *worse* than
`copy_last` at step 1 (0.68 vs 0.37 mm, where momentum is trivial) then flattens
to 16.55 mm at 1.67 s while the baselines diverge to ~59 mm. Per-episode:
**477/482 episodes** below the diagonal, median improvement **+26 mm**. On the
held-out-instruction split the model is **0.54× copy_last** on translation —
degraded but still winning. **NOT re-verified here** (no GPU).

## 9. Checkpoint

The fine-tuned weights are **not in this repo** — they live on the workstation
(≈120 GB of checkpoints). `runs/eval/checkpoint-17000-all/` holds only the text
+ array artifacts (report, per-episode `arrays.npz`, provenance). The intended
layout is `runs/sonata-vision-only/checkpoint-NNNNN/` on the workstation, with
`train_config.yaml`, `temporal_stats.json`, and per-split `manifest.json`
carrying the `model.safetensors` sha256 that ties a number to an immutable set
of bytes. **Action for the workstation:** copy the chosen checkpoint into a
stable `checkpoints/finetuned/` (and `checkpoints/best/` for the val-selected
one) so Project 2 loads a fixed path, not a step-numbered training output.

## 10. Project 2 interface

Project 1 already separates the three layers Project 2 needs to keep apart:

```
Project 1:   Open-H observation ─▶ GrootPredictor ─▶ REL_XYZ_ROT6D ─▶ absolute action
             (dataset.py)          (evaluate.py)     (model)          (actions.py)

Project 2:   Live ultrasound + UR7e state
                   │  provide the SAME observation contract (§5):
                   │  3 named video streams (tpv/wrist/ultrasound order),
                   │  state.eef_pose as REL reference (or masked, matching training),
                   │  a `task` instruction string
                   ▼
             GrootPredictor / GrootHPolicy   (unchanged core)
                   ▼
             absolute (H,6) xyz+Euler action  (§6)
                   │  Project 2 action adapter: convert to UR7e commands
                   ▼
             UR7e
```

To reuse the checkpoint **without touching the GR00T-H core**, Project 2 must
supply: (a) the checkpoint path + its `temporal_stats.json`; (b) the observation
in the §5 contract — three RGB streams at the trained resolution and names, plus
the `state.eef_pose` reference frame; (c) the language string; and provide (d)
an adapter turning the §6 absolute-pose chunk into UR7e motion (frame + units
already match: metres, radians, base frame). `writer.py` already emits SonATA-
shaped LeRobot v2.1 for a UR-style rig (note its pose is `xyz+quat`, so the
embodiment `ActionConfig` needs `rotation_format="quat"`), so live recordings
load through the same reader with no special-casing.

## 11. Remaining limitations

- **Tier 3 is unverified on this machine.** Zero-shot, fine-tune, and model eval
  need the 48 GB GPU + GR00T-H (cp310 wheels, flash-attn). The model numbers in
  §8 are trusted via on-disk provenance, not re-execution here.
- **No published number to compare against.** Open-H reports only closed-loop
  task success; this offline agreement metric is internally comparable only
  (baselines, ablations, held-out language) — never to a paper result.
- **Baselines `copy_last`/`constant_velocity` are privileged** (read pose
  history the model does not). `zero_delta` is the fair floor; keep the caveat.
- **The checkpoint is not local**; Project 2 depends on the workstation copy.
- **Base vs fine-tuned reduces to baselines vs fine-tuned** — there is no valid
  zero-shot baseline for an untrained action head.

## 12. Exact commands

Setup (this machine's env is `conda activate sonata-groot`, Python 3.10 + light
stack + conda-forge ffmpeg):

```bash
conda create -n sonata-groot python=3.10 && conda activate sonata-groot
pip install -r requirements.txt
conda install -c conda-forge ffmpeg          # AV1 decoder (libdav1d)
export SONATA_ROOT=/home/shiv/fine_Gr00t/data/openh
```

Dataset inspection & tests (VERIFIED here):

```bash
python scripts/verify_dataset.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m ""          # 200 tests
```

Baselines table (no model, VERIFIED-capable here):

```bash
python scripts/run_eval.py --baselines-only --figures
```

Visualization from a finished run (VERIFIED here):

```bash
python scripts/run_viz.py --run runs/eval/checkpoint-17000-all --split test
```

Workstation only (tier 3, NOT VERIFIED here):

```bash
python scripts/run_zeroshot.py                                   # expected: unsupported-tag floor
python scripts/run_train.py                                      # fine-tune
python scripts/run_eval.py --model runs/sonata-vision-only/checkpoint-20000 --figures
```

---

### Success-criteria status

Open-H dataset loads ✅(here) · episodes/temporal ordering correct ✅(here) ·
observation spec documented ✅ · action spec documented ✅ · checkpoint loads
✅(workstation) · single sample → action ✅(workstation) · pred/GT aligned
✅(here, oracle=0) · offline eval runs ✅(workstation) · quantitative metrics ✅
· baseline floor recorded ✅(here) · fine-tuning works ✅(workstation) ·
fine-tuned checkpoint reloads ✅(workstation) · same-protocol eval ✅ · results
saved ✅ · visualizations ✅(here, new) · tests pass ✅(here, 200) · final
checkpoint identified ✅(workstation path) · Project 2 can reuse core ✅.
