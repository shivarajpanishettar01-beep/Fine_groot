# Error-reduction report — Phases 1–5, with GPU experiments scaffolded

Scope of this pass: audit, verify the baseline, build the error-analysis and
experiment infrastructure, **diagnose why GR00T-H makes its errors**, and set up
the controlled fine-tuning experiments. Actual retraining is a GPU task and was
**NOT EXECUTED** on this machine (a laptop: 4 GB MX250, no GR00T-H stack). Every
number below tagged **VERIFIED (here)** was computed live from the real saved
run; nothing claims a training result that was not run.

**Verification legend** — same as `docs/PROJECT1_REPORT.md`: **VERIFIED (here)** ran
on this laptop; **VERIFIED (workstation)** is an on-disk artifact with intact
provenance; **NOT EXECUTED** needs the 48 GB GPU + GR00T-H.

---

## 1. Baseline (reproduced, not just quoted)

The current fine-tuned checkpoint `checkpoint-17000-all` (all phantoms, test
split, 482 episodes, 20 941 chunks, horizon 50):

| metric | value |
|---|---:|
| translation MAE | **10.70 mm** |
| rotation MAE | **3.35 deg** |
| endpoint error | **16.55 mm** |
| sign agreement | **0.825** |

**VERIFIED (here):** `error_analysis.reproduce_aggregate` recomputes these from
the saved per-episode `arrays.npz` and matches `test.json` to ~1e-9, with the
`oracle` method at exactly 0.000 mm (the alignment wiring check). The saved
predictions genuinely aggregate to the published table.

## 2. Error diagnosis — where and why the model fails

All **VERIFIED (here)** from `scripts/analyze_errors.py` over the real run.

**(a) Long-horizon prediction is the dominant failure mode.** Translation MAE
grows **24.5×** across the chunk:

| step | 1 | 5 | 10 | 20 | 30 | 40 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ahead / s | 0.03 | 0.17 | 0.33 | 0.67 | 1.00 | 1.33 | 1.67 |
| trans MAE / mm | 0.68 | 3.10 | 5.84 | 10.08 | 13.01 | 15.04 | 16.55 |
| trans median / mm | 0.27 | 1.30 | 2.53 | 4.63 | 6.20 | 7.41 | 8.30 |

The mean sits far above the median — the error is **tail-dominated**. This is
the single strongest justification for a long-horizon-weighted objective
(Experiment 2), and it is why a model can beat `copy_last` on the mean yet still
compound late.

**(b) Error concentrates in the `approach` phase.** Per-phase trans MAE:
approach **20.0 mm** (n=6902), contact_onset 13.0, sweeping **5.4** (n=12146),
holding 2.6. The worst-10% of chunks are **77% approach**; the best-10% are
**89% sweeping**. In contact the model already beats `copy_last` (5.4 vs
5.9 mm). Free-space approach — visually ambiguous, larger motions — is where the
error lives.

**(c) Error tracks how far the probe actually moved.** Spearman correlation of
per-chunk error with true probe path length is **0.83** (endpoint 0.81): large
errors happen on large motions, consistent with magnitude damping. Per-axis
error is balanced (x 4.73, y 5.68, z 5.26 mm) — no single-axis pathology.

**(d) The ground-truth motion is near-still-dominated.** 50% of steps move less
than the 0.354 mm median, 21% below 0.1 mm; heavy right tail (p95 5.5 mm, p99
8.8 mm). This is why a near-zero predictor scores well on millimetres and at
chance on sign, and why the mean is tail-driven.

**(e) DATA DEFECT — duplicate episodes and train/test leakage.** **VERIFIED
(here):** SonATA contains **100 groups of byte-identical episodes (200
episodes)**; **51 groups span splits** (train↔val/test). Verified concretely:
episodes 82 (train) and 2395 (test) share identical action trajectories **and
byte-identical tpv/wrist/ultrasound video (same md5)** — the same recording
re-indexed into two splits. This is separate from, and larger than, the
2-episode split-range off-by-one that `--fix-splits` handles.

*Impact, quantified* (**VERIFIED (here)**): 35 test episodes are duplicates of a
train/val episode. Removing them:

| test subset | episodes | groot_h trans MAE | copy_last |
|---|---:|---:|---:|
| full | 482 | 10.70 mm | 26.25 |
| clean (no train-dup) | 447 | **10.34 mm** | 25.93 |
| leaked | 35 | 21.43 mm | 35.95 |

Counter-intuitively the leakage does **not** inflate the headline: the leaked
episodes are *harder* (copy_last is also worse on them), so clean-test is
marginally **better** (10.34 vs 10.70). The result over baselines stands. But
the defect is real and must be fixed for Project 2 and any retraining —
deduplicate and re-split before training. Report: `runs/data_quality-arm/`.

## 3. Experiments — registry and status

`experiments/registry.json` holds the machine-readable state; run
`scripts/compare_experiments.py` to tabulate. All training experiments are
**NOT EXECUTED** (GPU). Selection is enforced on the **validation** split — the
comparison script *refuses to select* because the only executed run was
evaluated on test only.

| experiment | status | feasibility |
|---|---|---|
| `baseline_existing` | **executed** (workstation) | control |
| `longer_training_{30,40,60}k` | NOT EXECUTED | config: `train.max_steps` |
| `modality_{tpv,wrist,us,tpv_wrist,tpv_us,wrist_us}` | NOT EXECUTED | config: `streams` |
| `hparams_lr1e-4` | NOT EXECUTED | config: `train.learning_rate` |
| `data_horizon_25` | NOT EXECUTED | config: `horizon` (pad+action_mask) |
| `horizon_weighted_loss` | NOT EXECUTED | **requires GR00T-H source support** — the config exposes no per-step loss weight; `action_mask` only zeroes padded steps, it does not reweight real ones. Do not fake a knob. |
| `temporal_context` | NOT EXECUTED | **requires verification** that GR00T-H accepts multi-frame video `delta_indices` matching the checkpoint's input |

Override configs are in `configs/experiments/`. The two flagged experiments are
the honest limitation of §11/§13: their justification is strong (24.5× horizon
growth for weighting; single-frame ambiguity for context) but neither is a
config knob, and implementing them needs a GR00T-H code path this machine cannot
inspect.

## 4. Results and plots

- Error-analysis report + JSON: `runs/eval/checkpoint-17000-all/error_analysis/test/`
- Figures (`.../error_analysis/test/figures/`): `horizon_breakdown.png`
  (mean≫median, per-axis), `error_distribution.png` (CDF + histogram vs
  copy_last), `action_distribution.png` (near-still motion).
- Comparison table: `experiments/comparison.md`.
- Data-quality report: `runs/data_quality-arm/data_quality.md`.

## 5. Best configuration

Unchanged from the validated recipe (`configs/train.yaml`): frozen VLM backbone,
trained projector + action DiT, lr 3e-5 cosine, warmup 5%, weight decay 1e-5,
grad clip 1.0, effective batch 32, image crop 224×392, state dropout 1.0
(vision-only), horizon 50. No new configuration has been *validated* because no
training was run here.

## 6. Improvement (baseline → new)

**None demonstrated — and honestly so.** No fine-tuning was executed on this
machine, so there is no new checkpoint and no measured error reduction. What
this pass delivers instead is the prerequisite the master prompt asks for: a
verified baseline, a diagnosis identifying **long-horizon compounding** and the
**approach phase** as the dominant error sources, a data-leakage defect found
and quantified, and the controlled experiments configured and ready to run. The
justified next step is the long-horizon-weighting experiment — pending
confirmation that GR00T-H's objective supports per-step weights.

## 7. Ablations

Modality ablations (7 configs) are prepared and **NOT EXECUTED**. Their purpose
— which view actually carries probe-motion signal — cannot be answered without
retraining. The OOM guidance in `train.py` already notes tpv is "least likely to
carry probe-relevant signal"; the ablation would test that.

## 8. Failure cases (remaining weaknesses)

- Long-horizon steps (t+30…t+50): the bulk of the error, and where refinement
  must show up.
- `approach` phase: 20 mm mean, ~4× the sweeping error.
- Hard/long-motion episodes: error scales with true probe travel (Spearman 0.83).
- The 35 leaked test episodes and 100 duplicate groups: a dataset defect to fix
  before retraining, even though it does not inflate the current headline.

## 9. Final checkpoint

Still `checkpoint-17000` on the workstation (weights not local). **No new best
checkpoint was produced.** Before one is chosen, candidates must be evaluated on
the **validation** split — `run_eval.py --splits val` — and compared with
`compare_experiments.py`, which selects on val and refuses test. The frozen
final-checkpoint layout (`checkpoints/best/` with provenance) from
`docs/PROJECT1_REPORT.md §9` still applies.

## 10. Project 2 interface

Unchanged and preserved: live observations → GR00T-H → `REL_XYZ_ROT6D` →
absolute xyz+Euler → Project 2 action adapter. See `docs/PROJECT1_REPORT.md §10`. The
observation and action contracts (§5, §6 there) are frozen; none of this pass
touched them.

---

### Commands (all VERIFIED here except where noted)

```bash
conda activate sonata-groot
export SONATA_ROOT=/home/shiv/fine_Gr00t/data/openh

# Phase 2 — reproduce the baseline table from saved arrays (oracle must be 0):
python scripts/analyze_errors.py --run runs/eval/checkpoint-17000-all --split test

# Phase 5 — data-quality + leakage report:
python scripts/analyze_data_quality.py --phantom all --out runs/data_quality

# Experiment registry / selection (refuses to select on test):
python scripts/compare_experiments.py --split test

# NOT EXECUTED (workstation, GPU): edit a configs/experiments/*.yaml delta, then
python scripts/run_train.py --output-dir runs/train-<name>
python scripts/run_eval.py --model runs/train-<name>/checkpoint-<N> --splits val
```

### Success-criteria status (§28)

existing tests pass ✅ (217) · dataset integrity ✅(here) · temporal alignment
✅(here) · baseline reproduced ✅(here) · error-analysis pipeline ✅(here) ·
horizon analysis ✅(here) · failure cases identified ✅(here) · training-duration
experiments ⏸ NOT EXECUTED (configured) · modality ablations ⏸ NOT EXECUTED
(configured) · data-quality analysis ✅(here, leakage found) · candidates
compared on validation ⏸ (infra ready; no val runs yet) · test kept isolated ✅
(selection refuses test) · best checkpoint selected ⏸ (needs val runs) · final
test eval ⏸ · improvement demonstrated ❌ **with explanation** (no GPU here) ·
provenance frozen ✅ · observation contract documented ✅ · action contract
documented ✅ · Project 2 compatibility preserved ✅.
