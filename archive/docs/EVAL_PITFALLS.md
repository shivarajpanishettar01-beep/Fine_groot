# Evaluation pitfalls

Failures that produce a **plausible number** rather than a crash. Each one here
was actually hit on this project; none of them raised an exception, and every
one would have been written into a table and believed.

---

## 1. Train/eval normalisation mismatch (hit 2026-09-15, E9)

**Symptom.** E9's `checkpoint-2000` scored **32.212 mm** on val against E8's
**14.540 mm** at the same step — a 2.22x ratio that looked like the
intervention had made the policy twice as bad.

**Cause.** `normalize.install_per_stage` patches
`StateActionProcessor.apply_action` / `.unapply_action`. It was wired into
`scripts/groot_entrypoint.py` (training) and **not** into `scripts/run_eval.py`.
So E9 trained against per-stage targets and was scored with the marginal
statistics: `unapply_action` turned the model's normalised output back into
millimetres using standard deviations far wider than the ones it learned.

**Why the number looked real.** The inflation is a clean multiplicative factor,
so every episode got worse by roughly the same ratio. The curve kept its shape.
Nothing was NaN, nothing was out of range, no assertion fired.

| | x | y | z |
|---|---|---|---|
| marginal std (mm) | 14.05 | 28.17 | 21.97 |
| contact std (mm) | 4.56 | 11.38 | 11.24 |
| inflation if denormalised with the marginal | 3.08x | 2.48x | 1.95x |

Chunk-weighted that predicts **2.01x**. Observed: **2.22x**.

**Fix.** `run_eval.py` now installs the patch from the profile's own
`train.yaml` and **asserts** the statistics file exists rather than falling back
to the marginal. Two tests in `tests/test_normalize_per_stage.py` pin it:
`test_both_entry_points_install_per_stage_normalisation` and
`test_every_profile_with_stage_norm_points_at_statistics_that_exist`.

**The general rule.** *Any* transform applied to the targets at training time
must be applied at evaluation time by the same code path. A patch installed in
one entry point and not the other is not a bug that announces itself.

**How it was caught.** Only because E8's `checkpoint-2000` number existed to be
shocked by. Without a matched control at the same step there was nothing to
compare against, and 32.212 mm would have been reported as a result.

---

## 2. `build_image_transformations_albumentations` takes six required arguments

Calling it with none raises `TypeError` at launch — which is the good case.
Calling it with *guessed* values silently audits a pipeline the run does not
build. `us_augment.audit_transforms` therefore takes the resolved parameters
from `train.build_train_config` and asserts none are missing.

## 3. `A.Rotate` applies at `p=1.0`

Not "sometimes" — **every sample**. The resolved train pipeline has 10
transforms with `random_rotation_angle: 5` and 9 with `0`; the audit's
`expected_count` pins that number so a silently dropped augmentation key stops
the run. Two Table S2 augmentations were already absent for weeks because
GR00T-H ignores unknown augmentation keys without raising.

## 4. Open-loop chunk error is not executed error

Scoring one chunk at a time never asks what the arm would have executed. With
`replan_every=5` the executed error is ~7x lower than the full-chunk number.
Use `scripts/eval_trajectory.py` for mechanics — but see pitfall 5.

## 5. Replay cannot score loop closure

Once the executed path leaves the demonstrated one, the observation the policy
would have seen was never recorded. Replay scores ensembling, the deadband, the
envelope and the interlock. It cannot score recovery, and a good number there is
not evidence the policy recovers.

## 6. The interlock is nearly inert on in-distribution replay

Its value is in disagreement between a predicted stage and the measured force,
and on logged data those agree almost always. Measured: with a perfect mode head
and the interlock threshold equal to the stage threshold it fires on **0.00%**
of steps. Do not tune it offline.

---

## 7. `oracle` at 0.000 mm does not mean the decode is sound (hit 2026-09-19)

**Symptom.** An unexplained step-1 bias, open since 2026-09-10: on TUM test E8
reaches **0.479 mm and 0.75 deg at the first chunk step**, against `copy_last`'s
0.224 mm / 0.04 deg and `zero_delta`'s 0.756 mm / 0.15 deg. Worse than doing
nothing, on rotation. The rotation error is almost flat across the near field
(0.75 / 0.79 / 0.83 / 0.93 deg at steps 1/2/3/5), which is an offset, not
accumulating error.

**Two incompatible diagnoses were both in the repo.** `docs/PROJECT_REVIEW.md`
noted that K=4 sample averaging moved step 1 by only 5% and concluded
*"systematic bias, not sampler noise. Suspect the REL_XYZ_ROT6D reference
anchoring in `unapply_action`."* `docs/REPORT_USONLY.md` concluded *"It is
diffusion sampling noise, and it is attackable by averaging."* Neither was
tested, because the check that would separate them did not exist.

**Why the wiring check could not catch it.** `baselines.OracleChunk` is

```python
return np.asarray(sample.target, dtype=np.float64).copy()
```

It returns the target unchanged, so scoring it at exactly 0.000 mm proves
prediction and target are **aligned** and nothing whatever about the
transformation a prediction passes through. `GrootPredictor`'s docstring read
that row as evidence the decode was sound. The suspected bug was in the one
path the wiring check skips.

**What the round trip found** (`scripts/check_decode_roundtrip.py`, 400 TUM val
chunks, CPU, no model weights):

| tier | what it exercises | worst error |
|---|---|---|
| 1 | this repo: `from_relative_chunk` -> `relative_to` | 0.0 mm / 1.7e-6 deg |
| 2 | GR00T-H: `apply_action` -> `unapply_action` | ~1e-5 mm for ordinary motion |

**So the anchoring hypothesis is dead.** The decode is lossless to five decimal
places. The near-field floor is in the model, not the processor, and averaging
does not remove it because it is not variance.

**The mechanism is the normalisation asymmetry, and it is structural.**
`tum_sonata_franka action eef_pose` statistics ship as **(50, 3)** -- fifty
timesteps, three columns. Translation is normalised per timestep. Rotation has
no statistics at all, because `unapply_action` says

```python
# For EEF actions with XYZ_ROT6D format, only unnormalize xyz
# (rot6d was not normalized)
```

What 0.01 of error in the space the model actually emits is worth:

| step | xyz block | rot6d block |
|---|---|---|
| 1 | 0.0235 mm | 0.9777 deg |
| 50 | 0.8151 mm | 0.9785 deg |
| growth | **34.7x** | **1.0x** |

The per-timestep std shrinks a translation error by ~35x at step 1 and leaves
it alone at step 50. Rotation gets no such protection at any step, so a uniform
output noise floor produces a translation error that grows with the horizon and
a rotation error that is **flat** -- which is exactly the measured shape.

**And the clip is on the targets.** `gr00t.data.utils.normalize_values_meanstd`
ends with `return np.clip(normalized, -5.0, 5.0)`. It is hardcoded: the
processor's `clip_outliers=False` does not disable it, and
`--no-clip` produces identical numbers, which is what the test
`test_clip_is_unconditional` pins. On 400 val chunks, max `|z|` reaches **7.13**:

- **14 of 400 chunks (3.50%)** contain a clipped step
- up to **39.56 mm** of travel removed from the target, 5.224 mm mean over
  clipped chunks

Those chunks are taught to the model truncated and scored against the
untruncated ground truth. It is a floor no recipe moves, it lands on the
largest motions, and it is consistent with three separate observations already
in this repo: `magnitude_ratio` 0.868 (systematic 13% under-travel), error
concentrating in `approach`, and a 0.83 Spearman correlation between per-chunk
error and true path length.

**What to do about it.** Run `scripts/check_decode_roundtrip.py` before
attributing a near-field error to the policy, and add the
`roundtrip_oracle` row with `run_eval.py --roundtrip-oracle`. Per-step errors
at or below that row are the decode, not the model.

---

## Checklist before believing an eval number

1. Does the profile's `train.yaml` declare a transform the eval path must also
   apply? (`stage_normalization` today; anything similar tomorrow.)
2. Is there a **matched control scored at the same step**? Without one, a
   uniform multiplicative error is invisible.
3. Does the first checkpoint's number sit where the control's did? A large gap
   at step 2000 is far more likely to be a pipeline fault than a real effect.
4. Are the two arms scored by the same code, on the same split, same seed?
5. Are per-episode and chunk-weighted aggregates pointing the same way? When
   they disagree, a few long episodes are driving the result.
6. Is the number you are reading larger than the decode floor? `oracle` at
   0.000 mm does not answer this -- `roundtrip_oracle` does. A near-field error
   below the floor is the processor, not the policy (§7).
7. Are you selecting on a 50-step mean? Step 50 contributes ~17 mm to E8's
   test aggregate and step 1 contributes ~0.5 mm, so that mean is ~95%
   long-horizon extrapolation and cannot see a near-field improvement.
