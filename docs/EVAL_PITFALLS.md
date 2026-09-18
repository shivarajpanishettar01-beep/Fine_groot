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
