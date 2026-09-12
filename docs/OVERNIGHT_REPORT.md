# Overnight report — 2026-09-11 into 2026-09-12

Everything below is measured, not estimated. Eval JSONs are under `runs/eval/`.

---

## 1. The result

Rig fine-tune from the vision-only co-train, on `rig_force_18hz_v2`.
Val = `clp-2`, `clp-2a` (2 episodes, 363 chunks). `state_visible=False`
throughout — a genuine vision-only policy.

| method | trans (mm) | rot (°) | endpoint (mm) | sign | vs `copy_last` |
|---|---|---|---|---|---|
| `constant_velocity` | 0.412 | 0.010 | 0.987 | 0.955 | 0.91× |
| `copy_last` | 0.452 | 0.026 | 1.045 | 0.934 | 1.00× |
| **ckpt-2000** | **0.797** | 1.200 | 1.616 | 0.862 | **1.77×** |
| `zero_delta` | 1.222 | 0.004 | 2.470 | 0.000 | 2.70× |

**The policy clears its equal-footing baseline by 34.7%** (0.797 vs 1.222)
**on validation — but not on test.** See §1a, added 2026-09-12: per-episode
evaluation shows the policy fails on `clp-3` (3.068 mm, 2.52x worse than
predicting no motion) and the test mean is 1.994 mm, not 0.795 mm. Read §1a
before quoting anything in this section.

That framing is the repo's own, not a gloss: `baselines.py` states that
`copy_last` and `constant_velocity` "read the robot's recent pose history. The
vision-only model does not... `zero_delta` is the only one on strictly equal
footing." This policy never saw state, in training or evaluation. Beating
`zero_delta` is the honest claim; losing to the privileged pair is expected and
should be reported alongside.

**Not comparable to the old 1.364 mm / 3.43× figure** — different held-out
episodes (docs/EXPERIMENT_PLAN.md §0).

### Per-phase, best checkpoint

| phase | n | `zero_delta` | `copy_last` | policy | vs `zero_delta` |
|---|---|---|---|---|---|
| sweeping | 229 | 1.269 | 0.260 | 0.657 | **0.52× wins** |
| holding | 86 | 0.236 | 0.204 | 0.455 | 1.93× loses |
| approach | 37 | 1.513 | 0.888 | 1.344 | **0.89× wins** |
| contact_onset | 11 | 6.957 | 4.904 | **4.558** | **0.66× wins** |

Wins three of four against equal footing. At contact onset it also beats
`copy_last` — but n=11, so that is suggestive, nothing more.

**The clear weakness is `holding`**: magnitude ratio 1.822, direction cosine
0.348. The policy emits 82% too much motion when the probe should be still, and
in a near-random direction. It cannot recognise stillness.

### Fine-tuning worked; the residual is calibration, not perception

| | zero-shot transfer | after fine-tune |
|---|---|---|
| trans MAE | 670.2 mm | 0.797 mm (841×, but see below) |
| direction cosine | 0.302 | 0.720 |
| magnitude ratio | 549× | 0.757× |
| per-axis r | 0.359 / −0.165 / 0.204 | **0.894 / 0.914 / 0.794** |
| per-axis slope | 2218 / 28 / 26 | 2.31 / 0.74 / 0.35 |

Per-axis correlation ~0.9 on all three axes means the model **sees the motion**.
The remaining error is a per-axis *scale* fault (x over-predicts 2.3×, z
under-predicts 2.9×). That is a more tractable problem than a perception failure.

### The 841× is almost entirely scale — do not quote it

Added 2026-09-12 after the number was challenged. Fitting **one global scalar**
to the zero-shot predictions (fitted on the eval data itself, an oracle
advantage):

| | trans MAE |
|---|---|
| zero-shot, as measured | 670.222 mm |
| zero-shot × one scalar (0.000136) | **1.214 mm** |
| fine-tuned ckpt-2000 | 0.797 mm |
| `zero_delta` | 1.222 mm |

**552× of the 841× is one multiplication** (577× with per-axis scalars). The
rescaled-but-unadapted model lands at 1.214 mm — indistinguishable from
`zero_delta`'s 1.222 mm, i.e. no better than predicting no motion.

**Everything fine-tuning did beyond rescaling is 1.46×** (1.214 → 0.797 mm).
That is the honest measure of what adaptation bought, and it is the component
that carries the policy past its equal-footing baseline. Quoting 841× flatters
the result; it measures only that the model did not know rig motions are ~0.06 mm
per step.

---

## 1a. Per-episode — the aggregate hid a failure

Added 2026-09-12 after re-running the selected checkpoint with per-episode
arrays on val AND test (selection was complete, so test is legitimate now).

| episode | split | n | probe travel in 0.89 s | `zero_delta` | `copy_last` | **policy** | vs `zero_delta` | blow-ups |
|---|---|---|---|---|---|---|---|---|
| clp-2 | val | 177 | 1.42 mm | 1.104 | 0.557 | **0.694** | 0.63x | 0.0% |
| clp-2a | val | 186 | 2.11 mm | 1.334 | 0.351 | **0.896** | 0.67x | 0.5% |
| clp-3 | test | 196 | 1.24 mm | 1.217 | 0.442 | **3.068** | **2.52x** | **16.3%** |
| clp-4 | test | 272 | 1.93 mm | 1.091 | 0.247 | **0.920** | 0.84x | 1.8% |

**val mean 0.795 mm, test mean 1.994 mm.** The policy beats `zero_delta` on
three episodes of four and fails badly on the fourth. With two episodes per
split we cannot say whether `clp-3` is the outlier or validation is.

Read the error columns against **travel** — the probe only moves 1.2-2.1 mm over
the prediction horizon, so a 0.8 mm error is roughly half the distance actually
covered.

### The failure mode: rare, large, one axis

Typical predictions are well calibrated: median predicted travel 1.81 mm against
1.59 mm actual. But **4.6% of chunks (38 of 831) command >5 mm while the probe
moves <1 mm**, and predicted travel has a p95 of 22.8 mm against the probe's
4.5 mm. On `clp-3` those blow-ups are 16.3% of chunks and **51.9% of the
episode's total error**; excluding them drops its MAE from 3.068 to 1.765 mm.

Example chunks, displacement over 0.89 s in mm:

```
steady sweep      clp-4 t=925    actual  x+0.01 y-0.01 z +1.24  |1.24|
                                 policy  x+0.01 y+0.03 z +1.32  |1.32|   miss 0.09
                                 copy_l  x-0.03 y+0.00 z +1.49  |1.49|   miss 0.26

median sweep      clp-2 t=430    actual  x-0.42 y-2.13 z +0.02  |2.17|
                                 policy  x-0.98 y-2.07 z -0.13  |2.30|   miss 0.59
                                 copy_l  x-0.40 y-2.48 z +1.04  |2.72|   miss 1.08

probe nearly still clp-3 t=220   actual  x+0.02 y-0.03 z +0.24  |0.24|
                                 policy  x+0.02 y+0.11 z+28.16  |28.2|   miss 27.92  <<<
                                 copy_l  x-0.13 y-0.01 z +0.90  |0.90|   miss 0.68

contact onset     clp-4 t=355    actual  x-0.37 y-0.81 z -0.88  |1.25|
                                 policy  x-0.06 y+0.06 z+23.68  |23.7|   miss 24.57  <<<
                                 copy_l  x-0.32 y-0.83 z -0.99  |1.33|   miss 0.12
```

Every blow-up inspected is along **z, the contact axis**. The policy is not
drifting — on a normal chunk it is within 0.1 mm of truth. It intermittently
commands a 20-30 mm plunge along the axis pressed into the phantom, in exactly
the phases where the probe should be still.

### What this means for using the model to collect data

**It cannot drive the arm unguarded.** A 4.6% rate of 20-30 mm commanded motion
along the contact axis is a safety property, not an accuracy one. Any use of
this checkpoint on hardware needs an external envelope — force limit, workspace
box, per-chunk displacement cap — of the kind in docs/DATA_COLLECTION.md §2.1. That
envelope is required regardless of how the aggregate MAE looks.

Aggregate MAE would never have surfaced this.

## 1b. Why the blow-ups are z-only

### z is physically a different axis

Actual probe displacement over the 0.89 s horizon, all four held-out episodes:

| phase | n | x med / max | y med / max | z med / p95 / max |
|---|---|---|---|---|
| sweeping | 468 | 0.40 / 1.53 | 1.28 / 3.20 | 0.63 / 3.66 / **52.92** |
| holding | 162 | 0.01 / 0.55 | 0.02 / 0.90 | 0.30 / 0.93 / 1.35 |
| approach | 132 | 0.01 / 0.69 | 0.01 / 1.55 | 3.05 / 4.61 / **60.21** |
| contact_onset | 69 | 0.01 / 0.74 | 0.02 / 1.65 | 0.88 / 17.92 / **84.58** |

Across 831 chunks **x never exceeds 1.53 mm and y never exceeds 3.20 mm, while z
reaches 84.58 mm.** Real z motion exceeds 5 mm in 3.5% of chunks; x in 0%.

Training data says the same: per-step `state_delta` std is 0.021 / 0.036 /
**0.368** mm for x / y / z (17x), and max single-step motion is 0.101 mm in x
against **6.056 mm** in z (60x).

**z is the contact axis.** x and y are the sonographer sweeping across the
phantom; z is lifting the probe off and putting it back. So z is *bimodal* —
sub-millimetre while imaging, centimetric during a lift-off — and the model
learned both modes. Its blow-up rate (4.6%) is close to the true large-z event
rate (3.5%). **It has roughly the right distribution and fires it at the wrong
moments.**

### The failures are coherent, not glitches

Cumulative z across the 16 steps, clp-3 t=220 (true value 0.24 mm):

```
step    1     2     3     4     6     8    10    12    14    16
z    2.05  3.59  5.12  6.74  9.87 13.34 16.95 20.41 25.21 28.16
```

Wrong at step 1, then a smooth accelerating retraction. The model is not
drifting — it is confidently executing the wrong behaviour.

### Mostly deterministic — sample averaging will NOT fix it

Re-ran the identical checkpoint and chunks at seed 1:

| episode | n | seed 0 | seed 1 | both | max per-chunk diff |
|---|---|---|---|---|---|
| clp-2 | 177 | 0 | 0 | 0 | 11.49 mm |
| clp-2a | 186 | 1 | 0 | 0 | 21.21 mm |
| clp-3 | 196 | 32 | 35 | **32** | 23.48 mm |
| clp-4 | 272 | 5 | 3 | **0** | 22.46 mm |

**32 of 38 (84%) recur**, and on clp-3 all 32 do. They also cluster in
contiguous stretches (t∈[0,85] and [195,275]) rather than scattering. So the
dominant population is image-driven, not sampler noise, and K>1 averaging or
temporal ensembling will not remove it. A minority *is* stochastic — on clp-4
none of the 5 recur.

### The information argument — the real conclusion

Whether the probe is about to lift off is operator **intent**. A B-mode frame
showing good contact looks much the same an instant before a deliberate
retraction as it does mid-sweep. A policy conditioned on the image alone has no
reliable evidence for the distinction.

Force carries *some* of it — median 2.13 N before a real large-z event vs 3.58 N
when the probe stays put — but the distributions overlap badly: a 1 N threshold
catches only **21%** of events at a 2.0% false-positive rate. Partial signal, not
a clean discriminator. And this policy sees none of it (`state_dropout_prob 1.0`).

**This is the clearest evidence in the project for what a vision-only ultrasound
policy structurally cannot do.** In-plane scanning is visible in the image and
the policy predicts it well. Out-of-plane intent is not. The state arm tests
this directly.

## 2. Two findings that change the plan

### Mixture training actively hurt

I set `max_steps: 10000` by pass-matching total training frames. **That was the
wrong calculation.** The optimum came at **2,000 steps** and then degraded
non-monotonically:

    1000: 1.081   2000: 0.797 ←   3000: 1.518   4000: 0.850   5000: 1.797
    6000: 1.454   7000: 1.518   8000: 2.565   9000: 1.856   10000: 1.811

2,000 steps is ~1.09 passes over the mixture. v2's train split is 87.4% `reboa`
and 12.6% `clp`, and val/test are `clp` only — so beyond about one pass, extra
`reboa` exposure degrades target performance. This is direct evidence for
docs/EXPERIMENT_PLAN.md §4 (staged training, not mixture), which has not been run.

### The overfitting guard paid for itself

`save_steps 1000` + `save_total_limit 10` found the 2,000-step optimum. The
original `save_steps 2500` / `save_total_limit 4` brackets it without sampling
it — nearest measured neighbours are 0.797 at 2,000 and 1.518 at 3,000, so the
best visible checkpoint would have been roughly **twice as poor**, and the run
would have read as a failure.

---

## 3. What I changed

**Pruned** — 505 GB free, up from 387 GB.

| run | before | after | kept |
|---|---|---|---|
| `rig18v2-usonly-finetune` | 220 GB | 44 GB | ckpt-2000 (best, stripped), ckpt-10000 (latest, resumable) |
| `cotrain-tum-hkbu-usonly` | 98 GB | 44 GB | ckpt-38000 (best, stripped), ckpt-40000 (latest) |

Nothing re-scorable was deleted. `runs/eval/` untouched.

**Archived, not deleted** — `runs/archive/` (13 MB): the FAILED co-train dir, an
empty config dir, and three source tarballs. Deleting them frees nothing and
loses provenance. `runs/cotrain-usonly-*.log` deliberately left in place —
`make_paper_figures.py:303` globs them for the loss-curve figure.

**Registry** — 16 `NOT_EXECUTED` Project-1 entries removed, archived to
`experiments/registry-archive-project1.json`. 1 executed entry remains.

**Paper** — `rig()` in `make_paper_tables.py` parameterised by glob so v1 and v2
emit *separate* tables; 5 new fragments generated. New §"A rig policy trained
from this base" in `main.tex` with headline, checkpoint-curve and per-phase
tables. Corrected a claim that is now false: main.tex stated "Nothing in this
report evaluates a rig policy trained from this base." Structurally validated
(balanced environments, all 12 `\inputtable` targets and all figures present,
all labels resolve). **Not compiled** — no LaTeX here and installing needs root.

**Codebase, for the next wave**
- `rig.loeo_splits` + `--loeo GROUP` — verified: 6 folds, one `clp` episode held
  out each, no val split by design.
- `--only-groups` — the stage-1 (`reboa,legacy_planar`) / stage-2 (`clp`) split.
- **`sonata_groot.foldstats`** — paired differences, two-sided exact sign test,
  fold spread, the §5a decision rule, `format_table`. No paired or interval
  statistics existed anywhere in this codebase before.
- **321 tests pass** (was 305): +9 foldstats, +6 LOEO/groups, +1 rig fixture.

**Docs** — README gained a documentation index marking each of the 12 root
markdown files current or historical, plus a "where things live" map. HANDOFF.md
rewritten; it described a state two rounds old. I did **not** move docs into
`docs/`: six are referenced by path from code and a dozen more by prose, so the
move would break things for cosmetic gain.

---

## 4. A correction

docs/EXPERIMENT_PLAN.md §5a said "5/6 folds = p 0.11". That is the **one-sided**
value; two-sided is **0.219**. I had mixed conventions — the 6/6 figure (0.031)
was two-sided. Corrected in the file, and `test_sign_test_is_two_sided_not_one_sided`
now guards it.

It matters: 5/6 is weak evidence alone, which is exactly why the decision rule
also requires the mean paired difference to exceed the fold spread.

---

## 5. Pre-registered predictions, scored

From the 2026-09-11 note, judged on this run:

| # | prediction | outcome |
|---|---|---|
| 2 | "Neither beats `constant_velocity` (0.412 val)" | **CORRECT** — 0.797 vs 0.412 |
| — | "expect parity with `copy_last`" | **WRONG** — 1.77×, not parity. I was optimistic |
| 4 | "reboa dilution → drift toward `zero_delta`" | **WRONG in mechanism** — overall magnitude ratio 0.757 (under-predicts), but it over-predicts 1.82× in *holding*. The dilution showed up as an early optimum, not as under-prediction |

Recording the misses matters more than the hit.

---

## 6. What I did not do

- **No GPU work after the run finished**, per your instruction. The state-arm
  co-train is still unrun, so the vision-vs-state A/B remains open.
- **No second controller.** The autonomous-collector design was removed on
  2026-09-12; the method is GR00T-H alone. `docs/DATA_COLLECTION.md` §0 records
  why, and retains the collection protocol and the action envelope, neither
  of which is a controller.
- **No PDF build** — needs root.
- **Nothing outside** `/home/user/workspace/shiv/fine_Gr00t`, no root, conda env
  `sonata-groot` only. I also stopped writing to my memory directory, which sits
  outside the project.

---

## 7. The one thing to decide first

`docs/DATA_COLLECTION.md` §8: **how is the UR7e commanded?** The bags prove there are
`tcp_pose`/`tcp_wrench` publishers, but nothing shows the command path —
`ur_rtde`, ROS 2 `ur_robot_driver`, or custom. That determines how the force
loop is written, and it blocks the first line of control code.

Second: the highest-leverage next task needs **no robot and no GPU** — label
~700 `clp` frames and train the vessel U-Net. The reference system reached Dice
0.887 on 697 labelled frames, and the images are already on disk.
