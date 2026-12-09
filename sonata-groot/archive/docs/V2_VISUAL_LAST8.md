# V2 — last-8 visual-block adaptation

**Status: COMPLETE, 2026-09-20.** Trained 20,000 steps in 8 h 07 m, all ten
checkpoints scored on validation, test read once on the selected checkpoint,
pruned to the top two. Archive: `results/V2-visual-last8/`. Paper chapter
"Visual-backbone adaptation depth" §§7.5–7.8 (`paper/main.pdf`, 66 pp).

V1's record is `docs/V1_VISUAL_LAST4.md` and is not repeated here. This
document covers only what the second depth adds.

## 0. Result

**Depth 8 wins validation decisively and is indistinguishable from depth 4 on
the held-out split.**

| depth | arm | val | test |
|---|---|---|---|
| 0 | E8 frozen vision | 9.361 mm (0.623×) | 9.699 mm (0.645×) |
| 4 | V1 blocks 20–23 | 9.443 mm (0.629×) | **9.253 mm (0.615×)** |
| **8** | **V2 blocks 16–23** | **8.839 mm (0.588×)** | 9.322 mm (0.620×) |

Paired per-episode on **test**, 84 episodes, same chunks, same generator:

| comparison | better / worse | median delta | Wilcoxon p |
|---|---|---|---|
| depth 8 vs depth 0 | 65 / 19 | +0.642 mm | **4.4e-09** |
| depth 4 vs depth 0 | 62 / 22 | +0.459 mm | **8.1e-08** |
| **depth 8 vs depth 4** | **40 / 44** | **−0.034 mm** | **0.665** |

**Adapting the backbone works. Doubling the adapted stack does not.** Two
independent arms clear the frozen control at p ≈ 1e-8 and 1e-9. Depth 8 over
depth 4 is a clean null, and the 0.069 mm test gap runs the *opposite* way
from what validation predicted.

**The generalisation gap is where the arms differ and is the whole story:**

| arm | val → test | change |
|---|---|---|
| depth 0 frozen | 9.361 → 9.699 | +3.6% |
| depth 4 | 9.443 → 9.253 | **−2.0%** |
| depth 8 | 8.839 → 9.322 | **+5.5%** |

The extra 50.4 M trainable vision parameters bought a better fit to the 44
validation episodes and did not carry it across the split. That is capacity
exceeding what 1,629 training episodes support — and it answers the question
V1 could not: four blocks was not too small a lever to see the effect. Four
blocks was **enough**.

## 1. What depth does buy

Translation MAE is a 50-step mean in which step 50 contributes ~17 mm and step
1 ~0.5 mm, so it is ~95% long-horizon extrapolation and cannot say whether the
*shape* of the action was reproduced. On test, two quantities that can move
monotonically with depth where it does not:

| depth | trans mm | rot ° | `magnitude_ratio` | `direction_cosine` |
|---|---|---|---|---|
| 0 | 9.699 | 2.159 | 0.868 | 0.810 |
| 4 | 9.253 | 2.128 | 0.888 | **0.828** |
| 8 | **9.322** | **2.084** | **0.895** | 0.819 |
| — | `copy_last` 15.045 | 3.036 | 1.023 | 0.808 |

Rotation error falls 2.159 → 2.128 → 2.084°, and `magnitude_ratio` rises
0.868 → 0.888 → 0.895, closing about a fifth of the frozen control's 13%
systematic under-travel. `direction_cosine` does not follow: it peaks at depth
4 and all three arms sit near `copy_last`'s 0.808.

**These are small, no paired test was run on them, and the overall depth-8
comparison is a null — suggestive, not established.** What they do establish is
methodological: a depth invisible to the headline distance is not necessarily
invisible in the quantities describing whether the action was reproduced, and
**none of those quantities is in the checkpoint-selection criterion**, so an
improvement in them cannot currently be selected for.

Part of the under-travel is not the policy's to fix. The [-5,5] clip
(`docs/EVAL_PITFALLS.md` §7) removes up to 39.56 mm from 3.5% of training
targets, and those are the largest-motion chunks, so a `magnitude_ratio`
ceiling below 1.000 is expected at any depth.

## 2. Ground truth, per episode, in both spaces

Action space, test, 84 episodes: chunk-weighted 9.322 mm, unweighted 13.728 mm
(47% apart), median 12.422, IQR 8.321–17.306. Win rate **97.6% vs
`zero_delta`**, 97.6% vs `copy_last`, 2 episodes lost. Worst ep 2262 at 38.294
mm; best ep 2064 at 3.473 mm.

Pose space (3D path composed from the predicted chunks vs the recorded path),
test: in-plane endpoint error 12.488 mm chunk-weighted / 17.677 episode-weighted,
contact 8.319 / 10.933, contact-over-in-plane 0.666. Per phase (mean, in-plane
/ contact): approach 25.995 / 16.059, contact_onset 19.962 / 14.563, sweeping
9.043 / 6.267, holding 7.096 / 4.065.

The two weightings differ by ~40% and are reported together. On V1 they
disagreed in *direction*; here they agree, which is a fact about this result
and not a general reassurance.

## 2b. Under the controller, the depth effect disappears

Replayed through `RecedingHorizonExecutor` at stride 5 (167 ms replan) on the
test split, 84 episodes, against the recorded path:

| | executed | in-plane | contact |
|---|---|---|---|
| `zero_delta` (no motion) | 26.276 | 23.662 | 6.781 |
| `copy_last` (momentum) | 24.199 | 22.673 | 4.633 |
| E8 frozen (depth 0) | 23.037 | 22.274 | 2.701 |
| V1 depth 4 | **23.033** | 22.279 | **2.692** |
| V2 depth 8 | 23.044 | 22.274 | 2.716 |

**All three arms within 0.011 mm.** The chunk metric spans 0.446 mm across the
same three and reaches p = 4.4e-09 frozen-vs-depth-8. Two metrics computed from
identical predictions disagree about whether the effect exists.

The margin over momentum is also far smaller than the chunk metric implies:
38% open-loop, **4.8% executed**, and marginally *worse* at stride 10 (18.232
vs 18.214).

## 2c. The contact axis is where this policy works

| arm | contact (mm) | vs `copy_last` | vs `zero_delta` |
|---|---|---|---|
| E8 depth 0 | 2.701 | −41.7% | −60.2% |
| **V1 depth 4** | **2.692** | **−41.9%** | **−60.3%** |
| V2 depth 8 | 2.716 | −41.4% | −59.9% |

Probe pressure — acoustic coupling, image quality, patient safety — and the
axis momentum cannot model, because contact force is not a smooth continuation
of recent motion.

**It is also almost the only thing training improves.** Executed error by axis
across each run's ten checkpoints:

| arm | in-plane | contact |
|---|---|---|
| V1, ckpt 2000 → 20000 | 18.043 → 17.635 (**−2.3%**) | 3.733 → 2.857 (**−23.5%**) |
| V2, ckpt 2000 → 20000 | 18.102 → 17.640 (**−2.6%**) | 4.164 → 2.895 (**−30.5%**) |

Twenty thousand steps buy ~2.5% in the plane of the sweep and 24–30% on
contact. The ultrasound image is teaching this policy about **contact, not
about where to sweep** — consistent with `direction_cosine` never clearing
`copy_last` by much (0.819 vs 0.808).

## 2d. Selection is now the executed contact axis

Four quantities, four different winners on V2:

| axis | V2 selects | V1 selects |
|---|---|---|
| **contact (now decides)** | **checkpoint-16000** | **checkpoint-18000** |
| executed total | checkpoint-18000 | checkpoint-18000 |
| in-plane | checkpoint-12000 | checkpoint-20000 |
| open-loop chunk MAE | checkpoint-20000 | checkpoint-18000 |

Why contact, measured rather than asserted — spread across the ten
checkpoints, which is what says whether a quantity selects at all:

| quantity | V1 spread | V2 spread |
|---|---|---|
| **contact** | **0.916 mm (32.5%)** | **1.286 mm (44.7%)** |
| executed total | 0.798 mm (4.3%) | 0.949 mm (5.1%) |
| in-plane | 0.408 mm (2.3%) | 0.471 mm (2.7%) |
| chunk MAE | 4.814 mm (51.0%) | 5.390 mm (61.0%) |

The executed 3D total is a norm dominated by in-plane magnitude (~17.6 mm vs
contact's ~2.9), so it dilutes the only component that is moving by about six
to one. In-plane barely discriminates at all. The chunk mean spreads widest,
but §2b shows what that spread measures: a part of the prediction the
controller never executes.

### What this cost

**`checkpoint-16000` — the contact-axis winner — had already been deleted.**
The prune kept the top two by *executed total*, where it ranked third. Its
scores survive (contact 2.878 vs 18000's 2.893 and 20000's 2.895); the weights
do not. The margin is 0.015 mm, well inside the noise floor, so in all
likelihood nothing of value was lost.

**The structure is the finding, not this instance.** The retention policy is
one metric wide and there are four. `after_training_visual.sh` now prints a
warning when the four disagree, *before* any deletion. For a run whose winners
disagree by more than the noise floor, widen `--keep-best` or keep the union by
hand.

The reported depth-8 result is therefore the best **surviving** checkpoint on
the selecting axis, `checkpoint-18000`, and that is the checkpoint carried to
test in §2e.

## 3. Run facts

Seed 42, 20,000 steps, lr 3e-05, micro-batch 4 × 8 accumulation = 32, cosine
with 5% warmup. 1.45 s/step (V1: 1.36). Peak reserved **35.8 GiB of 47.3** (V1:
35.0). Final train loss 0.0703. Inference latency median 99.1 ms — unchanged,
as expected: adaptation changes weights, not shapes.

**Gradient check PASS**, blocks 16–23 with grad norms 0.012–0.025 at step 0 and
blocks 0–15 with none, over three optimizer steps. **100.8 M** vision
parameters trainable (V1: 50.4 M); the 1.42 B action expert trains in all arms.

Validation curve is the first in the series that looks converged: 9.220, 8.852,
8.839 mm at 16k/18k/20k. The top two are 0.013 mm apart — inside the ~0.5%
noise floor, so the selection between them is arbitrary and both are kept.

## 4. What this cost the test split

Test has now been read for three arms in this chapter. The three comparisons
were fixed by the design of the series rather than chosen after looking, and no
checkpoint was ever selected on test — but the honest description is a series
that **consumed** its held-out split, not one that still holds it in reserve.

**A depth-12 arm would need a fresh split, and nothing here recommends one:**
the depth-8-vs-depth-4 null is the answer, and it points away from more depth.
