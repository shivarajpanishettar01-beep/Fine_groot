# Audit and roadmap — 2026-09-20, revised 2026-09-21

The complete record of the audit session: what was found, what it invalidates,
what must change, and the publication plan. Written so it can be read without
having been present.

Companion documents: `HANDOFF.md` (state), `docs/EVAL_PITFALLS.md` §7 (the
decode and clip findings in detail), `docs/V1_VISUAL_LAST4.md` and
`docs/V2_VISUAL_LAST8.md` (the two runs), `paper-rss/` (the submission draft).

---

## 0. One-paragraph summary

Four times in one session a number that looked like a property of the policy
turned out to be a property of the thing measuring it. Three of the four had
already entered a written record as findings. The models are probably fine;
the measurement was not. **Nothing in the training pipeline is leaking** — that
was checked directly and it is clean — but the evaluation instrument produced
two false conclusions, and a third conclusion (the adaptation-depth null)
survives only because it was arrived at by a statistic that happened to be
valid.

---

## 1. The four instrument failures

| # | assumed | actual | what it produced |
|---|---|---|---|
| 1 | `oracle` at 0.000 mm validates the decode | it returns the target unchanged and never enters the decode | an untested decode path, blamed for the step-1 bias |
| 2 | executor floor is zero | **22.229 mm** with ground-truth input | "the policy's advantage collapses under a controller" — false |
| 3 | the safety envelope is neutral | rig limits clamp **81%** of TUM chunks, halt **15%** | the 22 mm floor above |
| 4 | the chunk-weighted aggregate is a reliable estimator | bootstrap 95% CI is **±48%** of the mean | "V2 wins validation decisively" — actually p = 0.513 |

### 1.1 The rule that catches three of them

**Every metric must report a measured zero: push ground truth through the
identical path the prediction takes, and assert it scores ≈0.**

Failures 1, 2 and 3 are all the same omission. Failure 4 needs a second rule:
**every number reports a bootstrap interval**, and **comparisons are paired**.

### 1.2 Corrected numbers

- Executed, TUM-calibrated envelope, test, stride 5: oracle floor **0.214 mm**;
  `zero_delta` 13.681; `copy_last` 8.523; E8 5.867; V1 **5.710**; V2 5.750.
- The policy is **33% better than momentum executed** — not the 4.8% the
  clamped replay reported, and close to its 38% open-loop margin.
- Executed contact axis: **2.30 mm vs momentum's 3.62**, a 36% reduction.

---

## 2. What the audit invalidates, and what survives

### INVALID

1. **"V2 wins validation decisively."** Paired: 26/18, median +0.081 mm,
   **p = 0.513**. The 6.4% was a chunk-weighted aggregate — the exact artefact
   `HANDOFF.md` warns about ("read the chunk-weighted number last and least").
2. **"V2 overfits."** The generalisation-gap table (depth 8 +5.5%, depth 4
   −2.0%, frozen +3.6%) compares *unpaired* means with CI widths of 28–48%
   against effects of 2–5%. Uninterpretable. The whole V3-regularisation
   argument was built on it.
3. **All executor numbers before the envelope fix**, when quoted as levels.

### VALID — these stand

- **V1 vs E8** paired: val p = 0.0102, test p = 8.1e-08.
- **V2 vs E8** paired: val p = 0.00156, test p = 4.4e-09.
- **V2 vs V1 on the ARM-ONLY split**: null (p = 0.513 val, p = 0.665 test).

### SUPERSEDED 2026-09-21 — the depth null was a power artefact

The arm-only evaluation used **44 val / 84 test episodes of one phantom** while
training used **1,629 episodes of all three** (§4.1). Rescoring on the matching
distribution reverses the depth-8-vs-depth-4 conclusion:

| comparison | episodes | better / worse | median Δ | Wilcoxon p |
|---|---|---|---|---|
| V2 (d8) vs V1 (d4), **full val** | 222 | 139 / 83 | +0.131 mm | **9.4e-04** |
| V2 (d8) vs V1 (d4), **full test** | 444 | 259 / 185 | +0.140 mm | **5.0e-05** |
| V2 vs E8, full test | 444 | 349 / 95 | +0.664 mm | 1.1e-35 |
| V1 vs E8, full test | 444 | 333 / 111 | +0.536 mm | 1.3e-28 |

**Depth 0 → 4 → 8 is monotone and significant on held-out data.** The gain is
concentrated in the contact axis (9.277 → 8.939 mm, −3.6%) with in-plane
barely moving (13.278 → 13.183, −0.7%) — the same contact signature seen in
the executor results.

Note also how different the baselines look: `copy_last` is **25.861 mm** on
full test against 15.045 on arm-only. The arm phantom is the *easy* subset for
momentum, which systematically flattered it. On the training distribution the
policy is **2.6× better than momentum** (0.383×), not 1.6×.

**Two caveats.** Seed is still confounded with depth — a paired test says these
two checkpoints differ, not that depth causes it; the median Δ of 0.140 mm on a
~14 mm per-episode error is well inside plausible run-to-run variation, and
**0.2 (seed-43) is what separates the two**. And these checkpoints were
selected on the old arm-only val, so selection and reporting are now on
different distributions.

- **Conclusion, revised again 2026-09-21: not expressible.** The sentence that
  stood here — "depth 8 beats depth 4 on held-out data, pending the noise
  floor" — is not supported by the two caveats immediately above it, and is
  withdrawn. See §2b. What the full-phantom rescore establishes is that *these
  two checkpoints* differ on *this data*; it says nothing about depth, because
  the unit of analysis for a training-config claim is the run and there is one
  run per depth. Adapting the tower at all (depth 0 → 4, p = 1.3e-28) rests on
  the same n=1-per-arm structure but on a ~5× larger effect, so it is the more
  survivable of the two claims — not a secure one.

### 2b. The pseudoreplication that explains every flip

**The unit of analysis for a training-config claim is the run. This project
uses the episode.**

Pairing over 444 episodes tests *"do these two networks differ on this data?"*
That is true of any two distinct networks and becomes detectable as soon as
there are enough episodes. It does **not** test *"does depth 8 beat depth 4"*,
which needs variation across runs at each depth — and there is one run per
depth. The episodes are pseudo-replicates for the depth question.

That predicts exactly the observed history of this one comparison:

| date | slice | n | verdict, depth 8 vs 4 |
|---|---|---|---|
| 09-20 | val, chunk-weighted aggregate | 44 ep | **V2 wins, 6.4%** |
| 09-20 | val, paired per-episode, arm-only | 44 ep | null, p = 0.513 |
| 09-20 | test, paired per-episode, arm-only | 84 ep | null, p = 0.665 |
| 09-20 | executor replay, arm-only | 84 ep | null, within 0.011 mm |
| 09-21 | test, paired per-episode, **all phantoms** | 444 ep | **V2 wins, p = 5.0e-05** |

Win → null → null → null → win in two days, on the same two checkpoints and
the same weights. Going from 84 to 444 episodes did not overturn a null; it
**bought power on a question that was never the question**. Zero of that power
went to the depth claim, which is still n=1 vs n=1.

**Consequence.** The seed-43 replicate (§7 Tier 0.2) is not a noise-floor
nicety. It is the minimum n=2 that makes any depth statement *expressible*.
Until it exists, every depth claim in this repo, in `HANDOFF.md`, and in
`paper/` is uninterpretable — including the ones that say "null".

### 2c. Multiplicity is unaccounted for

The same underlying predictions have been sliced on: 4 metrics (chunk MAE,
executed total, in-plane, contact) × 2 weightings (chunk, episode) × 2 phantom
filters (arm-only, all) × 3 splits (val, test, held-out-instruction) × 10
checkpoints × 4 phases. The reported comparison is chosen after seeing the
others.

A Wilcoxon p-value computed on the slice that finally showed the effect is not
a p-value. **p = 9.4e-04, arrived at after p = 0.513 and p = 0.665 on the same
comparison, is descriptive, not inferential.** No number in §2 should be quoted
with an inferential reading until the slice is fixed *before* the run that
produces it — which is what pre-registration in the profile is for, and it has
been done before on this project (E8, V1).

---

## 3. Leakage audit — clean

Checked directly, not assumed:

| check | result |
|---|---|
| episode-index overlap between splits | **0** across all three pairs |
| dedup cross-split residue | **0** groups span two assigned splits |
| `eef_pose` (SonATA's known leak) | pass-through only, **never embedded** |
| action delta indices | `[1…50]` — future only |
| state / video delta indices | `[0]` — contemporaneous, no future frames |
| normalisation statistics | `include_splits: [train]` in all profiles |
| eval-time augmentation | `eval_image_transform` — none applied |
| eval config across arms | identical stride/seed/K/episodes/chunks |
| `loss_axes` | genuine no-op at unit weights (verified in source) |
| gradient checks | pass, correct blocks, nothing leaking outside them |

---

## 4. Structural findings — not leakage, but wrong or unresolved

### 4.1 Train/eval distribution mismatch (undocumented)

Training loads `sonata_all` with **no phantom filter**: the console log records
`using 1629 episodes after split filtering`, all phantoms. Evaluation filters
to `arm_phantom`: **44 val / 84 test**. There is no reference to "phantom" in
any training code path — the filter is reader-side only.

Not leakage (splits stay disjoint), but every published number describes
arm-phantom performance of a multi-phantom model, and nothing says so.
**Fix: evaluate with `--phantom all` (222 val / 444 test).** This also gives
~5× the statistical power, which is the binding constraint on every comparison.

### 4.2 Rotation augmentation on ultrasound — unresolved

`random_rotation_angle: 5` is active in E8, V1 and V2. It is the same knob E10
was built to test at `0` as "the one variable". **E10 died at step 594 of
20,000 (3%) and was never scored.** No checkpoints, no evals, unnoticed for
four days.

It matters physically: the image transform is built once and applied to every
video stream including B-mode ultrasound. Rotating an ultrasound image does
not correspond to any probe motion — the image plane *is* the probe frame —
yet the action label is unchanged. The model is taught an invariance that is
false for this modality.

**And it may confound the depth series specifically.** A frozen tower cannot
adapt to a false invariance; an unfrozen one can, and will spend capacity
doing so. That predicts deeper unfreezing is penalised more — a plausible
mechanism for why depth 8 bought nothing. This is a confound, not a constant
that cancels.

### 4.3 Smaller items

- **`episode_sampling_rate: 0.1`** — only 10% of each episode's timesteps are
  used (GR00T-H default). 357,100 steps from 1,629 episodes. "1,629 episodes"
  overstates temporal coverage by 10×.
- **Two published augmentations silently absent**: `coarse_pixel_dropout`
  (0.5), `multi_view_dropout` (0.25) — "not expressible in GR00T-H". Recorded
  honestly as recipe deviations, but relevant to any capacity argument.
- **Statistics are reused, never regenerated.** `temporal_stats.json` dated
  Sep 12; V1 ran Sep 18, V2 Sep 19. Correct here, but a silent-staleness trap:
  change the horizon or splits and they do not update without `--force-stats`.
- ~~**Git provenance not captured.**~~ **WRONG, corrected 2026-09-21.** This
  entry claimed all three runconfigs record `commit=None, dirty=None`. Read
  from disk they do not:

  | run | `sonata_groot_commit` |
  |---|---|
  | `runs/tum-wrist-us` (E8, depth 0) | `e38ac013...` **-dirty** |
  | `runs/V1-visual-last4` | `bfea4b5e...` clean |
  | `runs/V2-visual-last8` | `cfbf9095...` clean |

  V1 and V2 are clean and reproducible, and `git diff bfea4b5..cfbf909` over
  the training path (`train.py`, `dataset.py`, `embodiment.py`, `normalize.py`,
  `visual_freeze.py`, `us_augment.py`, `groot_entrypoint.py`) is **empty** --
  the V1/V2 comparison is code-identical, which is better than this document
  believed. The real gap is narrower: **E8, the depth-0 control the entire
  series is measured against, is `-dirty`**, so the one arm whose code state is
  unknown is the baseline. Re-running E8 on a clean commit is the only way to
  close it; until then every "vs depth 0" statement carries an unpinned
  control.
- **The noise floor has never been measured.** "~0.5% run-to-run" is inherited.
  `configs/profiles/v1_visual_last4_seed43` exists and has never been run.

---

## 5. New result: the held-out-instruction split

Scored by **every** evaluation for weeks and never read until 2026-09-20.
15 episodes / 2,556 chunks, TUM test.

| arm | trans | × `copy_last` | main-test ratio | change |
|---|---|---|---|---|
| E8 depth 0 | 8.878 mm | 0.706 | 0.645 | **+9.5% worse** |
| V1 depth 4 | 8.353 mm | **0.664** | 0.615 | +8.0% worse |
| V2 depth 8 | 8.524 mm | 0.678 | 0.622 | +9.0% worse |

**The policy loses ground against momentum on unseen instructions**, so the
language pathway is *not* inert — contradicting the working assumption that
language conditioning has never been exercised. The arm ordering (V1 < V2 <
E8) is preserved. Caveat: 15 episodes; the interval is wide and no paired test
has been run against a seen-instruction subset.

---

## 6. Code changes required

### Done this session
- `EnvelopeLimits.for_tum()` + `--envelope {tum,rig,none}` on
  `eval_trajectory.py` and `select_by_executor.py`.
- Selection moved to the **executed contact axis** (`--rank-by contact`),
  prune ranks by the same field, warns when the four axes disagree.
- `decode_roundtrip.py` + `check_decode_roundtrip.py`, wired into preflight
  (tier 1) and post-training (tier 2).
- `check_ground_truth_episodes.py` — per-episode ground truth in pose space.
- `eval_near_field_blend.py`, `measure_clip_damage.py`, `select_by_executor.py`.
- Prune heredoc bug (quoted `$RESULTS` never expanded — why V1 was pruned by
  hand); log filename ignoring the profile; `v1_collect_results.py` titling
  every archive "V1 — last-4"; Makefile not depending on its own inputs;
  Makefile reporting "no LaTeX" on a box with tectonic in the env.

### Still to do, in priority order
1. **Bootstrap CI in every eval output** (`results.py`). No number without an
   interval.
2. **Per-episode explanatory record**: instruction text, `n_chunks` and the
   episode's **leverage on the aggregate**, decode floor, clip incidence,
   envelope clamps, phase timeline, per-phase win/loss, dedup group, phantom.
   Leverage is the important one — chunk-weighting has produced a false
   conclusion three times (E9, V1, V2).
3. **Run watchdog** — write `FAILED` into the run directory on non-completion.
   E10 sat dead for four days.
4. **Capture git provenance** in `runconfig.json`.
5. **Parameterise the eval phantom filter** in the profiles (the `--phantom
   all` flag already exists; the profiles should default to matching training).

### Deliberately NOT changed
Clip (±5σ), rotation normalisation, rotation augmentation. Changing any of
them makes new runs incomparable to V1/V2. Fix them on a re-run of the whole
series, not piecemeal.

---

## 7. Experiment roadmap

### Tier 0 — instrument (before any training claim)
| # | experiment | cost | decides |
|---|---|---|---|
| 0.1 | ~~Full-val rescore~~ **DONE 2026-09-21** — plus full test | 90 min + 3 h | **overturned the depth null** (§2) |
| 0.2 | Seed-43 replicate | 8 h | **the noise floor** — nothing is interpretable without it |
| 0.3 | Rotation sensitivity probe on E8/V1/V2 | ~1 h | is the depth series confounded? |
| 0.4 | Language ablation (wrong/empty instruction) | ~1 h | is the LLM pathway worth unfreezing? |
| 0.5 | Leverage audit on existing results | free | do 3 episodes carry 30% of every aggregate? |
| 0.6 | ~~Read held-out-instruction results~~ **DONE 2026-09-20** | free | language pathway is NOT inert (§5) |

### Tier 1 — representation
| # | experiment | decides |
|---|---|---|
| 1.1 | Clip → ±10σ (max observed \|z\| = 9.59) | does under-travel close? |
| 1.2 | Rotation normalised, stats (50,3) → (50,9) | does the near-field floor collapse? **The causal experiment.** |
| 1.3 | Depth 4 vs 8 re-asked on the fixed representation | was the null a representation artefact? |
| 1.4 | Finish E10 (rotation off) | is the augmentation harmful? |

### Tier 2 — understanding, before more capacity
| # | experiment | decides |
|---|---|---|
| 2.1 | Linear probes on frozen vs adapted features: contact, force, velocity, sub-task, vessel presence | **what do the features actually encode?** |
| 2.2 | Intervention from 2.1: `pose_delta` in state, or `image_history: T=4` | does supplying velocity move `direction_cosine`? |
| 2.3 | Auxiliary contact head | does supervising the axis that learns sharpen it? |

Predicted from existing data: contact and force decode well and improve with
adaptation; velocity and spatial structure decode poorly and do not. That
would explain the contact-axis finding, the flat `direction_cosine`
(0.819 vs momentum's 0.808) and the depth null in one mechanism.

### Tier 3 — depth  **PREPARED AND QUEUED 2026-09-21**

`configs/profiles/v3_visual_last12`. `diff` against `v2_visual_last8` is
exactly three lines: `unfreeze_last_n` 8 -> 12, `output_dir`, archive `dest`.
dataset/embodiment/eval yaml byte-identical. One variable.

**The two blockers this section listed were estimates; both are now measured
and neither blocks.**

- *Disk.* The 440 GB figure assumed `save_steps: 1000` (20 checkpoints), which
  would itself be a second variable. At V1/V2's own schedule — `save_steps
  2000`, `save_total_limit 10` — V3 needs the same **231 GB** the launcher
  already gates on, against **445 GB free** (the 351 GB reading predated the
  E9/E10 reclaim). What does NOT fit is V3 and the seed-43 arm live at once
  (462 GB), so `scripts/queue_depth_chapter.sh` prunes V3 to ~33 GB before
  starting seed-43.
- *Memory.* Estimated here at 38–42 GiB. Measured peaks: depth 4 **35.0 GiB**,
  depth 8 **35.8 GiB** — +0.8 GiB for +50.4 M trainable parameters, which is
  about what Adam state plus the un-checkpointed activations of four more
  blocks costs. Two-point extrapolation puts depth 12 near **36.6 GiB of
  47.3**. Still an extrapolation: the run writes `diagnostics/peak_memory.json`
  from inside the training process, and activation memory peaks in the first
  steps, so an OOM would arrive in minutes rather than hours.

Freeze verified on real Cosmos weights at depth 12: blocks 0-11 frozen with no
gradient, blocks 12-23 trainable with grad norms 2.54-6.08, **151.2 M
trainable**, `RESULT: PASS` (`runs/V3-visual-last12/diagnostics/`). That check
does not exercise gradient checkpointing; the run's own
`diagnostics/gradient_check.json` is still the one that decides.

Layer-wise LR decay stays OUT — `lr_scale: 1.0`, as V1 and V2. It is a second
variable: in for a better model, out for a clean series point, cannot be both.

**Three predictions are pre-registered in the profile header** (P1: no gain
beyond the seed gap; P2: whatever moves, moves on contact; P3:
`direction_cosine` stays at momentum's level). Score them as written before
interpreting, per §2c — a slice chosen after the fact is not inferential.

**Queued with the seed-43 replicate immediately after it**, because §2b: with
one run per depth, a V3 number is uninterpretable until the between-run spread
is measured. `./scripts/queue_depth_chapter.sh` runs V3 -> score -> prune ->
seed-43 -> score, gating each stage on the one before.

---

## 8. Publication plan

### Venue read
RSS rewards **insight, rigour and mechanism** over SOTA, and has a genuine
tradition of publishing careful empirical and negative results. A
"we fine-tuned a foundation model on ultrasound" paper will be rejected there.
A paper explaining something the field has wrong, with receipts and a fix, is
what RSS publishes. Verify current deadlines; historically RSS lands late
Jan/early Feb and CoRL late Apr/early May.

### The paper that exists today
`paper-rss/main.tex` — *Measure the Instrument First: Near-Field Blindness in
Action-Chunking Policies for Robotic Ultrasound*. Every number in it is
already measured. Claims:

1. Action-chunking policies are worse than trivial momentum over the executed
   window (translation to step 14, rotation to step 7), and the chunk metric
   cannot see it because it is ~95% long-horizon.
2. Mechanism: translation normalised per step, rotation not at all → fixed
   output error costs a **flat 0.98°/0.01** at every step. Predicts flat
   near-field rotation error; measured 0.735/0.771/0.816/0.907°.
3. The clip truncates real motion (0 of 85 clipped chunks are artefacts).
4. Three further instrument failures, each of which entered a written record.
5. A verification protocol.
6. Case study: a depth conclusion that changes twice.

### What is missing for acceptance
- **Generality.** One policy, one dataset. Replicate the near-field deficit on
  HKBU (sim US), the rig, and ideally a second policy family. Without this it
  is a bug report, not a field finding.
- **The causal experiment** (1.2): fix rotation normalisation, show the
  near-field error collapses. Converts correlation to causation.
- **Hardware.** RSS manipulation reviewers will not accept a purely offline
  analysis. Even a modest closed-loop rig section changes the category.

### What would sink it
No hardware at all; framing it as fixing our own fork (the clip and the
normalisation are in the *released* code and affect every user); an unmeasured
noise floor; and writing any number from the 44-episode val set.

### Sequencing
Weeks 0–4: camera mounted, rig collection running, Tier 0 complete.
Weeks 4–10: Tier 1 including the causal experiment; near-field replication.
Weeks 10–16: closed-loop rig evaluation, ablations, writing, video.
If the camera slips past a month, switch to CoRL and stake the methodology
claim at an RSS workshop.

### Honest probability
RSS with a full autonomous-scanning system in 4–5 months: unlikely (~20%).
RSS with the near-field paper plus a modest hardware section: plausible.
CoRL with the full system: the comfortable target.

---

## 9. What not to do

- **Do not read a V3 number before the seed-43 arm is scored.** (Revised
  2026-09-21: V3 is queued, with seed-43 immediately behind it in the same
  queue, so the ordering constraint is enforced by the script rather than by
  memory. The original form of this rule — "do not RUN V3" — was overtaken by
  the decision to run the arm; the part that still binds is not quoting its
  number alone. With one run per depth, a V3 result without a measured
  between-run spread is another uninterpretable number, exactly what V2 was.)
- **Do not unfreeze the language model.** ~1.07 B frozen parameters, +8.5 GB of
  optimiser state alone against 11.5 GiB of headroom (it likely will not fit),
  to better encode a ~19-way categorical instruction, on data where 100.8 M
  trainable vision parameters already bought nothing held-out. Run the language
  ablation (0.4) first: if the action barely moves, the pathway is inert.
- **Do not build a US-specific pretrained encoder as a first move.** High cost,
  crowded space, and it answers a question you have not yet asked. Probe first
  (2.1).
- **Do not report an unpaired aggregate difference** without its interval.

---

## 10. The pattern, stated once

Each failure presented as a *finding*, or as a *disagreement between metrics*
that invited arbitration rather than audit. None presented as a malfunction.
That is what made them expensive, and it is the most transferable thing in
this document.

**Measure the instrument first. It is cheaper than the experiment.**
