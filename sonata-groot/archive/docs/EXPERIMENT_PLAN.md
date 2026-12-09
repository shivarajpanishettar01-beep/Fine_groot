# Experiment plan — the next round

Written 2026-09-11. Successor to the plan in HANDOFF.md §4, which is now spent:
the vision-only cotrain it called for has been trained and scored, and the rig
data has changed underneath it. Read HANDOFF.md for history and
docs/PROJECT_REVIEW.md for the full record; this file is what to DO next.

---

## 0. The mistake this plan exists to prevent

**Do not put old numbers and new numbers in the same table.** Every rig result
so far was measured on a different test set:

| run | split | test episodes |
|---|---|---|
| v1 `rig_force_18hz` | 3 / 2 / 1 | clp-4 |
| v2 `rig_force_18hz_v2` | 6 / 2 / 2 | clp-3, clp-4 |
| this plan (LOEO) | 5 / 1, six folds | each clp episode once |

A number measured on one held-out episode cannot be compared to a number
measured on another. Formatting them into one table makes the comparison look
authoritative while being meaningless.

**Keeping the old checkpoints is for RE-SCORING them, not for reusing their
numbers.** Every model kept must be re-run through the protocol in §2 before it
appears beside a new one. If a checkpoint is gone and only its eval survives,
that model is out of the comparison — say so rather than quoting its old score.

---

## 0a. Scope change, 2026-09-12: TUM only, HKBU dropped

**HKBU is out of the training mixture, and the TUM+HKBU co-train was stopped
mid-run at ~7,400/40,000 steps.** Its `checkpoint-6000` is kept — slot 7 in it
is already TUM-trained with force, so the slot-7-versus-slot-10 transfer test
below remains available without retraining.

The reason is an asymmetry that had been invisible because the two datasets
train different embodiment slots:

| | HKBU (slot 10, `new_embodiment`) | TUM (slot 7, `tum_sonata_franka`) |
|---|---|---|
| force channel | **none** — `modality.json` has only `eef_pose`, `pose_delta` | **`force_torque`** |
| ultrasound | simulated | **real** |
| units | millimetres | **metres, like the rig** |
| val result | 0.763x `copy_last` | **0.694x** |
| held-out-instruction split | empty | **non-empty** |

Every previous rig run inherited slot 10, so the rig's action head had **never
seen a wrench**. That matters specifically: the vision-only policy's worst phase
is `holding` (1.93x worse than `zero_delta`), and every z blow-up is a failure to
tell "in contact, hold still" from "about to lift off". Force is the signal that
separates them. Slot 10 could not carry it; slot 7 does.

Metres is the second win. The 1000x unit-bug class that bit three times exists
only because an HKBU-trained head emits millimetres onto a metric rig. TUM and
the rig are both metric: use `MODEL_UNIT_SCALE=1.0` and the bug class is gone
rather than guarded.

### What this changes in the plan

- **Base training** is now single-dataset, not co-training:
  `configs/profiles/tum_usonly_state` (tag `TUM_SONATA_FRANKA`, `force_torque`,
  from `nvidia/GR00T-H-N1.7`, 20,000 steps). Output `runs/tum-usonly-state`.
- **Rig fine-tune** descends from it on slot 7:
  `configs/profiles/rig18v2-tum`. Dense checkpointing (`save_steps 1000`,
  `save_total_limit 10`) because the v2 optimum was at 2,000 of 10,000.
- **Every HKBU number in this file is now a historical reference**, not a
  target. They are still the best-measured evidence that the method works when
  the data has content, and §12 keeps them for that.
- **The vision-versus-state A/B on HKBU is abandoned** as run. HKBU's state arm
  only ever fed `pose_delta`, so it never tested force. The question worth
  answering is now on the rig: does a force-fed head reduce the 4.6% blow-up
  rate? `audit_chunks.py` measures it directly against that baseline.

### Two things to verify before trusting the first result

1. **Rotation convention.** TUM's embodiment declares `euler`, the rig is
   quaternion-native. `actions.py` converts, but a silent mismatch would appear
   as rotation-only degradation — check rot MAE against the baselines first.
2. **Horizon semantics.** TUM is 30 Hz / 50 steps (1.67 s); the rig is 18 Hz /
   16 steps (0.89 s). Sharing slot 7 means one head for two rates. Acceptable for
   transfer plus a separate fine-tune; **not** acceptable for co-training TUM and
   the rig in one run. For that, move the rig to a free slot (8, 13, 20, 28-31)
   or to `tud_tundra_ur5e` (25).

---

## 1. The question

Does the ultrasound image contribute anything beyond proprioception, and can a
policy trained on it beat a blind momentum extrapolator on our rig?

Nothing measured so far answers this, because the controls were never run beside
their treatments on the same data.

---

## 2. Protocol — leave-one-episode-out on the 6 clp bags

The deployment target is the vascular phantom (`clp-*`). There are 6 episodes,
6,053 frames. A single train/val/test split wastes most of that: v2's split
leaves **1,842 in-domain training frames**, fewer than v1's 2,740.

**Six folds. Train on 5 clp episodes (~5,044 frames), test on the held-out one.**
Rotate so every episode is held out exactly once. Report **mean ± spread across
folds**, never a single fold.

At this sample size the spread matters more than the point estimate. A 75-chunk
eval once reported 6% when the truth was 23% (docs/PROJECT_REVIEW.md); six folds is
how you find that out before publishing it.

### Checkpoint selection without leaking

Primary: **fix the step budget a priori and do not select per fold.** Pass-match
it the way `configs/profiles/rig18v2-usonly/train.yaml` does:

    5.5 passes x 5,044 frames / batch 8 = ~3,500 steps per fold

Run every fold to 3,500 and report that. No selection touches the test episode.

Secondary (report separately, labelled): best-checkpoint-per-fold, as an oracle
upper bound. Never present it as the headline.

Do NOT select on the held-out episode. Do NOT reuse v2's val (clp-2, clp-2a) for
selection — those episodes are training data in four of the six folds.

---

## 3. The data, as measured

`data/DATA-US-POS`, 15 bags, all verified. **Three imaging domains, not one** —
sector-mask IoU is 0.99-1.00 within a group and 0.58-0.77 across
(`rig.BAG_GROUPS`).

| group | bags | frames @18Hz | force | use |
|---|---|---|---|---|
| `clp-*` | 6 | 6,053 | yes | **the target.** LOEO, §2 |
| `reboa-*` | 4 | 12,791 | yes | stage-1 only, §4 |
| `us_pose_*`, `poses_images_*` | 5 | 6,318 | **no** | stage-1 only |
| total | 15 | 25,162 | | |

Motion character (per-step p50, and zero_delta/copy_last ratio over 16 steps):

- `clp`: 0.086-0.132 mm, ratio 2.05-4.36
- `reboa`: 0.049-0.058 mm, ratio 1.34-1.98 — **near-stationary**
- legacy: 0.266-0.410 mm, but motion is **1-D** (X spans <1.2 mm per episode)

`reboa` being near-stationary is why it must not be mixed into clp training at
87%: it drags predicted motion scale toward zero. See §4.

---

## 4. Two stages, never a mixture

v2 mixes reboa into the clp training run at 87.4%. That spends almost the whole
gradient budget on a domain that is never scored, and biases motion scale down.

**Stage 1 — rig-domain adaptation.** Fine-tune on the 4 reboa + 5 legacy bags
(19,109 frames). This teaches probe optics, contact dynamics and force ranges
without touching clp. Pass-matched: 19,109 x 5.5 / 8 = **~13,000 steps** (~2.3 h).
Run once per arm, reuse across all six folds.

**Stage 2 — target.** Fine-tune stage 1 on the fold's 5 clp episodes,
**~3,500 steps** (~37 min). Six folds.

`tune_visual: true` **for stage 1 only.** The SigLIP backbone has never seen
ultrasound and stage 1 has 19k frames of off-target ultrasound to adapt it with,
at zero cost in clp data. Keep it frozen in stage 2 — 5 episodes cannot tune a
backbone without memorising them.

---

## 5. The comparison matrix

Every cell runs the same §2 protocol. This is the table the project has owed
since the beginning.

| arm | state | stage 1 | what it answers |
|---|---|---|---|
| A vision-only | `state_dropout_prob: 1.0` | yes | can the image alone do it |
| B state | `0.0`, `force_torque` + `pose_delta` | yes | does proprioception add |
| C vision-only, no stage 1 | `1.0` | **no** | is rig-domain adaptation worth it |
| D re-scored legacy | as trained | n/a | how the kept models rank here |

Baselines in every fold, always: `zero_delta` (the equal-footing control),
`copy_last`, `constant_velocity`, `oracle`.

**A vs B is the headline.** C is the ablation that justifies stage 1. Drop C if
GPU time is short; never drop the baselines.

Budget: 2 arms x (2.3 h stage 1 + 6 x 0.62 h stage 2) ~= **12 h**, plus evals.

---

## 5a. How to compare — pair the folds, pre-commit the rule

### Why pairing, not averaging

Episode difficulty dominates every other source of variation. Measured
2026-09-11: `copy_last` per held-out episode ranges **0.25 to 0.56 mm**, a 2.2x
spread. Any arm-to-arm difference will be smaller than that. Comparing
`mean(A)` against `mean(B)` across folds buries the signal in episode variance.

**Compare `A_i - B_i` on the same held-out episode.** Difficulty cancels.
Report all six differences explicitly, not just their mean.

**Normalise within fold**: each arm as a ratio to *that fold's own* `copy_last`.
Raw millimetres across folds are not commensurable.

### The statistic that is honest at n=6

**Sign test on the six paired differences**, two-sided exact binomial
(`sonata_groot.foldstats.sign_test`): 6/6 = p 0.031; **5/6 = p 0.219**; 4/6 =
p 0.688, i.e. nothing. Report "A beat B in k of 6 folds".

(An earlier draft of this file said 5/6 = p 0.11. That is the ONE-SIDED value;
two-sided is 0.219. Corrected 2026-09-12. It matters: 5/6 is weak evidence on
its own, which is exactly why the rule below also requires the mean difference
to exceed the fold spread.)

Do NOT run a t-test on six points and quote a p-value — false precision at this
sample size. If a chunk-level CI is wanted, cluster-bootstrap BY EPISODE
(adjacent chunks overlap and are not independent); with 6 clusters it will be
wide, which is the correct impression.

### The decision rule — fix this before looking at any result

Primary metric: **translation MAE ratio to `copy_last`, overall, on the held-out
episode.** One metric. Everything else is exploratory and must be labelled so.

An arm is declared better only if BOTH hold:

1. it wins in **>= 5 of 6 folds**, and
2. the mean paired difference **exceeds the fold-to-fold spread**.

Otherwise the result is **"no difference detected"** — which is a finding, and
gets written up as one. Per §13 that is the most likely outcome.

Multiplicity: 4 arms x 4 metrics x 4 phases = 64 chances to find noise. One
pre-registered primary is what keeps this from being a fishing expedition.

### The table

Per fold, per arm, ratio to that fold's `copy_last`:

    fold (held out)   copy_last/mm   A vis-only   B state   C no-stage1   A-B
    0  clp-0vid           0.xxx         x.xxx      x.xxx       x.xxx     +0.xxx
    ...
    mean                                x.xxx      x.xxx       x.xxx     +0.xxx
    spread (max-min)                    x.xxx      x.xxx       x.xxx
    A beats B in _ of 6 folds

Then the same table per phase. `sweeping` is ~63% of chunks and momentum wins
there; `approach` and `contact_onset` are where a real effect would appear.

### The plot

**Paired dot plot**, not bars with error bars. Six dots per arm, lines joining
the same held-out episode across arms. A reader sees immediately whether the
arms separate or whether the episodes merely differ. Bar charts hide exactly
that.

### "Best approach" is not "best model"

LOEO estimates the **recipe**, not a deployable artifact — every fold model saw
5 of the 6 episodes, so none of them is the model to ship.

To get the deployable model: **retrain on all 6 clp episodes** with the winning
recipe at the same fixed step budget (§2). That model has **no held-out estimate
of its own** — it inherits the LOEO mean as its expected performance. Report it
that way. Quoting a single fold's number as the deployed model's accuracy is the
same error as selecting on test.

### Extending the existing machinery, not replacing it

`experiments/registry.json` + `experiments.select_best` already fix a selection
rule (minimise trans MAE on val, never consult test) and
`scripts/compare_experiments.py` prints the table. What does not exist anywhere
in the codebase: **any paired or interval statistics** — no bootstrap, no sign
test, no CIs. That is the gap to fill.

- [ ] register each fold as its own entry (`arm`, `fold`, `held_out_episode`)
- [ ] `select_best` gains a paired-fold mode: aggregate by arm across folds,
      apply the §5a rule, refuse to name a winner when it is not met
- [ ] a sign test + fold-spread helper, with unit tests
- [ ] the paired dot plot in `scripts/make_paper_figures.py`

---

## 6. Ultrasound MAE — gated, not scheduled

Worth testing, but **only after the cheap version of the same hypothesis**:

1. Run arm A with `tune_visual: true` in stage 1 (already in the plan).
2. Compare against the same arm with it frozen.
3. **Gate:** if unfreezing the backbone moves the result by less than the
   fold-to-fold spread, the backbone is not the bottleneck and MAE will not
   rescue it. Stop and write that down — it is a real finding.
4. Only if it does move: pre-train a ViT with masked autoencoding on all 25,162
   frames, then re-run arm A on top.

25k frames is small for MAE. The gate is what keeps this from becoming a week
spent on a hypothesis a config flag could have tested in an afternoon.

---

## 7. Collecting more data — parallel track, does not block

Everything above is bounded by having 6 `clp` episodes. More episodes is what
changes that ceiling, and it is not a dependency of §2--§6.

**An earlier version of this plan proposed an autonomous image-driven collector.
It was removed on 2026-09-12.** The method for this project is GR00T-H alone:
demonstrations generated by an image-driven controller cannot support a claim
about whether a *learned* policy uses the image. docs/DATA_COLLECTION.md §0 has the
full argument, and also records that alternative learned methods (movement
primitives) were considered and set aside.

The remedy is the same size of job either way: **human demonstrations collected
to a deliberate protocol.** The protocol is the valuable part.

When collecting: **target contact events, not sweep coverage.** v2 val has 11
`contact_onset` chunks and that phase is the only one with real headroom
(`copy_last` 4.904 mm there, vs 0.204-0.260 mm in holding/sweeping). Long clean
sweeps maximise exactly the regime where the image cannot matter — and the
trajectory figures show every existing episode is a single straight traverse.
Randomise start poses, force lift-offs and re-approaches, vary speed, perturb
mid-sweep, and let the operator lose the vessel and re-find it.

50 episodes is about an hour of scanning (docs/DATA_COLLECTION.md §3). The month is
the protocol, the conversion path and the metrics — not the scanning.

## 8. Metrics — add one the image can win at

0.89 s open-loop pose MAE on smooth demonstrations is a momentum-prediction
task. `constant_velocity` uses no image and already beats `copy_last` by 9% on
v2 val and 24% on test. That metric will report parity forever.

Keep it as the comparable number, and add at least one of:

- recovery after a deliberate perturbation (closed-loop rig time, plus the
  action envelope of docs/DATA_COLLECTION.md §1)
- contact maintained (force stays in band across a sweep)
- vessel held in frame (needs the §7 detector)

Report **per-phase always**. The overall number hides where a policy can win.

---

## 9. Code changes needed

- [x] **DONE 2026-09-12.** `rig.loeo_splits` + `--loeo GROUP` on
      `convert_rig_bags.py`. Verified: 6 folds, each holding out one `clp`
      episode. No val split, by design.
- [x] **DONE 2026-09-12.** `--only-groups reboa,legacy_planar`. The caution
      stands: legacy force is zero-filled — **do not feed force as state in
      stage 1** or the zeros read as "not touching".
- [x] **DONE 2026-09-12.** `scripts/run_loeo.sh <arm>` — builds the six fold
      datasets, writes a per-fold profile, preps, trains to the fixed budget,
      scores the held-out episode WITH arrays, runs the chunk audit, and
      aggregates. `DRY=1` prints the plan; `FOLDS="0 1"` runs a subset;
      `SKIP_TRAIN=1` re-scores. Refuses to train into a populated output dir.
- [x] **DONE 2026-09-12.** `sonata_groot.foldstats`: paired differences,
      two-sided exact sign test, fold spread, the §5a decision rule, and
      `format_table`. 9 tests.
- [x] **DONE 2026-09-12.** Run by `run_loeo.sh` per fold.
- [x] **DONE 2026-09-12.** Run by `run_loeo.sh` per fold. The caution stands:
      **the evaluator needs these too, not just training.**

### Built 2026-09-12, beyond the original list

- [x] **`configs/profiles/rig-stage1`** — stage-1 domain adaptation on
      `reboa` + `legacy_planar` (9 episodes / 19,109 frames, verified). State
      masked because five of the nine bags have zero-filled force;
      `tune_visual: true` for this stage only. 13,000 steps (~2.3 h).
- [x] **`configs/profiles/loeo-usonly` and `loeo-state`** — stage-2 templates,
      3,500 steps fixed a priori, one checkpoint, no val split. `run_loeo.sh`
      rewrites `subset` per fold.
- [x] **Six fold datasets built**: `Ultrasound/rig_loeo_fold0..5`, 27 MB each,
      4,677–5,312 training frames per fold, each `clp` episode held out once.
- [x] **`scripts/aggregate_loeo.py`** — per-fold table, mean ± spread, and the
      paired comparison via `foldstats`. Refuses to name a winner unless both
      clauses of §5a are met.
- [x] **`sonata_groot.safety`** — the §2.1a action envelope, sized from the
      measured rig distribution and validated against the real predictions:
      **38/38 blow-ups bounded**, and on the 48 other chunks it touched it moved
      $z$ closer to the truth in **48/48**. 12 tests.

---

## 10. Disk and retention

A GR00T-H checkpoint is ~22 GB, of which ~6 GB is weights and ~16 GB is AdamW
state that only `resume` needs.

Rules:

- **Never delete a checkpoint before its eval exists.** `runs/eval/` (648 MB) is
  the permanent record; checkpoints are not.
- **Never delete a checkpoint you might re-score** (§0). A model without weights
  is out of the comparison.
- After scoring a fold: `scripts/prune_checkpoints.py --apply --strip-optimizer`
  keeps best + latest at ~6 GB each.
- `save_total_limit` must be >= the number of checkpoints a run writes.
  Rotation destroyed the best v1 rig model once already.

Budget: 12 fold-runs x 6 GB stripped = 72 GB, plus 2 stage-1 runs at ~22 GB.
Prune `runs/cotrain-tum-hkbu-usonly` (98 GB, 4 checkpoints) to best+latest once
this round's re-scoring (§0) is done — **not before**.

---

## 11. Folder layout

    runs/
      stage1-<arm>/                 rig-domain adaptation, one per arm
      loeo-<arm>-fold<N>/           stage 2, N = 0..5 (held-out episode index)
      eval/
        loeo-<arm>-fold<N>-test/    one held-out episode each
        loeo-<arm>-AGGREGATE.md     mean +- spread, the table that gets read
        <legacy>-rescored-fold<N>/  §0 re-scores of kept models
    data/openh/Ultrasound/
      rig_loeo_fold<N>/             six datasets, clp only
      rig_stage1/                   reboa + legacy

One run, one directory, never reused. The eval directory name must say which
fold and which arm, or the aggregate cannot be rebuilt.

---

## 12. Reference numbers measured 2026-09-11 (do not re-derive)

**v2 baselines**, `runs/eval/rig18v2-baselines/`, seed 0:

| split | copy_last | zero_delta | constant_velocity | n |
|---|---|---|---|---|
| val (clp-2, clp-2a) | 0.452 mm | 1.222 mm (2.70x) | 0.412 mm (0.91x) | 363 |
| test (clp-3, clp-4) | 0.328 mm | 1.143 mm (3.48x) | 0.250 mm (0.76x) | 468 |

Per-phase, val, copy_last / zero_delta: sweeping 0.260/1.269 (n=229), holding
0.204/0.236 (n=86), approach 0.888/1.513 (n=37), contact_onset 4.904/6.957
(n=11). Test contact_onset is 0.268 mm at n=58 — the val figure is noise.

**Vision-only cotrain** `runs/cotrain-tum-hkbu-usonly` (state_dropout 1.0,
ultrasound-only, from GR00T-H-N1.7):

| eval | trans | rot | endpoint | n |
|---|---|---|---|---|
| HKBU full val | 0.763x | 0.709x | 0.577x | 6,942 chunks / 1,056 eps |
| TUM val | 0.694x | 0.750x | 0.564x | 4,309 chunks / 44 eps |
| HKBU 60-ep sanity | 8.571 mm, 0.841x | 0.606x | 0.657x | 424 chunks |

The §4a unit regression check is **discharged** — 8.571 mm is single-digit mm.
Checkpoints 34k-40k span 0.841-0.846x: indistinguishable, that is the unseeded
noise floor. This is the best measured result in the project and it shows the
method works where data exists.

Note this is NOT a matched control for the handoff's 0.770/0.712/0.584 — that
was `hkbu_state`, trained on HKBU only, against a TUM+HKBU cotrain here.
Different mixtures. The matched state-arm cotrain has never been run.

**Vision-only zero-shot transfer to the rig**, v2 val:
670.2 mm, 1484x copy_last. **Not a unit bug** — magnitude ratio varies by phase
(holding 2841x, contact_onset 98x) and per-axis slopes differ (x 2218, y 28,
z 26); a unit error is a constant factor. Direction cosine 0.302, and -0.018 in
holding. A vision-only model has no proprioceptive anchor and rig ultrasound is
out of domain, so it emits near-constant uncorrelated motion. Expected. The
state-arm equivalent was 22.2 mm with sign 0.366 — worse direction, but
`pose_delta` pinned the scale.

Inference latency: 92.7 ms median, 96.3 ms p95, 936 ms max. At 18 Hz the budget
is 55.6 ms per step, so the policy **cannot close the loop per-step** — it works
only by executing 16-step chunks (0.89 s) open-loop between replans. That is
also why the 0.89 s horizon MAE is the deployment-relevant number.

---

## 13. Pre-registered expectations

Written before the runs. Score these as written; do not revise them afterwards.

1. Arm A (vision-only) and arm B (state) land within each other's fold spread.
   Proprioception adds little on this rig because `pose_delta` and the image
   both encode momentum.
2. Neither arm beats `constant_velocity` (0.412 mm val / 0.250 mm test) overall.
3. Stage 1 helps arm A more than arm B — the vision-only model has no anchor
   without it (see the 670 mm transfer above).
4. The fold-to-fold spread is large enough to swallow most differences. If it
   is not reported, the comparison is not trustworthy.
5. `tune_visual` in stage 1 moves the result by less than the fold spread.
6. Any headroom that shows up is in `approach` and `contact_onset`, not in
   `sweeping` or `holding`.

If a result contradicts one of these, that is the interesting finding — write it
up rather than quietly adjusting the expectation.
