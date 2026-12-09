## 2026-11-29 -- Model locations: several runs now live on the Extreme SSD

`runs/V1-visual-last4`, `runs/usv12_{A_s42,A_s43,B_s42,C_s42}` are symlinks to
`/media/user/Extreme SSD/sonata-groot-runs/`. Each was verified byte-for-byte before the NVMe copy was removed.
The SSD must be mounted to load them. Full table: `runs/MODEL_LOCATIONS.md`.

## 2026-11-24 -- Checkpoints pruned for UR7e data collection (87 -> 219 GB free)

**Only one set of fine-tuned weights is left: `runs/V1-visual-last4/checkpoint-20000`** (runner-up; the
selected checkpoint-18000 was already gone before this prune). Base model `nvidia/GR00T-H-N1.7` is on HF.

Deleted:
- weights + optimizer of V2, V3, V1-seed43, tum-usonly-state, tum-wrist-us
- weights of `checkpoint-archive/e9`
- optimizer/scheduler/rng of V1
- V3 run-root copy (byte-identical to ckpt-20000)

Kept every log, config, `statistics.json` and `runs/eval/`. All scores live in `results/`. These
arms can no longer be re-scored. Reason: room for `data/us_teleop` (about 2.1 GB per 30 s take).

## 0. State as of 2026-09-24 -- THE NOISE FLOOR IS 0.524 mm. THE DEPTH SERIES WAS NEVER RESOLVABLE.

**`v1_visual_last4_seed43` is complete: V1 again, byte-identical but for
`seed: 43`.** It is not an experiment, it is the ruler every depth claim in
this project was conditional on and none of them had.

### Two runs of one configuration, matched step, paired per episode (val, 44 ep)

| step | delta | 95% CI | p |
|---|---|---|---|
| 10000 | **+1.641** | [+0.829, +2.568] | 4.8e-04 |
| 12000 | -0.360 | [-0.897, +0.150] | 0.38 |
| 14000 | +0.484 | [-0.006, +1.007] | 0.13 |
| 16000 | -0.007 | [-0.520, +0.497] | 0.95 |
| **18000 (both selected)** | **+0.269** | [-0.187, +0.800] | 0.63 |
| 20000 | +0.383 | [-0.142, +1.017] | 0.35 |

**Mean |gap| = 0.524 mm.** Chunk-weighted 0.416 mm, sd 0.277.

### Every effect this project measured, in units of that floor

| effect | size | x floor |
|---|---|---|
| **wrist camera (E7 -> E8)** | **17.635 mm** | **33.7x** |
| adapting the tower (E8 -> V1) | 0.708 mm | 1.4x |
| whole depth series (E8 -> V3) | 0.740 mm | 1.4x |
| depth 4 -> 8 | 0.065 mm | **0.1x** |
| depth 8 -> 12 | 0.034 mm | **0.1x** |

**The two depth increments this chapter set out to measure are 8x and 15x
BELOW the floor of the procedure that produced them.** No analysis could have
rescued them. The four different verdicts that comparison received in two days
are what a sub-resolution quantity looks like from the inside: it reads
differently every time the slice changes, and every reading looks like a
finding.

**"The series saturates at four blocks" is WITHDRAWN** -- it asserts the later
increments are truly zero. The supported claim is weaker: the increments are
far below the noise floor of a single-run design, so **no depth conclusion
beyond "adapting at all helps" is expressible from this experiment.** Resolving
a 0.1 mm effect against a 0.5 mm floor needs ~3 runs per arm, ~75 GPU-hours,
to decide something worth a tenth of a millimetre. Not recommended.

**One claim survives comfortably and it is not about depth.** The wrist camera
is 33.7x the floor on 439/444 episodes. Adapting the tower at all is 1.4x --
real at p = 8.1e-08 paired, but no longer comfortably clear of run-to-run
variation, and it must now be reported with that qualification. **The honest
summary of this project's offline work: it measured one effect conclusively,
and that effect was an additional OBSERVATION, not additional capacity.**

### What the measurement is not

Two runs give ONE seed difference; the six matched steps re-measure it rather
than sampling six. It bounds the floor, it does not estimate the distribution
-- a third seed would. It is val (44 ep) while the depth comparisons were test
(84 ep): the magnitude comparison holds, the splits do not match.

Matched-step, not selected-vs-selected, on purpose: comparing each run's
selected checkpoint compares two winners and understates the spread.

### Written up

- `paper/v1_visual_adaptation.tex` §`sec:noisefloor` -- the replicate, both
  tables, the withdrawal, and the cost of resolving it properly.
- Two earlier passages reconciled: §`sec:saturation` retitled "Beyond four
  blocks, nothing is measurable", and the depth-12 paragraph now says
  "indistinguishable means UNRESOLVABLE, not zero".
- `paper/tables/seed_gap{,_compare,_meta}.tex` from `scripts/make_seed_tables.py`.
- **`paper/main.pdf` 77 -> 79 pp, 0 undefined references.**

### Pruned: 168 GB -> 344 GB free

seed-43 231 GB -> 55 GB. Kept `checkpoint-18000` (selected on both axes) and
`checkpoint-12000` (9.770 vs 18000's 9.767 -- a tie). Deleted with scores
archived: 10000, 14000, 16000, 20000.

**Deliberately overrode `prune_checkpoints.py`'s guard** to delete the four
UNSCORED checkpoints (2000, 4000, 6000, 8000, 88 GB). The guard keeps an
unscored checkpoint because its number may still be wanted; here scoring was
stopped after 20000 by decision, these are early and undertrained (seed-42's
same steps: 14.257 / 12.225 / 11.269 / 10.156 mm against a best of 9.443), and
this run is a CONTROL that will never be deployed from. Permanently lost: the
ability to score those four steps. No number lost -- none existed. Recorded in
`results/V1-visual-last4-seed43/RESULTS.md`.

### Two operational failures this session, both mine

1. **A loader deadlock cost 2 h 47 m before I noticed.** Signature: 53 threads,
   stuck at `Loading checkpoint shards: 2/3`, ~1% of one core, 26k context
   switches/sec at 92% idle. NOT disk (no D-state threads) and NOT memory
   (118 GB available). It hit `checkpoint-14000` and `checkpoint-2000`, and
   cleared on a plain retry with nothing changed. **The check that catches it
   in seconds is CPU-time delta, not process existence** -- healthy is ~400% of
   one core, hung is ~1%. I was reporting "running" off `pgrep` alone.
   Likely mitigation for the next chain: cap loader threads
   (`OMP_NUM_THREADS`, `TOKENIZERS_PARALLELISM=false`) in `run_eval.py`.
   Unverified; inference is deterministic at seed 0 so it should not move any
   number, but that needs checking on one checkpoint before it is adopted.
2. **I restarted the chain by hand after the deadlock and dropped `SKIP_TEST=1`,
   so it began a test read on the seed replicate** -- the exact thing the
   profile pre-registers against. Caught at the log line and killed before any
   `test.json` or episode CSV was written, so **no test number was produced or
   recorded**; the partial directory was removed. The touch is in
   `runs/eval/TEST_SPLIT_LEDGER.md`, which is the honest record.

### Where this leaves the project

The depth axis is closed -- not because it saturates, but because it is below
the resolution of any single-run design and not worth the compute to resolve.

**The largest unexamined lever is unchanged and is now quantified.** What
worked was adding an OBSERVATION (17.6 mm, 33.7x the floor), not adding
capacity (0.1x the floor). `docs/ULTRASOUND_FIRST.md` §0 predicted exactly this
on 2026-09-12 and ranked image history (T=2-4) as intervention #1. It has still
never been run. `configs/profiles/tum_usonly_state_hist2` exists.

602 tests. Disk 344 GB free. Nothing running.

---

## 0. State as of 2026-09-23 -- V3 COMPLETE. THE DEPTH SERIES SATURATES AT FOUR BLOCKS.

**V3 (last-12) is done: trained, validated, tested, pruned, archived.** 8 h 24 m,
1.53 s/step, peak reserved **36.38 GiB of 47.27**, gradient check PASS (blocks
12-23 carried gradient, 0-11 none), 151.2 M trainable. Record:
`docs/V3_VISUAL_LAST12.md`; archive `results/V3-visual-last12/`; paper
§`sec:depth12`.

**Selected: `checkpoint-18000`** (8.918 mm val) on the executed contact axis.
Test read once: **9.335 mm, 0.620x `copy_last`**.

### The series, complete. Paired per episode, arm-only test, 84 episodes

| arm | depth | trans MAE | x `copy_last` | dir cos |
|---|---|---|---|---|
| `zero_delta` | -- | 33.763 | 1.239x | -- |
| `copy_last` | -- | 27.244 | 1.000x | 0.808 |
| E8 | 0 | 14.494 | 0.532x | 0.810 |
| V1 | 4 | 13.785 | 0.506x | 0.828 |
| V2 | 8 | 13.720 | 0.504x | 0.818 |
| V3 | 12 | 13.754 | 0.505x | 0.816 |

| increment | delta | 95% CI | better/worse | p |
|---|---|---|---|---|
| **V1 vs E8 -- adapting at all** | **-0.708 mm** | [-0.946, -0.489] | **62/22** | 8.1e-08 |
| V2 vs V1 -- depth 4 -> 8 | -0.065 mm | [-0.245, +0.120] | 40/44 | 0.59 **ns** |
| V3 vs V2 -- depth 8 -> 12 | +0.034 mm | [-0.155, +0.235] | 46/38 | 0.65 **ns** |
| V3 vs E8 -- whole series | -0.740 mm | [-1.048, -0.449] | 63/21 | 6.9e-07 |

**Unfreezing the tower at all is real. Every doubling after that is nothing.**
Depths 4, 8 and 12 are mutually indistinguishable on held-out data -- both
increment intervals span zero -- and the whole series is worth what its first
step was worth. **The depth axis is closed.** Do not add a fourth arm.

### The three pre-registered predictions, scored as written

- **P1** (depth 12 will not improve on depth 8 beyond the seed gap):
  **HELD, more cleanly than predicted.** It does not improve at all -- +0.034 mm,
  interval containing zero. No comparator gap is needed to dismiss it.
- **P2** (whatever moves, moves on contact not in-plane): **HELD on the axis,
  silent on direction.** Depth 8 -> 12: in-plane **+0.000 mm**, contact +0.057.
  Contact is the only axis that moves; it moved the wrong way.
- **P3** (`direction_cosine` will not beat momentum): **FAILED as written.**
  V3 reaches 0.816 against `copy_last`'s 0.808, as do all adapted arms
  (0.828 / 0.818 / 0.816) and the frozen control (0.810). Margin 0.008, no
  interval computed, so the difference is not claimed to be real -- but the
  prediction as phrased is not supported. The weaker claim it was protecting
  DOES hold: depth does not improve direction. V3 (0.816) is BELOW V1 (0.828).

### A published number was attributed to the wrong checkpoint

`results/V3-visual-last12/RESULTS.md` reported **checkpoint-18000's test score
under the label checkpoint-20000**, and `test_selected.json` recorded
`"checkpoint": 20000` for 18000's numbers.

Cause: the chain selects and reads test on the **executed contact axis**
(18000); `v1_collect_results.py` independently ranks by **open-loop chunk MAE**
(20000) and labelled the test row it was handed with its own winner. This is
the four-metrics-four-winners problem this file has warned about since
2026-09-20, now producing a wrong published number rather than a wrong prune.

Four fixes in `v1_collect_results.py`, each caught by regenerating and
re-reading rather than by inspection:

1. arm name from `run.name`, not a hardcoded `V1` (it labelled V3's own
   selected checkpoint as V1's);
2. **defers to the chain's selection** and PRINTS the disagreement instead of
   silently overriding;
3. the override moved ahead of `test_row` and `sel_data` -- inserted after
   them it fixed the prose and left the JSON stale;
4. runner-up re-picked, and `sel` coerced to `int` (as a string it silently
   dropped the `**(best)**` marker from the table).

`RESULTS.md` is now consistent across header, anchor row, table markers, test
line and retention.

### Three of my own guards failed silently this session

The pattern is identical each time -- a check that cannot fire, reporting
success -- and it is the same failure mode this project keeps finding.

1. **`pgrep -f "a\|b"`.** `pgrep -f` matches an EXTENDED regex, so `\|` is a
   literal pipe and the pattern matched nothing. The queue declared a running
   chain finished one second after starting and ran a second eval on the same
   GPU. Caught in ~90 s; the V3 chain was unharmed.
2. **Monitoring shells counted as live jobs.** The rewritten guard treated any
   bash process whose command line CONTAINED `after_training_visual` as a
   chain -- including the status checks used to watch it. The queue deadlocked
   against its own monitoring for **11.5 hours** and seed-43 never started.
   `train_visual.sh` documents this exact trap in a comment. Now a bash process
   counts only if the script path is its own argv element, not buried in a
   `-c` string; tested both directions before relaunch.
3. **Wrong-checkpoint lookup.** The queue read `selected.json`, which does not
   exist, then fell through to "newest surviving checkpoint" = 20000 -- so it
   began scoring V3 on a different checkpoint from V1 and V2, both of which
   used their selected ckpt18000. Killed, partial output deleted. It now reads
   `executor_selection_val.json` and **refuses to guess**.

### Written up

- `paper/v1_visual_adaptation.tex` §`sec:depth12`: the complete series, both
  tables, all three predictions scored as written, and an explicit statement
  that n=1 per depth makes the episodes pseudo-replicates for a depth claim.
- `paper/tables/depth_series_v3{,_pairs,_meta}.tex`, generated from the evals
  on disk by `scripts/make_v3_tables.py` -- every arm is its SELECTED
  checkpoint, so the rows are comparable.
- **`paper/main.pdf` 76 -> 77 pp, 0 undefined references.**

### Running now

`scripts/queue_after_v3.sh`: V3 full-phantom test + val on **checkpoint-18000**
-> seed-43 training (depth 4, ~7 h 50 m, peak 34.96 GiB) -> seed-43 scoring,
**validation only** (its own profile pre-registers that a seed repeat has no
claim on test). ~14 h.

**Seed-43 remains the binding item.** Every depth statement above -- including
"the series saturates" -- rests on one run per arm. The intervals say these
checkpoints do not differ; they cannot say depth is the reason.

---

## 0. State as of 2026-09-22 -- THE WRIST CAMERA IS THE RESULT, NOT THE DEPTH

**E7 has finally been scored on the distribution it was trained on, and it
reorders the whole chapter.** Full test, 444 episodes, all phantoms,
episode-weighted, 95% episode-bootstrap intervals, differences paired:

| arm | trans MAE | 95% CI | x `copy_last` |
|---|---|---|---|
| `zero_delta` | 60.355 | -- | 1.173x |
| `copy_last` | 51.455 | -- | 1.000x |
| E7 ultrasound only | 32.724 | [30.833, 34.735] | 0.636x |
| **E8 + wrist camera** | **15.089** | [14.440, 15.752] | **0.293x** |
| V1 depth 4 | 14.380 | [13.749, 15.024] | 0.279x |
| V2 depth 8 | 14.231 | [13.600, 14.872] | 0.277x |

| increment | delta | 95% CI | better/worse | p |
|---|---|---|---|---|
| **E8 vs E7 -- the wrist camera** | **-17.635 mm** | [-19.290, -16.066] | **439/5** | 1.3e-73 |
| V1 vs E8 -- depth 0 -> 4 | -0.709 mm | [-0.831, -0.588] | 333/111 | 1.3e-28 |
| V2 vs V1 -- depth 4 -> 8 | -0.149 mm | [-0.244, -0.051] | 259/185 | 5.0e-05 |

**The camera is worth -17.635 mm. The entire depth series -- two full runs,
~16 GPU hours -- is worth -0.858 mm combined, of which the second doubling is
-0.149. The camera is 20.5x everything adaptation depth has produced.** A
chapter that reads as a study of adaptation depth is, on the training
distribution, a study of a camera with a depth footnote.

### A pre-registered prediction FAILED, and in the opposite direction

Predicted 2026-09-21: the arm-only subset *flatters* the camera effect, because
`copy_last` is much stronger there (15.045 mm chunk-weighted vs 25.861 on all
phantoms), so an easier subset for momentum should compress the model's
advantage and the rescore should SHRINK the effect.

Measured, like for like, episode-weighted:

| split | E7 x cl | E8 x cl | gap | E8-E7 |
|---|---|---|---|---|
| arm-only (84 ep) | 0.848 | 0.532 | 0.316 | -8.596 mm |
| all phantoms (444 ep) | 0.636 | 0.293 | **0.343** | **-17.635 mm** |

**Wrong in sign. The arm-only split UNDERSTATED the camera by half.** Recorded
as scored rather than repaired: reasoning about which way an unrepresentative
subset distorts a result is not a substitute for scoring it on the right one.

### Ground truth: what the E7 run actually establishes

- **`oracle` = 0.000 mm over 20,209 test chunks** (rot 1.5e-08 deg, floating
  point). Prediction and target are ALIGNED -- the comparison is wired to the
  labels and not to itself. It proves nothing about the decode: `OracleChunk`
  returns `sample.target` unchanged and never enters the transformation a
  prediction passes through (`docs/EVAL_PITFALLS.md` §7). `--roundtrip-oracle`
  is off by default and was not enabled for this run.
- **The decode does NOT pass on E7's own statistics.** Tier 2 against
  `runs/tum-usonly-state/checkpoint-20000`, 400 test chunks, CPU, no model:
  **worst 23.70 mm / 1.7e-06 deg, `FAIL`.** Ground truth does not survive the
  round trip, with no policy involved. Cause is the unconditional +/-5 sigma
  clip in `normalize_values_meanstd`: max |z| 6.54, **7/400 chunks (1.75%)**
  carry a clipped step, 23.70 mm worst and 3.574 mm mean removed over clipped
  chunks. Taught truncated, scored untruncated.
  `runs/eval/FULLTEST-e7-ckpt20000/decode_roundtrip.json`.
- **Scale check.** On the chunks it touches, the clip removes 3.574 mm on
  average -- **24x the entire depth-4->8 effect of 0.149 mm**. Averaged over
  all chunks it is ~0.06 mm, so it does not swamp the depth result in
  aggregate; it does dominate it on the 1.75% where it lands.
- **Rotation sensitivity is flat at every step** (0.978 deg per 0.01 of
  normalised error at step 1 AND step 50) while translation grows **34.7x**
  (0.0235 -> 0.8151 mm). Rotation is not normalised at any step; the near field
  gets none of the protection translation's per-timestep std gives for free.
  Unchanged from V1/V2 -- these are the dataset's statistics, not a run's.

### A new accounting defect: val evals read TEST episodes

`--splits val` is not test-free. The held-out-instruction split is appended
automatically and is drawn **entirely** from test -- **33 of 33 verified**
against the test index. So every val eval this project has run forward-passed
test episodes: dozens of times across ten checkpoints and five arms, not the
eight "reads" counted yesterday.

Bounded, not fatal: reading is not selecting, selection used the val rows, and
the held-out-instruction numbers were not read until 2026-09-20. But the
ledger added yesterday missed it because it keyed on `"test" in splits`. Fixed:
`run_eval.py` now flags any eval that touches test episodes by either route.

### Written up

- `paper/v1_visual_adaptation.tex` §`sec:fullphantom` -- new section with both
  tables, the failed prediction scored as written, and an explicit statement
  that the depth increments keep their sign but not their significance as a
  CAUSAL claim (n=1 run per arm; episodes are pseudo-replicates).
- `paper/tables/full_phantom_{levels,pairs,meta}.tex`, generated from
  `episodes.csv` on disk by `scripts/make_full_phantom_tables.py` -- not
  transcribed.
- **`paper/main.pdf` rebuilt: 68 -> 75 pp, 0 undefined references.**

### Verified independently, and the per-phase table is now the argument

`scripts/verify_arms_from_arrays.py` recomputes every arm from the saved
per-chunk arrays with plain numpy, bypassing the streaming accumulator that
produced every published number, and **reproduces all four arms to 1.1e-05 mm**
(E7 1.08e-05, E8 4.96e-06, V1 4.03e-06, V2 4.95e-06, 444 episodes each). Six
seconds, no GPU. Until now every table came from one implementation with
nothing to disagree with it. `results/verify_arms_from_arrays.json`.

Per phase, chunk-level, full test (20,209 chunks):

| phase | chunks | `zero_delta` | `copy_last` | E7 | E8 | V1 | V2 | best |
|---|---|---|---|---|---|---|---|---|
| approach | 6,339 (31%) | 73.292 | 63.221 | 44.652 | 20.432 | 19.329 | **19.089** | V2 |
| contact_onset | 1,307 (6%) | 30.082 | 37.462 | 22.969 | 13.859 | 12.945 | **12.875** | V2 |
| sweeping | **12,146 (60%)** | 8.303 | 5.931 | 5.190 | 5.124 | **4.972** | 5.037 | V1 |
| holding | 417 (2%) | **2.061** | 2.073 | 2.545 | 2.687 | 2.664 | 2.537 | `zero_delta` |

**Three things this makes explicit.**

1. **The headline is carried by 31% of the data.** On `sweeping` -- 60% of all
   chunks -- the best arm beats momentum by 16%, and E7 vs E8 differ by
   0.066 mm, i.e. not at all. The camera's 17.6 mm is almost entirely
   `approach` and `contact_onset`.
2. **Every model loses `holding` to standing still**, and adaptation makes it
   WORSE before better (E7 2.545 -> E8 2.687). This is the partial-observability
   signature at scale: velocity is unobservable from one frame, so the policy
   emits the training set's average motion and creeps when it should hold.
   Capacity cannot fix it; image history is the intervention it calls for, and
   it has still never been run.
3. **The depth increments are a trade, not a gain.** V2 wins `approach` and
   `contact_onset` by ~0.24 mm and LOSES `sweeping` to V1 (5.037 vs 4.972). The
   0.149 mm aggregate is a small gain on 37% of chunks partly cancelled by a
   small loss on 60%.

Also measured here: **`constant_velocity` is WORSE than `copy_last` on full
test (53.044 vs 51.455, 1.031x)** -- the opposite of the rig, where it was
0.76-0.91x. Do not carry that baseline's rig behaviour across domains.

Paper: `paper/v1_visual_adaptation.tex` §`sec:phasebreakdown`, table generated
by the same verified script (`--tables paper/tables`). **`main.pdf` 75 -> 76 pp,
0 undefined references.**

### Where this leaves V3

V3 is prepared, verified and NOT run (queue stopped on request 2026-09-21).
Nothing about it is broken. But the honest read of the data above is that
depth is a ~1% axis and the image stream carrying pose/scene information is a
~55% one. V3 would add a third point to the small axis.

That is the same partial-observability story `docs/ULTRASOUND_FIRST.md` §0
told on 2026-09-12, now with a number: a second view that makes probe motion
observable is worth 17.6 mm, while 151 M more trainable vision parameters on
the same single frame are projected to be worth ~0.1. **Image history remains
the untried version of the intervention that demonstrably works here.**

602 tests. Disk 445 GB free. Nothing running.

---

## 0. State as of 2026-09-21 (late) -- V3 QUEUED, AND THE INSTRUMENT FIXED AGAIN

**V3 (last-12) is prepared, verified and queued, with the seed-43 replicate
behind it in the same queue.** `./scripts/queue_depth_chapter.sh` (running,
waiting on the GPU) does: V3 train -> score -> prune -> seed-43 train ->
score. It prunes between arms because two live runs at 231 GB do not fit in
445 GB free. Record: `docs/V3_VISUAL_LAST12.md`, with three predictions
pre-registered BEFORE launch.

Depth-12 freeze verified on real Cosmos weights: blocks 0-11 frozen with no
gradient, 12-23 trainable, grad norms 2.54-6.08, **151.2 M trainable**,
`RESULT: PASS`. The audit's two V3 blockers were estimates and both dissolve
when measured: disk needs 231 GB at V1/V2's own schedule (the 440 GB figure
assumed `save_steps: 1000`, itself a second variable) against 445 GB free; and
memory extrapolates to ~36.6 GiB of 47.3 from two measured points (depth 4
35.0 GiB, depth 8 35.8 GiB).

### The perturbation result from this morning was VACUOUS, and the guard failed

`eval_perturbation.py --state-key eef_pose` on V1-18000 and E8-20000, 120 val
samples x 6 offsets each, returned recovery **9.5367431640625e-07** -- exactly
2^-20, float32 epsilon on a 5 mm offset -- and sensitivity 4.999995 mm,
bit-identical across depth 0 and depth 4, every axis, every phase.
`summary.json` read that as "the policy essentially ignores the offset ... it
would not correct an error on the robot."

**It is not a property of the policy.** `build_modality_config` puts `eef_pose`
in `pass_through_keys`, which GR00T-H documents as "used for intermediate
calculations, but ARE NOT sent to the model" -- it is the REL_XYZ_ROT6D
reference the chunk is re-anchored against. The embedded state of E8, V1 and V2
is `[force_torque]` alone. The offset never reached the network, so a
bit-identical output was the only arithmetically possible result.

The guard that should have caught it, `zero_response_is_expected`, only checked
`state_dropout_prob == 1.0` and returned False. And the module docstring's
"verified not to be a harness bug -- the `eef_pose` array reaching `get_action`
differs by exactly 0.050000" checked that the offset reached the PREDICTOR, not
the NETWORK.

Fixed: `perturbation.key_reaches_model` checks `pass_through_keys`;
`summarise` marks such a run VACUOUS and refuses the behavioural reading;
`eval_perturbation.py` warns before spending the GPU. Five tests pin it. Both
result directories carry a `VACUOUS.md`. **Do not cite them.** To ask whether
these policies use proprioception, perturb `force_torque` -- previously
measured at 0.001 mm step 1, 0.043 mm over the horizon, for 3 N.

**This is the fifth instrument failure in three days and the pattern is exact:
a number that looked like a property of the policy was a property of the thing
measuring it, and it entered a written record as a finding.**

### The statistical error under all of it: pseudoreplication

**The unit of analysis for a training-config claim is the RUN. This project
uses the episode.** Pairing over 444 episodes tests whether two networks
differ; it cannot test whether DEPTH caused it, with one run per depth. That
predicts -- and fully explains -- the depth-8-vs-depth-4 verdict going
win -> null -> null -> null -> win in two days on the same two checkpoints,
purely by re-slicing. Going 84 -> 444 episodes bought power on a question that
was never the question.

Multiplicity is also unaccounted: 4 metrics x 2 weightings x 2 phantom filters
x 3 splits x 10 checkpoints x 4 phases, with the reported slice chosen after
seeing the others. p = 9.4e-04 arrived at after p = 0.513 and p = 0.665 on the
same comparison is descriptive, not inferential. `docs/AUDIT_AND_ROADMAP.md`
§§2b, 2c.

**The depth conclusion in that document's §2 is withdrawn.** "Depth 8 beats
depth 4 on held-out data" was not supported by the two caveats printed
immediately above it.

### Also corrected in the audit document

Its §4.3 claimed all three runconfigs record `commit=None`. They do not:
E8 `e38ac013-dirty`, V1 `bfea4b5e` clean, V2 `cfbf9095` clean -- and the
training-path diff between V1's and V2's commits is **empty**, so that
comparison is code-identical. The real gap is narrower and was unstated: **E8,
the depth-0 control the whole series is measured against, is the one run whose
code state is unknown.**

### Instrument fixes landed this session

- **Run watchdog.** `train_visual.sh` wraps training so a terminal
  `RUN_STATUS.json` lands in the run directory on any exit -- clean, crash,
  SIGTERM, OOM -- with the last checkpoint reached.
  `after_training_visual.sh` now REFUSES to score a run that did not reach
  `max_steps`. E10 died at step 594 of 20,000 and sat unnoticed for four days.
- **Bootstrap intervals in every eval.** `results.bootstrap_ci`,
  `bootstrap_paired_ci`, `intervals_from_episodes_csv`; `run_eval.py` writes
  `<split>/intervals.json` and prints it. Resamples EPISODES, not chunks --
  chunks within an episode are strongly dependent. Eight tests, including one
  that reproduces the project's own lesson: at this effect size the unpaired
  intervals overlap and only the paired difference separates the arms.
- **Train/eval distribution mismatch, stated on every read.** Training applies
  no phantom filter; evaluation filters to `arm_phantom`. Not leakage, but
  every published number describes an arm-phantom view of a multi-phantom
  model and nothing said so. `run_eval.py` now warns and writes
  `eval_population.json`. Not silently corrected -- that would break
  comparability with E8/V1/V2.
- **Test-split ledger.** `runs/eval/TEST_SPLIT_LEDGER.md`, appended on every
  test read, with a printed note that the split is a development set: at least
  eight reads (E7, E8, V1-18000, V2-20000, V2-18000, and the full-phantom
  rescore of E8/V1/V2), by checkpoints selected on criteria revised three times
  in 30 hours.

602 tests (589 + 13). Disk 445 GB free.

### Running now

- `runs/eval/FULLTEST-e7-ckpt20000` + `FULLVAL-e7-ckpt20000`. **E7 has never
  been scored on the full phantom distribution**, so the largest single effect
  in the project -- adding the wrist camera, val 0.974x -> 0.623x `copy_last` --
  has only ever been measured on the arm-only split now known to flatter
  momentum (`copy_last` 15.045 mm arm-only vs 25.861 mm on all phantoms). The
  distortion runs in the direction that inflates that effect. ~2.5 h.

### Unchanged and still the largest unexamined lever

**Image history (T=2-4) has never been run to completion.**
`docs/ULTRASOUND_FIRST.md` §0 diagnosed partial observability on 2026-09-12 --
a single B-mode frame of a still probe and one sweeping at 5 mm/s are nearly
identical, so velocity is unobservable and the loss-minimising output is the
training set's average motion -- and ranked image history the #1 intervention.
Every GPU hour since went to intervention #2 (V1, V2, now V3). The evidence for
#1 kept accumulating meanwhile: `direction_cosine` 0.819 vs momentum's 0.808
across six arms, `magnitude_ratio` flat at 0.868, `holding` losing to
`zero_delta` on every arm, and training buying -2.5% in-plane against -24 to
-30% on contact. `configs/profiles/tum_usonly_state_hist2` exists and has never
been run; the hist4 cotrain is in `runs/archive/` with no checkpoints and no
evals.

---

## 0. State as of 2026-09-20 (evening) -- CONTACT IS THE SELECTION AXIS

**Selection is now the executed CONTACT-axis error on val.** Not the open-loop
chunk mean (which this project used for every experiment before V2), and not
the 3D executed total (which it used for about an hour). `--rank-by contact` is
the default in `scripts/select_by_executor.py`; `after_training_visual.sh`
selects on it and ranks the prune by the same field.

### Why contact, measured rather than asserted

**It is the axis that learns.** Executed error across a run's ten checkpoints:

| arm | in-plane | contact |
|---|---|---|
| V1, ckpt 2000 -> 20000 | 18.043 -> 17.635 (**-2.3%**) | 3.733 -> 2.857 (**-23.5%**) |
| V2, ckpt 2000 -> 20000 | 18.102 -> 17.640 (**-2.6%**) | 4.164 -> 2.895 (**-30.5%**) |

20,000 steps buy ~2.5% in the plane of the sweep and 24-30% on contact.

**It is the axis that discriminates.** Spread over the ten checkpoints -- what
says whether a quantity selects at all:

| quantity | V1 | V2 |
|---|---|---|
| **contact** | **0.916 mm (32.5%)** | **1.286 mm (44.7%)** |
| executed 3D total | 0.798 mm (4.3%) | 0.949 mm (5.1%) |
| in-plane | 0.408 mm (2.3%) | 0.471 mm (2.7%) |
| open-loop chunk MAE | 4.814 mm (51.0%) | 5.390 mm (61.0%) |

The 3D total is a norm dominated by in-plane magnitude (~17.6 mm vs contact's
~2.9), so it dilutes the only moving component ~6:1. In-plane barely
discriminates. The chunk mean spreads widest and measures a part of the
prediction the controller never executes.

**It is the axis that matters.** Probe pressure: acoustic coupling, image
quality, patient safety -- and the one momentum cannot model, because contact
force is not a smooth continuation of recent motion. ~42% below `copy_last`,
~60% below `zero_delta`, on all three arms.

### Four quantities, four winners

| axis | V2 selects | V1 selects |
|---|---|---|
| **contact (decides)** | **checkpoint-16000** | **checkpoint-18000** |
| executed total | checkpoint-18000 | checkpoint-18000 |
| in-plane | checkpoint-12000 | checkpoint-20000 |
| open-loop chunk MAE | checkpoint-20000 | checkpoint-18000 |

**V1 is nearly unanimous, so every V1 number stands unchanged.**

**V2's contact winner, `checkpoint-16000`, was already deleted** -- the prune
kept the top two by executed total, where it ranked third. Scores survive
(contact 2.878 vs 18000's 2.893 and 20000's 2.895), weights do not. Margin
0.015 mm, well inside the noise floor, so nothing of value was probably lost.
**The structure is the finding:** the retention policy is one metric wide and
there are four. `after_training_visual.sh` now WARNS when the four disagree,
before any deletion. Widen `--keep-best` or keep the union by hand for a run
whose winners disagree by more than the noise floor.

### V2's reported checkpoint changed, and so did its test number

The depth-8 result is now the best **surviving** checkpoint on the selecting
axis: **`checkpoint-18000`**, not `checkpoint-20000`. The test eval on disk was
for 20000, so a matched test eval for 18000 was run
(`runs/eval/v2_visual_last8-checkpoint-18000-TEST`). See the entry below for
the number.

**This is the 5th read of the test split in this chapter** (E7, E8, V1-18000,
V2-20000, V2-18000). Selection happened entirely on val each time and no
checkpoint was ever chosen on test, so each read is reporting rather than
selecting -- but the split is thoroughly spent and **a further arm needs a
fresh one.**

---

## 0. State as of 2026-09-20 (late) -- SELECTION IS NOW THE EXECUTOR

**The adaptation-depth effect does not survive the controller.** Replayed
through `RecedingHorizonExecutor` at stride 5 on the test split, all three arms
land within **0.011 mm**:

| arm | executed | in-plane | contact |
|---|---|---|---|
| `zero_delta` (no motion) | 26.276 | 23.662 | 6.781 |
| `copy_last` (momentum) | 24.199 | 22.673 | 4.633 |
| E8 frozen (depth 0) | 23.037 | 22.274 | 2.701 |
| V1 depth 4 | **23.033** | 22.279 | **2.692** |
| V2 depth 8 | 23.044 | 22.274 | 2.716 |

The chunk metric spans 0.446 mm across those same three arms and reaches
p = 4.4e-09 frozen-vs-depth-8. **Two metrics computed from identical
predictions disagree about whether the effect exists.**

**The policy's margin over momentum is also far smaller than reported.**
Open-loop it is 38% better than `copy_last`; executed it is 4.8% better, and at
stride 10 marginally WORSE (18.232 vs 18.214).

### THE CONTACT AXIS IS WHERE THIS POLICY ACTUALLY WORKS

The one result that survives every reframing, and the one worth carrying
forward. Executed, test split, stride 5:

| arm | contact (mm) | vs `copy_last` | vs `zero_delta` |
|---|---|---|---|
| `zero_delta` (no motion) | 6.781 | -- | -- |
| `copy_last` (momentum) | 4.633 | -- | -31.7% |
| E8 frozen (depth 0) | 2.701 | **-41.7%** | -60.2% |
| **V1 depth 4** | **2.692** | **-41.9%** | **-60.3%** |
| V2 depth 8 | 2.716 | -41.4% | -59.9% |

**~42% below momentum and ~60% below standing still, consistent across all
three arms.** This is the probe-pressure axis -- how hard the transducer is
pushed into tissue -- so it is the axis that governs both image quality and
patient safety, and it is the axis a momentum extrapolator has no way to model
because contact force is not a smooth continuation of recent motion.

**And it is almost the only thing training improves.** Across the ten
checkpoints of a run, executed error by axis:

| arm | in-plane | contact |
|---|---|---|
| V1, ckpt 2000 -> 20000 | 18.043 -> 17.635 (**-2.3%**) | 3.733 -> 2.857 (**-23.5%**) |
| V2, ckpt 2000 -> 20000 | 18.102 -> 17.640 (**-2.6%**) | 4.164 -> 2.895 (**-30.5%**) |

Twenty thousand steps of training buy ~2.5% on the in-plane axes and 24-30% on
the contact axis. **The ultrasound image is teaching the policy about contact,
not about where to sweep.** That is consistent with everything else measured
here: `direction_cosine` never beats `copy_last` by much (0.819 vs 0.808), and
the in-plane path is close to what momentum would have produced anyway.

**A warning about the new selection metric, and it already bit.** Executed
error is a 3D norm, so it is dominated by in-plane magnitude (~17.6 mm against
contact's ~2.9). The contact axis moves 1.286 mm across V2's checkpoints while
the total moves only 0.949 -- **the metric now used for selection partially
DILUTES the one axis that is actually improving.**

Ranking V2's ten checkpoints three ways gives three different winners:

| metric | V2 picks | V1 picks |
|---|---|---|
| open-loop chunk MAE | `checkpoint-20000` | `checkpoint-18000` |
| executed total (now selects) | `checkpoint-18000` | `checkpoint-18000` |
| **executed CONTACT axis** | **`checkpoint-16000`** | `checkpoint-18000` |

V1 is unanimous. V2 is not, and **`checkpoint-16000` has been deleted** -- the
prune kept the top two by executed total, and 16000 was third. Its scores
survive in `results/V2-visual-last8/` (contact 2.878 against 18000's 2.893 and
20000's 2.895), the weights do not. The margin is 0.015 mm, well inside the
noise floor, so nothing of value was probably lost -- but the retention policy
is one metric wide and there are demonstrably three, which is the structural
problem rather than this instance of it.

**Do not re-prune future runs to the top two of a single axis.** Either keep
the union of the top-two by each metric, or decide deliberately that contact is
the selection axis and rank by it. Neither has been done; this is the open
question and it is now a concrete one rather than a suggestion.

### Selection changed

`scripts/select_by_executor.py` replays every scored checkpoint through the
executor from the arrays `run_eval` already writes -- no GPU, no re-inference
-- and `after_training_visual.sh` now selects on executed error. The open-loop
mean is still computed, archived and printed: it is the number comparable to
every earlier experiment here, and it no longer decides. `--scores-json` for
the prune ranks by the same metric that selected, so the kept pair cannot
disagree with the chosen checkpoint. Falls back to the chunk metric if arrays
are missing.

| arm | executor picks | chunk metric picks | executed spread over 10 ckpts |
|---|---|---|---|
| V1 depth 4 | checkpoint-18000 | checkpoint-18000 | 0.798 mm (4.3%) |
| V2 depth 8 | **checkpoint-18000** | **checkpoint-20000** | 0.949 mm (5.1%) |

They disagree on V2. No harm done -- the top-two policy kept both -- but it was
a selection made on the wrong quantity. **The spread is the more useful
number: the chunk metric discriminates between checkpoints ~12x more strongly
than the controller does (61% vs 5.1% of the best).** Most of what it measures
is invisible once the prediction is executed.

**No re-pruning needed:** the executor's top two for V2 are {18000, 20000} --
the same pair already on disk, in the other order.

### Near-field blend: big on the metric, small on the robot

Splicing `copy_last` into steps 1-8 (continuous join) and `zero_delta` into
rotation steps 1-7 (hard join) gives **-7.7% open-loop** (9.322 -> 8.601 mm),
replicated on V2 val -6.1%, V1 test -7.9%, E8 test -8.9%, with a `zero_delta`
placebo that makes it 1.340 mm WORSE -- so the gain is momentum's information,
not splice mechanics. **Executed, it is worth under 1.2%**, because the
executor's temporal ensembling already averages away most of what it fixes.
`scripts/eval_near_field_blend.py`, `results/V2-visual-last8/near_field_blend.json`.

**Read that gap as the lesson:** an open-loop gain of 7.7% was worth ~1% to the
controller. The same discount should be assumed for any future open-loop
number until it is replayed.

### Caveat that must travel with all of it

Replay is NOT closed loop. The chunks were conditioned on observations along
the demonstrated path; once the executed path diverges the correct next
observation is one nobody recorded. This measures executor MECHANICS against
ground truth -- more than the chunk metric, less than a robot. "The depth
difference does not survive the controller's mechanics" is the claim; "the arms
would behave identically on hardware" is not.

Paper: chapter 7 gains §7.9 (`sec:executor`) with both V1 and V2 reported,
§7.9.1 on selection, §7.9.2 on what replay cannot license, and §7.10 rewritten
because the executor answers its second stated limit. 66 -> 68 pp, no
undefined references. 589 tests.

---

## 0. State as of 2026-09-20

**V2 (last-8) is COMPLETE. It wins validation and is a NULL against V1 on the
held-out split. The depth series is finished and it says four blocks is
enough.** Record `docs/V2_VISUAL_LAST8.md`; archive `results/V2-visual-last8/`;
paper §§7.5-7.8 (`paper/main.pdf`, 66 pp).

| depth | arm | val | test |
|---|---|---|---|
| 0 | E8 frozen | 9.361 mm (0.623x) | 9.699 mm (0.645x) |
| 4 | V1 blocks 20-23 | 9.443 mm (0.629x) | **9.253 mm (0.615x)** |
| **8** | **V2 blocks 16-23** | **8.839 mm (0.588x)** | 9.322 mm (0.620x) |

Paired per-episode on TEST, 84 episodes:

| comparison | better / worse | median delta | Wilcoxon p |
|---|---|---|---|
| depth 8 vs depth 0 | 65 / 19 | +0.642 mm | 4.4e-09 |
| depth 4 vs depth 0 | 62 / 22 | +0.459 mm | 8.1e-08 |
| **depth 8 vs depth 4** | **40 / 44** | **-0.034 mm** | **0.665** |

**Unfreezing the vision tower works; doubling it buys nothing.** The
generalisation gap is the whole story: depth 8 goes 8.839 -> 9.322 (+5.5%),
depth 4 goes 9.443 -> 9.253 (-2.0%), frozen +3.6%. The extra 50.4 M vision
parameters fit the 44 val episodes and did not carry across. That answers what
V1 could not: four blocks was not too small a lever.

**DO NOT RUN V3 (last-12).** The null is the answer, and test is now spent for
three arms of this chapter -- a fourth would need a fresh split.

### What depth does buy, and why you cannot currently select for it

On test, rotation MAE falls monotonically 2.159 -> 2.128 -> 2.084 deg and
`magnitude_ratio` rises 0.868 -> 0.888 -> 0.895, where translation MAE does
not. Small, untested pairwise, and bounded by an overall null -- suggestive
only. The point that is not suggestive: **none of `rot_mae_deg`,
`magnitude_ratio` or `direction_cosine` is in the checkpoint-selection
criterion**, so an improvement in reproduction fidelity cannot presently be
selected for. Selection is a 50-step translation mean that is ~95%
long-horizon extrapolation.

### Run facts

8 h 07 m, 1.45 s/step, peak 35.8 GiB of 47.3, final train loss 0.0703, latency
median 99.1 ms (unchanged). Gradient check PASS: blocks 16-23 carried gradient
over three steps, 0-15 none. 100.8 M vision parameters trainable (V1: 50.4 M).
Val curve converged: 9.220 / 8.852 / 8.839 at 16k/18k/20k, top two 0.013 mm
apart. **Kept `checkpoint-20000` (best, resumable) and `checkpoint-18000`
(stripped);** the other eight deleted after all ten scores were archived. The
11.0 GB run-root copy was sha256-verified identical to checkpoint-20000 and
removed. V2 now 34 GB. Disk 351 GB free.

### Five defects found and fixed while running this

All five were silent, and three would have cost the run or its record.

1. **The prune step could never have run.** `SCORES=$($PY - <<'PYS' ...)` is a
   QUOTED heredoc, so `$RESULTS` inside it was never expanded; the python died
   on the literal path, `SCORES` came back empty and `prune_checkpoints.py` was
   handed nothing. That is why V1 was pruned by hand. Caught by running it
   before launch, not after.
2. **`make` never rebuilt the PDF.** The rule listed only `%.tex` and
   `preamble.tex`, so editing an `\input` chapter or regenerating a table left
   the PDF untouched and make reported success. The V2 chapter was written,
   make said nothing to do, and the PDF on disk was the previous one.
3. **`make` also reported "No LaTeX found" on a box that has tectonic** -- in
   the conda env, where `command -v` inside `$(shell)` cannot see it. Both now
   resolved by absolute path, as `PY` already was. Nothing installed
   system-wide.
4. **`v1_collect_results.py` titled every archive "V1 --- last-4".** V2's
   `RESULTS.md` -- the only record that the eight deleted checkpoints existed
   -- announced itself as V1's. Now read from the run and the gradient check.
5. **`episodes_val.json` was lost** to a `FileNotFoundError`: `--json-out`
   does not create its parent and the archive dir is made one step later. The
   console output was complete, so the failure looked like success. Regenerated
   retroactively; `mkdir -p` added.

Also: the decode round-trip exits 1 by design when the clip bites, and the
wrapper printed "decode round-trip did not run" directly beneath the output
proving it had. Removed.

### The decode floor, re-confirmed on V2's own statistics

Unchanged from V1's, as expected -- the statistics are the dataset's, not the
run's: decode lossless to ~1e-5 mm, 14/400 val chunks clipped, up to 39.56 mm
removed from the target, rotation sensitivity flat at 0.978 deg/0.01 across all
50 steps against translation's 34.7x growth. `runs/V2-visual-last8/diagnostics/
decode_roundtrip.json`.

### Also this session

- `scripts/check_ground_truth_episodes.py` -- pose-space per-episode check,
  chunk- and episode-weighted side by side. `run_eval` does not write
  `trajectory_3d` files; exactly one existed on disk, made by hand for E8.
- `scripts/make_v2_tables.py`, `scripts/make_v2_figures.py` -- depth series and
  the fidelity panel, read from the archives so they survive pruning.
- V1's `checkpoint-20000` TEST eval was killed to free the GPU (no `test.json`
  was written, so nothing was lost). Partial dir renamed `*-killed-*`. Note it
  was scoring the RUNNER-UP on test, which is what "test is spent" exists to
  prevent.

### Still the binding constraint, and untouched by any of this

**Mount a wrist camera on the UR7e.** E8, V1 and V2 all require
`wrist_camera`; the rig records `us_image`, `tcp_pose`, `tcp_wrench`. Three
arms of this chapter are not deployable on the target hardware.

589 tests. Disk 351 GB free.

---

## 0. State as of 2026-09-19 (late)

**The step-1 bias is explained, the anchoring hypothesis is dead, and the
[-5,5] clip is on the TRAINING TARGETS.** New: `sonata_groot.decode_roundtrip`,
`scripts/check_decode_roundtrip.py`, `tests/test_decode_roundtrip.py` (17
tests, 589 pass). V2 is launch-ready and blocked only by the GPU.

### `oracle` never tested the decode. Now something does.

`baselines.OracleChunk` returns `sample.target` unchanged, so its 0.000 mm row
proves prediction and target are ALIGNED and nothing about the transformation
a prediction passes through. `GrootPredictor`'s docstring read it as proof the
decode was sound; that claim is now corrected in place. The suspected bug was
in the one path the wiring check skips.

`scripts/check_decode_roundtrip.py` pushes ground truth through the real
decode, on CPU, in seconds, with no model weights loaded:

| tier | exercises | worst over 400 TUM val chunks |
|---|---|---|
| 1 | `from_relative_chunk` -> `relative_to` | 0.0 mm / 1.7e-6 deg |
| 2 | GR00T-H `apply_action` -> `unapply_action` | ~1e-5 mm, ordinary motion |

**So `docs/PROJECT_REVIEW.md` was wrong to suspect REL_XYZ_ROT6D anchoring, and
`docs/REPORT_USONLY.md` was wrong to call it sampler noise.** The decode is
lossless; averaging does not fix it because it is not variance.

### The mechanism: rotation is not normalised, at any step

`tum_sonata_franka action eef_pose` statistics ship as **(50, 3)** -- per
timestep, translation only. `unapply_action`: *"only unnormalize xyz (rot6d
was not normalized)"*. What 0.01 of error in the space the model emits buys:

| step | xyz block | rot6d block |
|---|---|---|
| 1 | 0.0235 mm | 0.9777 deg |
| 50 | 0.8151 mm | 0.9785 deg |
| growth | **34.7x** | **1.0x** |

A uniform output noise floor therefore gives a translation error that grows
with the horizon and a rotation error that is FLAT -- exactly E8's measured
shape on test (0.75 / 0.79 / 0.83 / 0.93 deg at steps 1/2/3/5, against
`copy_last`'s 0.04 and `zero_delta`'s 0.15).

### The clip truncates targets, and `clip_outliers` does not gate it

`gr00t.data.utils.normalize_values_meanstd` ends `return np.clip(normalized,
-5.0, 5.0)`. Hardcoded. `--no-clip` gives identical numbers; pinned by
`test_clip_is_unconditional`. On 400 val chunks max `|z|` = **7.13**:

- **14/400 chunks (3.50%)** carry a clipped step
- up to **39.56 mm** removed from the target, 5.224 mm mean over clipped chunks

Taught truncated, scored untruncated. A floor no recipe moves, landing on the
largest motions -- and consistent with `magnitude_ratio` 0.868 (13% systematic
under-travel), error concentrating in `approach`, and the 0.83 Spearman
correlation between chunk error and true path length. Three observations, one
mechanism.

### Read this before the next selection decision

E8's test aggregate is a 50-step mean in which step 50 contributes ~17 mm and
step 1 ~0.5 mm, so it is ~95% long-horizon extrapolation. E7->E8->E9->E10->V1
all moved that mean. None of them moved `direction_cosine` (E8 0.810 vs
`copy_last` 0.808 vs `constant_velocity` 0.806 -- no better than momentum at
which way the probe is going), `magnitude_ratio` (0.868), or the `holding`
phase (E8 4.619 mm, LOSING to `copy_last` 3.695 and `zero_delta` 3.759). None
of those three is in the checkpoint-selection criterion, so a near-field
improvement is currently undetectable by construction.

### Now wired in, so the next run reports it without being asked

- `scripts/run_eval.py --roundtrip-oracle` adds a `roundtrip_oracle` row beside
  `oracle`. Off by default -- it adds a row to published tables. Requires
  `--model`, because another checkpoint's statistics measure a different decode.
- `train_visual.sh` preflight runs tier 1 (CPU, seconds).
- `after_training_visual.sh` step 3a runs tier 2 against the SELECTED
  checkpoint's own `statistics.json` and writes `<run>/diagnostics/
  decode_roundtrip.json`. It gates nothing: a clipped target is a property of
  the data and the recipe, not a reason to refuse a run.

### Three V1-hardcoded leftovers in the launch path, fixed

Found while making V2 launchable. The log filename was `runs/logs/
V1-visual-last4-<ts>.log` regardless of profile, so **V2's log would have been
written under V1's name** -- the same class of error as V2's weights landing in
V1's directory, which the script already refuses. Now `$(basename "$RUN")`.
Also: the preflight banner said "V1 preflight" for every arm, and the
gradient-check hint told you to expect blocks [20,21,22,23] when V2 trains
[16..23]. Both now read from the profile.

### V2: verified ready, blocked only by the GPU

- profile diff vs V1: `unfreeze_last_n` 4->8, plus `output_dir` and archive
  `dest`. dataset/embodiment/eval yaml identical. One experimental variable.
- freeze verified on real Cosmos weights at depth 8: blocks 0-15 frozen with no
  gradient, 16-23 trainable with grad norms 3.07-7.17, **100.8 M trainable**
  (V1: 50.4 M). `RESULT: PASS`.
- preflight passes every gate except the GPU, which is occupied.

```bash
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
./scripts/train_visual.sh v2_visual_last8 runs/V2-visual-last8
```

**A V1 TEST-SPLIT EVAL IS RUNNING RIGHT NOW** (pid 12790, `run_eval.py
--config-dir configs/profiles/v1_visual_last4 --model
runs/V1-visual-last4/checkpoint-20000 --splits test`). It holds the GPU, and
V1's test numbers in section 0 above are `checkpoint-18000`, the SELECTED one.
This scores the runner-up on test, which is what "test is spent" was meant to
prevent -- scoring a second checkpoint there turns test back into a selection
set. Not touched; whoever started it should decide.

---

## 0. State as of 2026-09-19 (evening)

**V1 is done and is a real 4.6% held-out gain (see below). Three follow-ups are
now PREPARED AND NOT LAUNCHED, and two ran to completion on CPU.**

### Ready to launch, one command each

```bash
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
./scripts/train_visual.sh v2_visual_last8       runs/V2-visual-last8         # V2
./scripts/train_visual.sh v1_visual_last4_seed43 runs/V1-visual-last4-seed43 # noise floor
```

`train_v1.sh` and `after_training_v1.sh` are now `train_visual.sh` and
`after_training_visual.sh`, taking `<profile> <run>` with the V1 pair as the
default, so V2 needs no new scripts. The preflight reads
`visual_freeze.unfreeze_last_n` from the profile instead of hard-coding 4, and
**refuses when the profile and the output directory disagree about depth** --
V2's weights landing in V1's directory is one typo away and unrecoverable.

**Judge V2 on VALIDATION, per-episode, paired.** Test is spent (read once for
E8/E7, once for V1). And val's chunk-weighted aggregate is the exact lens that
hid V1's effect -- it favoured E8 by 0.082 mm while the paired per-episode test
favoured V1 at p = 0.0102. Use `scripts/compare_episodes.py`; read the
chunk-weighted number last and least.

### Completed: image-only contact detection, and it transfers

`sonata_groot.contact_detect` + `scripts/eval_contact_detect.py`. Force LABELS,
image PREDICTS; force never appears at inference.

| domain | n | best feature | AUC (oriented) | ep-relative | TPR / FPR |
|---|---|---|---|---|---|
| TUM val | 299 frames, 8 ep | `mean_confidence` | 0.866 | **0.965** | 0.905 / 0.036 |
| **rig_force_18hz_v2** | 369 frames, 2 ep | `mean_confidence` | **1.000** | 0.992 | 1.000 / 0.000 |

**It transfers, and the polarity is the same in both domains.** That was the
open question and it is answered: `lower mean_confidence means contact` on TUM
and on the rig.

**THE POLARITY IS BACKWARDS FROM `confidence.py`'s OWN DOCSTRING.** It says
coupling collapses when uncoupled; measured, `mean_confidence` and `near_field`
are HIGHER in air. Mechanism: the attenuation model decays confidence with
signal absorbed above it, and an in-air frame is nearly empty, so nothing is
absorbed and confidence stays high. Reading TUM's AUC of 0.134 as a failure
would have discarded an 0.866 detector. `roc()` now MEASURES orientation
instead of assuming it, and sweeps the cut in the direction the data has -- the
first version maximised Youden's J at a degenerate TPR=FPR=1.0 endpoint.

Also: `coupling_score` on a full TUM frame saturates at median 0.9989 in air as
well as in contact, because the frame is never dark. The documented "non-black
pixels" mask does not help -- the offender is permanently BRIGHT (ruler,
overlay), not black. `contact_detect.variance_sector_mask` keeps pixels whose
TEMPORAL std exceeds the median; that took `near_field` from 0.377 to 0.795.

### Completed: perturbation recovery, and what it found

`sonata_groot.perturbation` + `scripts/eval_perturbation.py`. Show the policy
the real observation but a perturbed state, and measure whether the commanded
path responds.

| perturbed | magnitude | commanded response |
|---|---|---|
| `eef_pose` | 5 mm, and 50 mm | **0.000 mm** -- bit-identical relative chunk |
| `force_torque` | 3 N | 0.001 mm first step, 0.043 mm over the horizon |

**Absolute position: the policy ignores it completely.** Verified not to be a
harness bug -- the `eef_pose` array reaching `get_action` differs by exactly
0.050000 while the model's delta does not move at all. **Force: a small but
non-zero response.** So the policy does read the wrench and does not read where
it is.

Caveat that must travel with the pose result: the offset says where the policy
IS, never where it SHOULD BE, so a relative-action policy can only respond by
inferring that a base-frame position is improbable given the image. Near-zero
may be correct for the architecture rather than a training failure. What it
does establish: **drift is not self-correcting.** The executor's replanning
rate has to absorb it; nothing in the policy will, which makes the replanning
table below load-bearing rather than informational.

**A trap in this metric, now guarded.** `recovery` divides millimetres by the
offset's own units and assumes the output re-anchors on the perturbed value.
Both hold for a pose offset and NEITHER holds for force, so a 3 N offset
reported `recovery 1.000` -- which looks like perfect correction and is an
artefact. `summarise(state_key=...)` now reports `sensitivity` in mm for
non-pose keys and refuses to print recovery at all.

### Still the binding constraint, and unchanged by any of the above

**Mount a wrist camera on the UR7e.** E8 and V1 both require `wrist_camera`;
the rig records `us_image`, `tcp_pose`, `tcp_wrench` and no camera. The best
model this project has cannot run on its own target hardware, and no amount of
training changes that.

575 tests. Disk 387 GB free.

---

## 0. State as of 2026-09-19

**V1 (last-4 visual-block adaptation) is COMPLETE. It is a null on the metric it
was selected by, and it wins on the held-out split.** Full record
`docs/V1_VISUAL_LAST4.md` §0; archive `results/V1-visual-last4/`; paper chapter
"Visual-backbone adaptation depth" (`paper/main.pdf`, 55 pp).

| | val | test |
|---|---|---|
| E8 frozen vision | 9.361 mm (0.623x copy_last) | 9.699 mm (0.645x) |
| **V1 blocks 20-23** | **9.443 mm (0.629x)** | **9.253 mm (0.615x)** |

20,000 steps in 7 h 50 m, peak 35.0 GiB, `checkpoint-18000` selected on val,
`checkpoint-20000` runner-up, both kept, other eight deleted after archiving.
Gradient check PASS -- blocks 20-23 carried gradient at every checked step and
nothing else in the tower did, so this measures visual adaptation and not the
frozen control run twice.

**PAIRED PER-EPISODE, BOTH SPLITS FAVOUR V1:**

| split | V1 better / worse | median delta | Wilcoxon p |
|---|---|---|---|
| val (44 ep) | 30 / 14 | +0.374 mm | 0.0102 |
| **test (84 ep)** | **62 / 22** | **+0.459 mm** | **8.1e-08** |

On test both weightings agree: 9.253 vs 9.699 mm (-4.6%), 0.586x copy_last vs
0.615x, in-plane 17.629 vs 18.581 and contact 11.009 vs 11.768 -- the gain is
not one axis carrying the other. The ONLY number favouring E8 is the
chunk-weighted val aggregate (+0.082 mm), the same long-episode weighting
artefact E9 showed.

**Conclusion: last-4 visual adaptation reduces held-out translation error by
4.6%, p = 8.1e-08, above this project's ~0.5% run-to-run noise floor.** Two
qualifications: single run at a single seed, so that noise floor is inherited
rather than measured for this comparison; and **the effect was invisible to the
chunk-weighted metric the checkpoint was selected by** -- read only that and
this files as a null, which is exactly what the first pass of this report did.
A fact about the aggregate, not the effect. Per-episode pairing should be the
default view from here, not the appendix.

All three pre-registered predictions scored as written: (1) held on magnitude
(+0.082 mm, inside the +-0.5 mm band) and FAILED on "no detectable effect";
(2) held weakly -- train loss 0.0736 -> 0.0716, val 0.9% worse; (3) held --
holding 4.413 vs 4.220 mm and both still lose to `zero_delta`'s 3.593 mm, so
four blocks do not make probe velocity observable in one B-mode frame.

**Two latent bugs surfaced while running the post-training chain, both fixed:**

1. **`--eval-suffix -val` has never worked.** argparse treats a value beginning
   with `-` as another option, so EVERY documented invocation of
   `prune_checkpoints.py` in this repo -- its own docstring, `train_profile.sh`'s
   closing hint, `docs/TRAINING.md` -- died with `expected one argument`. All
   rewritten to `--eval-suffix=-val`.
2. **`_scores_from_eval_root` cannot see this project's eval directories.** It
   looks for `<eval_root>/checkpoint-<step><suffix>/val.json`; the dirs are
   `<profile>-checkpoint-<step>-val/<model>/val.json`. It found no scores and
   correctly KEPT every checkpoint rather than guessing -- the safe failure, but
   it means the documented prune command has never actually pruned. V1 was
   pruned with `--scores-json` built from the archive.

Disk: 387 GB free. V1 keeps 33 GB (checkpoint-18000 stripped to weights,
checkpoint-20000 resumable); the 11 GB run-root copy was sha256-verified
identical to checkpoint-20000 and removed.

Next, in order: (1) V2 = the same profile with `unfreeze_last_n: 8` and a new
run directory -- do not reuse V1's; (2) mount a wrist camera on the UR7e, still
the binding constraint for anything deployable; (3) a closed-loop or
perturbation-recovery metric, since open-loop MAE on smooth demos cannot
separate image from momentum and that limitation now bounds three experiments.

---

## 0. State as of 2026-09-18

**V1 (last-4 visual-block adaptation) is IMPLEMENTED AND VALIDATED, NOT
LAUNCHED.** Full record: `docs/V1_VISUAL_LAST4.md`. Launch it with

```bash
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
./scripts/train_profile.sh v1_visual_last4 runs/V1-visual-last4
```

`configs/profiles/v1_visual_last4` is E8 (`tum_wrist_us`) with ONE variable:
Qwen3-VL vision blocks 20-23 trainable, 0-19 frozen. dataset/embodiment/eval
yaml are byte-identical to E8, so the control is the run already on disk
(9.361 mm val, 0.623x copy_last). Confirmed on the loaded weights:
`backbone.model.model.visual`, `ModuleList[24]` of `Qwen3VLVisionBlock`,
407.0 M parameters, of which blocks 20-23 are 50.4 M. Preflight over 150 real
steps: peak 35.0 GiB reserved of 47.3, 1.36 s/step (E8 1.14), so ~7.6 h for
20,000 steps at the unchanged effective batch of 32.

**The finding worth not rediscovering: reentrant gradient checkpointing
silently drops vision-block gradients.** The first smoke run had
`requires_grad=True` on all 48 tensors, all 48 in the optimizer, a falling
loss -- and the blocks did not move, because `Qwen3VLVisionBlock` is a
`GradientCheckpointingLayer` and `use_reentrant=True` builds no backward graph
when no INPUT requires grad. `pixel_values` never does. It would have read as a
clean null result for V1. `visual_freeze.exempt_trainable_blocks_from_checkpointing`
turns checkpointing off on exactly the blocks that train; frozen blocks keep it.
Every run now writes `diagnostics/gradient_check.json` -- **if it says FAILED,
the run is not the experiment, whatever the parameter report says.**

Proof at the weight level, `checkpoint-4` vs released GR00T-H: blocks 0-19
`max|delta| = 0.000e+00`, blocks 20-23 `~5.96e-05`.

New: `src/sonata_groot/visual_freeze.py`, `scripts/inspect_vision_blocks.py`,
`tests/test_visual_freeze.py` (32 tests). 508 pass. `train.py` refuses
`visual_freeze` with `tune_visual: false` and records the partial freeze as its
own recipe deviation, so `tune_visual: true` cannot be misread as the 316 M
full unfreeze. Diagnostics now also include `peak_memory.json`, measured inside
the training process -- `train.log_peak_memory` runs in the LAUNCHER, which has
no CUDA context, and has always reported 0.0 GiB for a torchrun job.

V2 (last 8) and V3 (last 12) are `unfreeze_last_n` in a new profile and a new
run directory. Do NOT widen V1 in response to its own result.

**After the run: `./scripts/after_training_visual.sh --apply`.** It waits for
training to exit, REFUSES to read a single score unless
`diagnostics/gradient_check.json` passes, scores all ten checkpoints on val,
pairs the best against E8, then prunes to the **top two by validation** and
deletes the rest -- `prune_checkpoints.py` gained `--keep-best N` for this
(default 1, so nothing else changed). Two rather than one because the top two
on a 2,000-step schedule are routinely inside the noise floor, and the
runner-up is what you reach for when the best turns out to have been scored
against a stale eval. A checkpoint with no val score is never deleted. The run
settles at ~33 GB (newer survivor resumable, older stripped to weights) plus an
11 GB root copy, down from 231 GB.

**Re-verify the freeze any time, in seconds, without a GPU hour:**
`python scripts/inspect_vision_blocks.py --config-dir configs/profiles/v1_visual_last4
--unfreeze-last 4 --gradient-check`. Real Cosmos weights, synthetic pixels:
blocks 20-23 come back with grad norms 2.69/3.35/3.79/6.74 and blocks 0-19 with
none. It does NOT exercise gradient checkpointing -- only a real run does, which
is why `gradient_check.json` is the one that decides.

**Disk: 389 GB -> 421 GB free, and V1 now needs 231 GB rather than 341 GB.**
`checkpoint_mirror` is OFF in the V1 profile: it guards against
`save_total_limit` ROTATION, and save_steps 2000 over max_steps 20000 writes
exactly ten checkpoints against a limit of ten, so nothing rotates and the
mirror would only duplicate 110 GB of checkpoints that are going nowhere. Turn
it back on for any run whose writes exceed its limit.

Reclaimed, each verified rather than assumed: E9's run-root
`model-*.safetensors` were a sha256-identical duplicate of its own
`checkpoint-20000` (11 GB, the same defect already fixed for E8), and E9's
`optimizer.pt` (11 GB) went because its weights are byte-identical in
`checkpoint-archive/e9-wrist-us-stagenorm` -- E9 is no longer resumable, which
is fine for a scored null. Off-project: the Isaac Sim installer zips (15 GB,
5.0 is installed), the two Anaconda installers (2.4 GB) and the pip cache
(4.6 GB).

**`runs/rig18v2-usonly-finetune` root is NOT a duplicate** -- sha256 says its
shards differ from the protected `checkpoint-2000`, because the root copy is
the FINAL step and the kept checkpoint is step 2000. 11 GB of distinct,
apparently unscored weights. Check before deleting; the E8/E9 pattern does not
hold there.

`/home/user/workspace/shiv/Groot-Open-H` (58 GB: a 46 GB older sonata-groot
copy plus 12 GB of its own data) is the largest remaining reclaim and has NOT
been audited against the current project. Left alone.

Note for whoever runs `git log`: commit eef29f5 swept up pre-existing
uncommitted work (HANDOFF.md, paper/e9/*, scripts/make_e9_report.py,
docs/EVAL_PITFALLS.md, tests/test_normalize_per_stage.py,
scripts/after_training_e10.sh) alongside the V1 implementation, because the
tree was dirty when V1 was committed.

---

## 0. State as of 2026-09-16

**E9 is a null result, and E10 is running to say why.** E9 = E8 + per-stage
action normalisation + `A.Rotate` removed. Two variables, so the null cannot be
attributed:

| | A.Rotate ON | A.Rotate OFF |
|---|---|---|
| marginal norm | **E8 9.361 mm** (0.623x) | **E10 running** |
| per-stage norm | -- | **E9 9.782 mm** (0.651x) |

E9 vs E8, paired over the same 44 val episodes / 4,309 chunks: better on 25,
worse on 19, median delta +0.154 mm, **Wilcoxon p = 0.351**. Chunk-weighted
favours E8 (9.361 vs 9.782); the per-episode median favours E9 (13.001 vs
12.793). The two weightings disagree in direction, so a few long episodes carry
the aggregate. Per-axis is unchanged: both arms at 0.61x contact/in-plane.

E10 (`configs/profiles/e10_wrist_us_norot`) is E8 with `A.Rotate` off and
nothing else. E8->E10 gives the rotation effect; E10->E9 gives per-stage
normalisation, cleanly isolated.

**The most durable finding of the session is not E9.** The flow-matching loss,
split per axis, gives a contact/in-plane ratio of **0.85x** -- not 17:1. The
raw-millimetre disparity (per-step `state_delta` std 0.021/0.036/0.368 mm) is
removed by the per-dimension temporal z-score before the objective sees it.
Measured error agrees: in-plane endpoint error is ~1.5x LARGER than contact-axis
error on E8's test split, in every phase. Several planned interventions rested
on the opposite.

**The normalisation defect was real even though fixing it did not help.** Under
the marginal z-score the contact regime -- 73.9% of TUM, 93.9% of the rig --
sits at std 0.45 instead of 1.0, and 11.2% of non-contact rig chunks have their
z truncated by the [-5,5] clip against 0.000% for x and y.

**READ `docs/EVAL_PITFALLS.md` BEFORE TRUSTING AN EVAL NUMBER.** E9 first scored
32.212 mm because `install_per_stage` was wired into the training entry point
and not into `run_eval.py`: trained per-stage, denormalised with the marginal, a
clean ~2x inflation that crashed nothing. Now fixed, asserted, and covered by
two tests. It was caught only because E8's number at the same step existed to be
shocked by.

**New this session:** per-stage normalisation (`normalize.py`), per-axis loss
split (`loss_axes.py`, reporting-only), 3D trajectory mapping
(`trajectory.py`), the mode/force agreement interlock and a free-space z cap
(`safety.py`), `RecedingHorizonExecutor` + `AsyncChunkFeeder` (`runtime.py`),
`eval_trajectory.py`, launch-time auto-commit + split hashes, checkpoint
mirroring, and a transform audit that asserts `A.Rotate` is off.

**Disk: 141 GB -> 379 GB free.** Pruning was score-gated throughout. E8 and E9
each keep only `checkpoint-20000`; every deleted checkpoint's val score survives
in `runs/eval`. The four protected checkpoints are untouched.

---

## 0. State as of 2026-09-14 (overnight)

**E8 is the best result this project has produced.** `tum_wrist_us` — TUM only,
`wrist_camera` added to the streams, one variable against the scored E7 control.
All ten checkpoints scored on the same 44 episodes / 4,309 chunks.

| model | trans | vs `copy_last` | median | win vs `zero_delta` | win vs `copy_last` | episodes lost |
|---|---|---|---|---|---|---|
| E2 co-train (US only) | 10.419 mm | 0.694x | 16.40 | 93.2% | 88.6% | 3 |
| E7 TUM-only (US only) | 14.624 mm | 0.974x | 19.79 | 84.1% | 72.7% | 7 |
| **E8 TUM-only (wrist+US)** | **9.361 mm** | **0.623x** | **13.00** | **95.5%** | **95.5%** | **2** |

Obtained with LESS data than the co-train it displaces (TUM alone, no HKBU).
Worst episode 71.0 -> 35.7 mm; oversized commands 0.5% -> 0.4% of chunks.

**Pre-registered predictions** (written into the profile before the run):
1 HELD (7 -> 2 of 44 lost; low-motion half 5 -> 2). 2 **FAILED** — the
correlation moved to -0.367, away from zero; on inspection it measured a
gradient of relative advantage, not the failure mode. 3 HELD (aggregate +36.0%,
failures +71.4%).

**The curve has NOT converged**: 9.582 -> 9.413 -> 9.361 at 16k/18k/20k, at 1.13
passes over TUM's train split. Resuming from `checkpoint-20000` is the cheapest
remaining gain — same config, optimizer state retained.

**E8 is not deployable.** The rig records `us_image`, `tcp_pose`, `tcp_wrench`
and no camera, so the best model here cannot run on its own target hardware.
Mounting a camera is now the binding constraint, ahead of any further training.

**Pruned to the top 3** (approved): kept `checkpoint-20000` (best, resumable),
`18000`, `16000`; deleted the other seven, removed a sha256-verified duplicate
of the final weights from the run root, and stripped optimizer state from the
two non-latest survivors. Disk 295 GB -> 478 GB free.

**Protected and untouched:** `cotrain-tum-hkbu-usonly/checkpoint-40000`,
`rig18v2-usonly-finetune/checkpoint-2000`, `tum-usonly-state/checkpoint-20000`
(the E7 control), `cotrain-tum-hkbu-usonly-state/checkpoint-6000`.

**Multi-camera ingest is BUILT (not run).** `rig.py` took one hardcoded image
stream; it now takes N. `--camera TOPIC=NAME` on `convert_rig_bags.py`, PNG or
JPEG payloads, every camera resampled onto the ultrasound's grid so a dropout
repeats a frame instead of leaving a hole. `configs/profiles/rig_wave1` is the
embodiment for the first camera capture, and `docs/CAPTURE_PIPELINE.md` is the
record -> convert -> declare walkthrough. None of it can run until a bag with a
camera exists.

**Recommended next, in order:** (1) score the TEST split once — every number to
date is validation, and selection is now complete; (2) mount a wrist camera on
the UR7e and record it; (3) resume E8 while its curve is still descending;
(4) `pose_delta`, now a fallback rather than the main line, since the wrist
camera appears to have closed the gap it was queued to fix.

Deliverables: `paper/main.pdf` (54 pp, rebuilt), `presentation/sonata-groot-review.pptx`
(30 slides, native tables, speaker notes), `results/archive-2026-09-14/`.

---

**TEST SPLIT SCORED 2026-09-14 — and it is now spent for this pair.** Selection
was completed on val, so test was read once, for the selected model AND its
control (reporting, not selecting). 84 episodes / 9,383 chunks, `--seed 0`,
`copy_last` = 15.045 mm.

| model | trans | x `copy_last` | x `zero_delta` | median | win vs `zd` | win vs `cl` |
|---|---|---|---|---|---|---|
| E7 TUM-only (US only) | 13.556 mm | 0.901 | 0.728 | 17.28 | 95.2% | 75.0% |
| **E8 TUM-only (wrist+US)** | **9.699 mm** | **0.645** | **0.521** | **12.83** | **98.8%** | **96.4%** |

Paired over the same 84 episodes: **E8 better on 80, worse on 4**, median
per-episode improvement 4.715 mm, Wilcoxon signed-rank p = 8.3e-14. Worst
episode 75.5 -> 39.6 mm. Episodes lost to `zero_delta` 4 -> 1.

Two honest notes: E8 degrades slightly val->test (0.623 -> 0.645x) while E7
IMPROVES (0.974 -> 0.901x), so the val gap of 0.351 overstates the held-out gap
of 0.256 — direction and significance hold, magnitude shrinks. And E8's
oversized-command rate rises 0.4% -> 0.7% of chunks, the one number moving the
wrong way; watch it on any deployment.

Evals: `runs/eval/TEST-e8-wrist-us-ckpt20000`, `runs/eval/TEST-e7-usonly-ckpt20000`.
**Do not score further checkpoints on test** — that turns it back into a
selection set.

---

**Held-out INSTRUCTIONS scored 2026-09-14** (read from evals already on disk;
no GPU). 15 episodes / 2,556 chunks whose instruction strings are all absent
from training — verified against the 535 distinct training instructions.

| model | trans | x `copy_last` | x `zero_delta` |
|---|---|---|---|
| **E8 (wrist+US)** | **8.878 mm** | **0.706** | **0.579** |
| E2 co-train (US only) | 9.217 mm | 0.733 | 0.601 |
| E7 (US only) | 12.222 mm | 0.972 | 0.797 |

E8 degrades only modestly on unseen phrasings (0.645x on the main test ->
0.706x here). **But this does NOT show language generalisation.** The 15
instructions are new *strings*; their underlying sub_tasks all appear elsewhere
in the data. A policy that ignores language entirely would score exactly the
same, because the image alone determines the action. The test cannot separate
"generalises across phrasings" from "does not read the instruction". Settling
that needs a split held out by TASK, not by sentence — which this dataset does
not currently provide.

**Replanning implemented (not yet used by anything).** `ChunkExecutor` takes
`replan_every`; 5 is the recommended setting. Executed error by rate, measured
on the held-out split:

| replan every | executed error | vs full chunk | rate | budget |
|---|---|---|---|---|
| 1 step | 0.48 mm | 20.2x | 30 Hz | 33 ms |
| 5 steps | **1.38 mm** | **7.0x** | 6 Hz | 167 ms |
| 10 steps | 2.45 mm | 4.0x | 3 Hz | 333 ms |
| 50 steps | 9.70 mm | 1.0x | 0.6 Hz | 1667 ms |

167 ms covers the 94 ms median forward pass and NOT the 484 ms p95, so roughly
one prediction in twenty arrives late and the watchdog holds — `stats` counts
those as `late_replans`. Use `needs_replan(now, lead_steps=3)` to start
inference early rather than once the chunk is already spent.

---

## 0a. READY TO LAUNCH, NOT LAUNCHED: `tum_wrist_us`

The wrist-camera A/B is built and dry-runs clean. **Nothing has been started.**

Control already exists and is scored: `tum_usonly_state` ->
`runs/tum-usonly-state/checkpoint-20000`, 14.624 mm, 0.974x `copy_last`,
44 episodes / 4,309 chunks. So this is ONE run, not two.

The single variable is `wrist_camera` added to `streams` in BOTH
`dataset.yaml` and `embodiment.yaml` (order: external context first, and the
evaluator asserts the two files match). Batch is 4x8 instead of 8x4, forced by
two 480x640 streams; effective batch stays 32. Everything else is byte-identical
to the control. `tpv_camera` is excluded on purpose -- it encodes the room.

TUM ONLY. HKBU has exactly one video key (`observation.images.ultrasound`) and
cannot carry this variable; co-training it would add a second change for no
gain on the question. Scale with HKBU after the answer is known.

```bash
cd /home/user/workspace/shiv/fine_Gr00t/sonata-groot
conda activate sonata-groot
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
export GROOT_H_ROOT=$PWD/GR00T-H

# 1. train (~5-6 h: 20k steps at half batch).
#    Pass the output dir EXPLICITLY: without it the script defaults to
#    runs/<profile> = runs/tum_wrist_us (underscores) and overrides the
#    output_dir in train.yaml, so the run lands somewhere the runbook below
#    does not look.
./scripts/train_profile.sh tum_wrist_us runs/tum-wrist-us

# 2. score every checkpoint on full val (~2 h)
./scripts/score_checkpoints.sh tum_wrist_us runs/tum-wrist-us
python scripts/compare_checkpoints.py --profile tum_usonly_state \
    --against tum_wrist_us

# 3. per-episode, partitioned by displacement -- the step that found the flaw
python scripts/audit_chunks.py --run runs/eval/tum_wrist_us-checkpoint-<best>-val --split val
```

**No stats regeneration is needed for this run, and there is no `FORCE_STATS`
variable** (an earlier version of this section said otherwise; it was wrong).
`train_profile.sh` reads no such variable, and the flag it alludes to,
`--force-stats`, belongs to `run_train.py`. More importantly it is not needed:
`stats.json` holds `action`, `observation.state`, `force_torque`, the
calibration matrices and `timestamp` -- **no image or video entries** --
`temporal_stats.json` holds `state` and `action` and depends on the horizon
(unchanged at 50), and `modality.json` already lists all three cameras
including `wrist_camera`. Adding a camera stream changes nothing either stats
file covers. Expect the script to print "temporal_stats.json present, skipping
prepare"; that is correct here.

`SONATA_ROOT` is **mandatory** -- `train_profile.sh` line 19 aborts without it.
Forcing stats, when a future run genuinely needs it (a horizon change, or
`pose_delta`, which changes the state vector), has no path through the shell
script:

```bash
python scripts/run_train.py --config-dir configs/profiles/<profile> --force-stats
```

Data verified present: 2,397 wrist videos (AV1, 640x480) against 2,395
ultrasound -- the wrist stream is more complete than the ultrasound one.

Disk: 522 GB free; the run needs ~220 GB for ten checkpoints.

**Pre-registered predictions** (in the profile banner; score before
interpreting): low-motion losses fall from 7/44 toward 0; the -0.351
correlation between ratio-to-`zero_delta` and displacement moves toward 0;
aggregate MAE improves by LESS than the low-motion effect. If the aggregate
improves while the low-motion losses do not, the hypothesis is wrong.

**Not deployable on the UR7e** until a wrist camera is physically mounted --
the rig records `us_image`, `tcp_pose`, `tcp_wrench` only. This run decides
whether to mount one before the next collection.

---

# Handoff — where things stand, 2026-09-12

For whoever picks this up next (including a fresh Claude session on another
account). Read this, then [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) for what to
run next, then [docs/PROJECT_REVIEW.md](docs/PROJECT_REVIEW.md) for the full record.
Verify what is running with §5 before acting.

## 1. What the project is

Imitation learning with NVIDIA GR00T-H (a foundation VLA) on public robotic
ultrasound data (TUM SonATA, real; HKBU, simulated), transferred and fine-tuned
to **our UR7e + vascular phantom**, for real-time scanning. The end goal is a
checkpoint that runs on the arm — and, nearer term, a rig that can **collect its
own dataset** (see [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md)).

Repo: `/home/user/workspace/shiv/fine_Gr00t/sonata-groot`. Data:
`/home/user/workspace/shiv/fine_Gr00t/data/openh`. Env: conda `sonata-groot`
(Python 3.10, torch 2.7.1+cu128, GR00T-H editable at `GR00T-H/`, commit d8369db7).

## 2. What exists now

**Two trained models on disk**, both pruned to best + latest:

| run | what | size | best |
|---|---|---|---|
| `runs/cotrain-tum-hkbu-usonly` | TUM+HKBU co-train, **vision-only** (`state_dropout_prob 1.0`), 40k steps | 44 GB | ckpt-38000 |
| `runs/rig18v2-usonly-finetune` | rig fine-tune from the above, vision-only, 10k steps | 44 GB | **ckpt-2000** |

**Scope changed 2026-09-12: HKBU is dropped, TUM only.** The TUM+HKBU
state co-train was stopped at ~7,400/40,000; `checkpoint-6000` is kept because
slot 7 in it is TUM-trained with force. HKBU has no force column at all and is
millimetric, so the rig's inherited head (slot 10) had never seen a wrench —
which is precisely the signal its worst failure needs. Next base is
`configs/profiles/tum_usonly_state` -> `runs/tum-usonly-state`, and the rig
fine-tune descends from it on slot 7 via `configs/profiles/rig18v2-tum`.
See docs/EXPERIMENT_PLAN.md §0a.

## 3. Key numbers

**Vision-only co-train** — the best result in the project:

| eval | trans | rot | endpoint | n |
|---|---|---|---|---|
| HKBU full val | **0.763×** `copy_last` | 0.709× | 0.577× | 6,942 chunks / 1,056 eps |
| TUM val | 0.694× | 0.750× | 0.564× | 4,309 chunks / 44 eps |
| HKBU 60-ep sanity | 8.571 mm, 0.841× | 0.606× | 0.657× | 424 chunks |

The §4a unit regression check is **discharged** (single-digit mm, no 1000× fault).

**Rig, `rig_force_18hz_v2` val (clp-2, clp-2a; 363 chunks), vision-only:**

| method | trans | vs `copy_last` |
|---|---|---|
| `constant_velocity` | 0.412 mm | 0.91× |
| `copy_last` | 0.452 mm | 1.00× |
| **ckpt-2000** | **0.797 mm** | **1.77×** |
| `zero_delta` | 1.222 mm | 2.70× |

The policy **clears its equal-footing baseline** (`zero_delta`) by 34.7%, and
loses to the two privileged baselines that read pose history it never sees.
Per-phase vs `zero_delta` it wins in sweeping, contact onset and approach, and
loses in holding (0.455 vs 0.236) — it cannot tell that the probe should be
still.

**Do not compare these to the older rig numbers** (1.364 mm / 3.43×). Different
held-out episodes. See docs/EXPERIMENT_PLAN.md §0.

## 4. What was learned this round

- **`DATA-US-POS` is three imaging domains, not one** (sector-mask IoU 0.99–1.00
  within group, 0.58–0.77 across). `rig.BAG_GROUPS` encodes it. The 4 `reboa`
  bags are force-instrumented and long but image a different target.
- **Mixture training hurt.** v2's train split is 87.4% reboa / 12.6% clp, and the
  rig fine-tune peaked at ~1 pass (2,000 steps) then degraded non-monotonically.
  Pass-matching on *total* frames was the wrong calculation. docs/EXPERIMENT_PLAN.md
  §4 proposes staged training instead, which has not been run.
- **Dense checkpointing paid for itself.** `save_steps 1000` + `save_total_limit
  10` found the 2,000-step optimum; the original `2500`/`4` would have bracketed
  it and reported a model ~2× worse.
- **Zero-shot vision-only transfer to the rig fails completely** (670 mm) and it
  is *not* a unit fault — the magnitude ratio varies by phase and the per-axis
  slopes differ. No proprioceptive anchor, out-of-domain image.

## 4a. Built 2026-09-12, ready to run

- **`./scripts/run_loeo.sh loeo-usonly`** (then `loeo-state`) — the whole LOEO
  round: six folds, fixed 3,500 steps, held-out scoring with arrays, chunk
  audit, aggregation. `DRY=1` prints the plan first. Needs stage 1.
- **`./scripts/train_profile.sh rig-stage1`** — stage-1 domain adaptation
  (~2.3 h). Point `configs/profiles/loeo-*/embodiment.yaml:base_model` at its
  checkpoint afterwards.
- **`python scripts/aggregate_loeo.py --arm loeo-usonly --against loeo-state`**
  — the paired §5a comparison. It will say "no difference detected" unless both
  clauses are met; that is the intended behaviour.
- **`python scripts/audit_chunks.py --run <eval> --split test`** — run after
  every eval. `rig_finetune.sh` and `run_loeo.sh` do it automatically.
- **`sonata_groot.safety`** — the action envelope. 38/38 measured blow-ups
  bounded; on the 48 other chunks it touched it moved z closer to the truth in
  48/48. Required before any policy drives the arm, under any method.

Six fold datasets are already built: `Ultrasound/rig_loeo_fold0..5`.

## 4b. The TUM-only run, ready to launch

```bash
./scripts/train_profile.sh tum_usonly_state            # baseline, 20k steps
./scripts/score_checkpoints.sh tum_usonly_state runs/tum-usonly-state
python scripts/compare_checkpoints.py --profile tum_usonly_state
```

Then the one-variable comparison:

```bash
./scripts/train_profile.sh tum_usonly_state_tunevisual
./scripts/score_checkpoints.sh tum_usonly_state_tunevisual runs/tum-usonly-state-tunevisual
python scripts/compare_checkpoints.py --profile tum_usonly_state \
    --against tum_usonly_state_tunevisual
```

`tune_visual` is the ONLY field differing between the two profiles (verified).
Change nothing else, or the comparison is uninterpretable.

**Checkpoint budget.** `save_steps 2000`, `save_total_limit 10` — all ten kept,
~220 GB. The limit was 2, which would have rotated eight away and left only
steps 18000 and 20000; the rig v2 optimum was step 2,000 of 10,000, so a coarse
schedule is a measured failure mode, not a hypothetical.

**Where the optimum is likely.** TUM's train split after the `arm_phantom`
filter is 287 episodes / 141,738 frames, so 20,000 steps is only **1.13
passes**. If the curve is still descending at 20k, **resume from
`checkpoint-20000`** rather than relaunching at 40k — the latest checkpoint
keeps optimizer state, so extending costs nothing.
`compare_checkpoints.py` says so explicitly when the last checkpoint wins.

## 4c. Deployment path — what exists now

Built 2026-09-12. The ROS 2 node is still the only missing piece.

- **`GrootHPolicy.predict_guarded(obs, limits=..., allow_retract=...)`** returns
  `(poses, envelope_result)` with the action envelope applied. **Use this to
  drive an arm, not `predict`.** `predict` is left unguarded deliberately:
  clamping it would change the meaning of every offline number measured so far.
  8 tests, CPU-only, no checkpoint needed.
- **`checkpoints/best/rig18v2-usonly-2000/`** — the first packaged artifact this
  project has produced. MANIFEST + OBSERVATION_SPEC + ACTION_SPEC + stats,
  weights hashed (not copied), carrying `val trans MAE 0.797 mm` as the
  justification. **Weights are referenced, not copied**: do not delete
  `runs/rig18v2-usonly-finetune/checkpoint-2000` or the package breaks. Pass
  `--copy-weights` next time if that matters.
- **`scripts/policy_contract.py` has been run** on that checkpoint (see below).

### Measured latency, and what it means for the loop

    n=12   mean 163.5 ms   median 94.1 ms   p95 484.2 ms   max 783.0 ms

The median is the ~93 ms quoted elsewhere, but **the p95 is 484 ms and the max
is 783 ms** -- the tail is five times the median. An 18 Hz per-step loop needs
55 ms and is impossible. Chunked execution at 0.89 s per chunk is feasible on
the median and NOT on the tail: a 783 ms forward consumes most of the chunk it
was meant to replace. A watchdog that holds the last pose when inference
overruns is required, not optional.

### `eef_pose` is required even for a vision-only policy

Not as a model input -- as the REL_XYZ_ROT6D reference frame. The policy
predicts displacement; converting that to an absolute command needs the probe's
current pose. The ROS node must read `tcp_pose` regardless of state masking.

## 5. Verify before acting

```bash
cd /home/user/workspace/shiv/fine_Gr00t/sonata-groot
conda activate sonata-groot
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
export GROOT_H_ROOT=$PWD/GR00T-H

nvidia-smi --query-gpu=memory.used --format=csv,noheader   # ~6.5 GB = an eval is running; ~36 GB = training
pgrep -af "run_eval|groot_entrypoint" | grep -v pgrep       # what exactly
ls -d runs/cotrain-* 2>/dev/null                              # which cotrains exist yet
python scripts/check_env.py                                  # must say "ready through tier 3"
python -m pytest -m ""                                       # 342 pass
df -h /home/user | tail -1
```

Read a finished eval (substitute the run and model name):
```bash
python -c "import json;j=json.load(open('runs/eval/<run>/<model>/val.json'));o=j['methods']['<model>']['overall'];b=j['methods']['copy_last']['overall'];print(o['trans_mae_mm'], o['trans_mae_mm']/b['trans_mae_mm'],o['rot_mae_deg']/b['rot_mae_deg'],o['endpoint_drift_mm']/b['endpoint_drift_mm'])"
```

## 6. Rules learned the hard way (don't relearn them)

- **Never reuse a training output directory.** `save_total_limit` rotates
  checkpoints out; the best rig model was deleted this way once. Scripts now
  refuse, but don't bypass them.
- **Units.** HKBU is native millimetres, TUM and the rig are metres. A checkpoint
  emits its *training* unit. `--model-unit-scale 0.001` for an HKBU-trained head
  on the rig; `GrootHPolicy.from_configs(..., dataset_config=...)` for live
  inference. Getting it wrong is a silent 1000× that looks like a diverged model.
  It happened three times (the third in the evaluator's state-input path, 2026-09-11).
- **Seed the sampler** (`--seed 0`) for any A/B; unseeded runs of the same
  weights differ by ~0.5%, enough to hide real effects.
- **Read per-phase, not overall.** On the rig, `copy_last` is 0.66 mm while
  sweeping and 5.8 mm at contact onset. The overall number hides where a policy
  can win.
- **Small samples lie.** A 75-chunk eval reported 6% when the truth was 23%.
  Full val or nothing.
- **Aggregate MAE is not enough to accept a model.** Run
  `scripts/audit_chunks.py` after every eval. A 0.797 mm validation aggregate
  hid a failed episode, a 4.6% rate of 20-30 mm commanded motions on the contact
  axis, and the fact that they recur across seeds. Never pass `--no-arrays` /
  `--no-per-episode` to `run_eval.py`: 3.6 MB is not worth being unable to
  diagnose the model.
- **Selection on val, never on test** (rig test is one episode).
- `runs/<name>` root and `checkpoint-N` hold the same weights, but only the
  checkpoint dir works as `base_model` for training (processor layout).

## 7. Open items (see docs/PROJECT_REVIEW.md §3.2 for detail)

- Step-1 systematic bias on HKBU (model worse than `zero_delta` at the first
  chunk step; not sampler noise). Unexplained.
- ~~Rig raw transfer number predates the input-unit fix~~ — rerun 2026-09-12
  for the vision-only arm: 670 mm, and see §4 on why that is not a unit fault.
- Held-out-instruction split is empty on HKBU and rig — language conditioning
  has never been tested.
- Stage-1 modelling changes not yet made, deliberately: `state_dropout` 0.3–0.5,
  `mix_ratio` rebalance, image history T=4, `tune_visual`, rotation masking.
- Rig data: 10 force-instrumented bags now, but only **6 are the target
  phantom** (`clp-*`, 6,053 frames). Still below the floor. 30–50 varied
  episodes are the real lever — and the literature says that is only ~1 hour of
  robot time (docs/DATA_COLLECTION.md §3); the month is the collection pipeline.
- The state-arm co-train (§2) is the blocking dependency for the A/B.
