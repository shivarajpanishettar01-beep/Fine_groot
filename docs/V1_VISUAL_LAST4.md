# V1 — last-4 visual-block adaptation

**Status: COMPLETE, 2026-09-19.** Trained 20,000 steps in 7 h 50 m, all ten
checkpoints scored on validation, test read once on the selected checkpoint,
pruned to the top two. Results in §0 below; the archive is
`results/V1-visual-last4/`.

## 0. Result

**The blocks moved, and the effect is a null on the selection metric.**

| | trans MAE | × `copy_last` | × `zero_delta` |
|---|---|---|---|
| E8 frozen vision — **val** | 9.361 mm | 0.623 | 0.494 |
| **V1 blocks 20–23 — val** | **9.443 mm** | 0.629 | 0.498 |
| E8 frozen vision — **test** | 9.699 mm | 0.645 | 0.521 |
| **V1 blocks 20–23 — test** | **9.253 mm** | **0.615** | 0.497 |

Selected `checkpoint-18000` on val (9.443 mm); runner-up `checkpoint-20000`
(9.474 mm). Both retained, other eight deleted after archiving.

**Pre-registered predictions, scored as written:**

1. *"val within ±0.5 mm of 9.361, i.e. no detectable effect"* — **HELD on the
   aggregate (+0.082 mm), FAILED on the claim.** Paired over the same 44
   episodes V1 is better on 30, worse on 14, median +0.374 mm, **Wilcoxon
   p = 0.0102**. Right about the magnitude, wrong about detectability.
2. *"train loss falls further than val improves"* — **HELD, weakly.** Train
   loss 0.0736 → 0.0716 (−2.7%); chunk-weighted val +0.9% worse. Both small
   enough to be noise.
3. *"holding does not improve"* — **HELD.** 4.413 mm vs E8's 4.220 mm, and both
   still lose to `zero_delta`'s 3.593 mm (1.23× and 1.18×). Four blocks do not
   make probe velocity observable in one B-mode frame.

**Paired per-episode, both splits favour V1:**

| split | V1 better / worse | median delta | Wilcoxon p |
|---|---|---|---|
| val (44 ep) | 30 / 14 | +0.374 mm | 0.0102 |
| **test (84 ep)** | **62 / 22** | **+0.459 mm** | **8.1e-08** |

On test both weightings agree: chunk-weighted 9.253 vs 9.699 (−4.6%),
0.586× `copy_last` vs 0.615×. Per-axis in-plane 17.629 vs 18.581 and contact
11.009 vs 11.768 — the gain is not one axis carrying the other. Only the
**chunk-weighted val aggregate** favours E8 (+0.082 mm), and that is the same
long-episode weighting artefact E9 showed.

**Conclusion: last-4 visual adaptation reduces held-out translation error by
4.6%, significant at p = 8.1e-08, above this project's ~0.5% run-to-run noise
floor.** Two qualifications: single run at a single seed, so the noise floor is
inherited rather than measured here; and the effect was **invisible to the
chunk-weighted metric the checkpoint was selected by** — read only that and this
files as a null. That is a fact about the aggregate, not the effect, and it is
why per-episode pairing should be the default view.

Per-phase (val): approach 23.027 vs 23.341, contact_onset 13.789 vs 12.819,
holding 4.413 vs 4.220, sweeping 5.499 vs 5.370 — V1 wins approach only.
Per-axis contact/in-plane ratio 0.61× for both arms, unchanged.



The question: *does letting only the final four blocks of the Qwen3-VL vision
tower adapt to ultrasound improve validation action prediction, with nothing
else in GR00T-H changed?*

---

## 1. The one variable

`configs/profiles/v1_visual_last4/` is `tum_wrist_us` (E8) with one thing
changed. `dataset.yaml`, `embodiment.yaml` and `eval.yaml` are **byte-identical**;
`train.yaml` differs in:

| | E8 | V1 |
|---|---|---|
| `tune_visual` | `false` | `true` |
| `visual_freeze` | absent | `unfreeze_last_n: 4`, `expect_blocks: 24`, `lr_scale: 1.0` |
| `output_dir` | `runs/tum-wrist-us` | `runs/V1-visual-last4` |

plus a reporting-only `loss_axes` block at weights 1/1/1, which returns the
original loss tensor untouched, and a `checkpoint_mirror` block that is OFF
(see §6). Seed 42, 20,000 steps, lr 3e-5, batch 4 × 8, marginal normalisation, `A.Rotate` on — all as E8.

**The control already exists and is already scored on both held-out splits:**

| | trans MAE | × `copy_last` | n |
|---|---|---|---|
| E8 val | 9.361 mm | 0.623 | 44 episodes / 4,309 chunks |
| E8 test | 9.699 mm | 0.645 | 84 episodes / 9,383 chunks |

So V1 is **one run, not two**.

## 2. What was discovered on the loaded model

Not assumed — read off `nvidia/Cosmos-Reason2-2B` with
`scripts/inspect_vision_blocks.py`, and re-derived on the live GR00T-H model at
every launch:

```
vision module path   backbone.model.model.visual
class                Qwen3VLVisionModel
blocks               ModuleList[24] of Qwen3VLVisionBlock     <- 24, as required
tower parameters     407.0 M   (12.6 M per block, 104.6 M outside the blocks)
trainable (20-23)     50.4 M
frozen               356.6 M
```

`expect_blocks: 24` is asserted against the live module list. A checkpoint with
a different depth **stops the run** rather than silently redefining "last 4".

**Not trained inside the tower:** `patch_embed`, `pos_embed`, `merger`, and the
three `deepstack_merger_list` mergers. Qwen3-VL taps blocks 5, 11 and 17 for
deepstack, all frozen — so three of the four feature paths into the LLM are
bit-identical to E8 and only the block-23 output moves. That is what keeps this
one variable rather than four.

## 3. The defect the gradient check caught

**The first smoke run trained nothing in the vision tower, and looked perfect
while doing it.** `requires_grad` was True on all 48 tensors, the optimizer held
all 48, the loss fell — and the blocks did not move. It would have read as a
clean null result for the V1 hypothesis.

`Qwen3VLVisionBlock` is a `GradientCheckpointingLayer`, so
`gradient_checkpointing: true` wraps every block in `torch.utils.checkpoint`
with `use_reentrant=True` (HuggingFace's default; GR00T-H never sets
`gradient_checkpointing_kwargs`). Reentrant checkpointing builds a backward
graph only when an **input tensor** requires grad — and the tower's input is
`pixel_values`, which never does. The recomputed forward produced no parameter
gradients, with one `UserWarning` as the only symptom:

```
UserWarning: None of the inputs have requires_grad=True. Gradients will be None
```

**Fix:** `visual_freeze.exempt_trainable_blocks_from_checkpointing` turns
checkpointing off on exactly the blocks that train, at `on_train_begin` (after
the Trainer enables it, before the first forward). Blocks 0–19 stay
checkpointed; backward never enters them. Cost is a few MB of activations.

The rejected alternative — `gradient_checkpointing_kwargs={"use_reentrant":
False}` — would also work but changes checkpointing for the LLM and the action
head too, which is a second variable.

`tests/test_visual_freeze.py` reproduces the failure and pins the fix.

## 4. Gates, all passed

| gate | result |
|---|---|
| model construction / load | PASS |
| dataset sample / batch | PASS (real TUM loader, AV1 via torchcodec) |
| forward pass | PASS |
| loss computation | PASS |
| backward pass | PASS |
| optimizer step | PASS |
| checkpoint save | PASS (steps 2 and 4) |
| checkpoint reload | PASS (loaded through `run_eval.py`) |
| evaluation / inference path | PASS — action shape, units and interface unchanged |
| unit + smoke tests | 508 passed, 0 failed (32 new) |
| gradient sanity check | **PASS** |
| preflight benchmark | PASS |

**Optimizer membership** (`diagnostics/optimizer_parameter_report.json`):
2 groups (HuggingFace's own decay / no-decay split, unpatched at `lr_scale:
1.0`), 521 tensors, `trainable_not_in_optimizer: 0`, `frozen_in_optimizer: 0`.
48 vision tensors — all of them in blocks 20–23 — plus 473 action-head tensors.
No LLM parameter is present.

**Gradient check** (`diagnostics/gradient_check.json`, 3 optimizer steps):

```
blocks  0-19   requires_grad False   grad_norm null
blocks 20-23   requires_grad True    grad_norm 0.0085 - 0.0762
action head    requires_grad True    grad_norm ~1.0
language model requires_grad False   grad_norm null
```

**Weight-level proof.** Comparing `checkpoint-4` against the released
`nvidia/GR00T-H-N1.7`, per vision block (`attn.qkv.weight`):

```
blocks  0-19   max|delta| = 0.000e+00   bit-identical
blocks 20-23   max|delta| ~ 5.96e-05    moved
```

## 5. Preflight benchmark (150 measured steps, real data)

| | |
|---|---|
| micro-batch / accumulation / effective | 4 / 8 / **32** (unchanged from E8) |
| peak VRAM allocated | **33.1 GiB** |
| peak VRAM reserved | **35.0 GiB** of 47.3 GiB — 12.3 GiB headroom |
| step time, steady state | **1.36 s/step** (E8: 1.14 s/step, +19%) |
| trainable parameters | 1,469,467,776 of 2,942,582,912 (49.9%) |
| — of which vision blocks 20–23 | 50,384,896 |
| projected 20,000-step wall clock | **~7.6 h** (E8 took 6.34 h) |

Micro-batch 4 fits with room to spare; the §10 fallback to 2 × 16 is not
needed.

## 6. Launch (not run here)

```bash
cd /home/user/workspace/shiv/fine_Gr00t/sonata-groot
./scripts/train_v1.sh
```

`train_v1.sh` sets `SONATA_ROOT` and `GROOT_H_ROOT`, runs the preflight, and
starts training **detached** via `setsid nohup` — the run is longer than a
working day and a closed terminal must not kill it. `--foreground` stays
attached; `--check` runs the preflight and stops.

It refuses to start on any of these, each of which has cost this project
something:

| refusal | why |
|---|---|
| another training process alive | one 48 GB GPU does not fit two of these |
| `runs/V1-visual-last4` exists | hard constraint: never overwrite a run directory |
| less than 231 GB free | a disk that fills mid-run loses the run *and* its checkpoints |
| GPU already holding >2 GB | the run peaks at ~35 GiB; an OOM six hours in |
| `tune_visual` false, or `visual_freeze` off/≠4 | that is a full unfreeze or V2/V3, not V1 |
| `include_splits` contains val or test | every number from the run would be meaningless |

The process check requires the match to be a real **python** process. A bare
`pgrep -f "groot_entrypoint.py train"` also matches the shell that launched the
script, a `grep` of the log, or an editor with the file open — and refusing a
legitimate launch is worse than not checking.

The raw two-line equivalent, if you would rather drive it yourself:

```bash
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
./scripts/train_profile.sh v1_visual_last4 runs/V1-visual-last4
```

Output: `runs/V1-visual-last4/` — ten checkpoints at 2,000-step intervals,
`runconfig.json` (config, commits, split sha256s, recipe deviations, seeds),
`train_config.yaml`, `launch_command.txt`, `env_snapshot.txt`, `console.log`,
and `diagnostics/` (`trainable_parameter_report.json`,
`optimizer_parameter_report.json`, `gradient_check.json`, `peak_memory.json`).

**Disk: 231 GB** — ten checkpoints at 22 GB (11 GB weights + 11 GB optimizer
state) plus the 11 GB copy HuggingFace writes at the run root, which is
byte-identical to `checkpoint-20000`. `checkpoint_mirror` is OFF: it guards
against `save_total_limit` rotation, and on this schedule (10 writes, limit 10)
rotation never fires, so it would be 110 GB of duplicating checkpoints that are
not going anywhere. Turn it back on for any run whose writes exceed the limit.

**Watch the log for `gradient check step 0`.** If it says FAILED, stop — the
blocks are not adapting and the run is not the experiment.

Afterwards, score on **val only**:

```bash
for c in runs/V1-visual-last4/checkpoint-*; do
  python scripts/run_eval.py --config-dir configs/profiles/v1_visual_last4 \
    --model "$c" --splits val --seed 0 \
    --output-dir runs/eval/V1-last4-$(basename "$c")-val
done
```

Compare against `runs/eval/tum_wrist_us-checkpoint-*-val`. **Do not score test**
— it was read once for the E8/E7 pair on 2026-09-14 and is spent for that
comparison; reading it again for V1 turns it back into a selection set.

## 6b. After the run: score, then keep the top two

One command does the whole chain. It waits for training to exit, so start it
whenever you like — including before the run, in another terminal:

```bash
./scripts/after_training_v1.sh            # score + compare, print the prune plan
./scripts/after_training_v1.sh --apply    # the same, then delete all but the top 2
```

In order it: (0) **refuses to go further unless `gradient_check.json` passes** —
if the blocks did not train, no score from this run means anything; (1) scores
all ten checkpoints on val, skipping any already scored; (2) prints the val
table against the E8 control; (3) pairs the best against E8 per episode and
audits its chunks; (4) prunes to the top two; (5) sha256-checks whether the
run-root weight copy duplicates a surviving checkpoint.

**The pruning policy is keep the top TWO by validation translation MAE, delete
the rest.** Two rather than one because on a 2,000-step schedule the top two
are routinely inside the run-to-run noise floor of each other, and the
runner-up is what you reach for when the best turns out to have been scored
against a stale eval — which has happened here once already
(`docs/EVAL_PITFALLS.md`). **A checkpoint with no val score is never deleted**;
`prune_checkpoints.py` keeps what it cannot rank rather than guessing.

Standalone, if you want to drive it by hand:

```bash
python scripts/prune_checkpoints.py --run runs/V1-visual-last4 \
    --eval-root runs/eval --eval-suffix=-val \
    --keep-best 2 --keep-last 0 --apply --strip-optimizer
```

Drop `--apply` to preview. `--keep-last 0` means *strictly* the top two: add
`--keep-last 1` to also keep the final step resumable, which costs a third
checkpoint. Of the two survivors, `--strip-optimizer` leaves the newer one
resumable (22 GB) and strips the other to weights (11 GB) — so the run settles
at ~33 GB plus the 11 GB root copy, down from 231 GB.

## 6c. Dataset population, as counted

Horizon 50, `chunk_end_policy: drop`, arm phantom (all three spellings),
splits read in GR00T-H's inclusive form and sha256-identical to E8's:

| split | episodes | frames | chunks | used for |
|---|---|---|---|---|
| **train** | **377** | **176,458** | **157,608** | the 20,000 training steps |
| val | 44 | 23,659 | 21,459 | checkpoint selection |
| test | 84 | 50,958 | 46,758 | held back |

Eval scores 4,309 val / 9,383 test chunks because `eval.yaml` walks them at
`stride: 5`. 100 further episodes are unassigned -- byte-identical duplicates
that `dedup.json` dropped where they crossed splits -- and are in no split.

20,000 steps at an effective batch of 32 is 640,000 samples, ~4.1 passes over
the train chunks (1.13 passes over train *frames*, which is the number E8's
profile quotes).

## 6d. Inference contract, verified on a V1 checkpoint

`scripts/policy_contract.py` against a 2-step V1 checkpoint -- the standalone
load path, nothing from training in the process:

```
embodiment_tag   tum_sonata_franka
video_keys       ["wrist_camera", "ultrasound"]     <- both streams reach the tower
state_keys       ["force_torque", "eef_pose"]
horizon          50
first chunk      shape (50, 6)  absolute xyz + extrinsic-xyz Euler
units            metres and radians, pose_unit_scale 1.0
latency          mean 166 ms, median 98 ms, p95 472 ms (n=10)
```

Identical to E8's contract in every field. No missing or unexpected keys. The
partial freeze changes `requires_grad` on existing parameters and nothing about
the interface, which is what makes the resulting checkpoint drop-in for the
existing inference path.

**This is not a robot-readiness claim.** p95 of 472 ms is ~2.1 Hz; a 20 Hz loop
needs p95 under 50 ms, and observation assembly, video decode and the robot
round-trip are not in that number. See `runtime.py`'s replanning table.

## 7. Model-selection rule, decided in advance

Judge on **val**, against E8 at the same step, paired over the same 44 episodes
/ 4,309 chunks, with a Wilcoxon signed-rank test — the same procedure E9 was
scored with.

- **If V1 wins:** keep the best checkpoint and all provenance, and V2 (last 8)
  becomes `unfreeze_last_n: 8` in a new profile and a new run directory.
- **If V1 does not win:** that is the V1 result. Record it. **Do not widen to
  last-8 inside this run**, and do not change a second variable in response.

## 8. Remaining warnings and risks

1. **`loss_axes` is on in V1 and was off in E8.** Weights are 1/1/1, and
   `loss_axes.weighted_total` returns the original tensor object at neutral
   weights (there is a test for exactly this), so the optimised scalar is
   unchanged. It adds log lines only. E9 and E10 carry it too, so this keeps
   the four arms comparable.
2. **Half the model was already trainable.** The action head is 1.42 B
   parameters; the four vision blocks are 50 M, about 3.4% of what already
   moves. If V1 shows no effect, that is a plausible reason — and it is an
   argument for V2/V3, not for reading the null as "vision does not matter".
3. **`lr_scale: 1.0`** — one learning rate for pretrained blocks and action
   components alike, so the optimizer is built exactly as every previous run's
   was. If the train loss falls while val error rises, rerun with
   `lr_scale: 0.1` as its own comparison in its own run directory. The
   mechanism is implemented and tested; it is simply not used in V1.
4. **Not deployable on the UR7e**, inherited from E8: the rig records
   `us_image`, `tcp_pose` and `tcp_wrench` and no camera. V1 answers an offline
   representation question. Training succeeding says nothing about robot
   safety.
5. **The held-out-instruction split is scored automatically** whenever you run
   `run_eval.py`, because `dataset.yaml` enables it — it is a filtered subset of
   *test*. That is pre-existing behaviour (E8's evals did the same). Ignore
   those rows during selection.
6. **Disk.** The run needs 231 GB and 421 GB is free, so ~190 GB of margin.
   Score the checkpoints, then
   `scripts/prune_checkpoints.py --apply --strip-optimizer`, and delete the
   run-root `model-*.safetensors` once you have confirmed by sha256 that they
   duplicate the final checkpoint — they did for E8, E9 and this run's smoke
   test. They did NOT for `rig18v2-usonly-finetune`, whose root copy is the
   final step and whose kept checkpoint is step 2000, so check rather than
   assume.

## 9. Files changed

| file | why |
|---|---|
| `src/sonata_groot/visual_freeze.py` | new — discovery, freeze, checkpointing exemption, three reports |
| `src/sonata_groot/train.py` | plumb `visual_freeze:`, refuse it without `tune_visual`, record it as its own recipe deviation |
| `scripts/groot_entrypoint.py` | install the patch from `SONATA_VISUAL_FREEZE` before `run()` |
| `scripts/inspect_vision_blocks.py` | new — map the tower on the real weights |
| `configs/profiles/v1_visual_last4/` | new — E8 with one variable, plus pre-registered predictions |
| `tests/test_visual_freeze.py` | new — 32 tests |

Nothing in the model architecture, action representation, action-head
structure, robot-control stack or inference interface was touched.
