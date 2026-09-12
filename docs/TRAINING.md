# Training runbook — ultrasound-only GR00T-H on TUM + HKBU

Everything below runs on the **GPU workstation** unless marked otherwise. The
data preparation steps were already executed on the laptop and their outputs are
on disk; they are listed so the sequence is complete and reproducible.

The goal: an **ultrasound-only** policy — one US frame plus the task string (and,
in the state arm, the arm's own proprioception) → a chunk of future probe
actions. No external cameras, because the deployment rig has none.

---

## Quick start — the scripts you actually run

Config **profiles** live in `configs/profiles/<name>/` (dataset.yaml +
embodiment.yaml; train/eval are symlinks to the shared ones). Every script takes
`--config-dir`, so a variant runs **without overwriting your defaults**.

| profile | what it trains |
|---|---|
| `hkbu` | HKBU, ultrasound-only, vision-only (control) |
| `hkbu_state` | HKBU + probe velocity (**start here**) |
| `tum_usonly` / `tum_usonly_state` | TUM, ultrasound-only |
| `rig` | the UR rig (transfer eval / fine-tune) |

```bash
cd sonata-groot
export SONATA_ROOT=<your data root>

# one command: preflight -> dedup check -> stats -> train
./scripts/train_profile.sh hkbu_state

# co-training TUM + HKBU in one run (two embodiments, two heads)
python scripts/run_cotrain.py            # writes config + prints the exact commands
```

`train_profile.sh` stops and asks before dedup rather than deleting split data on
its own, skips stats if they already exist, and prints the val-eval and prune
commands when training finishes.


---

## 0. What "ultrasound-only" means here

`streams: [ultrasound]` for every embodiment. That removes the **cameras**, not
the robot's own senses. Two arms are configured so the contribution of
proprioception is measured rather than assumed:

| arm | control / treatment | TUM state | HKBU state |
|---|---|---|---|
| `cotrain_tum_hkbu.yaml` | **control** (vision-only) | masked | masked |
| `cotrain_tum_hkbu_state.yaml` | **treatment** | `force_torque` | `pose_delta` |

The rig (§7) is the third embodiment and the only one with **both** signals —
`force_torque` *and* `pose_delta` — because it is the only real robot here.
HKBU has no force channel at all (it is a simulation); TUM has force but its
`state.eef_pose` is read from the `action` column, which is why TUM's pose is
never embedded.

`eef_pose` is a **pass-through** in both — it is the REL_XYZ_ROT6D reference and
is never embedded, which is what keeps SonATA's state leak (its `state.eef_pose`
is read from the `action` column) harmless in either arm.

**Read the treatment's numbers carefully.** `pose_delta` is past motion only (it
cannot see the target), but it is exactly the momentum signal `copy_last`
exploits. Enabling it promotes `copy_last`/`constant_velocity` from *privileged*
baselines to *equal-footing* competitors. A number from the state arm is not
comparable to one from the vision-only arm unless you say which arm it came from.

**HKBU has no force/torque** — it is a synthetic simulation and ships only
ultrasound + pose. Force exists on TUM and on the rig, not on HKBU.

---

## 1. Data preparation — already done (laptop)

| step | command | status |
|---|---|---|
| Reassemble HKBU's 5 Drive chunks | hardlink merge | done — 51 cases, 6732 eps, 0 problems |
| Consolidate to one dataset | `scripts/consolidate_hkbu.py` | done — `Ultrasound/hkbu_all`, split **by CT case** |
| Derived probe velocity | `derived_state.add_state_delta` | done — `observation.state_delta`, 6732 eps |
| HKBU `modality.json` | `modality.write_modality_json` | done — verified against the parquet |

> **After every evaluation, run the per-chunk audit.** Aggregate `trans_mae_mm`
> is not sufficient to accept a model. On 2026-09-12 an aggregate validation MAE
> of 0.797 mm concealed a total failure on one held-out episode of four, a 4.6%
> rate of 20-30 mm commanded motions while the probe was stationary, and the
> fact that all of them were on the contact axis.
>
> ```bash
> python scripts/audit_chunks.py --run runs/eval/<name> --split test \
>     --compare-seed runs/eval/<name>-seed1
> ```
>
> It needs per-episode arrays, so **never** pass `--no-arrays` or
> `--no-per-episode` to `run_eval.py`. They save ~3.6 MB and cost the ability to
> diagnose the model. `rig_finetune.sh` runs the audit automatically.

| Convert the rig's ROS 2 bags | `scripts/convert_rig_bags.py --require-wrench --fps 18` | done — `Ultrasound/rig_force_18hz` (6 eps, real wrench, at the TRUE ~18 Hz; the earlier 20 Hz `rig_force` invented ~6% of its frames and is deleted). Profile: `configs/profiles/rig18`. Known defect: 6.8% of steps carry a timeline gap — see docs/PROJECT_REVIEW.md 3.2 |

**Still to run once on the workstation, before training** — the duplicate fix:

```bash
python scripts/verify_dataset.py --dedup-dry-run     # preview
python scripts/verify_dataset.py --dedup             # apply (reversible)
```

TUM ships **100 groups of byte-identical episodes**, 51 of them spanning
train/val/test (same recording, same video md5, re-indexed). Dedup drops the
redundant copies and rewrites the split ranges. Do this **before** generating
stats, or the normalisation is fitted on duplicated data.

---

## 2. Normalisation statistics (per dataset, per embodiment)

Horizon-dependent — regenerate whenever a horizon changes.

```bash
python scripts/run_cotrain.py --spec configs/cotrain_tum_hkbu_state.yaml
```

That prints the exact `stats` and `temporal-stats` commands for each dataset
(each with its own embodiment config) and writes `train_config.yaml`. Run the
four printed prepare commands, then the training command.

---

## 3. Train

```bash
# control (vision-only) or treatment (state) — same command, different spec
python scripts/run_cotrain.py --spec configs/cotrain_tum_hkbu.yaml
# ...then the torchrun line it prints
```

Two embodiments, two action heads, one shared ultrasound/language backbone:
TUM → `TUM_SONATA_FRANKA` (horizon 50, Euler, metres), HKBU → `NEW_EMBODIMENT`
(horizon 16, quaternion, millimetres). Each is normalised by its own stats, so
the unit difference never mixes.

**Horizon 16 for HKBU is not arbitrary:** its episodes are short (median 46
frames at 20 Hz) and the TUM default of 50 would silently drop 54% of them.

**Unverified on this machine:** that GR00T-H accepts these two tags as distinct
trainable heads in one run. Confirm early — if only one generic slot exists,
HKBU needs a different reserved tag.

---

## 4. Select on validation — never on test

```bash
for c in runs/cotrain-*/checkpoint-*; do
  python scripts/run_eval.py --model "$c" --splits val \
      --output-dir runs/eval/$(basename "$c")-val
done
python scripts/compare_experiments.py            # refuses to select on test
```

`compare_experiments.py` picks the lowest `trans_mae_mm` on **val**, breaking
ties by endpoint then rotation. It will refuse to select if only test evals
exist — that guard is deliberate.

---

## 5. Prune and strip — the disk plan

A GR00T-H checkpoint is ~23 GB, but only ~6 GB of it is model weights; the rest
is AdamW moments + fp32 master weights that only `resume` needs.

```bash
python scripts/prune_checkpoints.py --run runs/cotrain-... \
    --eval-root runs/eval --eval-suffix -val                  # preview
python scripts/prune_checkpoints.py --run runs/cotrain-... \
    --eval-root runs/eval --eval-suffix -val --apply --strip-optimizer
```

Keeps the best-by-val (stripped to ~6 GB) plus the most recent (left resumable),
deletes the rest. It never deletes the best, an unevaluated checkpoint, or all of
them. With `save_total_limit: 2` and `save_steps: 2000`, live usage stays
~46 GB instead of ~115 GB.

Do **not** try to keep every checkpoint "until it matches" — you need *best +
latest*, never the whole history.

---

## 6. Final evaluation and hand-off

```bash
python scripts/run_eval.py --model <best> --splits test --figures   # ONCE
python scripts/analyze_errors.py --run runs/eval/<best> --split test
python scripts/package_checkpoint.py --checkpoint <best> \
    --eval-run runs/eval/<best> --split val --copy-weights \
    --out checkpoints/best --name <name>
```

The package carries weights + `temporal_stats.json` + the frozen
observation/action contract + provenance, so Project 2 loads a hashed,
documented checkpoint rather than a bare `checkpoint-N` path.

### Loading it standalone (no dataset)

`GrootHPolicy` runs the checkpoint on raw arrays — one frame, the state vectors
and a task string — with no parquet or episode index anywhere. Check what a
checkpoint expects, and whether it fits your control cycle, before wiring a
robot to it:

```bash
python scripts/policy_contract.py --model checkpoints/best/<name> \
    --embodiment-config configs/embodiment_rig.yaml --benchmark 20
```

That prints the contract read from the checkpoint's *own* registered modality
config (video keys, state keys, horizon) and the measured inference latency —
a 20 Hz loop needs p95 under 50 ms, and `--denoising-steps` is the knob that
moves it. Then in code:

```python
from sonata_groot.policy import GrootHPolicy, Observation

policy = GrootHPolicy.from_configs("checkpoints/best/<name>",
                                   "configs/embodiment_rig.yaml")
action = policy.predict(Observation(
    images={"ultrasound": frame},              # (H, W, 3) uint8 RGB
    state={"eef_pose": pose7, "force_torque": wrench6, "pose_delta": vel6},
    instruction="Scan the vascular phantom with the ultrasound probe.",
))                                              # (horizon, 6) absolute xyz+Euler
```

The observation is validated against that contract, so a missing stream, a float
image, a wrong state width or an empty instruction raises at the boundary rather
than becoming a confidently wrong action. `predict_relative(obs, reference_pose)`
returns the (horizon, 9) chunk if you want to score a live prediction with the
same metrics the offline tables use.

---

## 7. Rig transfer — does it work on your hardware?

The rig is the point of the whole exercise, but it is a **transfer/validation
set, not a training corpus**: six long episodes of one phantom. Treat it as the
question "does an ultrasound policy trained on TUM+HKBU survive contact with
real hardware", not as more training data.

Configs: `configs/dataset_rig.yaml` + `configs/embodiment_rig.yaml`
(`Ultrasound/rig_force_18hz` — the 6 bags that actually record `tcp_wrench`; profile `configs/profiles/rig18`).

### 7a. The rig's own baselines first

Run these **before** any model, exactly as for the other datasets — they are the
bar, and they are unusually high here:

```bash
cp configs/dataset_rig.yaml configs/dataset.yaml
python scripts/run_eval.py --baselines-only --figures --output-dir runs/eval/rig-baselines
```

Measured at horizon 16: `zero_delta` 1.18 mm, **`copy_last` 0.475 mm with 0.941
sign agreement**. The rig's motion is slow and very smooth, so momentum predicts
it almost perfectly. A model that merely says "keep going" will look excellent —
beating `copy_last` here is a far harder bar than on TUM (26 mm) or HKBU (18 mm).

### 7b. Transfer evaluation (no training)

```bash
cp configs/embodiment_rig.yaml configs/embodiment.yaml
python scripts/run_eval.py --model <best-cotrain-checkpoint> \
    --splits test --figures --output-dir runs/eval/rig-transfer
python scripts/analyze_errors.py --run runs/eval/rig-transfer --split test
```

This applies the head trained on TUM+HKBU to real rig ultrasound.

**Correction (2026-09-10).** An earlier version of this paragraph said the rig's
own `temporal_stats.json` is used at inference, so denormalisation "adapts to
the rig's scale". That is wrong. `Gr00tPolicy` loads the processor and the
statistics baked into the *checkpoint* at training time; the target dataset's
stats file is never consulted. The rig inherits the `NEW_EMBODIMENT` head, which
is HKBU's, so a raw transfer emits HKBU-native **millimetres** whatever the rig's
`pose_unit_scale` says. `scripts/rig_transfer.sh` handles the output side with
`--model-unit-scale 0.001`; the *input* state side (rig metres fed to a
millimetre normaliser) is an open item -- see docs/PROJECT_REVIEW.md 2.5. The rig
stats below are still needed, for the rig fine-tune (7c) and the baselines:

```bash
python scripts/groot_entrypoint.py stats          --dataset-path <.../rig_force> --embodiment-config configs/embodiment_rig.yaml
python scripts/groot_entrypoint.py temporal-stats --dataset-path <.../rig_force> --embodiment-config configs/embodiment_rig.yaml
```

Expect this to be **poor**, and expect that to be informative rather than a
failure: synthetic liver → real vascular phantom is a genuine domain shift, and
the number tells you how much of it the ultrasound backbone actually crossed.

### 7c. Rig fine-tuning (optional, separate run)

Continue training the head on the rig's own train split (3 episodes — tiny, so
report it as an adaptation demo, not a benchmark):

```bash
python scripts/run_train.py --output-dir runs/rig-finetune   # after copying the rig configs
```

**Tag collision — the one hard constraint.** `embodiment_rig.yaml` reuses
`NEW_EMBODIMENT`, the same tag HKBU uses, because only two slots are confirmed
(`TUM_SONATA_FRANKA`=7, `NEW_EMBODIMENT`=10). Transfer eval and a separate rig
fine-tune are both fine. What you **cannot** do is co-train HKBU and the rig in
one run under that tag — they would share one action head and one normalisation.
If you need that, confirm a third reserved tag exists in GR00T-H first.

### What the rig data is, and its three traps

Already handled by the converter, but worth knowing when you look at the numbers:

- Ultrasound frames were **PNG-compressed inside `sensor_msgs/Image`** (the
  header claims raw `rgb8`); they are decoded, not read raw.
- Pose/wrench arrive at ~482 Hz against ultrasound's ~18.4 Hz, resampled onto a
  uniform **20 Hz** grid — SLERP for rotation, nearest *real* frame for the
  image, never an invented one.
- Three legacy bags record **no wrench**. `rig_force` excludes them
  (`--require-wrench`); `rig_all` keeps them with zero-filled force, which the
  contact-phase classifier reads as "not touching". Use `rig_force` whenever
  force is an input or a phase signal.

Pose and wrench are in **`base_link`**, metres, and `action[t] == state[t+1]` —
so, like HKBU and unlike TUM, the rig has **no state leak**.

---

## 8. How to read the result

Not as a single MAE.

- **Per phase.** Ultrasound is *blind* in free space (no acoustic coupling, no
  signal). Expect the model to hold up in `sweeping`/contact and degrade on
  `approach`. On TUM the vision-only 3-stream model already showed approach
  20.0 mm vs sweeping 5.4 mm. Approach is a force-control problem, not a
  US-perception one — don't judge the policy on it.
- **Sign agreement**, not just millimetres. Half of HKBU's steps move less than
  the median, so a near-still predictor scores well on distance and at chance on
  direction. Direction is what separates skill from stillness.
- **Against the baselines on the same split**, and never across datasets: TUM,
  HKBU and the rig are different embodiments at different scales and speeds. The
  bar is not one number — it is `copy_last` **on that dataset**: 26.3 mm on TUM,
  ~15.7 mm on HKBU, **0.475 mm on the rig**. A model scoring 1 mm is far below
  the bar on the rig and far above it on TUM.
- **There is an information ceiling.** Several actions are consistent with one US
  frame; the operator's choice is not fully determined by the image. Action error
  will not go to zero, and chasing it there is overfitting, not learning.
