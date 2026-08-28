# sonata-groot

Vision-only offline evaluation of NVIDIA's GR00T-H on the TUM SonATA robotic
ultrasound dataset.

Given only what the cameras saw, how closely does the model reproduce what the
human operator did? No robot, no simulator. Predicted action chunks are
compared against the dataset's recorded actions, against three baselines, on
the same frames, through the same conversion.

Read [NOTES.md](NOTES.md) before interpreting any result. Section -1 records
what was measured against the downloaded dataset — including a train/eval
contamination bug in how GR00T-H reads SonATA's split ranges, and several
figures that differ from what this project assumed.

---

## Requirements

| | | |
|---|---|---|
| **Python** | **3.10, exactly** | GR00T-H's `pyproject.toml` declares `requires-python = "==3.10.*"`. Its pinned torch, transformers and flash-attn wheels are built for cp310; 3.11 resolves to different wheels or fails outright. `environment.yml` pins it — don't raise it. |
| GPU | 1 × 48 GB | Hard ceiling. Only needed for tier 3 below. |
| CUDA toolkit | `nvcc`, major version matching torch | `flash-attn` compiles kernels at install time. A driver alone is not enough — see "If flash-attn fails". |
| ffmpeg | ≥ 6.0, with AV1 | SonATA video is AV1. Several builds decode it to an empty array *without raising*. conda-forge's ffmpeg is built with libdav1d. |
| Disk | dataset + checkpoints | 2,397 episodes × 3 AV1 streams. Run `download_openh.py --list` for actual counts before committing. |

Everything is installed from two sources and no others: `environment.yml`
(conda: python, ffmpeg, the numeric stack) and GR00T-H's own `pip install -e .`
(the entire GPU stack, with exact pins). This repository declares **no** runtime
dependencies of its own, so it cannot pull a second, conflicting torch.

### Three tiers

The bring-up is staged so a partial environment is still useful:

| tier | needs | unblocks |
|---|---|---|
| **1** | `environment.yml` only | `pytest` — conversion, chunk alignment, metrics, baselines, writer round trip |
| **2** | + the dataset | `verify_dataset.py`, `pytest -m needs_data`, **the full baseline results table** |
| **3** | + GR00T-H and a GPU | zero-shot, fine-tuning, model evaluation |

Tier 2 produces a complete results table before a single CUDA dependency has to
resolve. Check which tier you're at, at any point:

```bash
python scripts/check_env.py
```

It verifies the Python version, every required package (comparing installed
versions against GR00T-H's own pins, read from its `pyproject.toml` so it can't
drift), ffmpeg's AV1 decoder, config consistency, dataset layout, GPU memory,
whether the SonATA embodiment registers, and what the checkpoint knows. Every
failure prints the command that fixes it, and a check that raises is reported as
a failed check rather than a traceback — broken environments are the ones that
need it most.

---

## Workstation bring-up

Follow these in order. Nothing in this repository was executed on the machine
it was written on -- no GPU, no dataset, no conda environment there -- so
`scripts/check_env.py` in step 1 is the first real check that anything works,
and `pytest` in step 7 is the first check that anything is *correct*.

### 0. Clone, and make provenance work

Confirm the interpreter you are about to use is 3.10:

```bash
python -c "import sys; print(sys.version)"
```

If that is not 3.10, stop and fix it before anything else — see Requirements
above.

```bash
git init && git add -A && git commit -m "initial"
```

`runconfig.py` records the HEAD commit of this repository beside every
checkpoint and every results file. Without a commit it records `unknown`, and
two runs become indistinguishable.

### 1. Environment

```bash
conda env create -f environment.yml && conda activate sonata-groot
```

This gives Python 3.10, ffmpeg with AV1, and the numeric stack at GR00T-H's
pinned versions. Confirm tier 1 before going further:

```bash
python scripts/check_env.py --tier 1
```

Then install this package and GR00T-H. GR00T-H brings the entire GPU stack with
exact pins; `environment.yml` deliberately omits torch so only one thing
resolves it.

```bash
pip install -e .
```

```bash
git clone https://github.com/NVIDIA-Medtech/GR00T-H.git && cd GR00T-H && pip install -e . && cd -
```

```bash
export GROOT_H_ROOT=$PWD/GR00T-H
```

Then re-run the full check. It compares every installed version against
GR00T-H's own pins and tells you which tier you have reached:

```bash
python scripts/check_env.py
```

### If `flash-attn` fails

It usually does, and it is worth understanding why before fighting it.
`flash-attn` ships no universal wheel — it **compiles CUDA kernels from source
at install time**. That needs three things most environments are missing at
least one of.

**First, check `nvcc`.** A driver is not enough; you need the CUDA *compiler*.

```bash
nvcc --version
```

Nothing there means no compiler, and the build cannot start. `nvidia-smi`
showing a GPU does not imply `nvcc` exists — they are different packages.

```bash
conda install -c nvidia cuda-nvcc
```

**Second, its major version must match torch's.** A CUDA 11 `nvcc` against a
torch built for CUDA 12 fails several minutes into compilation with an error
naming neither cause.

```bash
python -c "import torch; print(torch.version.cuda, torch.__version__)"
```

**Third, torch must already be installed, and installed first.** `flash-attn`'s
build script imports torch to discover the ABI, so with build isolation on it
runs in a clean environment where torch is absent and fails immediately. Hence:

```bash
pip install ninja && pip install flash-attn==2.7.4.post1 --no-build-isolation
```

`ninja` is not optional in practice — without it the build is single-threaded
and can take hours instead of minutes. If the machine runs out of RAM while
compiling (each `nvcc` job wants several GB), cap the parallelism:

```bash
MAX_JOBS=4 pip install flash-attn==2.7.4.post1 --no-build-isolation
```

`python scripts/check_env.py` performs all three checks — `nvcc` present,
`nvcc` major version against `torch.version.cuda`, `ninja` present — and prints
the exact wheel tag for your environment (python / torch / CUDA / cxx11abi).

**The faster route: a prebuilt wheel.** The
[flash-attention releases page](https://github.com/Dao-AILab/flash-attention/releases)
publishes wheels for common combinations. Pick the one matching the tag
`check_env.py` prints — it must match on *all four* fields, e.g.
`cp310`, `torch2.7`, `cu12`, `cxx11abiFALSE`. Get the ABI flag wrong and it
installs cleanly, then fails at import.

```bash
python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"
```

**If it still will not build, do not block on it.** Tiers 1 and 2 are unaffected
— the pure-logic tests, dataset verification and the full baseline results table
need none of this. Get those done, then come back. GR00T-H sets
`use_flash_attention: True` by default; whether it will run without the package
is a `TODO(workstation)` in NOTES.md, and the honest fallback is a prebuilt
wheel rather than silently disabling attention you assumed you had.

### 2. Dataset access

```bash
export HF_TOKEN=...
```

Accept the terms on the
[dataset page](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment).
The repository may be gated; without accepting, every request returns 401.

### 3. See what exists, before downloading anything

```bash
python scripts/download_openh.py --list
```

Confirm that a root containing
`tum/computer_aided_medical_procedures_camp_lab/sonata_all` is listed.

### 4. Metadata first — megabytes, not gigabytes

```bash
python scripts/download_openh.py --out /data/openh --meta-only
```

Enough to check the schema, the split ranges and the feature keys before
committing to the video.

### 5. Full download

```bash
python scripts/download_openh.py --out /data/openh
```

Then point the repository at it, either by editing `configs/dataset.yaml:root`
or:

```bash
export SONATA_ROOT=/data/openh
```

### 6. Integrity assertions

```bash
python scripts/verify_dataset.py
```

**Then, before any training:**

```bash
python scripts/verify_dataset.py --fix-splits
```

SonATA writes its split ranges with a Python slice's *exclusive* end
(`train: "0:1677"` = 1677 episodes, matching its own README). GR00T-H's parser
documents an *inclusive* end and builds `range(start, end + 1)`. Read its way,
episode 1677 lands in both train and val and episode 1915 in both val and test —
two episodes of train/eval contamination. Our reader detects the convention, but
training goes through GR00T-H's loader, which does not. `--fix-splits` rewrites
the notation (episode sets unchanged) and backs up the original. Details in
NOTES.md §-1.1.

Everything here either passes or raises. It reports the filter results, the
post-filter split proportions, the Euler wraparound rate, probe motion and
contact force, and checks that parquet row counts equal video frame counts.

Add `--videos` to probe every video rather than one (slow: one `ffprobe` per
file), and `--checkpoint nvidia/GR00T-H-N1.7` to report what the checkpoint
knows about the SonATA embodiment.

### 7. Pure-logic tests

```bash
pytest
```

126 tests, a few seconds, no dataset and no GPU.

Conversion, chunk alignment, baselines, metrics, the evaluation wiring, a full
writer round trip through parquet, and the per-episode result storage.

### 8. Real-data tests

```bash
pytest -m needs_data
```

Includes the 50-episode delta/absolute round trip on real trajectories, the
video-decode check, and the assertions about SonATA's structure that the rest
of the pipeline relies on.

### 9. A complete results table, before any model

```bash
python scripts/run_eval.py --baselines-only
```

Three baselines plus an oracle row that must score exactly zero. This is the
bar the model has to clear, and it exists before there is a model so that
nobody has to decide after the fact what "good" looks like.

### 10. The untrained floor

```bash
python scripts/run_zeroshot.py
```

Expected to be noise, and worth running once anyway — see the script's
docstring and NOTES.md §1.1. It also catches wiring errors cheaply, before a
20,000-step run.

### 11. Fine-tune

```bash
python scripts/run_train.py --dry-run     # print the config and the command
python scripts/run_train.py
```

Generates normalisation statistics if they are missing, writes
`runconfig.json` and `train_config.yaml` into the output directory before the
first step, and launches training.

Statistics and training both run through `scripts/groot_entrypoint.py`, which
registers our modality config *in the same process* before calling GR00T-H.
A plain subprocess call to their launchers would silently re-register NVIDIA's
config instead — see NOTES.md §2.9.

### 12. Evaluate

```bash
python scripts/run_eval.py --model runs/sonata-vision-only/checkpoint-20000
```

Same baselines, same samples, same conversion, one table.

---

## What a run leaves on disk

Every evaluation writes one folder holding everything it produced — the tables,
and each episode's own predictions, targets and per-chunk errors, so a number
can be traced back to the frames it came from.

```
runs/eval/<run>/
  runconfig.json                  what produced all of this
  report.txt                      the printed tables
  test.json                       aggregate summary for the split
  test/
    manifest.json                 methods, horizon, episode list, totals
    episodes.csv                  one row per (episode, method)
    chunks.csv                    one row per (episode, chunk, method)
    episodes/
      episode_000417/
        meta.json                 instruction, phantom, acquisition,
                                  phase counts, paths to source parquet + video
        chunks.csv                this episode's rows only
        arrays.npz                targets and every method's predictions
```

`arrays.npz` per episode:

| key | shape | meaning |
|---|---|---|
| `t` | (S,) | chunk start, indexing the episode's frames |
| `reference_pose` | (S, 6) | absolute pose at `t` — what the chunk is relative to |
| `target` | (S, H, D) | ground truth, reference-relative |
| `pred_<method>` | (S, H, D) | one per method, same space as `target` |
| `force_n`, `speed_mm_s` | (S,) | contact force and probe speed at `t` |
| `phase` | (S,) | approach / contact_onset / sweeping / holding |

D is 9 for rot6d, 6 for euler. Source video and parquet are referenced by path
in `meta.json`, not copied.

Reading one episode back:

```python
from sonata_groot.results import load_episode, worst_episodes
ep = load_episode("runs/eval/baselines/test", 417)
ep["arrays"]["pred_copy_last"].shape       # (S, H, 9)
worst_episodes("runs/eval/baselines/test", "copy_last", n=10)
```

To turn a saved chunk back into absolute poses:

```python
from sonata_groot.actions import from_relative_chunk
poses = from_relative_chunk(ep["arrays"]["pred_copy_last"][3], ep["arrays"]["reference_pose"][3])
```

The per-chunk metrics in the CSVs are computed in the same pass, at full
precision, from the same arrays the printed table saw — `test_results.py`
asserts they aggregate back to it exactly. Pass `--no-arrays` to keep the CSVs
and drop the bulk, or `--no-per-episode` for tables only.

---

## The bar, measured

Real arm test split, horizon 50 (1.67 s), 122 episodes, 5,092 chunks. This is
what a vision-only model has to beat:

| method | trans MAE / mm | rot MAE / deg | endpoint / mm | sign |
|---|---:|---:|---:|---:|
| zero_delta | 20.93 | 4.57 | 40.01 | 0.000 |
| copy_last * | **16.58** | **3.68** | 38.58 | **0.806** |
| constant_velocity * | 17.02 | 3.83 | 39.05 | 0.805 |
| oracle | 0.00 | 0.00 | 0.00 | 1.000 |

`*` reads proprioceptive history the vision-only model does not get.

Two things to carry into the comparison. `copy_last`'s advantage is almost
entirely near-term — 3.4× better than `zero_delta` at step 1, converged by step
50 — so a model that beats it *late* in the chunk is doing something genuinely
different. And errors are dominated by the `approach` phase (45.7 mm against
6.4 mm while sweeping), so a headline mean is largely a statement about
approach.

---

## There is no published number to compare against

The Open-H paper (arXiv 2604.21017v3) reports **only closed-loop task success**:
trials passed, subtask success rates, Clopper-Pearson intervals. There is no
action MSE anywhere in it. The authors are explicit about why — validation loss
on held-out demonstrations is a poor proxy for closed-loop task success in
imitation learning, which is what led them to build a world-model evaluation
pipeline instead.

This study is offline. It measures agreement with recorded operator actions, not
task success. **No number it produces is comparable with any published result**,
and nothing in this repository should be read as if it were. Every comparison
here is internal, and there are exactly three worth making:

1. **Against the three trivial baselines.** The only thing that shows the model
   learned anything at all. At 0.354 mm of probe motion per 30 Hz step,
   `copy_last` is strong -- measured at 16.6 mm translation MAE on the real arm
   test split against zero_delta's 20.9 mm -- and a model that does not clearly
   beat it has learned nothing.
2. **Against the untrained zero-shot floor.** Shows the fine-tune moved
   something. SonATA's action head starts untrained (see NOTES.md), so this
   floor is genuinely a floor.
3. **Between ablations on the identical split.** Where the findings actually
   live: streams, horizon, language conditioning. These share the conversion,
   the sample set and the metric, so a difference between them is defensible
   even if the conversion itself has a bug.

An offline agreement metric that improves is evidence the policy is imitating
more closely. It is not evidence it would scan a patient.

---

## Reading the results

In this order:

1. **The relative comparison against `copy_last`.** Differences between rows of
   one table share the conversion and the sample set; they are defensible even
   if the conversion has a bug.
2. **Per-phase and per-horizon-step breakdowns.** A single mean is dominated by
   the `holding` phase, which is the easy part. At the default horizon of 50 the
   chunk spans **1.67 s**, so the headline comparison is step 1 (33 ms ahead)
   against step 50 (1.67 s ahead); the tables carry a wall-clock column because
   "step 50" alone means nothing to a reader.
3. **Directional sign agreement.** SonATA's probe moves 0.354 mm per 30 Hz
   step at the median, so a model predicting near-zero motion everywhere scores
   well on any distance metric and at chance here. The bar is `copy_last` at
   0.806.
4. **Absolute millimetres, last.** They depend on the conversion being right in
   a way the comparisons do not.

Two of the three baselines (`copy_last`, `constant_velocity`, marked `*`) read
proprioceptive pose history that the vision-only model never sees. `zero_delta`
is the only strictly equal-footing comparison. Do not drop that caveat.

---

## Why vision-only

Because that is how the model was trained. Table S2 of the Open-H paper lists
**State dropout 100%** — state was dropped entirely during post-training.
Vision-only is the conservative choice here, not the adventurous one.

`configs/embodiment.yaml` expresses it the way GR00T-H does, with
`state_dropout_prob_per_embodiment: 1.0`, which replaces the encoded state
features with a learned mask token and applies deterministically at inference.

It would be the right call independently, for a reason specific to this dataset:
`meta/modality.json` builds the state group's `eef_pose` from the `action`
column, so the model's notion of where the probe is now and the target it is
asked to predict are the same numbers at the same timestep. Joint angles are a
weaker version of the same thing — seven joint angles determine end-effector
pose through forward kinematics. Irrelevant at 100% dropout; central to any
future study that turns state back on. Details in NOTES.md.

---

## Layout

```
configs/
  dataset.yaml        subset, filters, streams, horizon, splits
  embodiment.yaml     tag, checkpoint, vision-only setting
  train.yaml          memory budget, what to tune, optimisation
  eval.yaml           splits, stride, metric parameters
src/sonata_groot/
  actions.py          relative EEF actions with 6D rotation, and chunking
  dataset.py          local LeRobot reader, arm filter, splits, samples
  metrics.py          mm and degrees, per phase, per step, sign agreement
  normalize.py        temporal z-score: per-timestep stats, [-5, 5] clipping
  baselines.py        zero-delta, copy-last, constant-velocity, oracle
  evaluate.py         one pass, every predictor, one table
  embodiment.py       GR00T-H registration and checkpoint introspection
  modality.py         modality.json generation and verification
  train.py            wrapper around GR00T-H's launcher, with an OOM guard
  writer.py           LeRobot v2.1 writer for our own rig
  results.py          per-episode predictions, targets and metrics on disk
  runconfig.py        the frozen artifact beside every run
scripts/
  check_env.py        preflight: versions, ffmpeg, configs, GPU, checkpoint
  download_openh.py   dataset download (provided; unmodified)
  groot_entrypoint.py registers our modality config, then calls GR00T-H
  verify_dataset.py   integrity assertions -- run first
  run_zeroshot.py     the untrained floor
  run_train.py        fine-tuning
  run_eval.py         baselines, model, tables
tests/
  test_actions.py     conversion and chunk alignment      pure logic
  test_baselines.py   baselines, metrics, evaluation wiring pure logic
  test_writer.py      synthetic write/read round trip      pure logic
  test_results.py     per-episode storage round trip       pure logic
  test_normalize.py   temporal z-score properties          pure logic
  test_imports.py     no GPU library imported at import time
  test_dataset.py     real SonATA                          needs_data
```

No module imports torch, transformers, pandas, pyarrow or gr00t at module
scope; `test_imports.py` enforces it. That is what makes `pytest` meaningful on
a machine with none of them.

---

## Recording our own demonstrations

`src/sonata_groot/writer.py` emits LeRobot v2.1 matching SonATA's structure, so
a recording from our own rig loads through `dataset.py` and GR00T-H's loader
with no special cases. It diverges in seven named places, each fixing something
found in SonATA's data — six-joint state, quaternion rotation storage, measured
pose kept apart from the commanded action, force/torque in `observation.state`,
phantom as a controlled enum, acquisition parameters validated at write time,
and an annotation group written from the start. The reasons are in the module
docstring so they are not "corrected" back.

```python
from sonata_groot.writer import LeRobotWriter

writer = LeRobotWriter("/data/ours/arm_v1", robot_type="ur5e")
for recording in recordings:
    writer.add_episode(recording)      # resamples to 30 Hz, validates, writes
writer.close()                          # all six meta files
```

Then prepare it the same way as SonATA:

```bash
python -c "from sonata_groot.modality import verify_modality_json as v; v('/data/ours/arm_v1')"
python scripts/run_train.py --root /data/ours
```

Note that our pose columns are `xyz + quaternion`, 7 wide, so the embodiment's
`ActionConfig` needs `input_rotation_format="quat"` and
`reference_rotation_format="quat"` rather than SonATA's `"euler"`. `writer.py`'s
`modality_json()` docstring says so at the point it matters.
