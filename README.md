# sonata-groot

Offline evaluation and fine-tuning of NVIDIA's GR00T-H on robotic-ultrasound
data, across three embodiments.

> **New here? Read [`STORY.md`](STORY.md) first** — one page on what this
> project did, what it found, and why, with every number sourced to a file.
> Then [`HANDOFF.md`](HANDOFF.md) for the current state, and
> [`docs/README.md`](docs/README.md) for the map.
>
> The one-line version: **what worked was giving the policy another
> observation (a second camera, 33.7× the noise floor), not giving it more
> capacity to interpret the one it had (0.3–1.4×).**

How closely does the model reproduce what the operator did, given only what the
probe saw? No closed loop, no simulator. Predicted action chunks are compared
against recorded actions, against three baselines, on the same frames, through
the same conversion.

| dataset | what it is | episodes | role |
|---|---|---|---|
| **TUM SonATA** | real teleoperation, 3 cameras + ultrasound, 30 Hz | 2,397 | training / eval |
| **HKBU Ultravision** | physics-simulated liver ultrasound, 20 Hz | 6,732 | training / eval |
| **our UR rig** | real robot, ultrasound + pose + force, ~18 Hz | 6 | transfer / validation |

The current direction is **ultrasound-only**: one ultrasound frame plus a task
string (and, in the state arm, the arm's own proprioception) → a chunk of future
probe actions. No external cameras, because the deployment rig has none.

### Where to start

`README.md` and `HANDOFF.md` are at the root; every other document lives in
`docs/` (indexed in [docs/README.md](docs/README.md)). They are **not** all
current — this table says which is which, so nothing has to be read to find
that out. Code and scripts that referenced them by path were updated with the
move; `pytest` and the profile dry-runs were re-run afterwards.

**Current — read these:**

| document | for |
|---|---|
| **[HANDOFF.md](HANDOFF.md)** | **state of play. Read first.** |
| **[docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md)** | **what to run next, and how to compare it** |
| **[docs/TRAINING.md](docs/TRAINING.md)** | **the runbook — read this to train anything** |
| [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md) | collecting a better rig dataset: the protocol, the action envelope, and the GR00T-H-only scope decision |
| [docs/OVERNIGHT_REPORT.md](docs/OVERNIGHT_REPORT.md) | 2026-09-12 results: per-episode, the z-axis blow-ups, what was changed |
| [docs/PROJECT_REVIEW.md](docs/PROJECT_REVIEW.md) | the full measured record |
| [docs/NOTES.md](docs/NOTES.md) | what was measured against the real data; read before trusting a number |

**Historical — accurate for when they were written, superseded since:**

| document | for | superseded by |
|---|---|---|
| [docs/ERROR_REDUCTION_REPORT.md](docs/ERROR_REDUCTION_REPORT.md) | where the model fails and why | its §3 experiment table — those plans were never run and are archived in `experiments/registry-archive-project1.json` |
| [docs/REPORT_USONLY.md](docs/REPORT_USONLY.md) | the ultrasound-only arm write-up | docs/PROJECT_REVIEW.md |
| [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md) | what is publishable, what is missing | `paper/` itself |
| [docs/PROJECT1_REPORT.md](docs/PROJECT1_REPORT.md) | the frozen observation/action contract for Project 2 | still authoritative for the contract |
| [docs/AUDIT.md](docs/AUDIT.md) | judging a finished run from its text artifacts | — |

### Where things live

    docs/                       all documentation except README/HANDOFF; see docs/README.md
    configs/profiles/<name>/    one directory per experiment variant
    data/openh/Ultrasound/      datasets (rig_force_18hz, _v2, hkbu_all, sonata_all)
    runs/<name>/                training runs; never reused, one run one directory
    runs/eval/<name>/           THE PERMANENT RECORD. Do not delete.
    runs/logs/                  console logs from every run
    runs/archive/               inert run artifacts, kept for provenance
    runs/data_quality*/         dataset-quality analysis output
    experiments/                run registry + selection rule
    paper/                      LaTeX; `make figures` regenerates from runs/eval/

Two findings worth knowing before you interpret anything: SonATA contains **100
groups of byte-identical episodes**, 51 of them spanning train/val/test (fixed by
`verify_dataset.py --dedup`), and its split ranges are written with an exclusive
end while GR00T-H's parser reads them as inclusive (`--fix-splits`).

### Config profiles

Variants live in `configs/profiles/<name>/`; every script takes `--config-dir`,
so a variant runs without overwriting the defaults:

```bash
export SONATA_ROOT=<your data root>
./scripts/train_profile.sh hkbu_state          # preflight -> dedup -> stats -> train
```

`hkbu` · `hkbu_state` · `tum_usonly` · `tum_usonly_state` · `rig18`

---

## Requirements

| | | |
|---|---|---|
| **Python** | **3.10, exactly** | GR00T-H's `pyproject.toml` declares `requires-python = "==3.10.*"`. Its pinned torch, transformers and flash-attn wheels are built for cp310; 3.11 resolves to different wheels or fails outright. Pin it — don't raise it. |
| GPU | 1 × 48 GB | Hard ceiling. Only needed for tier 3 below. **Blackwell (sm_120) needs the cu128 torch build** — see the error guide. |
| CUDA toolkit | `nvcc`, major version matching torch | `flash-attn` compiles kernels at install time. A driver alone is not enough — see "If flash-attn fails". |
| ffmpeg | ≥ 6.0, with AV1 | SonATA video is AV1. Several builds decode it to an empty array *without raising*. conda-forge's ffmpeg is built with libdav1d. Not installable via pip. |
| Disk | dataset + checkpoints | 2,397 episodes × 3 AV1 streams. Run `download_openh.py --list` for actual counts before committing. |

Everything is installed from two sources and no others: the light stack —
either `environment.yml` (conda) **or** `requirements.txt` (pip) — plus
GR00T-H's own `pip install -e .` for the entire GPU stack with its exact pins.
This repository declares **no** runtime dependencies of its own, so it cannot
pull a second, conflicting torch. Whichever light-stack file you use, ffmpeg and
Python 3.10 are handled outside pip (see step 1).

### Three tiers

The bring-up is staged so a partial environment is still useful:

| tier | needs | unblocks |
|---|---|---|
| **1** | `environment.yml` or `requirements.txt` | `pytest` — conversion, chunk alignment, metrics, baselines, writer round trip |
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

Follow these in order. Tiers 1 and 2 have been exercised on a laptop (284 tests
pass, all three datasets load, baselines and the full error analysis run there);
**tier 3 -- GR00T-H, the GPU, training -- has never been run and is what this
bring-up is for.** `scripts/check_env.py` is the first check that the GPU stack
works, and the first training step is the first check that it is *configured*.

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

Two ways in. Both need **Python 3.10 exactly** (GR00T-H's wheels are cp310) and
**ffmpeg with an AV1 decoder** (SonATA video is AV1). Neither the interpreter
version nor the ffmpeg binary can come from `pip`, so those two are handled the
same way regardless of which path you pick.

**Option A — conda (one command does everything, including ffmpeg):**

```bash
conda env create -f environment.yml && conda activate sonata-groot
```

**Option B — pip / requirements.txt** (if you prefer pip, or the env already
exists). Create the 3.10 interpreter, install the light stack, then add ffmpeg
separately because pip cannot provide the binary:

```bash
conda create -n shiv_offline python=3.10 && conda activate shiv_offline
```
```bash
pip install -r requirements.txt
```
```bash
conda install -c conda-forge ffmpeg        # AV1 decoder; or your system ffmpeg
```

Either way, verify ffmpeg can actually decode AV1 — this is the single most
common silent failure:

```bash
ffmpeg -hide_banner -decoders | grep -i av1        # want a line with libdav1d
```

Then confirm tier 1 before going further:

```bash
python scripts/check_env.py --tier 1
```

Now install this package and GR00T-H. GR00T-H brings the entire GPU stack with
exact pins; both `environment.yml` and `requirements.txt` deliberately omit
torch so only one thing resolves it.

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
is a `TODO(workstation)` in docs/NOTES.md, and the honest fallback is a prebuilt
wheel rather than silently disabling attention you assumed you had.

---

## Errors you will probably hit

Every one of these was hit on a real Blackwell workstation bringing this up.
They are ordered by when they occur. None is a bug in this repo; all are
environment or dataset facts, and each has a one-command fix.

### `ffprobe not found on PATH` / video decodes to nothing

**Where:** `verify_dataset.py`, or any real-data test.
**Cause:** ffmpeg/ffprobe absent, or an ffmpeg without an AV1 decoder. SonATA
video is AV1; some builds return an empty array instead of raising, so this repo
shells out to ffprobe and fails loudly on purpose.
**Fix:**

```bash
conda install -c conda-forge ffmpeg
```
```bash
ffmpeg -hide_banner -decoders | grep -i av1        # must show libdav1d
```

If you see an AV1 *encoder* but no *decoder*, that build cannot read the
dataset. conda-forge's is built with libdav1d.

### `no kernel image is available for execution on the device`

**Where:** the first `.cuda()` call, or model load, on a new GPU.
**Cause:** the installed torch has no compiled kernels for your GPU's compute
capability. On **Blackwell (RTX PRO 5000 / 6000, sm_120)** the default
`+cu126` torch only goes up to sm_90 and errors here.
**Fix:** install the CUDA 12.8 build, which carries sm_120 kernels:

```bash
pip install torch==2.7.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
```
```bash
python -c "import torch; print(torch.zeros(1).cuda())"   # want: tensor([0.], device='cuda:0'), no warning
```

Check your build with `python -c "import torch; print(torch.__version__)"` — a
`+cu126` or `+cu121` suffix on a Blackwell card is the tell. If `cu128` still
warns about sm_120, jump to `torch==2.8.0` from the same index (a recorded
recipe deviation, which `runconfig.py` captures).

### flash-attn install silently upgrades torch, breaking everything

**Where:** right after reinstalling torch, if you run
`pip install flash-attn ... --force-reinstall`.
**Cause:** `--force-reinstall` follows flash-attn's *unpinned* `torch`
dependency and pulls the newest torch from PyPI — undoing the cu128 build you
just installed and dragging numpy/einops off GR00T-H's pins. You will see a wall
of `gr00t 0.1.0 requires torch==2.7.1, but you have torch 2.13.0`.
**Fix:** never `--force-reinstall` flash-attn. Reinstall the correct torch, then
install flash-attn with `--no-deps` so it cannot touch torch:

```bash
pip install torch==2.7.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
```
```bash
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-deps --force-reinstall
```
```bash
pip install numpy==1.26.4 einops==0.8.1        # restore the two pins it bumped
```

Then confirm the whole set at once:

```bash
python -c "import torch, flash_attn, numpy, einops; print(torch.__version__, flash_attn.__version__, numpy.__version__, einops.__version__)"
```

Want `2.7.1+cu128 2.7.4.post1 1.26.4 0.8.1`.

### `Embodiment tag 'NEW_EMBODIMENT' is not supported by this checkpoint`

**Where:** `run_zeroshot.py`.
**This is not an error to fix — it is the result.** GR00T-H refuses to run
`NEW_EMBODIMENT` against the base checkpoint because SonATA's action head was
never trained (it is absent from the released training mix; the script prints
`in_release_training_mix: False`). There is no zero-shot prediction to obtain.
**What to do:** skip zero-shot entirely. Your floor is the trivial baselines
(step 9). Do **not** substitute another robot's tag (e.g. `TUD_TUNDRA_UR5E`) —
that loads a head trained for a different kinematic chain and produces
confidently wrong output. Go straight to fine-tuning, which is where
`NEW_EMBODIMENT` becomes valid. See docs/NOTES.md §0.2.

### `/usr/bin/ld: cannot find -lcuda`

**Where:** building the trainer, via a Triton JIT compile (pulled in by
DeepSpeed's ops, `torch.compile`, or the trainer's model-unwrap probe).
**Cause:** Triton compiles a small CUDA helper and links it with `-lcuda`.
`libcuda.so` is the NVIDIA *driver* library — not part of any CUDA pip wheel —
and the driver installs only the versioned `libcuda.so.1`. The linker's `-lcuda`
needs the unversioned name.
**Fix:** `scripts/groot_entrypoint.py` now locates `libcuda.so.1` and creates
the missing symlink automatically, so a fresh `run_train.py` handles it. To do
it by hand in the current shell:

```bash
LIBCUDA=$(find /usr /opt -name 'libcuda.so.1' 2>/dev/null | head -1); mkdir -p ~/.cache/sonata-groot/cuda_stub && ln -sf "$LIBCUDA" ~/.cache/sonata-groot/cuda_stub/libcuda.so && export LIBRARY_PATH=~/.cache/sonata-groot/cuda_stub:$LIBRARY_PATH LD_LIBRARY_PATH=~/.cache/sonata-groot/cuda_stub:$LD_LIBRARY_PATH
```

The exports live only in that shell, so launch training in the same one.

### `Flash Attention 2 only supports float16 and bfloat16 … current dtype is torch.float32`

**Where:** trainer setup. Usually a **warning, not a failure** — GR00T-H applies
bf16 autocast during the step.
**Fix, only if step 1 actually errors on it:** set `load_bf16: true` in
`configs/train.yaml` and relaunch. Do not change it pre-emptively.

### `split ranges are not a clean partition` / two episodes in two splits

**Where:** training, or `verify_dataset.py`.
**Cause:** SonATA writes split ranges with a Python-slice *exclusive* end;
GR00T-H's loader reads them as *inclusive*, putting episode 1677 in both train
and val and 1915 in both val and test.
**Fix:** run once, before training, on every fresh copy of the dataset:

```bash
python scripts/verify_dataset.py --fix-splits
```

It rewrites the notation (episode sets unchanged) and backs up the original.
Details in docs/NOTES.md §-1.1.

### CUDA out of memory

**Where:** the first training step.
**Fix, in order:** lower `image_crop_size`, then drop `global_batch_size` to 1,
then drop a video stream in `configs/train.yaml`. The action horizon is **not** a
memory lever — the model always pads to its internal max, so shortening it saves
nothing. `train.py` prints the full config and this ordered list on OOM.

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
docs/NOTES.md §-1.1.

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
docstring and docs/NOTES.md §1.1. It also catches wiring errors cheaply, before a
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
config instead — see docs/NOTES.md §2.9.

### 12. Evaluate

```bash
python scripts/run_eval.py --model runs/sonata-vision-only/checkpoint-20000
```

Same baselines, same samples, same conversion, one table.

### 13. Figures

Add `--figures` to any eval to render the standard set, or produce them after
the fact from a finished run -- no dataset, no GPU, no GR00T-H, just the saved
result tree:

```bash
python scripts/run_viz.py --run runs/eval/checkpoint-17000-all --split test
```

Five views, each tied to a question worth asking: error against horizon step
(does the model beat `copy_last` *late* in the chunk, not only at step 1);
error by contact phase (where the error lives, and whether directional sign
agreement survives); per-episode scatter (is the win broad or a few easy
episodes); a per-episode action timeline (predicted vs ground-truth motion over
time, shaded by phase); and a probe-path trajectory. The per-episode figures
default to the best/median/worst episodes so the spread is shown, not a
flattering pick. Plotted errors are computed with the same `metrics` functions
the tables use, and `tests/test_visualization.py` pins that they agree.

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
   something. SonATA's action head starts untrained (see docs/NOTES.md), so this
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
future study that turns state back on. Details in docs/NOTES.md.

---

## Layout

```
environment.yml       light stack via conda (includes ffmpeg)
requirements.txt      light stack via pip (ffmpeg installed separately)
pyproject.toml        the package; declares no runtime deps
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
  visualization.py    offline figures from a saved run -- no dataset or GPU
  error_analysis.py   where/why the model errs: horizon, buckets, correlations
  experiments.py      experiment registry + validation-only model selection
  data_quality.py     dataset defects: duplicates, leakage, discontinuities
  dedup.py            drop byte-identical duplicate episodes, re-split, reversibly
  contract.py         frozen observation/action spec for Project 2
  policy.py           standalone checkpoint loader -- raw arrays in, actions out
  runconfig.py        the frozen artifact beside every run
scripts/
  check_env.py        preflight: versions, ffmpeg, configs, GPU, checkpoint
  download_openh.py   dataset download (provided; unmodified)
  groot_entrypoint.py registers our modality config, then calls GR00T-H
  verify_dataset.py   integrity assertions -- run first
  run_zeroshot.py     the untrained floor
  run_train.py        fine-tuning
  run_eval.py         baselines, model, tables (add --figures to plot)
  run_viz.py          render figures from a finished run, after the fact
  analyze_errors.py   Phase 3/4 error analysis from a finished run
  analyze_data_quality.py  Phase 5 dataset defects + train/test leakage
  compare_experiments.py   registry table + validation-only selection
  package_checkpoint.py    freeze a val-selected checkpoint for Project 2
  policy_contract.py       print what a checkpoint expects + time it
  convert_rig_bags.py      ROS 2 bags -> LeRobot (rig)
  verify_dataset.py --dedup  drop duplicate episodes + re-split (before training)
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
