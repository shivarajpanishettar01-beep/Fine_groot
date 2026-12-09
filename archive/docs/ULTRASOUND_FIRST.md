# Making GR00T-H an ultrasound-first policy

Written 2026-09-12/13, against the measured state of this repo. Every claim that
comes from our own runs cites the number; every claim that comes from the
literature cites the paper. Ranked by expected value **for the stated goal**,
which is not "beat `copy_last`" — it is:

> a policy good enough to sit in the loop while a human collects 30–50 varied
> phantom episodes on the UR7e, safely and faster than pure teleoperation.

That bar changes the engineering. A collection assistant may be *worse* than a
human at tracking, as long as it is **smooth, safe, and never surprising**. It
must know when it does not know.

---

## 0. The diagnosis that drives everything below

The rig result (`rig_force_18hz_v2` val, vision-only, ckpt-2000):

| method | trans MAE | vs `copy_last` |
|---|---|---|
| `constant_velocity` | 0.412 mm | 0.91x |
| `copy_last` | 0.452 mm | 1.00x |
| **policy** | **0.797 mm** | **1.77x** |
| `zero_delta` | 1.222 mm | 2.70x |

Per phase, the policy **beats** `zero_delta` in sweeping, contact onset and
approach, and **loses** in holding (0.455 vs 0.236). It cannot tell that the
probe should be still.

This is not a capacity problem and not a data-scale problem. It is **partial
observability**. The policy sees one B-mode frame and a force vector. A single
B-mode frame of a stationary probe and of a probe sweeping at 5 mm/s are nearly
identical images. Nothing in the observation distinguishes them, so the optimal
single-frame predictor emits the *average* motion of the training distribution —
which is exactly the observed failure: it keeps moving when it should hold, and
`copy_last`/`constant_velocity` (which read pose history the policy never sees)
beat it precisely because velocity is the missing variable.

**Everything in section 1 follows from this.** Fix the observability before
spending a month on data.

---

## 1. Ranked interventions

### 1.1 Temporal context — image history T=2..4  *(highest value, already supported)*

Consecutive B-mode frames carry probe motion directly: **speckle decorrelates as
a function of out-of-plane displacement**, and in-plane motion shows up as
translation of the tissue pattern. Two frames make velocity observable; the
model no longer has to guess it.

- Supported today: `EmbodimentConfig.image_history` builds
  `delta_indices=list(range(-(T-1), 1))` (`embodiment.py:239`), and
  `allow_padding: true` is already wired for it (`train.py:292`) — without which
  step 0 of an episode asks for frame -(T-1) and silently wraps to the END of
  the episode. That trap is already documented and handled.
- Cost: memory. The existing hist4 config drops to `global_batch_size 2`,
  `gradient_accumulation_steps 16` to hold effective batch 32.
- **Prediction to pre-register:** if partial observability is the mechanism, the
  hold-phase gap closes substantially while the sweep phase moves little. If
  holding does *not* improve, the mechanism is wrong and this document's
  ranking is wrong — which is worth knowing for one run.
- T=2 is the cheap probe; T=4 is the published setting. Start at T=2.

### 1.2 Unfreeze the vision encoder (`tune_visual`)  *(ready to run)*

SigLIP has never seen B-mode ultrasound. Frozen, it maps every US frame into a
region of feature space it was never trained to resolve. NVIDIA's own
post-training guidance for new embodiments recommends fine-tuning the visual
backbone, projector and diffusion model for best results; the stock recipe
freezes the backbone and leans on state dropout and colour jitter so the policy
uses vision — an assumption that holds for natural-image manipulation and is
untested for greyscale B-mode.

TUM's 287 train episodes / 141,738 frames is the only regime here where
unfreezing is defensible (5 rig episodes would memorise). The A/B profile exists
and differs in exactly one field (verified).

This is also the **cheap test of the MAE-pretraining hypothesis**: if unfreezing
moves the result by less than the ~0.5% run-to-run noise floor, the backbone is
not the bottleneck and ultrasound-specific visual pretraining will not rescue
it. One flag instead of a week.

### 1.3 Replace colour jitter with ultrasound physics augmentation  *(and fix a likely bug)*

Current augmentation is `brightness 0.12, contrast 0.15, saturation 0.15,
hue 0.02` plus `random_rotation_angle: 5`.

**Two problems.**

1. **`saturation` and `hue` are no-ops on B-mode.** The image is greyscale. Two
   of the four jitter knobs do nothing, so the effective augmentation is weaker
   than the recipe claims.
2. **`random_rotation_angle: 5` is worse than a no-op — it is plausibly
   harmful.** The ultrasound image plane *is* the probe frame. The action is a
   displacement expressed in that frame. Rotating the image by 5 degrees without
   applying the same rotation to the action label teaches the policy that a
   rotated anatomy maps to an unrotated action — destroying exactly the
   image-to-motion equivariance an ultrasound servoing policy needs. For an
   external third-person camera, image rotation is a harmless nuisance
   augmentation; for a probe-mounted imaging plane it is a label corruption.
   **This should be measured, then most likely set to 0 for ultrasound streams.**

**What to use instead** — augmentations that model real ultrasound variation:

| augmentation | what it models | source |
|---|---|---|
| multiplicative speckle (Rayleigh/Gamma) | scatterer realisation, gain | Singla et al., *Speckle and Shadows* (PMLR 172) |
| depth-dependent gain / TGC curve | time-gain-compensation the sonographer turns | *Revisiting Data Augmentation for Ultrasound Images* (arXiv:2501.13193) |
| acoustic shadowing wedges | bone, gas, poor coupling | Singla et al. |
| log-compression / dynamic-range jitter | machine preset differences | arXiv:2501.13193 |
| sector-mask preserving crop | never crop away the sector geometry | this repo's own finding |

That last row matters here specifically: `DATA-US-POS` is **three imaging
domains**, separated by sector-mask IoU 0.99–1.00 within group and 0.58–0.77
across. The sector mask is a domain label the model can trivially latch onto.
Augmentation that perturbs the image *inside* the sector while preserving the
mask attacks that shortcut; a crop that mangles the mask creates a new one.

### 1.4 Confidence maps — the interpretable "am I imaging anything?" signal

Karamalis et al. introduced the ultrasound confidence map: a per-pixel estimate
of signal quality from a random-walk model of sound propagation, high where the
beam reached and returned, low in shadow and where coupling failed. Chatelain &
Krupa used it as the feature in a visual-servoing law for image-quality
optimisation; Jiang et al. use confidence optimisation for normal positioning
and for repositioning. It is the standard quality observable in robotic
ultrasound, it is cheap, and it needs no labels.

Two uses here, in increasing ambition:

1. **As a gate (do this first).** Compute mean confidence in the sector per
   frame. If it collapses, the probe has lost coupling — pause autonomous
   motion and hand back to the human. This is a *safety and usability* feature
   for the collection assistant, and it needs no retraining at all.
2. **As an auxiliary head.** Predict the confidence map (or its scalar mean)
   alongside the action. Auxiliary dense prediction gives the encoder a reason
   to represent acoustic contact rather than texture, and gives the operator an
   interpretable read of what the policy thinks it is seeing.

For a data-collection assistant, (1) is worth more than most of section 1 —
because the dominant failure of an unattended scanner is scanning nothing.

### 1.5 Make the force channel say what a sonographer regulates

`force_torque` is in state as raw values. A sonographer does not regulate raw
force, they regulate **contact-force error against a target** and they respond
to its **rate of change**. Both are one line of derived state each, and both are
physically the control variable in the force-guided robotic-ultrasound
literature (admittance/impedance control with a force setpoint is the standard
architecture).

`derived_state.py` already has the machinery (`add_state_delta`). Adding
`force_error = F_z - F_target` and `dF/dt` is cheap and testable offline.

### 1.6 Phase-aware training and a hold deadband

The failure is phase-specific, so measure and treat it per phase:

- **Inference deadband (free, today).** If the predicted translation magnitude
  is below a threshold, emit exactly zero. The evaluator already has
  `sign_deadband_mm: 0.1`; the *policy output* has no such gate. For a
  collection assistant, a probe that is still when unsure is strictly better
  than one that drifts.
- **Auxiliary phase head.** Predict {approach, contact-onset, sweep, hold} as a
  4-way classification alongside the action. Labels are derivable from the
  existing phase segmentation used in the per-phase eval.
- **Phase-balanced sampling.** Holding is under-represented relative to its
  importance; sweeping dominates the loss.

### 1.7 Inference-time chunking and the latency tail  *(required before the arm moves)*

Measured: `n=12, mean 163.5 ms, median 94.1 ms, p95 484.2 ms, max 783.0 ms`.
An 18 Hz per-step loop needs 55 ms and is impossible. Chunked execution at
0.89 s per chunk works on the median and **not** on the tail — a 783 ms forward
consumes most of the chunk it was meant to replace.

- A **watchdog that holds the last pose on overrun is mandatory**, not optional.
- Adaptive/real-time action chunking (arXiv:2604.04161) addresses exactly this
  regime: overlap chunk inference with execution and blend, instead of stalling.
- `sonata_groot.safety` (the action envelope: 38/38 measured blow-ups bounded,
  and on 48 other chunks it moved z closer to truth 48/48) must be in the path
  under every method.

### 1.8 Data — the real lever, which is the point of the whole exercise

6 `clp-*` phantom episodes / 6,053 frames is below any reasonable floor. The
literature puts useful imitation-learning datasets for a task like this at
30–50 varied episodes, which is roughly **one hour of robot time**. The month is
the collection pipeline, not the collection.

Hence the goal: a policy good enough to make that hour pleasant.

---

## 2. What "good enough to collect data" actually requires

Not accuracy. Four properties, in order:

1. **Never moves fast when uncertain.** Deadband + safety envelope + confidence
   gate (1.4.1, 1.6, `sonata_groot.safety`).
2. **Holds still on command and by default.** (1.1, 1.6)
3. **Degrades to the human instantly.** Watchdog, single override input,
   last-pose hold on any overrun or exception. (1.7)
4. **Records everything it did, including the overrides.** The overrides are the
   most valuable frames in the dataset — they are labelled corrections, i.e.
   DAgger data, worth more per frame than nominal sweeps.

Item 4 is the flywheel: shared autonomy where the human corrects the policy
turns every collection session into targeted training data. That is the pipeline
worth building, and it is a *software* deliverable, not a modelling one.

---

## 3. Recommended order

| # | change | cost | risk | why now |
|---|---|---|---|---|
| 1 | image history T=2 | 1 run | low | the diagnosed mechanism |
| 2 | `tune_visual` A/B | 1 run | low | already built, settles the backbone question |
| 3 | `random_rotation_angle: 0` for US | free | low | plausible label corruption |
| 4 | US physics augmentation | 1 run | med | replaces two no-op jitter knobs |
| 5 | confidence gate | CPU only | low | biggest safety win per line |
| 6 | force error / dF/dt state | CPU only | low | the actual control variable |
| 7 | deadband + watchdog | CPU only | low | required before the arm moves |
| 8 | phase head | code | med | targets the measured failure |

Items 3, 5, 6, 7 need no GPU and no new data. Items 1 and 2 are one run each.

---

## 4. Sources

- Karamalis et al., ultrasound confidence maps (random-walk sound-propagation model).
- Chatelain & Krupa, *Optimization of ultrasound image quality via visual servoing*, ICRA 2015.
- Jiang et al., *Machine Learning in Robotic Ultrasound Imaging*, Annual Review of Control, Robotics, and Autonomous Systems.
- Jiang et al., *Intelligent robotic sonographer: mutual-information-based disentangled reward learning from few demonstrations*, IJRR 2024.
- Singla et al., *Speckle and Shadows: Ultrasound-specific Physics-based Data Augmentation*, PMLR 172, 2022.
- *Revisiting Data Augmentation for Ultrasound Images*, arXiv:2501.13193.
- *Adaptive Action Chunking at Inference-time for Vision-Language-Action Models*, arXiv:2604.04161.
- NVIDIA, *Post-Training Isaac GR00T N1.5 for LeRobot SO-101*, and Isaac-GR00T repository guidance on `tune_visual` / new embodiments.
- *Robotic Ultrasound Imaging: State-of-the-Art and Future Perspectives*, arXiv:2307.05545.
