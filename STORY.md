# What this project did, and what it found

One page, then the evidence. Every number here is on disk and every claim
names the file that produced it. Written 2026-09-24.

---

## The question

Can a general robot-foundation model be taught to perform a robotic ultrasound
scan from demonstrations — and if it can, what is actually limiting it?

We fine-tuned NVIDIA's **GR00T-H** on real and simulated ultrasound across
three embodiments, and evaluated it offline against baselines that use no
model at all.

---

## The answer, in one table

Every effect this project measured, expressed against the thing that decides
whether an effect is real — **the spread between two runs of one configuration,
0.524 mm**:

| what we changed | effect | × noise floor | verdict |
|---|---|---|---|
| **Gave the policy a second view** (wrist camera) | **17.635 mm** | **33.7×** | real, unambiguous |
| Trained more of the vision tower (0 → 4 blocks) | 0.708 mm | 1.4× | plausible, not comfortable |
| Trained more still (4 → 8 blocks) | 0.149 mm | 0.3× | below the floor |
| Trained more still (8 → 12 blocks) | 0.234 mm | 0.4× | below the floor |

**One intervention worked, by a factor of 34. It was not capacity — it was an
additional observation.** Three training runs and ~25 GPU-hours spent on
capacity produced effects smaller than the difference between running the same
config twice.

---

## How we got there

### 1. The mechanism works, and the image really is doing something

Transfer plus adaptation takes a policy from 22.2 mm to 1.76 mm on the target
rig with no projector reinitialisation. And the contribution is not smuggled in
through proprioception: an arm trained with `state_dropout_prob: 1.0` — state
provably replaced by a mask token — reaches **0.763× `copy_last`** on
simulation and **0.694×** on real ultrasound, beating momentum hardest exactly
where momentum is blind (`contact_onset` 0.46×, `approach` 0.58×).

→ `docs/REPORT_USONLY.md`

### 2. But the headline metric does not measure the task

The standard offline score is open-loop chunk MAE: given one frame, predict the
operator's next 0.9–1.7 s. On smooth teleoperation that is a **momentum
benchmark**. The tell is in our own baselines — `constant_velocity` reads no
image at all and still beats `copy_last`.

Decomposed by phase, the headline comes from a minority of the data:

| phase | chunks | `copy_last` | best model |
|---|---|---|---|
| approach | 6,339 (31%) | 63.221 | **19.089** |
| contact onset | 1,307 (6%) | 37.462 | **12.875** |
| sweeping | **12,146 (60%)** | 5.931 | 4.972 |
| holding | 417 (2%) | 2.073 | 2.537 — **loses to standing still** |

On 60% of chunks the best model beats momentum by 16%. On `holding`, **every
arm we ever trained is worse than not moving at all.**

→ `paper/` §`sec:phasebreakdown`, `scripts/verify_arms_from_arrays.py`

### 3. The mechanism behind that failure, diagnosed early

A single B-mode frame of a stationary probe and of a probe sweeping at 5 mm/s
are nearly the same image. **Velocity is unobservable from the observation the
policy is given**, so the loss-minimising output is the training set's average
motion — and the probe creeps when it should hold.

Written down on **2026-09-12**, before the experiments that confirmed it.
Everything since agrees: `direction_cosine` stuck at 0.81–0.82 against
momentum's 0.808 across seven arms; `magnitude_ratio` flat at ~0.87; training
buys −2.5% in-plane against −24 to −30% on contact.

→ `docs/ULTRASOUND_FIRST.md` §0

### 4. The experiment that settled it

Two ways to attack a partially observed problem: give the policy **more
capacity** to interpret what it sees, or give it **more to see**.

We ran both, on the same data, same recipe, same seed.

- **More to see** — add a probe-mounted camera: **−17.635 mm**, better on
  **439 of 444** episodes.
- **More capacity** — unfreeze 4, then 8, then 12 of the 24 vision blocks
  (50.4 M → 151.2 M trainable, ~25 GPU-hours): **−0.149 mm** and **−0.234 mm**,
  both below the noise floor.

→ `paper/` §`sec:fullphantom`, §`sec:depth12`

### 5. How we know the difference: we measured the instrument

This project reported the depth comparison **four times in two days with four
different verdicts** — win, null, null, win — on the same two checkpoints,
purely by changing the slice. That is not analysis drift. It is what a
sub-resolution quantity looks like from the inside.

So we built the ruler: **the same configuration, trained twice, seeds 42 and
43.** They differ by **0.524 mm**. The effects being reported were **8–15×
below that.**

Five further measurement failures were found and fixed along the way, each of
which had already entered a written record as a finding — an `oracle` row that
validated nothing, an executor floor of 22 mm reported as zero, a safety
envelope silently clamping 81% of chunks, a ±48% confidence interval used to
adjudicate 2% differences, and a held-out score published under the wrong
checkpoint.

→ `paper/` §`sec:noisefloor`, `docs/EVAL_PITFALLS.md`, `docs/AUDIT_AND_ROADMAP.md`

---

## What this means

**For this system.** The binding constraint is what the policy can *observe*,
not how much of it you train. Keep V1 (depth 4): identical held-out
performance to depth 8 and 12 at a third the trainable parameters.

**For the field.** Action-chunking policies for robotic ultrasound are
routinely evaluated with an open-loop chunk metric that a momentum
extrapolator wins, on aggregates whose intervals are wider than the effects
being claimed, from single runs whose seed-to-seed spread is never measured.
Every one of those produced a false conclusion here, and we have receipts for
each.

---

## What we have not done

- **No closed loop.** Every number is replay against recorded actions. Replay
  scores executor mechanics; it cannot score recovery, and no logged data can.
- **No hardware run.** The best arms require a wrist camera; the UR7e has none
  mounted. The best model this project produced cannot execute a single
  forward pass on its own target hardware.
- **Image history is still untried** — T=2–4 frames, the cheap version of "give
  it more to see", ranked intervention #1 on 2026-09-12 and never run. The
  profile exists: `configs/profiles/tum_usonly_state_hist2`.

---

## Where to go next

| | why |
|---|---|
| **Mount the wrist camera on the UR7e** | the binding constraint since 2026-09-14; makes every good arm deployable and supplies the hardware evidence the work lacks |
| **Run image history (T=2)** | the untested version of the one intervention that demonstrably works, with a falsifiable prediction already on record |
| **Shadow-mode run** | policy live, commanding nothing — the first closed-loop-ish number, and it risks nothing |

**Do not** add a fourth depth arm. Resolving a 0.1 mm effect against a 0.5 mm
floor needs ~3 runs per arm and ~75 GPU-hours to decide something worth a
tenth of a millimetre.

---

## Reading order

1. **`STORY.md`** — this file
2. **`HANDOFF.md`** — current state; what is on disk, what is running, what to verify before touching anything
3. **`docs/README.md`** — map of every document
4. **`paper/main.pdf`** — the full record, 79 pp
