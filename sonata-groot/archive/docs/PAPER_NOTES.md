# Paper notes — what we can claim, what we can compare, what is missing

Written 2026-09-09, **before any model has been trained**. Everything below
separates what is already measured from what is predicted, because the
difference is the whole point.

---

## 1. GPU configuration (verified)

The training path is GPU-native; nothing forces CPU.

| setting | value |
|---|---|
| launcher | `torchrun --nproc_per_node=1` → `groot_entrypoint.py train` |
| precision | `bf16: True`, `tf32: True` |
| sharding | DeepSpeed ZeRO-2 |
| memory | `gradient_checkpointing: True`, batch 8 × 4 accum = 32 effective |
| eval | `--device cuda:0` |

If the workstation has more than one GPU, raise `num_gpus` in `configs/train.yaml`
— it flows into `--nproc_per_node`. Confirm the GPU is actually used at step 1
with `nvidia-smi`; a silent CPU fallback would show as ~100× slower steps.

---

## 2. Expected results — honest predictions

None of this is measured yet. It is what the *already-measured* numbers imply.

**Baselines are the bar, and they differ wildly per dataset.** Measured:

| dataset | horizon | `zero_delta` | `copy_last` | sign (copy_last) |
|---|---|---|---|---|
| TUM (arm+abd+thy, 3-stream) | 50 | 30.66 mm | **26.25 mm** | 0.805 |
| HKBU | 16 | 18.1 mm | **15.7 mm** | 0.527 |
| rig (`rig_force`) | 16 | 1.18 mm | **0.475 mm** | 0.941 |

A single "our model gets X mm" claim is meaningless across these. The rig's
motion is so smooth that momentum nearly solves it.

**What I expect from an ultrasound-only model:**

- **It will be worse than the 3-stream model.** The existing 3-stream vision-only
  checkpoint gets 10.70 mm on TUM against `copy_last`'s 26.25. Dropping to one
  view removes the only cues about where the probe is in the workspace. If
  ultrasound-only lands anywhere near 10–15 mm on TUM that is a strong result.
- **It will fail in `approach` and hold up in `sweeping`.** Measured on the
  3-stream model: approach 20.0 mm vs sweeping 5.4 mm, and 77% of the worst-10%
  chunks are approach. Ultrasound is *blind* in free space — no acoustic
  coupling, no signal. Expect this gap to widen, not narrow.
- **Long-horizon error will dominate.** Measured 24.5× growth from t+1 (0.68 mm)
  to t+50 (16.55 mm), with mean ≫ median (tail-driven).
- **Beating `copy_last` on the rig will be hard.** 0.475 mm / 0.941 sign is a
  brutal bar. A model at 1 mm is *below* baseline there while being excellent on
  TUM.
- **Adding force/velocity state should help**, but it also hands the model the
  momentum signal `copy_last` uses — so the state arm's gain is partly "the model
  now has what the baseline had". Report both arms.

**There is an information ceiling.** Several actions are consistent with one
ultrasound frame; the operator's choice is not determined by the image. Action
error will not go to zero, and driving it there is overfitting.

---

## 3. What you can compare against

**Critically: there is no published number to beat.** The Open-H paper reports
*only closed-loop task success* (trials passed, subtask success, Clopper-Pearson
intervals) — no action MSE anywhere. The authors say why: validation loss on
held-out demonstrations is a poor proxy for closed-loop success. **A reviewer
will know this.** Any offline-only paper must confront it head-on rather than
quietly presenting offline metrics as if they were the accepted currency.

So every comparison is internal:

1. **Trivial baselines** (`zero_delta`, `copy_last`, `constant_velocity`, `oracle`)
   — already built, already the strongest honest framing.
2. **Modality ablation** — 1 vs 2 vs 3 streams. Directly answers "what does
   ultrasound alone buy you", which is the paper's actual question.
3. **State ablation** — vision-only vs +force/+velocity (both arms configured).
4. **Cross-domain transfer** — TUM (real teleop) → HKBU (synthetic) → rig (real
   robot). Three domains under one observation contract is genuinely uncommon.
5. **Horizon curves** — error vs prediction distance, per phase.

---

## 4. Candidate contributions, ranked by how defensible they are

**(a) Benchmark integrity audit — strongest, and already measured.**
SonATA/Open-H contains **100 groups of byte-identical episodes (200 episodes)**,
verified identical in the action column *and* in all three video streams (same
md5). **51 groups straddle train/val/test.** Separately, SonATA writes split
ranges with an exclusive end while GR00T-H's parser reads them as inclusive,
putting 2 more episodes in two splits. Both are reproducible, both are fixed by
tooling in this repo, and the impact is quantified (removing the 35 leaked test
episodes moves TUM's headline 10.70 → 10.34 mm — small, because the duplicates
happen to be *harder* episodes, which is itself worth reporting).

This is a real finding about a published benchmark. It is the most novel thing
here and it is already done.

**(b) Ultrasound-only feasibility with a principled phase decomposition.**
The argument that US is *blind* in free space (not merely weak), backed by the
measured approach-vs-sweeping gap, motivating "learn the in-contact policy,
force-control the approach". This is a useful negative/structural result.

**(c) Cross-embodiment ultrasound corpus.** Unifying real teleop, physics-sim,
and a real UR rig under one observation/action contract, with per-embodiment
heads and normalisation. Engineering-heavy but real.

**(d) Sim-to-real transfer (HKBU → rig)** — *if* you run it and it shows
something. Currently unrun.

---

## 5. The gap for CoRL specifically — read this before committing

**CoRL is a robot-learning venue. An offline action-error paper with no
closed-loop result is likely to be rejected**, and the Open-H authors' own
stance gives reviewers the argument ready-made. The honest position:

- What we would have: offline agreement with recorded operator actions.
- What CoRL reviewers will ask: *did the robot acquire the target plane?*

To make it a credible CoRL submission you need **closed-loop rollouts on the
rig**: run the policy, measure task success (e.g. did it reach standard plane P1–P4,
within what tolerance, in how many trials), with confidence intervals. That is
Project 2, and it is the single thing standing between this work and a robotics
venue.

**Realistic options:**

| framing | venue fit | what's missing |
|---|---|---|
| Offline benchmark audit + leakage finding | workshop, or a datasets/benchmarks track | little — mostly written |
| Ultrasound-only VLA feasibility (offline) | medical-imaging venue (MICCAI/IPCAI) tolerates offline metrics better | trained model + ablations |
| Full closed-loop robotic US policy | **CoRL / ICRA / RSS** | closed-loop rollouts on the rig |

My recommendation: **do not aim the offline-only story at CoRL.** Either target a
medical-imaging venue where offline action agreement is an accepted proxy, or
finish the closed-loop rig evaluation and go to CoRL/ICRA with that as the
headline and the offline analysis as supporting material.

---

## 6. Minimum experiment table for a credible submission

Every row on the **same** protocol, selected on **val**, reported once on test.

| # | experiment | status |
|---|---|---|
| 1 | Baselines per dataset | ✅ done |
| 2 | US-only, vision-only — TUM / HKBU | ⏸ not run |
| 3 | US-only + force/velocity state | ⏸ configured, not run |
| 4 | Modality ablation (6 combos) | ⏸ configured, not run |
| 5 | Deduped vs original TUM (leakage impact) | ✅ partially measured |
| 6 | Seed variance (≥2 seeds) | ⏸ configured — **needed**, or small deltas are noise |
| 7 | Transfer: TUM+HKBU → rig | ⏸ not run |
| 8 | Closed-loop rig success | ❌ Project 2 |

Rows 6 and 8 are the ones reviewers will hold you to. Without **6** you cannot
claim an ablation difference is real; without **8** you cannot claim the policy
works on a robot.

---

## 7. What a reviewer will attack, and the honest answer

- *"Offline action error doesn't predict task success."* — True, and the Open-H
  authors said so. Either add closed-loop or scope the claim to imitation
  fidelity and say plainly it is not a claim about scanning competence.
- *"Your rig dataset is 6 episodes of one phantom."* — True. It is a transfer
  probe, not a benchmark. Do not present it as more.
- *"You beat `copy_last` by X — is that within noise?"* — Only answerable with
  multiple seeds (row 6).
- *"HKBU is synthetic."* — True. Any claim that transfers to real anatomy needs
  the real-rig result.
- *"Isn't the state arm just re-deriving the momentum baseline?"* — Partly, yes.
  Report both arms and say so, rather than reporting only the better number.

---

## 8. What is genuinely ours

Worth being precise, since this is what a contributions paragraph must survive:

- The evaluation protocol and its tooling (baselines, per-phase, sign agreement,
  horizon curves, per-episode artifacts, provenance).
- The **leakage and duplicate findings** in a published benchmark, with fixes.
- The **PNG-in-`Image`** and 26× rate-mismatch handling in our own rig capture
  (an engineering note, not a research contribution).
- The unified cross-embodiment ultrasound-only contract.
- The rig dataset itself — small, but ours, and real.

The GR00T-H model, the SonATA and HKBU datasets, and the REL_XYZ_ROT6D
representation are **not** ours and must be cited as given.
