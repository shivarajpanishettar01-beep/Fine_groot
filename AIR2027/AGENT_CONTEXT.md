# AGENT_CONTEXT.md — Read this before doing anything

(As given by the project owner on 2026-12-08. The repo layout spec that came with it is implemented in this repo; the
deviations from it are listed in README.md. Scope changed by the project owner on 2026-12-22: the paper covers
bifurcation-view detection only. Vein identity is no longer a task of the paper.)

## What this project is

A detection-only fork of a dual-head VLA ultrasound paper. The original paper
had two heads: a view head (bifurcation recognition) and a stop head (stop-time
estimation). We are KEEPING ONLY THE VIEW HEAD and turning it into the whole
paper. The stop head, hazard model, commit rule, chunk selector and pause
analysis are DELETED. Do not reintroduce them.

New paper title:
  "VLA-Based Bifurcation-View Detection in Ultrasound:
   A Controlled Session-Held-Out Benchmark"

## What the model does

Input:  a B-mode ultrasound frame (+ optional operator language instruction).
Backbone: GR00T-H vision-language encoder (frozen / LoRA / full variants).
Head:   logistic or 2-layer MLP on mean-pooled image tokens.
Output: per-frame probability of the target view.
Detection rule: threshold crossing after a 1 s refractory window.

One task:
  Branch view = both lumens visible and separate (anatomical claim).

Vein identity (probe on the bifurcated vein or on another vein) was the
secondary task until 2026-12-22. The paper keeps one Discussion sentence on
it, with the caveat that it may reflect tube depth. The code still computes
it because the faithfulness check needs it. Do not add it back to the
abstract, methods, results or tables. Wrong-vein frames stay in the robot
replay, where a detection on them is a false alarm.

## What we are comparing against (and why)

There is NO published paper with a comparable frame-level bifurcation-view
AUROC/AUPRC on a vascular-access phantom. We do not claim SOTA against
unrelated numbers. Our comparison rows are:

1. Chance — sanity.
2. TIME-ONLY CONTROL (mandatory in every detection table).
   Elapsed time in episode -> logistic head -> same detection rule.
   The source paper's own view head scored 0.87 on branch view with this
   control while their fine-tuned features scored 0.18. If we cannot beat
   this control cross-session, we do not have an anatomical detector.
3. Raw-pixel CNN — non-VLA image baseline.
4. Frozen GR00T-H + head — VLA without fine-tuning (paper's floor).
5. LoRA GR00T-H + head — OUR METHOD (detection-objective fine-tuning).
6. Full fine-tune GR00T-H + head — upper bound, expected to overfit.
7. Action-fine-tuned GR00T-H + head — NEGATIVE CONTROL.
   Reproduces the paper's route (action behavior cloning, then freeze).
   Expected to LOSE on branch view. This row is a finding, not a failure.
8. BIFURC-like classical detector — reimplemented on our frames:
   segment lumen -> skeletonize -> detect branch point.
   This is our external-method comparison.
9. ACT encoder + same head — policy-encoder comparison.
10. Diffusion encoder + same head — policy-encoder comparison.

Every backbone exposes the SAME `BaseEncoder.encode() -> pooled tokens`
interface so the SAME head is attached to all of them. That is what makes
the table fair.

## What we are NOT comparing against

- We do not copy numbers from BIFURC [11], AURA-CVC [15], UltraDP [5],
  UltraHiT [18], Jiang et al. [7], Bi et al. [2] or Hase et al. [6].
  None reports our metric. They are Related Work, not table rows.
- We do not use the source paper's 0.88 vein-identity number as a bar to beat.
  It is a same-phantom reference, not SOTA.
- We do not compare ACT/diffusion as end-to-end detectors without the shared
  head. If the encoder does not expose clean pooled features, report it in the
  caption, do not fake a comparison.

## Our fine-tuning strategy (in order)

1. Frozen features + temporal head + language prompt + hard negatives. Safe baseline.
2. LoRA (rank 8-16) on the VLM vision + language transformers,
   trained with detection loss + phase auxiliary. THIS IS "OURS".
3. Full fine-tune only if dataset grows. On current data it overfits.
4. Action fine-tune is the negative control, never the main method.

Data-side (real data only, no simulation):
- ultrasound-realistic augmentation: speckle, gain/contrast/TGC jitter,
  depth attenuation, small elastic deformation, temporal jitter.
- hard negatives mined from our own recordings: one-branch-visible frames,
  frames just before view onset, wrong-vein frames at matched depth,
  probe-lifted frames.
- class-balanced sampling + focal loss.

## Evaluation protocol

Splits: session-held-out only. S1->S2 and S2->S1. Never frame-level splits.
Threshold: selected on the TRAINING session at sens@spec0.90, saved to disk,
loaded unchanged for the test session. Never recomputed on test.
CIs: bootstrap resampled BY EPISODE, not by frame.
Permutation tests: paired, by episode.

Frame-level metrics: AUROC, AUPRC, sens@spec0.90, sens@spec0.95, ECE.
Robot-level metrics (offline replay over real recorded episodes):
  episode detection success, wrong-vein false-positive rate (printed in the
  paper as NT-FP, non-target episodes with a false detection: episodes 1 and 3
  have no wrong-vein frames, and LoRA never fires on a wrong vein), FP/min,
  time-to-detection from human view onset, detection stability.

## The end goal

One of two publishable outcomes, both honest:

POSITIVE:
  LoRA GR00T-H + head beats the time-only control on branch-view AUROC
  cross-session (permutation p < 0.05), with a low wrong-vein FP rate at
  robot level, and beats the BIFURC-like classical baseline.
  Claim: VLA features carry branch-view information that transfers across
  sessions, unlike raw pixels or clock.

NEGATIVE:
  The time-only control still wins and wrong-vein FP rate is high.
  Claim: apparent bifurcation detection on this phantom is timing/depth
  leakage; a time-only control and a wrong-vein FP audit are prerequisites
  for any detection claim. This matches the source paper's own warning and
  is publishable.

We do not know which outcome we will get. Write the abstract and discussion
so both are true under \TBD placeholders.

## The four tables we must produce

Table 1: frame-level cross-session detection (branch view), all rows above.
Table 2: robot-level detection from offline replay (success, wrong-vein FP, FP/min, TTD, stability).
Table 3: ablations (frozen/LoRA/full/action-ft, language on/off, window size, task, session direction).
Table 4: paired permutation tests (ours vs time-only, frozen, raw, BIFURC-like, ACT).

## The figures we must produce

Fig 1: B-mode teaser strip, labelled by phase, no stop signal.
Fig 2: architecture — backbone -> pooled tokens -> head -> threshold+refractory.
       NO action expert, NO stop branch.
Fig 3: detection rule — score vs time with threshold, refractory, TP/FP/FN.
Fig 4: ROC and PR curves, branch view, S1->S2, all methods.
Fig 5: three detection timelines: clean TP, wrong-vein FP, miss.
Fig 6: cross-session degradation bars, other-episode vs new-session AUROC.

## Hard rules for the agent

- Never write code that imports or reimplements a stop head, hazard model,
  survival, commit rule, pinball loss, chunk selector, transition rate,
  pause extraction, marked stops, key A/B, nats-per-step, or intent observability.
- Never invent a number. Use `\TBD{experiment_name}` in LaTeX and raise an
  error in Python if a result file is missing.
- Never select the detection threshold on the test session.
- Never report an AUROC without the time-only control value in the same sentence.
- Never claim SOTA against BIFURC/AURA-CVC/UltraDP/UltraHiT.
- Never present the 0.88 vein-identity number as a target to beat.
- Every backbone must implement `BaseEncoder.encode()`; the head is shared.
- Every table and figure is generated by a script from `results/scores/*.parquet`.
  Do not hand-edit generated LaTeX or PDFs.

## Faithfulness check before any new claim

Step 1: train `groot_frozen + logistic` and reproduce the paper's
        vein-identity 0.88 and branch-view 0.18.
Step 2: train `time_only` and reproduce the paper's 0.87 branch-view control.
If either fails, the data, labels or split is wrong. Fix that first.
Only after both reproduce do we run LoRA and claim improvement.

(Note from the implementation, 2026-12-08: 0.88 / 0.18 come from the paper's *action-fine-tuned* features
(`groot_action_ft`, 3 seeds, wrist + ultrasound tokens), not the base backbone, which gives 0.82 / 0.36. Both are
reproduced exactly by `scripts/check_faithfulness.py`. See README.md.)
