# V3 — last-12 visual-block adaptation

Record for `configs/profiles/v3_visual_last12` / `runs/V3-visual-last12`.
Written **before the run** so §0 can be scored as written. Companions:
`docs/V1_VISUAL_LAST4.md`, `docs/V2_VISUAL_LAST8.md`,
`docs/AUDIT_AND_ROADMAP.md` §2b (why this arm cannot be read alone).

---

## 0. Pre-registered predictions — SCORE THESE FIRST, AS WRITTEN

Written 2026-09-21, before launch. The point of writing them down is that the
depth-8-vs-depth-4 verdict changed four times in two days by re-slicing the
same two checkpoints; a slice chosen after seeing the result is not
inferential. Score 1–3 before any interpretation, and do not revise them.

**P1. Held-out translation MAE at depth 12 will not improve on depth 8 by more
than the seed-43 gap.**
Basis: depth 4 → 8 moved the full-test paired median by 0.140 mm on a ~14 mm
per-episode error while adding 50.4 M trainable parameters. The same increment
is added here, against the same 1,629-episode train split at
`episode_sampling_rate: 0.1`.
*Scored:* pending.

**P2. Whatever moves will move on the contact axis, not in-plane.**
Basis: 20k steps buy ~2.5% in-plane and 24–30% on contact across both prior
arms; depth 0 → 8 concentrated its gain there (contact 9.277 → 8.939 mm,
−3.6%; in-plane 13.278 → 13.183, −0.7%).
*Scored:* pending.

**P3. `direction_cosine` will not beat momentum.**
Basis: six arms (E7, E8, E9, E10, V1, V2) all sit at 0.81–0.82 against
`copy_last`'s 0.808. If V3 moves it, the partial-observability diagnosis in
`docs/ULTRASOUND_FIRST.md` §0 is wrong and image history is not the next
intervention.
*Scored:* pending.

---

## 1. What this run is

One variable against V2. `diff configs/profiles/v2_visual_last8/train.yaml
configs/profiles/v3_visual_last12/train.yaml` returns exactly three lines:
`unfreeze_last_n` 8 → 12, `output_dir`, archive `dest`. dataset / embodiment /
eval yaml are byte-identical. Seed 42, 20,000 steps, lr 3e-5, batch 4 × 8 = 32,
`lr_scale: 1.0`.

| arm | blocks trainable | trainable params | commit |
|---|---|---|---|
| E8 | none (frozen control) | 0 | `e38ac013` **-dirty** |
| V1 | 20–23 | 50.4 M | `bfea4b5e` clean |
| V2 | 16–23 | 100.8 M | `cfbf9095` clean |
| **V3** | **12–23** | **151.2 M** | pending |

Freeze verified on real Cosmos weights before launch: blocks 0–11 frozen with
no gradient, 12–23 trainable with grad norms 2.54–6.08, `RESULT: PASS`
(`runs/V3-visual-last12/diagnostics/vision_block_map.json`). That check does
**not** exercise gradient checkpointing — the run's own
`diagnostics/gradient_check.json` is the one that decides, and if it says
FAILED the run is not this experiment whatever the scores say.

Memory: depth 4 peaked at 35.0 GiB and depth 8 at 35.8 GiB, so +0.8 GiB per
50.4 M trainable parameters; two-point extrapolation puts depth 12 near
36.6 GiB of 47.3. Activation memory peaks in the first steps, so an OOM
arrives in minutes, not hours. Disk: 231 GB at this schedule against 445 GB
free.

---

## 2. What this run CANNOT establish on its own

**The depth series is n=1 per arm, and that — not the episode count — is the
binding limit.**

Pairing over 444 test episodes tests whether two particular networks differ on
this data. It does not test whether *depth* caused the difference, because
there is one run per depth and the episodes are pseudo-replicates for that
question. Adding episodes buys power on the first question and none on the
second.

The history of the one comparison this project has already made at this
structure:

| slice | n | verdict, depth 8 vs 4 |
|---|---|---|
| val, chunk-weighted aggregate | 44 ep | V2 wins, 6.4% |
| val, paired per-episode, arm-only | 44 ep | null, p = 0.513 |
| test, paired per-episode, arm-only | 84 ep | null, p = 0.665 |
| executor replay, arm-only | 84 ep | null, within 0.011 mm |
| test, paired per-episode, all phantoms | 444 ep | V2 wins, p = 5.0e-05 |

Win → null → null → null → win, same weights throughout.

**So: `v1_visual_last4_seed43` must be scored before any V3 number is quoted.**
It is the only measurement of how far two identical-config runs sit apart, and
therefore the only thing that can say whether a depth gap of ~0.14 mm on a
~14 mm error means anything. `scripts/queue_depth_chapter.sh` enforces the
order: V3 → score → prune → seed-43 → score.

---

## 3. Known confound, deliberately not controlled here

`random_rotation_angle: 5` is active and applies to the B-mode stream. The
ultrasound image plane *is* the probe frame, so rotating the image corresponds
to no probe motion while the action label is unchanged — a false invariance.
A frozen tower cannot adapt to it; an unfrozen one can and will spend capacity
doing so, which predicts deeper unfreezing is penalised more. That makes it a
confound for this series specifically, not a constant that cancels.

Left on deliberately: turning it off here would make V3 incomparable to V1 and
V2. E10 was built to isolate it and **died at step 594 of 20,000, unnoticed for
four days**. If V3 is flat or worse, finishing E10 is the next test, not more
depth. (The launcher now writes `RUN_STATUS.json` on exit, and
`after_training_visual.sh` refuses to score a run that did not reach
`max_steps`, so that specific failure cannot repeat silently.)

---

## 4. Result

Pending. Fill from `results/V3-visual-last12/` and the run's own
`diagnostics/`. Report the paired per-episode comparison with its bootstrap
interval; read the chunk-weighted aggregate last and least.
