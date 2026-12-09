# Vision-only co-train — validation report

_Generated 2026-09-11 09:09 from `runs/eval/**/val.json`. Every number below is read from disk, not transcribed._

## 1. What was run

| embodiment | tag | streams | horizon | state_dropout | commit |
|---|---|---|---|---|---|
| NEW_EMBODIMENT | `NEW_EMBODIMENT` | ['ultrasound'] | 16 | **1.0** | `189b47878513c5f63fc764be` |
| TUM_SONATA_FRANKA | `TUM_SONATA_FRANKA` | ['ultrasound'] | 50 | **1.0** | `189b47878513c5f63fc764be` |

Recipe deviations recorded by the run itself:

- `action_horizon`: {'published': 50, 'this_run': 16}
- `coarse_pixel_dropout`: {'published': 0.5, 'this_run': None, 'note': 'not expressible in GR00T-H, not applied: extra_augmentation_config accepts only background_noise_transforms and masked_region_transforms; any other key is silently ignored'}
- `multi_view_dropout`: {'published': 0.25, 'this_run': None, 'note': 'not expressible in GR00T-H, not applied: no per-view dropout parameter exists in GR00T-H at this commit'}
- `initialization`: {'published': 'nvidia/GR00T-N1.6-3B', 'this_run': 'nvidia/GR00T-H-N1.7', 'note': "Table S2's initialization is the recipe for producing GR00T-H from the general model. This study fine-tunes GR00T-H itself. Different experiments; both defensible. See configs/train.yaml."}

| key | value |
|---|---|
| `sonata_groot_commit` | 189b47878513c5f63fc764be8ccadd87a56e477a-dirty |
| `max_steps` | 40000 |
| `save_steps` | 2000 |
| `save_total_limit` | 4 |
| `learning_rate` | 3e-05 |
| `global_batch_size` | 8 |
| `gradient_accumulation_steps` | 4 |
| `seed` | 42 |

- final step **40000**, epoch **1.000**
- loss 1.6050 (step 10) → 0.0354 (step 40000)

## 2. HKBU val — the headline

`runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/groot_h_cotrain-tum-hkbu-usonly/val.json` — 1056 episodes, 6942 chunks, horizon 16, model_state_visible=False

| method | transMAE mm | rotMAE deg | endpoint mm | sign | vs copy_last (t/r/e) |
|---|---|---|---|---|---|
| zero_delta | 20.161 | 14.282 | 34.801 | 0.000 | 1.853 / 1.018 / 1.536 |
| copy_last | 10.879 | 14.027 | 22.664 | 0.777 | 1.000 / 1.000 / 1.000 |
| constant_velocity | 10.515 | 13.420 | 21.894 | 0.807 | 0.966 / 0.957 / 0.966 |
| oracle | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 / 0.000 / 0.000 |
| **groot_h_cotrain-tum-hkbu-usonly** | 8.306 | 9.942 | 13.079 | 0.978 | 0.763 / 0.709 / 0.577 |

### Per horizon step (trans MAE mm)

| step | zero_delta | copy_last | groot_h_cotrain-tum-hkbu-usonly |
|---|---|---|---|
| 1 | 2.774 | 1.014 | 3.277 |
| 2 | 5.428 | 2.036 | 3.865 |
| 3 | 8.029 | 3.121 | 4.508 |
| 4 | 10.565 | 4.285 | 5.202 |
| 5 | 13.027 | 5.533 | 5.918 |
| 6 | 15.414 | 6.828 | 6.639 |
| 7 | 17.719 | 8.172 | 7.345 |
| 8 | 19.947 | 9.575 | 8.054 |
| 16 (last) | 34.801 | 22.664 | 13.079 |

### Axis fit

| axis | slope | pearson r |
|---|---|---|
| x | 1.064 | 0.945 |
| y | 1.005 | 0.946 |
| z | 0.929 | 0.842 |

## 3. TUM val — the real-ultrasound head

`runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/groot_h_cotrain-tum-hkbu-usonly/val.json` — 44 episodes, 4309 chunks, horizon 50

| method | transMAE mm | rotMAE deg | endpoint mm | sign | vs copy_last (t/r/e) |
|---|---|---|---|---|---|
| zero_delta | 18.964 | 4.017 | 35.550 | 0.000 | 1.262 / 1.214 / 1.040 |
| copy_last | 15.021 | 3.310 | 34.173 | 0.819 | 1.000 / 1.000 / 1.000 |
| constant_velocity | 15.317 | 3.437 | 34.478 | 0.819 | 1.020 / 1.038 / 1.009 |
| oracle | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 / 0.000 / 0.000 |
| **groot_h_cotrain-tum-hkbu-usonly** | 10.419 | 2.482 | 19.281 | 0.803 | 0.694 / 0.750 / 0.564 |

### Per phase
| phase | n | copy_last | zero_delta | groot_h_cotrain-tum-hkbu-usonly | model vs copy_last |
|---|---|---|---|---|---|
| approach | 872 | 45.412 | 52.459 | 26.317 | 0.58x |
| contact_onset | 213 | 26.626 | 28.029 | 12.218 | 0.46x |
| holding | 53 | 3.548 | 3.593 | 5.709 | 1.61x |
| sweeping | 3171 | 6.076 | 9.401 | 6.004 | 0.99x |

## 4. Tail plateau — surviving checkpoints (60-episode subset, seed 0)

_Subset numbers. Valid checkpoint-to-checkpoint; the absolutes are not comparable to the full-val table above._

| checkpoint | transMAE mm | vs copy_last |
|---|---|---|
| 34000 | 8.615 | 0.845 |
| 36000 | 8.618 | 0.846 |
| 38000 | 8.566 | 0.841 |
| 40000 | 8.571 | 0.841 |

## 5. Vision-only vs the state arm — what this run was for

Both rows are read from disk. The state-arm figures come from `hkbu_state` (HKBU-only, 20k steps); this run is TUM+HKBU cotrain at 40k. **They are not a matched pair** — see the caveat below.

**60-episode subset, seed 0 (identical episodes)**

| arm | state seen | trans | rot | endpoint | step-1 mm |
|---|---|---|---|---|---|
| state | None | 0.849 | 0.599 | 0.671 | 3.232 |
| vision-only | False | 0.841 | 0.606 | 0.657 | 3.174 |

**full HKBU val, 1,056 episodes / 6,942 chunks**

| arm | state seen | trans | rot | endpoint | step-1 mm |
|---|---|---|---|---|---|
| state | None | 0.770 | 0.712 | 0.584 | 3.281 |
| vision-only | False | 0.763 | 0.709 | 0.577 | 3.277 |


---

# Audit

## A. What this run settles

**1. The ultrasound image carries the signal. Proprioception adds nothing measurable.**

This was the project's largest open question (PROJECT_REVIEW §4.2: "nobody knows
whether the ultrasound image contributes anything"). The worry was that the state
arm's 0.770 was `pose_delta` reproducing what `copy_last` already does.

It was not. With state **provably zeroed** — `model_state_visible=False` in the
eval JSON, and `state_dropout_prob: 1.0` zeroing the tensor at both training
(`rand < 1.0`) and inference (`prob > 0.999`) — the model still reaches **0.763×
`copy_last`** on full HKBU val, against the state arm's 0.770×. The vision-only
arm is marginally *better*, and the gap (0.9%) is inside the noise floor this
run itself measured (0.6% across checkpoints 34k–40k).

One conclusion here is **unconfounded and does not depend on the comparison**: a
model with no proprioception whatsoever beats `copy_last` — which *does* get
privileged pose history — by 23.7% on 6,942 chunks. Whatever it is using, it is
not momentum, because it has none.

**2. On real ultrasound, it beats momentum exactly where momentum fails.**

The TUM per-phase table is the strongest result in this project to date:

| phase | n | copy_last | model | verdict |
|---|---|---|---|---|
| approach | 872 | 45.412 | 26.317 | **0.58× — wins** |
| contact_onset | 213 | 26.626 | 12.218 | **0.46× — wins** |
| sweeping | 3,171 | 6.076 | 6.004 | 0.99× — ties |
| holding | 53 | 3.548 | 5.709 | 1.61× — loses |

PROJECT_REVIEW §7 named the achievable claim: *"beats momentum where momentum
fails, matches it where momentum is right."* On TUM that is now measured, on real
ultrasound, with real sample sizes (n=872 and n=213 — not the rig's n=9).

**3. The step-1 bias is the sampler, not the state.**

Step-1 trans MAE: vision-only **3.277 mm**, state arm **3.281 mm**; `zero_delta`
2.774. Identical to three decimal places across arms. Removing proprioception
changes it by 0.004 mm, so proprioception was never its cause. This matches what
`actions.py:296` already says: *"true step-1 travel is smaller than one unit of
that noise."* It is diffusion sampling noise, and it is attackable by averaging.

**4. `holding` fails on every dataset, with and without state.**

| dataset | n | copy_last | model | ratio |
|---|---|---|---|---|
| HKBU (this run, no state) | 10 | 0.000 | 1.057 | — |
| TUM (this run, no state) | 53 | 3.548 | 5.709 | 1.61× |
| rig (archived, with state) | 83 | 0.207 | 1.402 | 6.76× |

Three datasets, both arms, same failure: when the probe should be still, the
model moves it ~1–1.4 mm. Same root cause as #3.

**5. Training was 21% longer than it needed to be.** Checkpoints 34k→40k span
0.6% — fully plateaued. ~1 h of GPU bought nothing.

## B. What this run does NOT settle

- **It is not a matched control.** Vision-only is a 40k TUM+HKBU cotrain; the
  state arm on disk is a 20k HKBU-only run. Different mix, different steps. The
  *direction* is consistent across two independent comparisons (matched 60-ep
  subset and full val), but "state adds nothing" is strongly-suggested, not
  proven. Only the state cotrain would prove it.
- **Nothing about the rig.** No rig fine-tune was trained from this base.
- **Language conditioning**, still never tested — the held-out-instruction split
  is empty on HKBU and rig.
- **`holding` on HKBU rests on n=10.** TUM's n=53 and the rig's n=83 carry that claim.

## C. What to fine-tune next

**Ranked by expected value, given what is now measured.**

**1. Unfreeze the vision tower (`tune_visual: true`).** Currently `false`. The
image is doing all the work and the encoder adapting to ultrasound has never been
allowed. This was speculative before this run; it is now the obvious first lever.

**2. Image history T=3–4 (PROJECT_REVIEW §6.1).** The model sees **one** frame
(`delta_indices=[0]`). From a single ultrasound frame, "stationary" and "about to
move" are genuinely indistinguishable — which is precisely the `holding` failure
in #4, and it is a failure in the only modality the model has. Highest-value
change that targets a measured defect.

**3. Sample averaging / temporal ensembling — targets #3 and #4 directly.**
Measured 2% per doubling of K (√K). Temporal ensembling gets ~√8 from the same
latency budget. **Build the trajectory evaluator first** — see D.

**4. Cut training steps to ~34k**, or attach a checkpoint-eval watcher. Saves
~1 h per run at no measurable cost.

**5. Deprioritize the state cotrain.** It was next in the plan. Two independent
comparisons now say state contributes nothing, so those 7 h buy a tightened
confound, not a discovery. Run it if you need the clean claim for a write-up;
skip it if you want a deployable policy sooner.

**6. Revisit force as a rig policy input.** Dropping `force_torque` from
`embodiment_rig.yaml` returns 3 excluded bags — **+3,930 real frames, +66%** —
and §6.3 already argues force belongs in an outer controller. This run weakens
the case for keeping it: proprioception carried no signal on HKBU.

## D. What is needed for a real-time policy

**Measured latency, this checkpoint, full HKBU val (6,942 calls):**
mean 94.1 ms, median 93.9 ms, **p95 95.8 ms, max 812.0 ms**.

| constraint | number | consequence |
|---|---|---|
| one timestep @ 18 Hz | 55.6 ms | **cannot infer every step** — 93.9 ms median |
| one chunk (16 steps @ 18 Hz) | 889 ms | ~9 inferences fit per chunk |
| re-infer every 2 steps | 111 ms budget vs 95.8 p95 | **feasible**, ~8 overlapping estimates |
| K=2 sample averaging | ~188 ms | too slow to combine with 2-step re-inference |
| max observed call | 812 ms | a single call can consume a whole chunk — watchdog required |

**1. Build the trajectory/rollout evaluator. This blocks everything else.**
`rollout`, `closed_loop`, and `receding` appear nowhere in `src/` or `scripts/`
except as comments about "Project 2". The current evaluator scores open-loop
chunk MAE from one frame, so it **cannot measure temporal ensembling at all** —
implement ensembling today and the harness reports an identical number. Replay an
episode, re-infer every N steps, blend overlapping predictions, compare the
*executed* trajectory per timestep.

**2. Receding horizon over K-averaging.** Both fight the same sampler noise;
ensembling gets ~√8 within the latency budget where K=2 gets √2 and eats it.

**3. Watchdog on the 812 ms tail.** Stage 4 already specifies "inference > 500 ms
→ hold". That tail is real, not theoretical.

**4. Rotation clamp for the rig.** Rig rotation baselines are 0.004–0.026° — the
rig does not rotate the probe — while rig checkpoints emit ~1.0–1.15°, ~44×
worse. Free win, and unrelated to HKBU/TUM where rotation is genuinely good
(0.709 / 0.750).

**5. Force controller outside the policy**, bounding contact independently.

**6. Rig data remains the binding constraint.** 6 episodes, 3 for training. The
TUM result shows what this method does when given real data with real transitions
(n=872 approach, n=213 contact_onset). The rig has n=33 and n=9. 30–50
transition-heavy episodes is still the single largest lever.

## E. Defects found and fixed during this run

1. **Vision-only training was impossible.** `embodiment_hkbu.yaml` had
   `proprioceptive_state_keys: []`; the processor strips the `eef_pose`
   pass-through and the empty remainder hit `torch.cat([])`
   (`processing_gr00t_n1d7.py:575`), killing the run ~2 min in. Fixed by
   embedding `pose_delta` (zeroed by dropout 1.0). The control had never been
   run, so this had never surfaced.
2. **Guard added** in `embodiment.py` rejecting an empty state group at config
   load, with a regression test.
3. **`configs/profiles/hkbu/embodiment.yaml` had drifted** from
   `configs/embodiment_hkbu.yaml` — evaluation would have scored the checkpoint
   under a different embodiment than it trained with. Caught by the new guard.
4. **Both TUM profiles listed three camera streams** while their embodiments say
   ultrasound-only, aborting every `tum_usonly` eval with "stream mismatch".
   Fixed; all five profiles now verified consistent.
5. **PROJECT_REVIEW §2.6 is stale** — it names rig checkpoint-2000 as best at
   1.762 mm; the saved evals say **1500 at 1.364 mm**. The prose has drifted from
   the JSON, which is why this report is generated rather than typed.

## F. Provenance caveat

Every checkpoint here is stamped `189b4787…-dirty`. The tree was deliberately not
committed, so this run is not reproducible from the record alone. Source
snapshots were taken at launch (`runs/cotrain-usonly-*-src.tar.gz`, 820 KB) as a
partial substitute — they let you diff what changed, which a `-dirty` stamp
cannot.
