# us_teleop vein_1 + vein_2: preliminary results (2026-11-28)

GR00T-H-N1.7 fine-tuned on UR7e teleop demos. One model for both veins (the instruction picks the vein).
The split is by session, so the test episodes come from a different day than training.
Scores are open-loop: the error between the predicted and the recorded probe path over the next 1.07 s (16 steps at 15 Hz).
`copy_last` = repeat the last step's motion. It reads no image.

## Data
- 119 episodes: train 47 (vein_1 1123 + vein_2 1124, success+recovery), test 50 (vein_1 1124 + vein_2 1125), failure 22.
- 15 Hz grid, header-stamp clock, H.264 CRF 12 (42-50 dB PSNR vs raw), 5.1 GB.

## Main table (test, 50 episodes, 4,334 chunks)
| arm | inputs | seed | trans MAE mm | rot MAE deg |
|---|---|---|---|---|
| A | B-mode + pose_delta + force | 42 | 1.655 | 1.28 |
| A | same | 43 | 1.697 | n/a |
| B | A + wrist D415 | 42 | 1.501 | 1.25 |
| C | B + TPV webcam | 42 | 1.531 | 1.36 |
| copy_last | none (motion only) | n/a | **1.073** | **0.12** |
| constant_velocity | none | n/a | 1.089 | 0.12 |
| zero_delta | none | n/a | 3.705 | 0.16 |

- Seed gap for arm A is 0.04 mm.
- A to B (adding the wrist camera) is -0.15 mm. That is 3.6x the seed gap, but B has only one seed so far.
- B to C (adding TPV) is +0.03 mm, within noise.
- Every arm is worse than copy_last.

## Diagnosis: overfitting to the training sessions, not a bug
Arm A seed 42, 12 episodes per split, stride 10:

| | model | copy_last |
|---|---|---|
| TRAIN episodes | **1.03 mm** | 1.24 |
| TEST episodes | 1.82 | **1.06** |

By phase on train vs test:
| phase | train: model | train: copy_last | test: model | test: copy_last |
|---|---|---|---|---|
| sweeping | **0.96** | 1.78 | 1.87 | **1.21** |
| contact onset | **1.18** | 1.45 | 1.59 | **0.95** |
| holding | **0.67** | 0.76 | 2.02 | **0.75** |

The model learns the task on its own sessions: it beats copy_last by 17% overall and by 46% while sweeping. It does not carry over to another day's session.

## The rotation error is a property of the action format, not of the policy
- The decode round-trip is lossless (`scripts/check_decode_roundtrip_quat.py`): 1e-5 mm, 0.00000 deg.
- GR00T-H's REL_XYZ_ROT6D normalises translation only. rot6d is emitted raw.
- An output error of sigma = 0.01 costs 0.045 mm on translation but 0.91 deg on rotation.
- The observed 1.25-1.36 deg corresponds to sigma of about 0.014.
- The demos barely rotate, so copy_last gets 0.12 deg.

## Issues found and status
1. **Split leakage (fixed in analysis, still to fix for training).**
   - GR00T-H reads info.json ranges as inclusive, so test episode 47 was trained on.
   - It is these models' best test episode (B: 1.03 mm).
   - Excluding it moves every test mean by less than 0.01 mm.
   - Run `verify_dataset.py --fix-splits` before any further training.
2. Watchdog counting bug: it never fired. Fixed and tested 2026-11-28.

## Not yet run
- B and C seed 43: paused for this diagnosis.
- vein_3 held-out, momentum, force and image-swap tests: the post runner is paused.
