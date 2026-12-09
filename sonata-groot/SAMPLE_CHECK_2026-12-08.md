# Sample session check — 2026-12-08

> **Update, same day: the project pivoted to detection, and the capture protocol is now v2.** What still holds:
> 5 (speed), 6 (force), 7 (frame averaging), 9 (storage) and the converter fix. What changed:
> - 1 (key marks) and 4 (branch command) are no longer needed; labels come from the per-frame phrases.
> - 2 (free-air start, lift-off) is fine if each is ≤ 2 s; those frames are now hard negatives.
> - 3 (fixed lengths) matters **more** now: fixed lengths are what let elapsed time predict the view.
> See `CAPTURE_PROTOCOL.md` v2.

The sample session `us_teleop/bifurcated_vein/session_20261207` has 4 episodes: 2 success, 2 recovery, 14 GB. I
converted it to LeRobot and checked it against `CAPTURE_PROTOCOL.md`.

The bags were not changed. The converted copy is in the session scratchpad. The stand-in label sheet says
`both` for every episode.

## Works (no change needed)

| Check | Result |
|---|---|
| All topics present | B-mode 27.4 Hz, pose / wrench / twist 50 Hz, wrist 14.9 Hz. No gaps over 2× the period |
| Wrist–B-mode sync | median 16.8 ms, p95 31.9 ms (the gate is < 20 ms median) |
| Conversion | 4 episodes, 2990 frames at 15 Hz, in 100 s. Parquet rows match the video frames in all 3 streams |
| `verify_dataset.py --config-dir configs/profiles/bif2_s42 --videos` | all checks pass. `modality.json` is the UR layout |
| Action alignment | detected `next_pose`, the same as the `bif2_*` profiles |
| `/teleop/twist` | present, frame `probe`, exported as `observation.meta.teleop_twist` |
| Force mode | while in contact, motion along the probe axis is about 0.27 mm/s against about 9 mm/s in-plane, and probe-axis commands are about 1–2% of frames. R4 holds |
| Tests | 572 pass, 3 skip |

## Fixed in code today

- **The `bifurcated_vein` folder name broke the default instruction.**
  - Without a label sheet, the converter made "Scan vein vein with the ultrasound probe." from the folder name.
  - Now, for any folder that isn't `vein_<N>`, it stops and asks for `labels_<session>.csv`.
  - Test added: `tests/test_us_teleop.py::test_vein_task_refuses_unnumbered_folder`.

## Recording problems: fix these before the real capture

The table lists them most serious first. Each one breaks a protocol rule, and the "Seen in the sample" column is
what the 4 episodes actually show.

| # | Problem | Seen in the sample | Why it matters | Protocol rule |
|---|---|---|---|---|
| 1 | **No key marks** | `/episode/marks` is recorded but has **0 messages** in all 4 bags | No view-onset or view-complete time, so no stop-head or view-head labels and no time-to-view | R1, R9 |
| 2 | **Episodes start in free air and end lifted off** | First contact at 11.7–17.2 s; lift-off at 27.7 / 34.5 / 48.5 / 51.9 s. Only **40–66 %** of frames are in contact | The last frames, which should be the held complete view, are a retreat in air. About half of every episode is a free-air approach, which the closed-loop policy won't do (it starts in contact) | §4 steps 1, 3, 8; gate "contact never lost" |
| 3 | **Fixed lengths by type** | success = 40.1 s, recovery = 60.1 s exactly; ended by a timer, not key B | Episode length then gives away success vs recovery. Under the protocol, a recovery that hits 60 s counts as a timeout failure | R2, §4 Timing |
| 4 | **No branch command** | `instruction` holds the free-text description; there is no label sheet and no A / B / both | The converter now refuses (see above); with the old code the model would have trained on the wrong sentence | §2.4, §5 |
| 5 | **Speed over the limit, and stepped** | Commanded in-plane speed is almost always 0 or 10 mm/s (keyboard). Max 14.1 mm/s (two keys at once) in all 4; episode 4 reached **21–29.7 mm/s** | Breaks the ≤ 10 mm/s gate; the policy learns two speeds instead of a smooth one | R3 |
| 6 | **Force** | Episode 4 peaks at **15.3 N** (\|F\|). The recorder's flag uses the probe axis (8.0 N) and says OK | Decide one rule. The protocol means \|F\| > 15 N → discard | R5 |
| 7 | **Frame averaging is still 4** | `frame_info.processing.frame_averaging = 4` | The image lags the pose by about 150 ms | R7 |
| 8 | **No start-pose grid** | `start_pose` is null in all 4 | The start poses won't be spread out evenly, and the test can't control for them | §2.3 |
| 9 | **Disk space** | 70 MB/s, i.e. 2.8 GB per 40 s episode. The TPV webcam takes **39 %** (30 Hz raw RGB) and is unused. The data SSD has **83 GB free**, about 25 episodes | 300 episodes at about 50 s each would need roughly 1 TB | new R10 |

## What a good episode looks like

The recording starts with the probe already in contact at the start pose, force settled at the setpoint, then
1 s still. The operator scans at 10 mm/s or less with no lift-off. Key A marks the view appearing, key B marks the
view complete, and recording stops 1 s after B. That row of the label sheet then gets the command (A / B / both),
the start pose and the outcome.

## Before the first real session

1. **Recorder:** make keys A/B/R/F publish on `/episode/marks`. Make key B stop the recording 1 s later, with a 60 s
   timeout. Then run the 20 s R9 test and check that `ros2 bag info` shows 4 marks.
2. **Start each recording in contact:** move to the start pose, settle the force, then press Record. Turn off
   `record_from_free_air`.
3. **Speed:** cap the speed on the vector norm, or use the SpaceMouse. Keep the speed boxes fixed at 10 mm/s during a take.
4. **Frame averaging:** set it to 1 or 2.
5. **Storage:** drop `/tpv/camera/color/image_raw`, or record it at 15 Hz. Free space on the data SSD, or use a
   bigger drive. Without TPV the rate is about 43 MB/s, so 300 × 50 s ≈ 650 GB.
6. **Label sheet:** fill in `labels_<session>.csv` during capture (command, start pose, outcome). Put descriptions in
   `notes`, not in `instruction`.
7. **Then:** record the first real session, run the converter and `verify_dataset.py` on it the same day, and send
   it to me before recording more.
