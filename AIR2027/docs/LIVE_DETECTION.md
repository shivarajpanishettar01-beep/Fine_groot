# Live detection of the branch view

The detector reads the ultrasound stream and reports when both branches come into view. A person teleoperates the robot. The code
sends nothing to the robot.

**Status (2026-12-24): written, never run.** Do section 2 before the lab session.

| File | Environment | What it does |
|---|---|---|
| `scripts/export_live_detector.py` | analysis | freezes the head, the threshold, the time-only baseline and the LoRA adapters in one folder |
| `scripts/run_live.py` | GPU (`sonata-groot`), ROS 2 sourced | scores the stream and saves every scan |
| `scripts/summarise_live.py` | analysis | scores the session against annotations made afterwards |
| `src/bifdet/live.py`, `src/bifdet/data/frames.py` | both | the shared code |

## 1. Which detector

Use a detector trained on the new recordings (`RERUN_V2.md`). The pilot detector gave a false detection in all eight test scans
of session 2, so use it only to check that the pipeline works.

```bash
BIFDET_RUN=v2 python scripts/export_live_detector.py --dataset <export> --method groot_lora --split s1_to_s2 --seed 0
```

The threshold comes from the training session and is copied unchanged. The folder has an id that changes if any file in it changes,
and every scan stores this id.

## 2. Check before the lab

1. `python -m pytest tests/test_live.py` in the analysis environment. It checks that the online rule and the exported head give the
   same decisions as the offline code.
2. Play one recorded bag through the live code:
   ```bash
   BIFDET_RUN=v2 python scripts/run_live.py --detector results/v2/live_detectors/<name> --session check_1 --bag <bag folder>
   ```
   Compare `scores.csv` with the offline scores of the same episode. Small differences are expected, because the training images
   come from compressed video and the bag holds the raw frames.
3. Open `scan_001/model_input.png` next to a frame of `results/v2/frames/ultrasound_256.npz`. They must have the same crop and shape.
   The pilot videos are 640 x 480, but the current rig sends 793 x 800. If the shapes do not agree, the script refuses to run and
   asks for `--fit`. Choose the option that matches how the training videos were made; do not guess.
4. In the lab, source ROS 2 inside the GPU environment and check `python -c "import rclpy"`. ROS 2 Humble needs Python 3.10, which
   is the version of `sonata-groot`.
5. Read `delay_ms`. It runs from the arrival of a frame in this program to the decision. It does not include the delay of the
   ultrasound machine or of the network.

## 3. Plan of the session

Decide and write down before the first scan:

- the number of scans, with and without the bifurcation (suggested: at least 20 of each), and that no scan is left out afterwards;
- the start position, speed and direction of each scan, in random order, so that the elapsed time does not give the answer away;
- the veins to scan. Veins without a bifurcation are needed to measure false detections.

Use a new session that is not in the training data. Refill or reposition the phantom as in a normal session. Run with `--hide`, so that
the operator does not react to the detector.

```bash
BIFDET_RUN=v2 python scripts/run_live.py --detector results/v2/live_detectors/<name> --session live_<date> --operator op1 --hide
```

Do not change the detector, the threshold or the code during the session. Film the setup if a video is wanted; keep faces and names out of it.

## 4. What is saved

`results/<run>/live/<session>/scan_<number>/`:

| File | Content |
|---|---|
| `frames/*.png`, `frames.csv` | every received frame without loss, with its time stamp |
| `scores.csv` | per scored frame: time since the first scored frame, score, detection (0 or 1), delay in ms |
| `signals.csv` | probe pose and force/torque |
| `model_input.png` | the first image as the model saw it |
| `scan.json` | vein, detector id, threshold, code version, frame counts, and `complete` or `failed` |

If the model is slower than the stream, it always takes the newest frame. Skipped frames are still saved. A failed scan is kept and
counted in the summary. The frames take much disk space; keep a copy of the session on the data SSD, since these files are not in git.

## 5. Annotation and result

A person who has not seen `scores.csv` marks the frames by `LABEL_RULE.md` in a CSV file:

```
scan,state,start_frame,end_frame
1,split,210,236
1,branches,237,390
2,none,,
```

```bash
BIFDET_RUN=v2 python scripts/summarise_live.py --detector results/v2/live_detectors/<name> --session live_<date> --annotations <file>.csv
```

It reports the same measures as the offline replay, for the detector and for the time-only baseline on the same frames, together with
the number of failed scans and the delay. A result from this phantom says nothing about patients.
