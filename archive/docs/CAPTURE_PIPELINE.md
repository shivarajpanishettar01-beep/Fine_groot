# Capturing wave-1 data: rosbag → LeRobot → a new embodiment

Written 2026-09-14, after E8 showed that a probe-mounted camera is worth
0.645× against 0.901× on held-out data. This is the path from an arm with a
camera on it to a dataset GR00T-H will train on.

Three stages, and the order matters: **record → convert → declare**. Each one
has a failure that is invisible until the next one, so each ends with a check.

---

## 0. What already works, and what you have to add

| piece | state |
|---|---|
| rosbag2 → LeRobot v2.1 conversion | **done** — `scripts/convert_rig_bags.py` |
| uniform 18 Hz grid, no timing gaps | **done** — `--fill-gaps` is the default |
| pose SLERP, wrench interpolation | **done** |
| multiple image streams | **done 2026-09-14** — `--camera TOPIC=NAME` |
| a camera publishing on the arm | **yours to add** |
| an embodiment declaring the new views | **yours to add** (§3) |

So the code is ready. What is missing is a topic.

---

## 1. Record

### What to publish

The converter reads four kinds of topic, on the **bag receive clock**:

| topic | type | notes |
|---|---|---|
| `us_image` | `sensor_msgs/Image` | payload must be **PNG bytes** — the rig's existing quirk |
| `tcp_pose` | `geometry_msgs/PoseStamped` | xyz + quaternion |
| `tcp_wrench` | `geometry_msgs/WrenchStamped` | force + torque; optional but wanted |
| *your camera* | `sensor_msgs/Image` | payload **PNG or JPEG**, not raw |

**Encode the camera at record time.** A raw `sensor_msgs/Image` is rejected with
an explicit message rather than silently mis-decoded. JPEG at quality ~90 is
right: it is a natural-image stream and the bag is otherwise enormous.

    ros2 run image_transport republish raw in:=/wrist_cam/image_raw \
        compressed out:=/wrist_cam/image_png

### Rate and sync

The **ultrasound fixes the grid**; every other stream is resampled onto it by
nearest frame. So the camera does not have to match the ultrasound's rate, and a
camera dropout appears as a repeated frame rather than a hole in the timeline.
That property is load-bearing: GR00T-H chunks by index, not by time, so rows
must stay uniformly spaced.

Aim for a camera at or above the ultrasound rate (~18 Hz). Below it, frames
repeat — which is recorded honestly in `episodes.jsonl` as `camera_filled`, so
check that number rather than assuming.

**Do not** try to hardware-sync the two. Nearest-frame on a common receive clock
is accurate to half a frame interval (~28 ms at 18 Hz), which is well inside the
horizon the policy predicts over.

### The recording itself

    ros2 bag record -o wave1_clp_001 \
        /us_image /tcp_pose /tcp_wrench /wrist_cam/image_png

One bag per episode, named by imaging domain (`clp-*` for the vascular phantom,
following `rig.BAG_GROUPS`). **Record your corrections too** — when you override
the arm, those frames are labelled corrections and are worth more per frame than
nominal sweeps.

### Check before you collect fifty

Record **one** thirty-second bag and convert it (§2). Do not collect a dataset
against an unverified pipeline. What this catches: a camera pointed past the
contact patch, a raw-image topic, a mount that vibrates, a clock that is not the
receive clock.

---

## 2. Convert

    python scripts/convert_rig_bags.py \
        --src ../data/WAVE1 --out ../data/openh/Ultrasound/rig_wave1 \
        --camera /wrist_cam/image_png=wrist_camera \
        --fps 18 --dry-run

Drop `--dry-run` when the plan looks right. Then:

    python scripts/verify_dataset.py --config-dir configs/profiles/<profile>

### What you get

    rig_wave1/
      data/chunk-000/episode_000000.parquet      state, action, force, timestamp
      videos/episode_000000/
        observation.images.ultrasound.mp4
        observation.images.wrist_camera.mp4      <- new
      meta/info.json                             image_streams: [ultrasound, wrist_camera]
      meta/episodes.jsonl                        camera_filled per episode

### Two things the converter refuses to do

- **Mix episodes with and without a camera.** An embodiment declares a fixed
  `streams:` list; an episode missing one fails at load time, hours into a run.
  Convert pre-camera bags into a separate dataset.
- **Guess an encoding.** Raw image payloads are rejected by name, not decoded
  on a hunch.

### Check

    python -c "
    import json,glob,pandas as pd,numpy as np
    d='../data/openh/Ultrasound/rig_wave1'
    print(json.load(open(d+'/meta/info.json'))['image_streams'])
    for r in map(json.loads, open(d+'/meta/episodes.jsonl')):
        print(r['episode_index'], r['length'], r.get('camera_filled'))
    dt=np.diff(pd.read_parquet(glob.glob(d+'/data/*/*.parquet')[0]).timestamp.values)
    print('dt uniform:', np.allclose(dt, dt[0]), dt[0])"

`dt uniform: True` is the one that matters.

---

## 3. Declare a new embodiment

An embodiment is where the model learns what it is looking at. Adding a view
means a new profile, not an edit to an existing one — `rig18v2` and its results
must keep meaning what they meant.

    configs/profiles/rig_wave1/
      dataset.yaml      streams: [wrist_camera, ultrasound]   # external context first
      embodiment.yaml   streams: [wrist_camera, ultrasound]   # MUST match, same order
      train.yaml        base_model: the E8 checkpoint
      eval.yaml

### The fields that matter

```yaml
# embodiment.yaml
tag: NEW_EMBODIMENT          # or TUM_SONATA_FRANKA to inherit slot 7's head
base_model: runs/tum-wrist-us/checkpoint-20000
streams:                     # order is asserted against dataset.yaml
  - wrist_camera
  - ultrasound
state_dropout_prob: 0.0
state_keys_when_not_masked: [force_torque, pose_delta]
proprioceptive_state_keys:   [force_torque, pose_delta]
rotation_format: quat        # the rig stores quaternions; TUM stores Euler
action_horizon: 16           # 0.89 s at 18 Hz
language_key: task
```

**Which tag?** `TUM_SONATA_FRANKA` inherits the projector E8 trained, which is
the point of having trained it — the head already knows wrist+ultrasound. A
fresh `NEW_EMBODIMENT` slot starts cold and needs far more data. Use the former
unless the action space genuinely differs.

**`streams` order is asserted** between `dataset.yaml` and `embodiment.yaml`,
because it is the order the model receives views in. Getting it wrong is a
silent quality loss, not a crash.

**`rotation_format: quat`** — the rig stores xyz+quat, TUM stores Euler. This is
per-dataset and has been a source of error before.

### Then

    python scripts/run_train.py --config-dir configs/profiles/rig_wave1 --force-stats

`--force-stats` is required: the state vector and stream count both changed, and
stale statistics miscalibrate every action.

---

## 4. The traps, from this project's own history

- **Never reuse a training output directory.** `save_total_limit` rotates
  checkpoints out; it has destroyed two of this project's best models.
- **Units.** The rig is metric, HKBU is millimetric. A checkpoint emits its
  *training* unit. Getting it wrong is a silent 1000× that looks like divergence.
- **Seed every eval** (`--seed 0`). Unseeded runs of identical weights differ by
  ~0.5%, enough to hide a real effect.
- **Score all checkpoints, then prune.** The optimum has been at step 2,000 of
  10,000 before now.
- **Select on val, never on test.** The TUM test split is already spent for the
  E7/E8 pair.
- **Read per-episode, partitioned by displacement.** The aggregate has twice
  hidden the failure that mattered — `scripts/episode_report.py`.
