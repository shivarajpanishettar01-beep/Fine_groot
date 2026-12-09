# Building `us-capture`: a standalone dataset-capture project for the UR7e rig

A specification for a project whose only job is to turn a scanning session into
a LeRobot v2.1 dataset with a registered GR00T-H embodiment. It is deliberately
separate from `sonata-groot`: that repo is a research record, full of one-off
evaluation code and half-answered questions, and a capture pipeline should be
boring, tested, and stable while the research around it changes.

Written 2026-09-14. Every rig-specific number here comes from measurements in
`sonata-groot`; nothing is assumed.

---

## 0. What this project owes its caller

One promise, and it is worth stating because everything else follows from it:

> Given a scanning session, produce a dataset that GR00T-H can train on, where
> the timeline is uniform, the units are known, the views are consistent across
> every episode, and the provenance of every frame is recoverable.

Four things, in that order, because each one has silently broken this project
before:

1. **Uniform timeline.** GR00T-H chunks by index, not by time. A dataset with
   ragged intervals trains on time-inconsistent targets and the model looks
   merely mediocre rather than mis-fed.
2. **Known units.** The rig is metric; HKBU is millimetric. A unit error is a
   silent 1000× that reads as a diverged model. It has happened three times.
3. **Consistent views.** An embodiment declares a fixed `streams` list. One
   episode missing a camera fails at load, hours into a run.
4. **Recoverable provenance.** Which bag, which frame, what was interpolated,
   what was repeated. Without it a suspicious number cannot be chased.

---

## 1. Scope

**In:** recording, conversion, validation, embodiment definition, inspection.

**Out:** training, evaluation, policy code, deployment. Those stay in
`sonata-groot` (or wherever the research lives) and consume the dataset this
project produces.

The boundary is the dataset directory. If a change is about *how a model reads
the data*, it belongs the other side of that line.

---

## 2. Repository layout

```
us-capture/
  README.md                  what this is, and the one-command paths
  pyproject.toml
  environment.yml            pinned; rosbags, numpy, scipy, pyarrow, pillow, ffmpeg

  src/us_capture/
    topics.py                THE CONTRACT: topics, types, encodings, rates
    session.py               episode naming, operator metadata, run log
    bag.py                   rosbag2 -> raw per-topic signals on one clock
    resample.py              uniform grid; nearest-frame images; SLERP pose
    writer.py                LeRobot v2.1: parquet + mp4 + meta/*
    modality.py              meta/modality.json
    validate.py              the gates of section 6
    provenance.py            per-episode record: bag, frame map, fills
    embodiment/
      __init__.py
      ur7e_ultrasound_config.py    Open-H style registration (section 5)
      modality.json                shipped copy of the layout
      README.md                    the dataset card

  scripts/
    record.py                wrap `ros2 bag record` with naming + preflight
    convert.py               bags -> dataset
    validate.py              gates, exit non-zero on failure
    inspect.py               look at an episode: frames, timeline, forces

  launch/
    capture.launch.py        camera + probe driver + republish, one command

  tests/                     pytest; synthetic bags, no hardware needed
  docs/
```

**Why `topics.py` is first.** The contract between the robot and the dataset is
the thing that changes when hardware changes, and everything downstream reads
it. Make it a single module with no dependencies:

```python
# topics.py
from dataclasses import dataclass

@dataclass(frozen=True)
class TopicSpec:
    topic: str
    msgtype: str
    encoding: str | None      # "png" | "jpeg" | None for non-image
    required: bool
    stream: str | None        # becomes observation.images.<stream>

ULTRASOUND = TopicSpec("/us_image", "sensor_msgs/msg/Image", "png", True, "ultrasound")
WRIST_CAM  = TopicSpec("/wrist_cam/image_png", "sensor_msgs/msg/Image", "jpeg", True, "wrist_camera")
TCP_POSE   = TopicSpec("/tcp_pose", "geometry_msgs/msg/PoseStamped", None, True, None)
TCP_WRENCH = TopicSpec("/tcp_wrench", "geometry_msgs/msg/WrenchStamped", None, True, None)

CONTRACT = (ULTRASOUND, WRIST_CAM, TCP_POSE, TCP_WRENCH)
GRID_HZ = 18.0
```

Everything else — the recorder's preflight, the reader's topic filter, the
validator's expectations — derives from `CONTRACT`. Adding a camera becomes a
one-line change with a failing test, not an archaeology exercise across 24 call
sites, which is what it was in `sonata-groot`.

---

## 3. Recording

### 3.1 The rig's quirks, which are not negotiable

| signal | type | note |
|---|---|---|
| `us_image` | `sensor_msgs/Image` | payload is **PNG bytes inside an Image message**, `step=1920`, header claims `rgb8`. It should have been `CompressedImage`. Assert the PNG magic and say so. |
| `tcp_pose` | `PoseStamped` | xyz **metres** + quaternion xyzw |
| `tcp_wrench` | `WrenchStamped` | force N, torque Nm |
| camera | `Image` | **encode at record time**. Raw is rejected, not decoded on a guess. |

Native ultrasound rate is ~18.4 Hz. **Grid at 18 Hz.**

### 3.2 Preflight, before any bag is written

`scripts/record.py` should refuse to start unless:

- every `required` topic in `CONTRACT` is publishing (not merely advertised)
- each image topic's first message carries the declared encoding's magic bytes
- observed rates are within tolerance of nominal — a camera at 3 Hz because
  autoexposure is hunting in a dark room is a silent dataset-ruiner
- there is disk for the session

A failed preflight costs thirty seconds. A session discovered bad afterwards
costs the session.

### 3.3 Session structure

One bag per episode. Name for the imaging domain, because mixing domains
silently is a mistake this project has already made — `DATA-US-POS` turned out
to be **three** imaging domains (sector-mask IoU 0.99–1.00 within group,
0.58–0.77 across), and a training split ended up 87.4% off-target.

```
wave1/
  clp-001/                 rosbag2 dir
  clp-001.json             operator, phantom, probe preset, instruction,
                           intent, and whether the operator corrected the arm
```

**Record the instruction per episode.** Language conditioning has never been
tested on this project's data, and the reason is that the field was not captured
in a way that allows a task-held-out split.

**Record operator corrections.** If a policy ever assists, the frames where a
human intervened are labelled corrections and are worth more per frame than
nominal sweeps.

---

## 4. Conversion

### 4.1 The resampling rule

One rule, and the whole dataset's integrity rests on it:

> The **ultrasound** defines the grid. Every other signal is resampled onto it:
> pose by SLERP, wrench linearly, every image by nearest frame.

Consequences worth making explicit in code comments:

- A camera cannot change the row count or the timing. A camera dropout is a
  **repeated frame**, never a hole.
- A grid point with no ultrasound frame nearby **reuses the nearest one** and is
  counted. The alternative — dropping the row — leaves ragged intervals, which
  is worse: a duplicated frame is honest, a ragged timeline is a lie about time.
- Nearest-frame on a common receive clock is accurate to half a frame interval
  (~28 ms at 18 Hz), well inside the prediction horizon. **Do not hardware-sync.**

### 4.2 Output: LeRobot v2.1, exactly

```
rig_wave1/
  data/chunk-000/episode_000000.parquet
  videos/episode_000000/
    observation.images.ultrasound.mp4
    observation.images.wrist_camera.mp4
  meta/
    info.json          features, fps, splits, image_streams
    episodes.jsonl     one row/episode: length, task, group, source_bag, fills
    tasks.jsonl        the instruction strings
    modality.json      how GR00T-H slices the columns
    stats.json         per-feature mean/std
```

Parquet columns:

| column | shape | unit |
|---|---|---|
| `timestamp` | (T,) | seconds from episode start |
| `observation.state` | (T,7) | xyz **metres** + quat xyzw |
| `action` | (T,7) | next-step absolute pose, terminal frame holds |
| `observation.meta.force_torque` | (T,6) | N, Nm |
| `observation.state_delta` | (T,6) | per-step dxyz + axis-angle |

**Write `state_delta` at conversion time.** It is the backward difference of
past poses — legitimate at inference, since the arm publishes pose at 500 Hz —
and it is the variable the measured low-motion failure needs. Deriving it later
means every consumer re-derives it differently.

`info.json` must carry `"image_streams": ["ultrasound", "wrist_camera"]` so a
consumer can discover the views without opening a video directory.

### 4.3 Splits

Write split ranges with an **inclusive end**, and say so in `info.json`.
GR00T-H's parser assumes inclusive; TUM ships exclusive, and the mismatch caused
train/eval contamination.

Assign splits **by episode, stratified by imaging domain**, never by slicing a
sorted list. And provide a **task-held-out** split option: hold out whole
instructions, not sentences, so language conditioning becomes testable. That is
the split `sonata-groot` cannot build from its current data.

---

## 5. The embodiment, Open-H style

Open-H embodiments are a directory with three files. Mirror that exactly, so it
can be dropped into `open_h/embodiments/` and registered.

```
embodiment/ur7e_ultrasound/
  ur7e_ultrasound_config.py
  modality.json
  README.md
```

### 5.1 `modality.json` — how columns are sliced

```json
{
  "video": {
    "wrist_camera": {"original_key": "observation.images.wrist_camera"},
    "ultrasound":   {"original_key": "observation.images.ultrasound"}
  },
  "state": {
    "eef_pose":     {"start": 0, "end": 7},
    "force_torque": {"start": 0, "end": 6, "original_key": "observation.meta.force_torque"},
    "pose_delta":   {"start": 0, "end": 6, "original_key": "observation.state_delta"}
  },
  "action": {"eef_pose": {"start": 0, "end": 7}}
}
```

**Differences from TUM's, each for a reason:**

| | TUM SonATA | UR7e rig |
|---|---|---|
| state source | 7D **joint angles** | 7D **TCP pose** — the rig publishes no joint states |
| rotation | Euler (RPY) | **quaternion** xyzw |
| `eef_pose` origin | read from the `action` column (a leak) | a real `observation.state` column |
| views | tpv, wrist, ultrasound | **wrist, ultrasound** — no third-person camera exists |
| horizon | 50 @ 30 Hz = 1.67 s | **16 @ 18 Hz = 0.89 s** |

### 5.2 `ur7e_ultrasound_config.py`

```python
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (ActionConfig, ActionFormat, ActionRepresentation,
                              ActionType, ModalityConfig)

ACTION_HORIZON = 16          # 0.89 s at 18 Hz

ur7e_ultrasound_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["wrist_camera", "ultrasound"],   # external context first
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["force_torque", "pose_delta", "eef_pose"],
        mean_std_embedding_keys=["force_torque", "pose_delta"],
        pass_through_keys=["eef_pose"],     # REL reference, never embedded
    ),
    "action": ModalityConfig(
        delta_indices=list(range(1, ACTION_HORIZON + 1)),
        modality_keys=["eef_pose"],
        action_configs=[ActionConfig(
            rep=ActionRepresentation.REL_XYZ_ROT6D,
            type=ActionType.EEF,
            format=ActionFormat.XYZ_ROT6D,
            state_key="eef_pose",
            normalization_type="temporal_meanstd",
            input_rotation_format="quaternion",
            reference_rotation_format="quaternion",
        )],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
}

register_modality_config(ur7e_ultrasound_config,
                         embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
```

### 5.3 Which tag — the decision that actually matters

`EmbodimentTag.NEW_EMBODIMENT` gives a **cold** projector: it learns this
action space from scratch, and 30–50 episodes will not be enough.

`EmbodimentTag.TUM_SONATA_FRANKA` inherits **slot 7**, which E8 trained on
wrist+ultrasound. That head already knows this pair of views, and the E8
checkpoint measures 0.645× `copy_last` on held-out data.

**Start with slot 7.** Move to a dedicated tag only when the action space
genuinely diverges or there is enough data to train a slot cold. Note the cost
honestly: borrowing a slot means the rig and SonATA share a head, so training
one perturbs the other.

### 5.4 `README.md` — the dataset card

Episode and frame counts, rates, the contract from `topics.py`, units per
column, the imaging domains present with their sector-mask IoUs, split policy,
and known defects. Write it as the thing you would want to read before trusting
a number six months from now.

---

## 6. Validation gates

`scripts/validate.py` exits non-zero on any failure. Run it after every
conversion; wire it into CI.

| gate | check | why |
|---|---|---|
| **timeline** | every `diff(timestamp)` within 1e-6 of 1/18 | ragged time = time-inconsistent targets |
| **views** | every episode has the same `image_streams` | a missing view fails at load, hours in |
| **frames** | video frame count == parquet rows, per stream | off-by-one desync is invisible otherwise |
| **units** | pose in metres, quat norm 1.0 ± 1e-6 | the 1000× error, three times over |
| **splits** | disjoint; inclusive-end honoured; stratified by domain | contamination |
| **duplicates** | no byte-identical episodes across splits | TUM had 100 groups, 51 spanning splits |
| **domains** | sector-mask IoU clusters reported, not hidden | 87.4% off-target once |
| **force** | present on every episode claiming it | silently-zero wrench |
| **fills** | `camera_filled` / `n_filled` reported per episode | repeats must be visible |
| **modality** | every key resolves to a real column of the right width | fails at step 1 otherwise |

Two of these — duplicates and domains — need the actual pixels, so budget a
slower `--deep` mode.

---

## 7. What to port from `sonata-groot`, and what to leave

**Port (they encode measurements you paid for):**

- `rig.py`'s SLERP pose interpolation and nearest-frame image resampling
- the `fill_gaps` rule and its justification
- `BAG_GROUPS` / `GROUP_TASKS` — imaging-domain classification
- `derived_state.pose_delta` — axis-angle, seam-free
- `dedup.py` — byte-identical episode detection
- the split-range inclusive-end repair

**Leave behind:**

- everything evaluation-shaped
- the HKBU and TUM paths — that is research-repo business
- `modality.py`'s TUM-specific group constants; write the rig's fresh

**Do not port the single-stream assumption.** It was 24 call sites in `rig.py`.
Start from N streams: one image stream is the special case, not the shape.

---

## 8. Milestones

| # | deliverable | done when |
|---|---|---|
| 1 | `topics.py` + `record.py` preflight | refuses to record with the camera unplugged |
| 2 | `bag.py` + `resample.py` + tests | synthetic bag at mismatched rates converts; timeline uniform |
| 3 | `writer.py` | one real 30 s bag becomes a loadable LeRobot dataset |
| 4 | `validate.py` | all gates pass on that dataset, and fail on a deliberately broken copy |
| 5 | embodiment + `modality.json` | `register_modality_config` succeeds; GR00T-H loads one batch |
| 6 | wave-1 capture | 30–50 episodes, validated, split, with instructions recorded |

**Milestone 4 before milestone 6.** The gates exist to be run on a small
dataset first; discovering a defect after fifty episodes means recollecting
fifty episodes.

---

## 9. The mistakes this project has already paid for

Read these as requirements, not anecdotes. Each cost real time here.

1. **A defect fixed in code stays "open" until someone re-measures.** The rig
   timing gap was repaired and still reported as broken for weeks.
2. **`save_total_limit` deletes your best model.** Two of this project's best
   checkpoints are gone.
3. **Aggregate metrics hide episode-level failure.** A 0.797 mm average
   concealed a failed episode and a 4.6% rate of 20–30 mm commanded motions.
4. **Pass-matching on total frames is not pass-matching on the target domain.**
   87.4% of a training split was the wrong phantom.
5. **A dataset can be too easy to reveal whether a policy works.** Single
   straight traverses at near-constant speed make a velocity extrapolator
   near-optimal. **Vary speed, direction, start position, probe angle and
   operator** — or wave 1 will answer the same question wave 0 did.
6. **Capture the instruction properly.** Without task-held-out splits, language
   conditioning stays untestable, which it currently is.

Number 5 is the one that will most affect what wave-1 data is worth.
