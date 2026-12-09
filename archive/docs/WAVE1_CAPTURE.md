# Wave 1: capturing a dual-stream ultrasound dataset on the UR rig

Written 2026-09-24. **This is a fresh capture. Nothing in `DATA-US-POS` is a
model for it** — that data was ultrasound-only, collected to see whether pose
could be predicted at all, and its demonstrations were smooth single traverses.
Wave 1 records **ultrasound and a wrist camera together, on every episode**, to
a protocol designed so the images have something to explain.

The document is operational: what to bolt on, what to publish, what to record,
what the bytes look like on disk when you are done, and what to check at each
step. Every stage ends with a gate, because each stage has a failure that is
invisible until the next one.

Read alongside `docs/CAPTURE_PIPELINE.md` (the original single-camera walk-through,
still correct) and `docs/DATA_COLLECTION.md` §0 (why the demonstrator is a human).

---

## 0. What is already built, and what is yours

| piece | state |
|---|---|
| rosbag2 → LeRobot v2.1 conversion | **done** — `scripts/convert_rig_bags.py` |
| uniform grid, SLERP pose, interpolated wrench | **done** — `src/sonata_groot/rig.py` |
| multiple image streams, one video each | **done** — `--camera TOPIC=NAME`, repeatable |
| gap filling with an honest counter | **done** — `--fill-gaps` is the default |
| a camera publishing on the arm | **yours** — §1 |
| bag-name prefixes for wave 1 | **yours** — §4.1, one-line edit, hard-errors if skipped |
| an embodiment declaring two streams | **yours** — §6 |

The converter has never run on a two-stream bag in this project. It is written
for it; it has not been exercised. That is what the §3 gate is for.

---

## 0.1 Pre-flight: the list to clear before session 1

Everything below is expanded later in the document. This is the ordered
checklist, by how much it costs if it is skipped. Nothing here takes more than
an afternoon; every item costs a wave if it is discovered late.

### Decisions to write down (do these first — they are free now, expensive later)

| decision | options | where |
|---|---|---|
| **grid rate** | 20 Hz (HKBU-compatible, ~8% frame reuse) or 18 Hz (native, cleaner, breaks HKBU alignment) | §1.4 |
| **phase path** | A1 capped rehearsal, or A2 record the camera topic from day one | §0.5 |
| **bag naming** | fix the prefix scheme; the converter reads meaning from it and hard-errors on unknown prefixes | §4.1, §9.2 |
| **test sites** | which phantom sites and sessions are held out, decided before recording them | §2.6 |

Fill in the blanks in §0.5 and §1.4 rather than leaving them to be remembered.

### Physical setup

- [ ] **TCP set to the probe contact face**, on the acoustic axis — verified by
      jogging a pure rotation and watching the contact point stay put. The
      single most damaging thing to get wrong, because nothing fails. **§1.6**
- [ ] TCP offset and payload recorded numerically in the session log. **§1.6**
- [ ] Mount rigid, contact patch in frame at maximum tilt, clear of the wrist
      envelope, lighting independent of arm pose *(phase B / A2)*. **§1.1**
- [ ] Both screens in front of the operator; the arm and phantom are **not** the
      operator's view of the target. **§2.3**
- [ ] Force limits configured, e-stop within reach, workspace bounded. **§1.7**

### Pipeline, proven once

- [ ] **Smoke bag recorded and converted today**, before the mount is final —
      three topics is enough. **§3**
- [ ] All seven §3 checks pass, including *looking at* the wrist video.
- [ ] **Wrench is real** — `has_wrench: true` only means the topic existed;
      confirm the force column is not all zeros. **§3**
- [ ] Bytes-per-second measured off the smoke bag, multiplied out to a
      sessions-per-disk budget. **§1.5**
- [ ] Bag prefixes registered in `rig.BAG_GROUPS` + `GROUP_TASKS`. **§4.1**

### Session protocol, agreed before the first real episode

- [ ] **Recording starts only once the human has the probe** — the scripted
      move-to-start never enters the data. **§2.7**
- [ ] Episodes capped at 20–60 s; sessions at 20–40 episodes. **§2.5**
- [ ] Session log started, with a "what changed since last time" line. **§9.2**
- [ ] Agreed out loud that **sessions 1–3 are rehearsal and will be discarded**.
      Deciding this now is what makes discarding them possible later. **§9.4**

### Before session 4

- [ ] **A short end-to-end fine-tune on 15–20 episodes**, run for the traceback
      and not for the numbers. Proves the config trains, which no conversion
      check can. **§9.0**


---

## 0.5 Phasing: US-only first, wrist camera second

The capture happens in two phases, and **the boundary between them is a dataset
boundary, not a session boundary.** This is the single most expensive thing to
get wrong, so it is stated before anything else.

### Phase A — arm + ultrasound only

No camera on the arm. Three topics: `us_image`, `tcp_pose`, `tcp_wrench`.

**This needs no new code at all.** `rig.CAMERA_TOPICS` is empty by default and
the converter's existing path is exactly this shape. Phase A can start the day
the arm and probe are working.

What phase A is *for*:

- shaking out the rig, the mount, the clock, and the recording command;
- tuning the demonstration protocol of §2 until sessions come out usable;
- establishing the US-only baseline numbers on **this** rig, this phantom, this
  operator — which is the control arm §7 compares against;
- learning how long an episode takes, how many fit in a session, how big the
  bags get.

### Phase B — add the wrist camera

Four topics. Everything in §1.1–§1.3 applies.

### The rule joining them

> **Phase A and phase B episodes cannot live in one dataset.**

A LeRobot dataset declares a fixed feature set; an embodiment declares a fixed
`streams:` list. An episode missing a declared stream fails at load time, deep
into a training run. The converter asserts against the mix — and §4.3b explains
why that assert cannot be fully trusted, which makes the discipline yours:
**convert phase A and phase B into separate output directories, always.**

    ../data/openh/Ultrasound/rig_w1a_usonly     <- phase A
    ../data/openh/Ultrasound/rig_w1b_uswrist    <- phase B

### The consequence, stated plainly

**Phase A episodes can never become part of a wrist-camera comparison.** They
are a US-only dataset forever. That is fine — a US-only arm is exactly the
control you need — but it means phase A volume does not add to phase B volume,
and the paired comparison of §7 can only use episodes that carry both streams.

So there are two honest ways to run this, and you should pick one now:

| | what you do | cost |
|---|---|---|
| **A1 — rehearsal** | Treat phase A as a throwaway shakedown. Collect 15–30 episodes, learn the rig, keep them as the US-only control, then start phase B properly. | Phase A effort does not accumulate toward the main result. |
| **A2 — record the camera from day one** | Mount the camera before phase A and record its topic even while ignoring it in training. Every episode is then convertible either way. | A bigger bag per episode, and the mount must be right before you start. |

**A2 is better if the camera exists.** It costs disk and buys you the option to
convert the entire wave both ways, which is worth far more than the bytes. Take
A1 only if the camera genuinely is not ready — and if you take A1, cap the phase
A volume deliberately rather than drifting into a hundred episodes you cannot
reuse.

> **Chosen path: \_\_\_\_** — write it down here.


---

## 1. The rig

### 1.1 Mount

The wrist camera must see **the contact patch and the surface around it**. This
is the whole reason for the second stream: the ultrasound shows what is under
the probe, the camera shows what is *next to* it and what is coming. A camera
framing only the probe body records nothing the encoders do not already have,
and the dataset will not be able to distinguish the two arms in §7.

Requirements, in order of how badly they bite:

1. **Rigid.** Any mount that oscillates at the sweep frequency puts motion into
   the image that correlates with the action and is not information. Check by
   recording a sweep and watching the static background — it should be static.
2. **Contact patch in frame** through the whole workspace, including at maximum
   probe tilt. Verify at the extremes, not at the neutral pose.
3. **Clear of the wrist's rotation envelope**, so the arm does not fault or
   self-collide at the ends of a sweep.
4. **Lighting that does not change with arm pose.** A wrist light moving with
   the camera is better than room light the arm shadows.

### 1.2 Topics

Four topics, one bag per episode, all on the **bag receive clock**:

| topic | type | payload | required |
|---|---|---|---|
| `/us_image` | `sensor_msgs/Image` | **PNG bytes inside the Image** — the rig's existing quirk | yes |
| `/wrist_cam/image_png` | `sensor_msgs/Image` | **PNG or JPEG bytes**, not raw | yes |
| `/tcp_pose` | `geometry_msgs/PoseStamped` | xyz + quaternion, `base_link` | yes |
| `/tcp_wrench` | `geometry_msgs/WrenchStamped` | force + torque, `base_link` | yes |

The converter checks the magic bytes and **rejects a raw image with an explicit
message** (`rig.py` asserts against `PNG_MAGIC` / `JPEG_MAGIC`) rather than
decoding it wrongly in silence. Encode at record time:

```bash
ros2 run image_transport republish raw in:=/wrist_cam/image_raw \
    compressed out:=/wrist_cam/image_png
```

JPEG at quality ~90 is right for the wrist camera: it is a natural-image stream
and the bag is otherwise enormous. Leave the ultrasound as PNG — it is a
low-entropy sector image and JPEG ringing on speckle is not worth the bytes
saved.

**Record the wrench on every episode.** It costs nothing, and wave 1 will be
converted with `--require-wrench`, which drops any bag that lacks it. A
zero-filled force channel reads to the model as "no contact", which is worse
than a missing episode.

### 1.3 Rates and synchronisation

**The ultrasound fixes the grid.** Every other stream is resampled onto it by
nearest frame within half an interval. Consequences:

- The wrist camera does not have to match the ultrasound's rate.
- A camera dropout appears as a **repeated frame**, never as a hole in the
  timeline. This is deliberate: GR00T-H chunks by *index*, not by time, so a
  non-uniform timeline silently changes what every chunk means. Measured cost of
  getting this wrong on the old data: **23% worse** (`docs/PROJECT_REVIEW.md` 2.7).
- Repeats are counted per stream and written to `episodes.jsonl` as
  `camera_filled`. **Check that number; do not assume the rate held.**

Run the wrist camera at or above the ultrasound rate (~18 Hz native). Below it,
frames repeat and the wrist stream is carrying less information than the row
count suggests.

**Do not hardware-sync the two cameras.** Nearest-frame on a shared receive
clock is accurate to half a frame interval — ~28 ms at 18 Hz — which is well
inside the 0.8 s the policy predicts over. The engineering is not worth it.

### 1.4 Grid rate: pick 18 or 20 now and never change it

`rig.DEFAULT_FPS` is **20.0**, not the native ~18.4 Hz, so the rig shares HKBU's
temporal semantics (horizon 16 = 0.8 s on both). At 20 Hz about 8% of grid
points reuse their nearest ultrasound frame. At `--fps 18` almost none do, but
horizon 16 becomes 0.89 s and no longer lines up with HKBU.

**Decide before collecting, record the decision here, and use the same value for
every wave-1 bag.** Mixing rates across a dataset makes `pose_delta` mean
different things in different episodes. If wave 1 will be co-trained or compared
with HKBU-derived runs, take 20. If it stands alone, 18 is marginally cleaner.

> **Wave 1 grid rate: \_\_\_\_ Hz** — fill this in and stop deliberating.

### 1.5 Recording efficiently

Bags are the expensive, transient artifact; the converted dataset is the small,
permanent one. H.264 at conversion is one to two orders of magnitude smaller
than the compressed stills sitting in the bag, so the storage strategy is
**convert early, verify, then get the bags off the working disk.**

**Record only the four topics.** Never `ros2 bag record -a`. A UR driver
publishes joint states, TF, controller diagnostics, and a raw image topic at
full rate; none of it is read by the converter and the raw image alone can
dominate the bag.

```bash
ros2 bag record -o w1-clp-001 \
    --max-bag-size 2000000000 \
    /us_image /wrist_cam/image_png /tcp_pose /tcp_wrench
```

What actually saves space, in order of effect:

1. **Never record a raw image topic.** Both image streams must be
   PNG/JPEG-encoded before they hit the bag — this is already required by §1.2
   for correctness, and it is also the single biggest size lever. Raw
   640x480 RGB at 18 Hz is ~16 MB/s; the same stream as JPEG q90 is well under
   a tenth of that.
2. **JPEG quality on the wrist camera.** q90 → q80 is a large size drop and
   visually almost nothing on a natural-image stream. Do not do this to the
   ultrasound: speckle is the signal, and JPEG ringing on speckle is damage.
3. **Resolution at the source.** A wrist camera above ~640x480 is not buying the
   policy anything at the sizes GR00T-H's tower consumes. Configure the camera
   down rather than recording large and shrinking later.
4. **Rate at the source.** The wrist camera only needs to match the grid (§1.3).
   Recording it at 60 Hz triples the bytes and the extra frames are discarded at
   conversion.
5. **Bag-level compression buys little.** Both image payloads are already
   compressed. Zstd on top gains a few percent on the images and costs CPU
   during recording, where a dropped frame is worse than a large file. If the
   distribution's rosbag2 offers the **mcap** storage plugin, prefer it over
   sqlite3 — it writes smaller and faster — but do not enable message
   compression on a recording machine that is near its CPU limit.
6. **`--max-bag-size` to split.** Splitting keeps a crashed session from losing
   everything and makes copying resumable.

**The lifecycle, per session:**

```
record session  ->  convert  ->  run the §3 checks  ->  archive bags off-disk
```

Only delete a bag after its episode exists in a converted dataset **and** has
passed the checks. The bag is the only raw record; the dataset is lossy relative
to it (fixed grid, discarded frames, H.264). Keep bags for the sessions
currently being iterated on, archive the settled ones, and delete nothing you
have not verified.

Budget roughly before you start: measure your own bytes-per-second on the smoke
bag in §3, multiply by 40 s x episodes-per-session, and know how many sessions
the working disk holds. Disk exhaustion mid-session loses the session.


### 1.6 Define the TCP before the first bag, and never change it

`tcp_pose` is the pose of whatever the controller currently calls the tool
centre point. If that is the flange rather than the **probe contact face**, then
every pose in the dataset is offset by the probe's length, and every rotation is
about the wrong point — a tilt at the flange becomes a large translation at the
contact face. The data is still self-consistent, so nothing fails; it is simply
describing a different motion than the one the images show.

Before session 1:

1. Set the TCP to the probe's contact face, on the probe's acoustic axis.
2. Record the TCP offset and the payload in the session log, numerically.
3. Verify it: jog a pure rotation about the TCP and confirm the contact point
   stays put on the phantom while the probe body swings.

**If the TCP changes mid-wave, every bag before the change is in a different
coordinate convention than every bag after it**, and no conversion flag can
recover the boundary. If a change is unavoidable, it ends the wave — the
episodes before and after are separate datasets.

Same for the probe mount: re-seating the probe in a different orientation is a
TCP change whether or not the controller was told.


### 1.7 Safety

Phase A and phase B are human-driven, so the risks are the ordinary ones of a
compliant arm holding a rigid object against a surface — but they are ordinary
risks that still break probes and phantoms.

Before anything moves:

- **Force and speed limits configured** in the controller for freedrive, not
  left at defaults. A probe driven into a phantom at full stiffness is how
  probes die.
- **E-stop physically within the operator's reach**, and tested, at the start of
  every session — not across the bench.
- **Workspace bounded** in the controller, so a mis-grab cannot sweep the arm
  into the ultrasound machine or the operator.
- **Payload and TCP correct** (§1.6). A wrong payload makes freedrive fight the
  operator or drift, and both show up in the data as motion nobody intended.

The **action envelope** of `docs/DATA_COLLECTION.md` §1 is not needed for
wave 1, because no policy is driving the arm. It is a hard precondition for
wave 2 (§8), and it is far easier to build now, calmly, than later under time
pressure with a trained checkpoint waiting.


---

## 2. What to actually demonstrate

This section decides whether the dataset is worth collecting. The rig,
conversion, and training are all solved problems by comparison.

### 2.1 The failure being designed against

The evaluation is open-loop pose MAE over a chunk. **On a smooth straight sweep
that is a momentum-prediction task.** On the old rig data a constant-velocity
extrapolator that reads no pixels reached 0.250 mm on test and beat `copy_last`
by 24%. If wave 1 consists of clean uniform traverses, every learned arm will
land in the same place as that extrapolator, both image streams will look
useless, and the dataset will not be able to tell you anything about the wrist
camera.

**Information enters the dataset only where the demonstrator made a decision
they could not have made with their eyes shut.** Everything below is a way of
manufacturing those moments.

### 2.2 Teleoperation mode: freedrive

Use **kinesthetic hand-guiding (freedrive)** for wave 1.

- Natural sonography motion — real tilt, real pressure, real contact dynamics,
  not an artifact of an input device.
- Genuine contact forces in `tcp_wrench`, which is what makes contact-onset
  frames worth having.
- The action space already matches: the policy predicts TCP pose, freedrive
  records achieved TCP pose. No leader-follower retargeting to get wrong.
- Roughly 10× the episodes per hour of a 6-DOF input device.

A SpaceMouse or leader arm buys commanded-vs-achieved separation and a
demonstrator whose dynamics match how the policy will execute. That matters for
closed-loop deployment, not for wave 1. Keep it in reserve.

### 2.3 The rule that makes the data image-driven

> **The operator looks at the screens, never at the arm or the phantom.**

Put the ultrasound image and the wrist-camera feed side by side, in front of the
operator, and make them the only view of the target. If the demonstrator guides
by hand feel while watching the probe, the decisions in the trajectory came from
proprioception, the images explain nothing, and §2.1 happens anyway.

This is a physical setup requirement, not advice. Check it at the start of every
session.

### 2.4 Episode mix

Per imaging domain, approximately:

| share | episode type | why |
|---|---|---|
| **40%** | **approach and contact onset** — start off-surface, approach, make contact, settle | Before contact the ultrasound is noise; the wrist camera is the *only* stream with information. This is where the second view can win, and the old dataset had 11 such chunks in total. |
| **25%** | **reacquisition** — lose the structure mid-sweep, recover it | Forces a decision that is legible only from the image. |
| **20%** | **sweeps with varied speed and curvature** | The nominal behaviour, but not at constant velocity — constant velocity is exactly what the pixel-free baseline already predicts. |
| **15%** | **corrections** — deliberate excursion, then recover | Correction frames carry more information per frame than nominal ones. |

Vary across episodes: start pose, approach angle, approach speed, contact
location on the phantom, probe roll. Repeating the same traverse from the same
place at a new mount adds rows, not information.

### 2.5 Volume and session hygiene

Collect in sessions of 20–40 episodes, 20–60 s each. Convert and inspect after
**every** session, not at the end of the wave — a bad mount or a dropped topic
costs one session instead of the dataset.

Log per session, by hand, in a text file next to the bags: date, operator,
phantom, probe preset, mount revision, anything unusual. Six weeks later this is
the only way to explain an outlier group.

### 2.6 Splits are decided when you collect, not when you convert

The converter splits **by bag**, stratified within imaging group. That is only
sound if bags are independent. Two sweeps of the same spot on the same phantom
in the same session are not independent, and putting one in train and one in
test leaks.

So: **plan which phantom sites and sessions are test before recording them**, and
hold them out physically. Record test material in its own session, on its own
sites, and convert with an explicit split map rather than the ratio default.

### 2.7 Scripted positioning: useful, and a trap

Phase B will involve commanded motion — driving the arm to a start pose, moving
it into the neighbourhood of the sweep, then handing over to the human. That is
a sensible way to work and it makes sessions much faster. It also has a specific
failure mode that is worth naming before it costs a wave.

**A scripted segment is identical every time it runs. It contains no decision,
and it is perfectly predictable from the previous frames alone.** If every
episode opens with the same move-to-start, then:

- those frames teach the policy a constant, not a behaviour;
- they inflate the dataset's apparent size with rows that carry no information;
- worst, they land in exactly the region §2.4 weights most heavily — approach
  and contact onset — and replace the decisions that were supposed to live
  there with a recording of a script.

You end up with 40% of the dataset being the most predictable motion in it, and
open-loop MAE improves for a reason that has nothing to do with perception.

**Three ways to use scripted motion without this happening**, in order of
preference:

1. **Cut the script out of the episode.** Drive to the start pose with the
   recorder stopped. Start `ros2 bag record` only once the human has the probe.
   The cleanest option and usually the easiest — an episode then contains only
   demonstrated motion.
2. **Randomise the script.** If the approach must be inside the episode,
   randomise its start pose, its approach direction, its speed, and its
   stopping point per episode — enough that it is not one trajectory repeated.
   This is strictly worse than (1) because it still contains no *decisions*, but
   it at least stops the policy memorising one path.
3. **Label the frames and exclude them at training time.** Record a phase or
   segment marker so scripted spans are identifiable after conversion. This is
   the most work and needs a column the current schema does not have — note it
   as future work rather than a wave-1 plan.

**Take (1) unless there is a reason not to.** "Recording starts when the human
takes over" is one sentence of session protocol and it removes the problem
entirely.

A related point for the same reason: if the arm is *servoing* to a position
using the ultrasound image, those frames are not demonstrations either, for the
validity reason in `docs/DATA_COLLECTION.md` §0. Scripted joint or pose moves
that read no image are fine to exclude; image-driven automatic motion is the
thing that must not be trained on at all.


---

## 3. The gate: one bag before fifty

**Record one 30-second bag and take it all the way through conversion before
collecting anything else.** This is not optional and it is not a formality; it
is the only cheap moment to catch the five failures that otherwise cost a wave.

```bash
ros2 bag record -o w1_clp_000_smoke \
    /us_image /wrist_cam/image_png /tcp_pose /tcp_wrench
```

```bash
python scripts/convert_rig_bags.py \
    --src ../data/WAVE1_SMOKE --out /tmp/w1_smoke \
    --camera /wrist_cam/image_png=wrist_camera \
    --require-wrench --fps 18 --dry-run
```

Drop `--dry-run` when the plan reads right, then check every one of these:

| check | where | fails when |
|---|---|---|
| both streams present | `meta/info.json` → `image_streams` is `["ultrasound", "wrist_camera"]` | the `--camera` topic name is wrong; you get a silent single-stream dataset |
| wrist video decodes and is **pointed at the contact patch** | open `videos/episode_000000/observation.images.wrist_camera.mp4` and watch it | the mount is wrong — the single most expensive failure, and only a human eye catches it |
| grid uniform | `episodes.jsonl` → `dt_max_deviation_s` is 0 | never, by construction; it is asserted. Confirm it anyway |
| camera keeping up | `episodes.jsonl` → `camera_filled` is a small fraction of `length` | the camera is slower than the grid, or dropping |
| ultrasound not being invented | report → `frames_filled` small | the ultrasound stream itself is gappy |
| wrench real | `episodes.jsonl` → `has_wrench: true`, and the force column is not all zeros | the topic was recorded but the sensor was not publishing |
| mount rigid | watch the static background in the wrist video | the mount oscillates with the sweep |

Only after all seven pass does §2 collection begin.

---

## 4. Convert

### 4.1 Register the bag-name prefixes first

`rig.BAG_GROUPS` maps a bag-name prefix to an imaging domain, and **an unknown
prefix is a hard error**, deliberately — it is what stops a new target being
silently absorbed into an existing group and landing in the wrong split with the
wrong language instruction. The old data turned out to be three different
probe/target presets masquerading as one dataset (IoU 0.99–1.00 within group,
0.58–0.77 across), which is why the guard exists.

Before converting wave 1, add your prefixes to `BAG_GROUPS` in
`src/sonata_groot/rig.py` and a matching instruction to `GROUP_TASKS`:

```python
BAG_GROUPS = {
    "clp-": "vascular_phantom",
    "w1-clp-": "vascular_phantom",     # wave 1, same target
    ...
}
```

Name bags `w1-<target>-<NNN>` from the start so this stays a one-line edit.

### 4.2 Run it

```bash
python scripts/convert_rig_bags.py \
    --src ../data/WAVE1 --out ../data/openh/Ultrasound/rig_wave1 \
    --camera /wrist_cam/image_png=wrist_camera \
    --require-wrench --fps 18 --dry-run
```

`--camera` is repeatable if a second camera is ever added. `--fill-gaps` is the
default and should stay on — its cost (a few duplicated frames) is *visible* in
`frames_filled`; the alternative's cost is silent.

### 4.3 Two sharp edges in the current converter

Both are real, both are in `rig.py`, and neither will announce itself.

**(a) `info.json` reports the wrong shape for the wrist stream.** The extra
camera videos are encoded at their *own* native resolution — correct, a wrist
camera is not an ultrasound sector and letterboxing it would waste pixels — but
the `features` block writes every camera's shape as the **ultrasound's**
`[height, width, 3]`. So `info.json` will claim the wrist stream has the
ultrasound's dimensions. Anything trusting that metadata instead of the video
header gets a wrong answer. Fix it before training, or record the true
resolution here and know that the field lies.

**(b) The mixed-camera guard cannot see a perfect camera.** After conversion
there is an assert that every episode carries the same camera streams, so a
dataset cannot mix bags with and without a camera. It tests the keys of
`camera_filled` — but `camera_filled` is only written when it is non-empty, so an
episode where the camera never needed filling (a camera running comfortably
above the grid rate) is indistinguishable from an episode with no camera at all,
and passes the check. **Do not rely on it. Never point `--src` at a directory
mixing wave-1 bags with older camera-less ones** — convert them as separate
datasets, which is what the assert's message tells you to do anyway.

---

## 5. What you get: the LeRobot v2.1 layout

One bag becomes one episode. The output is a LeRobot v2.1 dataset, schema
mirroring HKBU so the same loader path applies, plus the force channel HKBU
lacks.

```
rig_wave1/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...                        # chunk-NNN = episode_index // 1000
├── videos/
│   ├── episode_000000/
│   │   ├── observation.images.ultrasound.mp4
│   │   └── observation.images.wrist_camera.mp4
│   └── episode_000001/
│       └── ...
└── meta/
    ├── info.json
    ├── episodes.jsonl
    └── tasks.jsonl
```

Paths are declared inside `info.json`, not hard-coded by consumers:

```json
"data_path":  "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
"video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4"
```

### 5.1 One parquet per episode, one row per grid point

| column | dtype | shape | meaning |
|---|---|---|---|
| `episode_index` | int32 | — | |
| `frame_index` | int32 | — | 0-based within the episode |
| `timestamp` | float64 | — | seconds from episode start, uniform by construction |
| `task_index` | int32 | — | index into `tasks.jsonl` |
| `observation.state` | float32 | 7 | `x, y, z, qx, qy, qz, qw` — metres, `base_link` |
| `action` | float32 | 7 | **absolute pose at t+1**; the terminal frame holds pose |
| `observation.state_delta` | float32 | 6 | per-step `[dxyz, axis-angle]` |
| `observation.meta.force_torque` | float32 | 6 | `fx, fy, fz, tx, ty, tz`, `base_link` |

Two things to internalise:

- **`action` is the next absolute pose, not a delta.** It is `state` rolled by
  one. `state_delta` is the derived per-step motion and is a separate column.
- **Translation is metres and rotation is a quaternion**, in `base_link`. Not
  millimetres (HKBU's convention), not Euler. Getting this wrong denormalises by
  a factor of a thousand and the failure looks like a bad model.

### 5.2 One mp4 per stream per episode

Feature keys are `observation.images.<stream>` — here
`observation.images.ultrasound` and `observation.images.wrist_camera`. Both are
H.264, both on the same grid, both with **exactly the same row count as the
parquet**. The ultrasound is resized to a common size across the dataset; each
extra camera keeps its own native resolution (see §4.3a).

### 5.3 `meta/episodes.jsonl` — one JSON object per episode

This is the provenance and quality record, and it is where you look when a
number surprises you:

```json
{"episode_index": 0, "tasks": ["Scan the vascular phantom with the ultrasound probe."],
 "task_index": 0, "group": "vascular_phantom", "length": 1080,
 "source_bag": "w1-clp-001", "dt": 0.0556, "n_steps": 1079, "n_gapped": 3,
 "dt_max_deviation_s": 0.0, "camera_filled": {"wrist_camera": 12},
 "split": "train", "has_wrench": true, "pose_frame_id": "base_link"}
```

- `dt_max_deviation_s` — proof the timeline is uniform. Zero by construction and
  asserted. It is the guarantee that index-chunking is meaningful.
- `n_gapped` — uniform steps that reused an ultrasound frame because none landed
  near them.
- `camera_filled` — the same count, per extra stream. **Absent when zero** (§4.3b).
- `source_bag`, `group`, `split` — traceability from any row back to the bag.

### 5.4 `meta/tasks.jsonl` and the language instruction

One row per imaging group present, from `rig.GROUP_TASKS`. The group's
instruction is the language conditioning for every episode in it, which is the
second reason §4.1 matters: a misclassified bag trains under the wrong sentence.

### 5.5 `meta/info.json`

`codebase_version: v2.1`, `robot_type: ur_rig_ultrasound`, fps, the path
templates, `image_streams`, per-split episode ranges, the full `features` block,
and provenance fields (`coordinate_frame`, `translation_units`, `split_policy`).
Read `image_streams` here first after any conversion — it is the fastest
confirmation that both cameras actually made it in.

---

## 6. Declare the embodiment

`configs/embodiment_rig.yaml` declares `streams: [ultrasound]`. Wave 1 needs a
sibling declaring both. Copy it and change the stream list:

```yaml
streams:
  - ultrasound
  - wrist_camera
```

Keep the rest as-is unless you have a reason: `state_dropout_prob: 0.0` and the
`force_torque` / `pose_delta` state keys are right for this rig, where
proprioception is a real onboard sensor. Set `action_horizon` from §1.4 — 16 at
20 Hz is 0.8 s.

Note the tag collision documented in that file: the rig reuses
`NEW_EMBODIMENT`, the same tag HKBU uses. Transfer evaluation and separate rig
fine-tuning are fine; **co-training HKBU and the rig in one run is not**, because
they would share one action head and one normalisation.

Also make a **second** config identical but for `streams: [ultrasound]`. That is
the control arm, and §7 is why.

---

## 7. What wave 1 is for

Two fine-tunes off the **identical** dataset, differing only in the stream list:

- **US-only** — `streams: [ultrasound]`
- **US + wrist** — `streams: [ultrasound, wrist_camera]`

Same episodes, same splits, same seed, same schedule. The difference between
them is then a paired per-episode comparison, and it is the only clean way to
learn what the wrist camera is worth *on this rig*.

Two things that must appear on every table:

1. **`copy_last` and `constant_velocity` baselines.** `constant_velocity` reads
   no pixels. If it matches the learned arms, the protocol of §2 did not work and
   no amount of training will fix it — go back and collect decisions.
2. **A closed-loop or perturbation metric** (`scripts/eval_perturbation.py`),
   not open-loop MAE alone. Open-loop MAE on smooth demonstrations cannot
   separate image from momentum; that is the lesson §2.1 encodes.

And one thing to fix before interpreting anything: **run each arm at two seeds.**
The offline chapter of this project established a run-to-run noise floor of
0.524 mm and then spent a chapter measuring 0.065 mm effects against it. Do not
repeat that. A second seed per arm is cheap next to the cost of a wrong verdict.

---

## 8. Wave 2, later

Once wave 1 exists, is converted, and has trained a policy on *this* rig with
*both* streams, the policy earns a role in collecting more data: run it under a
human hand on the e-stop and record the corrections. Those correction frames are
the highest-value frames per unit time available.

**Two preconditions, both hard.** The action envelope of `docs/DATA_COLLECTION.md`
§1 must exist first — the recorded behaviour is 20–30 mm plunges along the probe
contact axis in 4.6% of chunks, and that must be clamped before any checkpoint
moves a real arm against a phantom. And the wave-1 dataset must stay a separate
dataset: policy-generated rollouts cannot be mixed into human demonstrations
without destroying the claim that the human demonstrations support.

---

## 9. Working through the trial and error

This will not come out right on the first session, or the third. The protocol of
§2 is a hypothesis about what makes usable demonstrations, and it will need
revising against real bags. What follows is how to iterate without generating a
pile of data no one can interpret later.

### 9.0 Train once on almost nothing, before session 4

The §3 gate proves a bag converts. It does not prove the dataset **trains** —
that the embodiment config matches the features, that normalisation is sane,
that the loader finds both videos, that a checkpoint comes out the far end.
Those failures live in config, and they are invisible until a training run
starts.

So after two or three sessions, take whatever exists — 15 or 20 episodes is
plenty — and run a short fine-tune end to end. Not for the numbers; they will be
meaningless at that volume. For the traceback.

Finding a wrong `streams:` list or a mismatched `action_horizon` after 20
episodes costs an afternoon. Finding it after the wave costs the wave.


### 9.1 Convert every session, the same day

A session that has not been converted is a session whose failures are unknown.
The full loop — record, convert, run the §3 checks — costs minutes and is the
entire defence against discovering at wave's end that the camera was loose or
the wrench stopped publishing on session 4.

Convert into a **dated scratch directory**, not into the wave dataset:

    ../data/scratch/w1a_s03_2026-09-30/

The real dataset is built in one pass at the end, from the sessions that passed.

### 9.2 Name and log everything, from the first bag

Bag names carry meaning the converter reads (§4.1), so fix the scheme before
session 1 and do not change it:

    w1a-clp-003        phase A, vascular phantom, episode 3
    w1b-clp-017        phase B, same target, episode 17

Keep a plain-text session log beside the bags — one block per session: date,
phase, operator, phantom, probe preset, mount revision, grid rate, what you
changed since last time, and what went wrong. **The "what you changed" line is
the one that matters.** When session 7 is unexpectedly good or bad, that line is
the only thing that can tell you why.

### 9.3 Change one thing per session

Mount, lighting, protocol weighting, episode length, operator — change one, and
keep the session log honest about it. Two changes in one session and a
difference in the result means you have learned nothing about either.

### 9.4 Expect to throw sessions away, and plan for it

The first two or three sessions are rehearsal. Their value is the protocol
revisions they produce, not their rows. Deciding this up front is what lets you
discard them cleanly instead of rationalising them into the dataset because
they cost a morning.

Two rules that make discarding safe:

- **Never train on data from a session whose checks you have not run.**
- **Never quietly fold a rejected session back in later.** If it is reinstated,
  say so in the log, with the reason.

### 9.5 Freeze before you measure

Iteration is for the capture process. **Once you start producing numbers, the
dataset stops moving.** Adding episodes between two training runs makes them
incomparable, and the difference will look like a result.

So: iterate freely, then declare the wave closed, convert once, split once
(§2.6), and train against that fixed dataset. If a later wave adds episodes, it
is a new dataset with a new name and every number is re-measured on it.

### 9.6 Where the numbers get their meaning

When the first results arrive, two things must be on the table before any of it
is interpreted:

- **the pixel-free baselines** — `copy_last` and `constant_velocity` (§7). If
  they match the learned arms, the protocol did not work, and that is a finding
  about the data, not the model.
- **a second seed per arm.** The offline chapter of this project measured a
  run-to-run noise floor of 0.524 mm and spent a chapter chasing 0.065 mm
  effects against it. Anything smaller than the gap between two seeds of the
  same configuration is not a result, however clean the table looks.
