# NOTES

Assumptions, and everything that turned out to contradict the brief.

This repository was authored on a laptop with no GPU, no dataset and no conda
environment. Nothing here was run against real data or a real checkpoint.

Two sources were read, and both contradicted things the project started from:

- The **Open-H-Embodiment paper**, arXiv 2604.21017v3. Section 0 records what it
  settled and what it overturned, citing Table S2 (training recipe), Table S3
  (training mixture) and the corpus description.
- The **GR00T-H source**, `https://github.com/NVIDIA-Medtech/GR00T-H` at commit
  `d8369db` ("Add GR00T-H N1.7 support"), of which
  `https://github.com/NVIDIA/Isaac-GR00T` (N1.7) is the upstream. Section 1
  records what was established from reading it, before the paper was available.

Section -1 records what was measured against the **downloaded dataset itself**,
and outranks both -- including one train/eval contamination bug that neither
source would have revealed. Where sections disagree: -1 beats 0 beats 1.

Also read before believing any result: §0.8 -- the paper reports no offline
action metric of any kind, so nothing here is comparable with a published
number.



---

## -1. Measured on the real dataset

Everything in this section was measured against the downloaded SonATA subset
(`data/openh/Ultrasound/tum/computer_aided_medical_procedures_camp_lab/sonata_all`,
2,397 episodes / 633,604 frames / 7,191 videos, complete). It supersedes both
the brief and the paper wherever they disagree, because it is the data.

`pytest -m needs_data` -- 19 tests -- passes against it.

### -1.1 The split ranges are EXCLUSIVE, and GR00T-H reads them as inclusive

**The most consequential finding here. It is a train/eval contamination bug.**

`meta/info.json` states:

    "splits": {"train": "0:1677", "val": "1677:1915", "test": "1915:2397"}

SonATA means these as Python slices, with an **exclusive** end. GR00T-H's
`split_utils.parse_split_ranges` documents `"0:499"` as an **inclusive** end and
builds `range(start, end + 1)`.

The arithmetic settles it, with no judgement required:

| reading | train | val | test | sum | overlaps | out of range |
|---|---:|---:|---:|---:|---|---|
| exclusive | 1677 | 238 | 482 | **2397** | none | none |
| inclusive | 1678 | 239 | 483 | 2400 | ep 1677 in train+val, ep 1915 in val+test | ep 2397 (only 0..2396 exist) |

SonATA's own README states train 1677 / val 238 / test 482. Exclusive matches
exactly; inclusive overshoots by three and puts two episodes in two splits each.

**Consequences.** Read the GR00T-H way, one val episode is trained on and one
test episode is validated on. Two episodes out of 2,397 is small, and it is
also precisely the class of defect that makes a result impossible to defend.

**What was done.** `dataset.split_ranges()` no longer assumes a convention: it
parses both ways and keeps the reading that partitions `[0, total_episodes)`
without overlap or overflow, raising if that is ambiguous. So everything in this
repository is correct by construction.

That is not sufficient on its own. Training runs through GR00T-H's loader with
`--include-splits train`, which uses *its* parser. Before training, run:

    python scripts/verify_dataset.py --fix-splits

which rewrites the ranges into the inclusive notation GR00T-H expects
(`"1915:2397"` becomes `"1915:2396"`), backs up the original to
`info.json.orig`, and asserts the episode sets are unchanged. Notation only.

### -1.2 The arm subset reproduces exactly

| | README states | we measure |
|---|---:|---:|
| episodes | 605 | 605 |
| train / val / test | 423 / 60 / 122 | 423 / 60 / 122 |
| frames | 265,451 | 265,451 |

The split is a **per-subset stratified shuffle**, which settles a concern from
the brief: restricting to the arm phantom does *not* skew the proportions.
After filtering we get 69.9% / 9.9% / 20.2%. No re-splitting is needed and none
is done.

Arm alone is **2.46 hours**, not the 5.87 h of the full corpus. Against the
paper's 2-6 h of downstream task data (§0.9), we sit at the bottom of the range.

### -1.3 All three arm phantom spellings occur, and the filter needs all three

    arm_phantom  564    arm  39    arm_phathom  2      total 605

Matching only `arm_phantom` silently loses **41 episodes, 6.8%**. The other
typos in the brief are real too: `thyrod_phantom` (260) and `abdomen_phathom`
(8) both appear.

### -1.4 Probe motion is 0.354 mm/step, not 0.137

Measured over 150 arm training episodes, 66,930 transitions:

| | measured | brief said |
|---|---:|---:|
| per-step motion, median | **0.354 mm** (10.6 mm/s) | 0.137 mm (~4 mm/s) |
| per-step motion, p99 | 7.93 mm | -- |
| while sweeping, median | 0.283 mm | -- |
| contact force, median | 6.18 N | 6.48 N |
| contact force, p99 | 15.9 N | 15.8 N |
| Euler wraps | 0.111% of transitions, 72% of episodes | 0.24%, ~60% |

Force matches. Motion is 2.6x larger than the brief stated, and every comment in
the repository that justified a threshold by "0.137 mm" has been corrected.

The practical effect is on the sign-agreement deadband: at 0.1 mm, **81.5%** of
single steps are scored, not the "roughly half" the original reasoning assumed.
The deadband is unchanged -- scoring more steps is the better outcome -- but the
justification was wrong and is now measured.

### -1.5 The 0.2 MHz episodes are kept, not dropped

189 of 605 arm episodes log a 0.2 MHz centre frequency on a 6.7-8.4 MHz probe.
The brief said "filter or flag". Measured, then flagged:

- all three groups are the same probe (`Siemense_ACUSON_12L3`), same 192
  elements, same 51.3 mm field of view; only frequency differs, plus depth
  (5.5 vs 6.5 cm)
- they are **interleaved** through the dataset -- 173 separate runs, mostly
  single episodes -- so not a distinct session
- they are spread proportionally across splits (129 / 22 / 38)
- all 6 of their sub-tasks also occur in the other groups; none is unique

A metadata field logged wrong at random, in a column this study never feeds to
the model. Dropping would have cost **31% of the arm data** to fix nothing.
`min_centre_freq_mhz` now defaults to `0.0`, every episode carries
`centre_freq_group`, and the split is available as an analysis breakdown.
Groups kept: 6.7 MHz 372, 0.2 MHz 189, 8.4 MHz 44.

### -1.6 The held-out-instruction split needs `text`, not `sub_task`

Measured on the arm subset:

| key | distinct in train | test episodes unseen in train |
|---|---:|---:|
| `sub_task` | 19 | **0** |
| `task` | 2 | 0 |
| `text` | 146 | **15** |

`sub_task` gives an empty split -- there are only 19 anatomical descriptors and
every one appears in training. `configs/dataset.yaml` now uses `text`, which is
the right semantics anyway: those 15 test episodes use phrasings never seen in
training while their underlying `sub_task` *was* seen, making this a
language-generalisation test rather than a new-task test.

15 episodes is a small sample. Report the count next to any number from it.

### -1.7 Timestamps are uniform to float32 storage precision

`timestamp` is float32. At t = 20 s one ulp is 1.9e-6 s, so differencing two
stored timestamps carries ~4e-6 s of quantisation noise regardless of the
underlying clock -- a synthetic *perfect* 30 Hz grid round-tripped through
float32 already shows dt std ~5e-7 s.

Measured worst case over 40 episodes: dt std 1.19e-6 s, max deviation 7.1e-6 s.
Entirely consistent with a perfect grid stored in float32.

The first version of `test_timestamps_are_a_uniform_30hz_grid` used a fixed
1e-6 bound and failed on long episodes purely because they reach larger
timestamps. The tolerance is now derived from the episode's own duration.

### -1.8 SonATA's README does NOT carry the four collection fields

§0.10 asked for collection method, operator skill level, synchronisation
strategy and kinematic representation. **The shipped README contains none of
them.** It carries per-subset statistics, the file structure, and attribution.

`scripts/verify_dataset.py` reports this correctly -- four fields not matched,
plus the labels the README does carry -- rather than inferring anything.

So the answer to "what is the operator skill level" is **still unknown**, and it
is not a matter of parsing harder. Options, in order of cost:

1. The `overview/` directory the README describes (`SonATA_*.csv`,
   `lerobot_config.yaml`) is not pulled by the downloader's `META_PATTERNS`.
   Fetch it and look.
2. The SonATA paper, cited in the README as
   *Huang, Liu, Jiang, Navab -- SonATA: A Robotic Sonography Dataset for
   Abdomen, Thyroid and Arm Examination* (2025).
3. Ask. The README gives a contact: Dianye Huang, TUM, `dianye.huang@tum.de`.

This still matters for the reason §0.10 gave: "the policy failed to reproduce
the operator" and "the operator was inconsistent" are different findings, and
without the skill level they cannot be separated.

### -1.9 Structural facts confirmed

- 2,397 parquet files, 7,191 mp4 (exactly 3 per episode), all six meta files
- `robot_type: "panda"`, `codebase_version: "v2.1"`, `fps: 30`
- video is **AV1 at 480x640**; parquet row count equals frame count in every
  stream of every episode checked
- the shipped `meta/modality.json` is byte-for-byte the file
  `sonata_groot.modality.build_modality_json()` generates, including
  `state.eef_pose -> action[0:6]` -- the state leak is present exactly as
  described in §1.3
- phase distribution over 25 episodes: sweeping 70.3%, approach 21.0%,
  contact onset 7.6%, holding 1.2%

### -1.10 Baseline results, real arm test split

Horizon 50 (1.67 s), stride 10, 122 episodes, 5,092 chunks. Vision-only model
still to come; this is the bar it has to clear.

| method | trans MAE / mm | rot MAE / deg | endpoint / mm | sign |
|---|---:|---:|---:|---:|
| zero_delta | 20.93 | 4.57 | 40.01 | 0.000 |
| copy_last * | **16.58** | **3.68** | 38.58 | **0.806** |
| constant_velocity * | 17.02 | 3.83 | 39.05 | 0.805 |
| oracle | 0.00 | 0.00 | 0.00 | 1.000 |

`*` uses proprioceptive history the vision-only model will not receive.

Two things worth carrying into the model comparison:

- **copy_last's advantage is almost entirely near-term.** At step 1 it is 3.4x
  better than zero_delta (0.178 mm against 0.611 mm); by step 50 they have
  converged (28.4 against 29.5 mm). Extrapolation buys the first few frames and
  nothing after. A vision model that beats copy_last *late* in the chunk would
  be doing something genuinely different, and that is the comparison to watch.
- **Errors are dominated by `approach`.** Sweeping is 6.4 mm for copy_last;
  approach is 45.7 mm, seven times worse, on 23% of the chunks. A headline mean
  is largely a statement about the approach phase.

The held-out-instruction split (15 episodes, 1,283 chunks) gives the same
ordering, so nothing about it is anomalous.

---

## 0. Paper-derived revisions

The Open-H-Embodiment paper (arXiv 2604.21017v3) settled several things this
project had marked unknown, and contradicted one design decision. Everything in
this section supersedes what follows it; section 1 is kept as the record of what
was established by reading the GR00T-H source alone, before the paper.

### 0.1 Ultrasound was excluded from GR00T-H post-training

Post-training used a **601-hour surgical subset** of the 780-hour corpus.
Real-world surgical datasets only; ultrasound, endoscopy and simulation were
explicitly left for future work.

SonATA ships in the released dataset but never reached the model. **This is the
first fine-tune of GR00T-H on ultrasound.** There is no in-domain prior to
inherit, and no published ultrasound result of theirs to sit beside.

### 0.2 Franka Panda has no trained action head -- confirmed

The training mixture (Table S3) covers Versius, dVRK and dVRK-Si variants, Rob
Surgical, KUKA, Torin, Turin MITIC, and a small UR5e contribution. Franka Panda
is absent.

Each robot configuration gets its own MLP projection, and the paper notes these
are deliberately **not shared** even across datasets on the same platform. So
SonATA's projector is untrained, `NEW_EMBODIMENT` is the honest tag, and
zero-shot output is noise rather than a weak prediction.

This confirms §1.1 from a second direction. The GR00T-H source does register a
`TUM_SONATA_FRANKA` tag at projector index 7 (verified at commit d8369db), so
the choice is between two untrained projectors, not between a trained one and an
untrained one. `configs/embodiment.yaml` now defaults to `NEW_EMBODIMENT`;
`TUM_SONATA_FRANKA` remains supported and reuses NVIDIA's column mapping.

### 0.3 Vision-only is confirmed, not a workaround

Table S2 lists **State dropout 100%**. State was dropped entirely during
post-training. Our vision-only design matches how the model was trained rather
than fighting it, which reverses the burden of justification: running *with*
state would be the deviation.

The workstation check is therefore no longer "does the pipeline accept an empty
state group". It is narrower: **how the config expresses 100% dropout** --
omitted group, zeroed values, or dropped by a transform. GR00T-H's own answer is
`state_dropout_prob_per_embodiment = 1.0`, which replaces the encoded features
with a learned mask token and applies deterministically at inference, and that
is what we use. Confirm on the workstation that the group must stay populated
for the REL_XYZ_ROT6D reference (§1.2).

The `modality.json` state leak (§1.3, `eef_pose` sourced from the `action`
column) is retained in the notes. It is irrelevant under 100% dropout and
central to any future study that turns state back on.

### 0.4 Action representation: relative EEF with 6D rotation

The paper normalises every dataset in the corpus to relative end-effector
control with 6D rotation matrices, because relative actions remove the need to
learn each embodiment's forward kinematics and are more robust to workspace
variation.

`actions.py` was rewritten accordingly:

    to_relative_eef(absolute_pose: (T,6)) -> (T-1,9)
    to_absolute(initial_pose: (6,), relative: (T-1,9)) -> (T,6)
    chunk(relative: (T-1,9), t, horizon=50) -> (horizon,9)

The `rotation_repr` option is gone. 6D is not one alternative among two; it is
the model's native input space, so an Euler target is not a configuration this
study supports. Euler is derived at load for reporting only.

Two relative forms remain, and the distinction from §1.5 still holds and still
matters: `to_relative_eef` is per-step, `to_relative_chunk` is GR00T-H's
`REL_XYZ_ROT6D` relative to a single chunk-start reference.
`test_relative_chunk_composes_from_per_step` now pins down **both** the
translation (cumulative sum) and the rotation (ordered matrix product), where
before it checked translation only.

### 0.5 Training recipe (Table S2) adopted as defaults

`configs/train.yaml` now carries the published recipe verbatim: horizon 50,
temporal z-score normalisation, 224 x 392 images, 95% random crop, 5 degree
rotation, coarse pixel dropout 0.5, the listed color jitter, multi-view dropout
0.25, state dropout 100%, AdamW at 3e-5, weight decay 1e-5, cosine schedule with
5% warmup, gradient clipping 1.0.

`train.recipe_deviations()` compares the live configuration against that table
and writes any difference into `runconfig.json`, so a result can be attributed
to the recipe or to a departure from it without anyone having to remember.

**One deviation is deliberate and recorded.** Table S2's initialization is
`nvidia/GR00T-N1.6-3B` -- the recipe for producing GR00T-H from the general
model. This study fine-tunes GR00T-H itself, which is a different experiment.
The trade-off, given §0.1 and §0.2: GR00T-H brings 601 hours of surgical visual
representation and no ultrasound and no Panda action head; N1.6 brings the exact
initialization the recipe was validated with and no surgical prior at all. Both
are defensible, `configs/embodiment.yaml:base_model` selects one, and the
deviation appears in every run artifact.

### 0.6 Frozen backbone, not adapters

The paper freezes the VLM backbone and fine-tunes only the action prediction
components, following the GR00T-N1.6 protocol, to preserve the domain
representations while specialising the action expert DiT.

The adapter framing is removed. It was never LoRA in practice -- §1.6 records
that GR00T-H has no LoRA path -- but the configuration is now described as what
it is, and `build_train_config` warns loudly if `tune_llm` or `tune_visual` is
turned on. Freezing is also what makes three 480x640 streams fit 48 GB
comfortably: the backbone's optimizer state and most of its activations go away.

### 0.7 Normalisation is per-timestep -- `normalize.py`

New module. Statistics per action dimension **and per temporal step within the
chunk**, then z-scored with **[-5, 5] clipping**, fitted on train only.

The per-timestep part is the easy-to-miss detail. A reference-relative chunk
accumulates displacement from the chunk start: step 1 moves about 0.35 mm, step
50 has moved two orders of magnitude further. A single standard deviation for
the whole chunk is dominated by the late steps, so early steps arrive at the
loss as near-zero and the model gets no gradient distinguishing "move 0.1 mm"
from "move 0.2 mm" -- which is the entire near-future prediction problem.
Statistics are `(horizon, n_dims)`, and `TemporalStats` asserts that shape on
construction.

`fit_from_dataset` refuses any split but train unless explicitly overridden, and
records the split it used inside the statistics.

Two implementation notes worth keeping:

- **Welford, not sum-of-squares.** The naive `E[x^2] - E[x]^2` cancels
  catastrophically when the mean is large relative to the spread, and that is
  not hypothetical here: the rot6d block at early horizon steps sits at exactly
  the identity, mean 1.0 with spread of order 1e-6. The naive form got the
  variance wrong in the fifth decimal. Chan's parallel merge handles batches.
- **Clipping is not invertible**, by design. `denormalize(normalize(x))`
  recovers `x` only where `x` was inside the clip range, and `clipped_fraction`
  reports how often it was not. The tests state the round-trip property that
  way rather than relying on a sample that happens to contain no outliers.

### 0.8 There is no published number to compare against

The paper reports only closed-loop task success -- trials passed, subtask
success rates, Clopper-Pearson intervals. There is no action MSE anywhere in it.
The authors state directly that validation loss on held-out demonstrations is a
poor proxy for closed-loop task success in imitation learning, which is why they
built a world-model evaluation pipeline instead.

This study is offline and measures agreement with recorded operator actions. No
number it produces is comparable with any published result. The README says so
in its own section, and nothing in the repository should imply otherwise.

All three legitimate comparisons are internal: against the trivial baselines,
against the untrained zero-shot floor, and between ablations on an identical
split.

### 0.9 Scale context

Their downstream fine-tunes used roughly **2-6 hours** of task data. SonATA is
**5.87 hours** in total, so we are in range on volume.

The caveat that matters: their data-efficiency results were on surgical tasks
where the model had 601 hours of in-domain post-training behind it. Ultrasound
got none (§0.1). Treat their efficiency numbers as encouraging, not predictive.

### 0.10 SonATA's own README

Every Open-H dataset ships a structured README recording the data-collection
method (teleoperation or autonomous execution), operator skill level,
synchronisation strategy, and kinematic representation.

`scripts/verify_dataset.py` now locates that README and prints those four
fields. `dataset.readme_fields()` does the extraction, permissively -- it handles
markdown tables, bold labels and plain `Label: value` lines, because the exact
schema of SonATA's README could not be inspected from a machine without the
dataset. When a field is not matched it returns `None` and prints the labels the
README *does* carry, rather than letting an absent match look like an absent
fact.

**Not yet known, and to be filled in on the workstation:**

| field | value |
|---|---|
| collection method | **not in the README** -- see §-1.8 |
| operator skill level | **not in the README** -- see §-1.8 |
| synchronisation strategy | **not in the README** -- see §-1.8 |
| kinematic representation | **not in the README** -- see §-1.8 |

Operator skill level in particular bears on demonstration quality. An imitation
learning result against demonstrations of unknown quality is not interpretable:
"the policy failed to reproduce the operator" and "the operator was
inconsistent" are different findings and this table is what separates them.

---

## 1. Corrections to the brief (pre-paper, from the GR00T-H source)

### 1.1 SonATA's Franka Panda *is* a registered GR00T-H embodiment

The brief says: "GR00T-H's trained embodiments are CMR Versius, dVRK, dVRK-Si,
UR5, Rob Surgical Bitrack, Tuodao MA2000, KUKA. Panda is not among them" and
that `NEW_EMBODIMENT` registration is therefore required.

What is actually in the repository:

- `gr00t/data/embodiment_tags.py` defines `EmbodimentTag.TUM_SONATA_FRANKA =
  "tum_sonata_franka"`, documented as "The TUM SonATA ultrasound sonography
  dataset. Franka Panda robot with ultrasound probe end-effector."
- `open_h/embodiments/tum_sonata_franka/` ships a complete config:
  `tum_sonata_franka_config.py` (ModalityConfig + ActionConfig),
  `modality.json` (the column mapping) and a README describing the dataset.
- `open_h/embodiments/__init__.py` discovers and executes every `*_config.py`
  on import, so the tag is registered as soon as anything imports
  `open_h.embodiments` -- which both launcher scripts do at the top.
- `gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py` maps
  `"tum_sonata_franka" -> 7` in `EMBODIMENT_TAG_TO_PROJECTOR_INDEX`.

**However**, the conclusion the brief draws is still right, for a different
reason. `open_h/gr00t_h_config.yaml` is the recipe that produced the released
checkpoint, and it lists 14 embodiments:

    cmr_versius, jhu_imerse_dvrk, jhu_imerse_dvrk_mono, jhu_lscr_dvrk_smarts,
    stanford_dvrk_real, obuda_dvrk, rob_surgical_bitrack, jhu_imerse_star_il,
    ustc_torin_tuodao, hamlyn_dvrk_30hz, ucsd_dvrk, ucb_dvrk,
    turin_mitic_ex_vivo, tud_tundra_ur5e

`tum_sonata_franka` is not among them. So projector slot 7 is *reserved* but
almost certainly *never trained*. Zero-shot output should be treated as an
untrained floor, exactly as the brief says -- just not because the tag is
missing.

NVIDIA make the same point directly in `open_h/docs/overview.md`: the expected
workflow is to finetune from GR00T-H, and zero-shot on new embodiments is
"unlikely to produce usable results".

**What this repository does:** `configs/embodiment.yaml` defaults to
`TUM_SONATA_FRANKA`, because reusing NVIDIA's own column mapping and action
config is fewer things to get wrong, and it makes results comparable with
anyone else running the same tag. `NEW_EMBODIMENT` remains a supported value
for the case where the checkpoint turns out not to carry projector 7 at all.

**TODO(workstation):** `python scripts/verify_dataset.py --checkpoint
nvidia/GR00T-H-N1.7` reads `embodiment_id.json` from the checkpoint and reports
whether the tag is present and at which index.
`sonata_groot.embodiment.projector_is_trained()` compares that projector row's
weight norm against the other rows in the same tensor; a slot that was reserved
but never trained typically stands out. That check is heuristic and its output
should be reported, not branched on -- the exact parameter name for the
per-embodiment projector could not be confirmed without the checkpoint, so it
enumerates candidates rather than guessing one.

### 1.2 Vision-only has a supported mechanism, and it is not an empty state group

> Superseded in part by §0.3: the paper confirms state was dropped entirely
> during post-training, so the open question is no longer *whether* to drop
> state but only how the config expresses it.

The brief's workstation question 1 asks whether the pipeline accepts an empty
or omitted state group, and suggests zeroed state as a fallback.

It does not need to. GR00T-H trains *every* surgical embodiment vision-only,
using per-embodiment state dropout. From `open_h/gr00t_h_config.yaml`:

    # ... with per-embodiment state dropout (1.0), meaning the model operates
    # purely from vision + language (no proprioceptive state).
    state_dropout_prob: 0.0
    state_dropout_prob_per_embodiment:
      cmr_versius: 1.0
      jhu_imerse_dvrk: 1.0
      ...  # all 14

and from the same file's comments:

    - state_dropout_prob_per_embodiment: per-embodiment overrides. When
      triggered, encoded state features are replaced with the learned
      mask_token embedding. At inference, prob >= 1.0 applies this replacement
      deterministically.

So the released GR00T-H checkpoint is *already* a vision-only model for
surgical embodiments. Setting `state_dropout_prob_per_embodiment:
{tum_sonata_franka: 1.0}` puts our run in exactly the regime the checkpoint was
trained in, rather than in a hand-built one.

**Consequence for the state group:** it stays populated. `state.eef_pose` is a
`pass_through_key` -- `tum_sonata_franka_config.py` marks it as such, and the
docstring on `ModalityConfig.pass_through_keys` says these are "used for
intermediate calculations, but ARE NOT sent to the model". The REL_XYZ_ROT6D
conversion needs it as the reference frame. Emptying the state group would
break the action conversion while removing nothing the model actually sees.

`Gr00tN1d7Config` also has `exclude_state: bool = False  # Zero out all state
inputs (ablation)`, which is a second, blunter mechanism. Dropout is the one
the checkpoint was trained with, so it is the one used here.

### 1.3 The state leak is real, and slightly narrower than described

Confirmed: `open_h/embodiments/tum_sonata_franka/modality.json` contains

    "eef_pose": {"start": 0, "end": 6, "original_key": "action"}

so the state group's end-effector pose is read out of the action column. The
brief is right that current pose and target pose are the same numbers at the
same timestep.

The narrowing: because `eef_pose` is a pass-through key, it is never embedded
into the model even without dropout. The keys that *are* embedded are
`joint_angles` and `force_torque`. Joint angles are the real leak vector --
seven joint angles determine the end-effector pose through forward kinematics,
which is the weaker form of the leak the brief warns about. Vision-only
removes all three.

`configs/embodiment.yaml` refuses to put `joint_angles` in
`state_keys_when_not_masked` for exactly this reason.

### 1.4 `modality.json` annotation groups are not read by GR00T-H

The brief asks for a `modality.json` "with an annotation group" mapping
`instruction.text`, `instruction.task` and `instruction.sub_task`, on the basis
that the shipped file has none and therefore no instruction field reaches the
model.

The shipped file indeed has no annotation group. But adding one changes
nothing, because the loader does not consult `modality.json` for language.
`LeRobotEpisodeLoader.create_language_from_meta` accepts exactly two keys:

    "task"      -> random.choice(episode_meta["tasks"])
    "sub_task"  -> episode_meta["sub_tasks"], a list of {start, end, text}

and raises `ValueError: Language key ... not supported` for anything else. Both
come from `meta/episodes.jsonl`.

So language *does* reach the model: `tum_sonata_franka_config.py` sets
`language: ModalityConfig(modality_keys=["task"])`, and SonATA's
`episodes.jsonl` carries `tasks`, resolved through `tasks.jsonl`. The README
for the embodiment states there are 287 unique task descriptions for the
abdomen subset.

**What this repository does:** `src/sonata_groot/modality.py` generates a
`modality.json` that is byte-for-byte equivalent to NVIDIA's shipped file (this
is asserted, not assumed). The annotation group is available behind
`include_annotation_group=True` but is off by default for SonATA and flagged in
the log as documentation-only, precisely because it looks like it is doing
something. `writer.py` writes it for our own data, where recording the mapping
alongside the data is worth having even if the loader ignores it.

To make `sub_task` usable as a language key,
`modality.add_sub_task_annotations()` reads the `instruction.sub_task` column
out of the parquet, run-length encodes it into `{start, end, text}` spans, and
writes them into `episodes.jsonl` (with a backup, and `dry_run=True` by
default). That is the only route by which `instruction.sub_task` can reach the
model.

### 1.5 REL_XYZ_ROT6D is not per-step deltas

The brief specifies `to_delta` / `to_absolute` over per-step differences, and
separately notes that targets must be relative. Both are implemented, but they
are two different things and conflating them would misalign every comparison.

GR00T-H's `REL_XYZ_ROT6D` (`gr00t/data/state_action/pose.py`,
`convert_to_rel_xyz_rot6d`) expresses every step of the chunk relative to a
*single* reference pose -- the pose at the chunk start -- not relative to its
predecessor:

    translation[k] = pose[t+k] - pose[t]
    rotation[k]    = R_ref^T @ R_{t+k},  written as rot6d

`src/sonata_groot/actions.py` implements both, and
`test_actions.py::test_relative_chunk_is_cumsum_of_deltas` pins down the
relationship between them: the translation block of a relative chunk is the
cumulative sum of the corresponding per-step translation deltas. Evaluation
happens in the reference-relative space, because that is what the model
predicts.

The Euler convention is `Rotation.from_euler("xyz", ...)` -- lowercase, i.e.
*extrinsic* xyz roll-pitch-yaw. Our code uses the same string so the two agree
exactly. rot6d is the first two **columns** of the rotation matrix, in column
order (`rotation_matrices_to_rot6d` takes `m[..., :, 0]` and `m[..., :, 1]`); a
row-major reading transposes the rotation, still round-trips through our own
code, and disagrees with the model's. There is a test for this.

Because the conversion goes through rotation matrices, REL_XYZ_ROT6D needs no
Euler unwrapping -- a matrix has no seam. Unwrapping is still required for the
per-step delta path, which the baselines use.

### 1.6 There is no LoRA in GR00T-H

> See §0.6: the paper confirms a frozen backbone with only the action
> components trained, and the adapter framing has been removed from the configs.

`peft==0.17.1` is a declared dependency in `pyproject.toml`, but nothing in the
repository imports it. "Adapter fine-tuning" therefore means selective module
freezing via the `tune_*` flags, which is what `configs/train.yaml` does:

    tune_llm: false            # freeze the language backbone
    tune_visual: false         # freeze the vision encoder
    tune_projector: true       # the embodiment projector must move -- SonATA's
                               # starts untrained
    tune_diffusion_model: true # the action head

There is also `tune_top_llm_layers: int = 0` in `Gr00tN1d7Config` for partially
unfreezing the language model, and `tune_vlln: bool = True`.

### 1.7 There are two action horizons, and they are not the same knob

Workstation question 5 asks for the action-horizon parameter name and default.
There are two, they mean different things, and conflating them is a mistake
this repository made before it was corrected.

**The model's horizon.** `Gr00tN1d7Config.action_horizon: int = 50`. It sizes
the noise tensor the diffusion head starts from
(`gr00t_n1d7.py`, `torch.randn(size=(batch_size, self.config.action_horizon,
self.action_dim))`) and must match the checkpoint. Do not set it.

**The data horizon.** `ModalityConfig.delta_indices` on the `action` modality.
`tum_sonata_franka_config.py` uses `list(range(1, 51))`, i.e. steps t+1..t+50.
This one is ours to choose, because the processor pads every chunk up to
`max_action_horizon` and builds an `action_mask` that zeroes the padded steps
(`processing_gr00t_n1d7.py`, "Pad action to max_action_horizon"), so the loss
only ever sees the real steps.

**The consequence, which is easy to get backwards:** shortening the data
horizon saves no memory and no compute. The model runs at its full internal
width regardless; only the mask changes. An earlier draft of
`configs/train.yaml` listed the horizon as a memory lever and defaulted to 16
on that basis. It is a semantics knob -- how far ahead the policy is asked to
commit -- and the default is now 50, matching NVIDIA.

Neither launcher exposes an `--action-horizon` flag; the data horizon comes
from the registered ModalityConfig. See §2.9 for what it takes to actually
change it.

`meta/temporal_stats.json` has shape `(horizon, dim)`, and `gr00t/data/stats.py`
reads `delta_indices` as well, so **both** statistics files are invalidated by a
horizon change. `scripts/run_train.py` says so and offers `--force-stats`.
`runconfig.assert_consistent()` fails the run if `configs/dataset.yaml:horizon`
and `configs/embodiment.yaml:action_horizon` disagree.

### 1.8 The checkpoint is N1.7-derived

Workstation question 3. The repository is a superset of Isaac-GR00T N1.7:
`open_h/docs/overview.md` gives `--base-model-path nvidia/GR00T-H-N1.7`, the
backbone is `nvidia/Cosmos-Reason2-2B` (Qwen3-VL), and the training recipe
starts from `nvidia/GR00T-N1.7-3B`. An earlier `nvidia/GR00T-H` exists and is
N1.6-derived. `configs/embodiment.yaml` defaults to N1.7.

---

## 2. Choices made here, with reasons

### 2.1 Chunk-end policy: drop

`actions.chunk` supports `"drop"` and `"pad"`; `"drop"` is the default and
`configs/dataset.yaml` sets it explicitly. The cost is real, and larger than it first looks: with a median episode of
about 158 frames and the default horizon of 50, dropping the tail loses roughly
a third of the possible chunk starts, and short episodes near the 58-frame
minimum contribute nothing at all. The alternative invents ground truth at the episode boundary, and the
padded steps would be exactly the "probe has stopped" case that flatters a
zero-motion predictor.

If that attrition matters more than the invented ground truth would, `"pad"` is
implemented and tested -- padded steps repeat the terminal pose, so the probe
stops rather than teleporting home. Never mix the two across runs you intend to
compare. The policy is recorded in `runconfig.json`.

### 2.2 The baselines are not all on equal footing

`copy_last` and `constant_velocity` read the robot's recent pose history. The
vision-only model does not get that -- its state input is masked. They are the
right bar for "is this motion prediction useful" and the wrong bar for "did the
model extract more from the images than a blind extrapolator would".
`zero_delta` is the only one on strictly equal footing.

Results tables mark the privileged rows with `*` and print a note. This is a
deliberate framing choice and it should survive into any write-up.

### 2.3 `oracle` is a wiring check, not a result

`baselines.OracleChunk` returns the ground truth and must score exactly zero.
`scripts/run_eval.py` asserts that before printing anything else. A non-zero
oracle means prediction and target are misaligned and nothing else in the table
means anything.

### 2.4 Force and speed are analysis signals, never inputs

Phase segmentation (`approach` / `contact_onset` / `sweeping` / `holding`) uses
`|F| > 1.5 N` and a smoothed speed threshold of 1 mm/s. Both thresholds come
from the measured arm statistics: |F| median 6.18 N and p99 15.9 N, probe
motion 0.354 mm per 30 Hz step (10.6 mm/s), 0.28 mm while sweeping. Force never enters the model in this
study; it is used to say *where* the errors are.

### 2.5 Sign agreement is scored with a deadband

Only steps whose true displacement along an axis exceeds 0.1 mm are scored.
Below that the "correct" direction is noise. At 0.1 mm, 81.5% of single steps
are scored (median per-step motion 0.354 mm) and effectively all of them by the
end of a 50-step chunk. Counts are aggregated, not fractions, so
that samples with more scored steps weigh more.

`zero_delta` scores exactly 0.0 here by construction (`sign(0)` is 0, which
never matches ±1). That is the point of the column.

### 2.6 The probe-frame axis mapping is unverified

`metrics.to_eef_frame` rotates chunk translation into the reference
end-effector frame, which is where "lateral" and "in-plane" are meaningful. But
which EEF axis is the probe's lateral direction depends on the probe mount, and
`observation.meta.probe_cali_mtx` (tx, ty, tz, qx, qy, qz, qw) is where that
lives. Until it is checked, the three axes are reported unlabelled as
eef_x/y/z. Marked `TODO(workstation)` in the source.

### 2.7 Video decoding goes through ffmpeg

SonATA video is AV1. `gr00t/utils/video_utils.py` treats `torchcodec` as the
only officially supported backend and warns that some backend/codec pairs
"silently fail (only first frame read)". Our own `dataset.extract_frames` shells
out to ffmpeg, checks the byte count against the expected frame count, and
raises if zero bytes come back with a message naming AV1 as the likely cause.
Training uses `video_backend: torchcodec`, set in the generated training config.

`test_dataset.py::test_video_decodes_to_real_frames` decodes two different
frame indices and asserts they differ -- a decoder that returns frame 0 for
every request fails there rather than in a training run.

### 2.8 `writer.py` diverges from SonATA in seven named places

Each fixes something found in SonATA's data rather than expressing a
preference. The list, with reasons, is in the module docstring of
`src/sonata_groot/writer.py`. In brief: 6-DoF state, quaternion rotation
storage, measured pose as its own column, force/torque inside
`observation.state`, phantom as an enum, acquisition parameters validated at
write time, annotation group present from the start.

The round trip -- write a synthetic episode, read it back through `dataset.py`,
run the baselines over it -- is tested and passes.

### 2.11 The environment is checked, not assumed

`scripts/check_env.py` verifies what the bring-up depends on rather than
trusting it: Python is exactly 3.10, every required package is present, ffmpeg
has an AV1 decoder, the four config files agree, the dataset resolves, the GPU
has the memory the config assumes, the SonATA embodiment registers, and the
checkpoint knows the tag.

Two decisions in it are worth recording:

**Version pins are read from GR00T-H, not copied.** The checker parses the
`==` pins out of the checkout's own `pyproject.toml` and compares installed
versions against those. A hardcoded table here would silently go stale against
the very thing it is checking. (Parsed with a regex rather than `tomllib`,
because `tomllib` is 3.11+ and this script has to run on the 3.10 environment
it is validating.)

**A check that raises is a failed check, not a traceback.** The environments
most in need of a diagnostic are the broken ones. A torch that is installed but
unimportable -- built against a different CUDA or MKL -- is a real and common
workstation state, and it crashed the first version of this script. Every check
is now wrapped, and reports the exception as its result.

Checks are grouped by which tier they unblock, so a partial environment gets a
useful answer ("usable through tier 2: run the baselines") instead of stopping
at the first missing thing. ffmpeg is deliberately in tier 2, not tier 1:
nothing in the pure-logic suite decodes video.

### 2.10 Results are stored per episode, in one pass

An aggregate table answers "is method A better than method B" and nothing else.
It cannot answer "which episodes made it worse", "does it fail on approach or
on sweeping", or "what did it actually predict at frame 300 of episode 417" --
and those are usually where the finding is.

`results.EpisodeRecorder` therefore writes, per episode: the ground-truth
chunks, every method's predictions, the reference poses, the force and speed
and phase at each chunk start, and per-chunk scalar metrics. Layout is in the
module docstring and in the README.

Two properties are load-bearing:

**One pass.** The recorder is fed from inside `run_evaluation`'s sample loop,
not from a second sweep. The saved arrays and the printed table are therefore
the same frames by construction, and `test_results.py` asserts that the
per-chunk CSV rows aggregate back to the accumulator's summary exactly.

**Full-precision metrics, narrowed arrays.** Arrays are stored float32 --
millimetres and radians do not need more, and the volume matters at stride 1.
But the metrics are computed from the float64 arrays the table saw. An earlier
version computed them from the float32 copy, which gave the oracle row about
2e-9 mm of error in the CSV and exactly zero in the table. Physically nothing,
but it meant the two files could disagree, and a check that is only approximately
true stops being a check.

Source video and parquet are referenced by path in each episode's `meta.json`,
not copied. Copying three AV1 streams per episode would multiply the dataset for
no gain; a path plus the frame indices in `t` is enough to go back and look.

### 2.9 Registering a modality config across a process boundary

`open_h/embodiments/__init__.py` auto-registers NVIDIA's SonATA config on
import, and both GR00T-H launchers import it at module scope.
`embodiment.register_config()` overrides that registration -- but only in the
process that calls it.

An earlier version of `train.py` wrote a training YAML and then launched
`gr00t/experiment/launch_train.py` as a subprocess. That subprocess is a fresh
interpreter: it re-registers NVIDIA's config, at horizon 50, and never sees
ours. With a configured horizon of 16 the data pipeline would have produced
50-step chunks regardless, and `gr00t/data/stats.py` would have written
`temporal_stats.json` at the wrong horizon too. The mismatch would have been
caught eventually -- `evaluate.GrootPredictor` asserts that the checkpoint's
horizon equals the configured one -- but only after a full training run.

`scripts/groot_entrypoint.py` is the fix. It registers our config, asserts that
the registration took, and then calls the same functions the launchers call, in
the same process:

    stats           -> gr00t.data.stats.main
    temporal-stats  -> gr00t.experiment.launch_finetune.calculate_norm_stats_only
    train           -> gr00t.experiment.experiment.run

Every line mirrors one in GR00T-H; nothing is reimplemented. At the default
horizon of 50 the override is a no-op, but the path is used unconditionally so
there is only one code path to keep correct.

This is also why `--modality-config-path` is not used. `launch_finetune.py`
accepts it, but only for `NEW_EMBODIMENT` -- passing it for an auto-registered
Open-H tag makes `register_modality_config` assert -- and `launch_train.py`,
the YAML path, has no such flag at all.

---

## 3. What could not be checked from the laptop

Marked `TODO(workstation)` in the source. Both branches are implemented
wherever a branch exists.

1. **Does the released checkpoint carry a trained projector for
   `tum_sonata_franka`?** Evidence says the slot exists (index 7) but was not
   trained. `scripts/verify_dataset.py --checkpoint` and
   `embodiment.projector_is_trained()` report on it.
   Fallback if absent: `tag: NEW_EMBODIMENT` in `configs/embodiment.yaml`.

2. **The exact parameter name of the per-embodiment projector.**
   `projector_is_trained()` enumerates every candidate tensor whose leading
   dimension could index embodiments, rather than guessing one name.

3. **The shape and key of `Gr00tPolicy.get_action`'s return value.**
   `evaluate.GrootPredictor._extract_chunk` handles `(H, 6)`, `(1, H, 6)` and
   `(H, 7)`, and asserts with a diagnostic on anything else -- including the
   specific case of width 9, which would mean the REL_XYZ_ROT6D output was not
   converted back to absolute.

4. **Whether `torchcodec` decodes SonATA's AV1 on this machine.** If it does
   not, `video_backend` in the generated training config is the single place to
   change, and `gr00t/utils/video_utils.py` accepts `"ffmpeg"`.

5. **How to freeze the VLM backbone and tune only the action components.**
   `tune_llm: false` / `tune_visual: false` is the intent, and matches the
   paper's protocol, but confirm that what is actually frozen is what the paper
   means by "VLM backbone" -- `Gr00tN1d7Config` also has `tune_top_llm_layers`
   and `tune_vlln`, and their defaults may leave parts of the backbone
   trainable. Log the trainable parameter count at startup.

6. **Whether multi-view dropout at 0.25 allows evaluating a three-stream model
   on two streams without retraining.** If it does, stream ablations get much
   cheaper -- no retrain per configuration. Test it **both** ways regardless: a
   model trained on three views and evaluated on two is not the same thing as a
   model trained on two, and reporting the first as if it were the second would
   be wrong. Also confirm the parameter name; `configs/train.yaml` emits
   `multi_view_dropout_prob` on a TODO basis and will fail at launch rather than
   train silently without the augmentation.

7. **The parameter name for coarse pixel dropout** (Table S2, p = 0.5) in
   `gr00t/model/gr00t_n1d7/image_augmentations.py`. Same failure mode: emitted
   as `extra_augmentation_config.coarse_dropout_transforms`, and a wrong key
   raises at launch rather than quietly dropping the augmentation.

8. **The four fields from SonATA's README** (§0.10). One command:
   `python scripts/verify_dataset.py` prints them; copy them into §0.10.

9. **Memory.** The 48 GB ceiling with three 480x640 streams is a guess.
   `configs/train.yaml` starts at batch size 1 with GR00T-H's own 224x392 crop
   and gradient checkpointing on. `train.report_oom()` prints the full
   configuration and an ordered list of knobs when CUDA runs out.

10. **The library versions.** The pure-logic suite was developed against numpy
   1.26.4 and scipy 1.17.1, which are close to but not identical to the pins in
   GR00T-H's `pyproject.toml` (numpy 1.26.4, scipy 1.15.3). No API used here
   changed between those scipy versions, but the suite is the check.

11. **`instruction.cmd_sets`.** Recorded in the schema and written by
   `writer.py`, but nothing consumes it yet. The obvious use -- sampling a
   paraphrase per epoch as language augmentation -- would need the paraphrases
   in `tasks.jsonl`, which is a dataset-preparation step, not a loader change.

---

## 4. Things worth checking before believing any number

- Does the `oracle` row score exactly 0? If not, stop reading the table.
- Does `runconfig.json` show the recipe deviations you expect, and only those?
  An empty `recipe_deviations` means the run followed Open-H Table S2 exactly.
- Did you run `verify_dataset.py --fix-splits` before training? Without it,
  GR00T-H's loader puts one val episode in train and one test episode in val
  (§-1.1).
- Do you know the operator skill level yet (§-1.8)? It is not in the README and
  it is not optional context for an imitation-learning result.
- Does the filter report show a plausible episode count, or did the phantom
  filter quietly match a handful?
- Do the split proportions look like what you expected after filtering to the
  arm subset? They will not be 70/10/20.
- Is the held-out-instruction split non-empty? If it is empty, that is a
  finding about the split, not a reason to report the test numbers twice.
- Do `runconfig.json` files for two runs you are comparing differ only in the
  thing you meant to change?
