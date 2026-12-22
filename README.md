<div align="center">

# Fine_groot

### Does a robot's vision-language-action model *see* the vessel bifurcation, or does it just know *when* it usually appears?

**A controlled, session-held-out benchmark for bifurcation-view detection in robotic ultrasound**<br>
UR7e robot · Telemed linear probe · vascular phantom · NVIDIA GR00T-H

![target venue](https://img.shields.io/badge/target-AIR%202027-1f6feb)
![detectors](https://img.shields.io/badge/detectors%20compared-12-2a9d8f)
![reproduction](https://img.shields.io/badge/source%20study-reproduced%20exactly-success)
![tests](https://img.shields.io/badge/tests-602%20passing%20(local)-success)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.14-blue)
![status](https://img.shields.io/badge/main%20study-data%20collection-orange)

<img src="AIR2027/docs/readme/replay.gif" width="860" alt="Replay of a real held-out episode: B-mode stream on the left, detector scores over time on the right">

*A real held-out episode replayed through two detectors. Left: the B-mode stream the robot sees. Right: the score of
the **time-only control** (dashed; it never looks at the image) and of **GR00T-H adapted with LoRA** (red). Green:
where the operator actually had both branches in view.*

</div>

---

## The finding in one paragraph

<!-- AUTO:headline:START -->
> On the pilot data, a detector that **sees no image at all** (only how long the episode has been running) reaches a branch-view AUROC of **0.87** on a held-out session. The best image-based detector reaches 0.48, and GR00T-H adapted with LoRA reaches 0.24 (exact paired permutation p = 0.016, 0.11 after correction for seven comparisons). On the secondary task, recognising the bifurcated vein, frozen GR00T-H features reach 0.91 against 0.54 for the time-only control.
<!-- AUTO:headline:END -->

The image models are not useless: they recognise *which* vein the probe is on. But on data recorded the usual way,
"the bifurcation appears around second 20 of every take" predicts the branch view better than anything the models
extract from the image. This repository contains the benchmark that exposes this, the reproduction of the study that
motivated it, every detector, and the capture protocol that removes the shortcut for the main study.

<p align="center"><img src="AIR2027/docs/readme/teaser.png" width="900" alt="B-mode frames of each labelled phase"></p>
<p align="center"><sub>One frame per labelled phase of a pilot episode. The detection target is the last one: both branches of the bifurcated vein visible and separate.</sub></p>

## Results on the pilot data

<!-- AUTO:results:START -->
| Detector | Branch view AUROC, S1→S2 [95% CI] | Branch view AUROC, S2→S1 | Vein identity AUROC, S1→S2 | Robot replay: views found | Robot replay: false alarms on wrong-vein episodes |
|---|---|---|---|---|---|
| Time-only control (sees no image) | 0.87 [0.76, 0.96] | 0.51 | 0.54 | 1/3 | 5/5 |
| Raw pixels + logistic head | 0.30 [0.12, 0.53] | 0.66 | 0.69 | 1/3 | 5/5 |
| Raw-pixel CNN | 0.28 [0.07, 0.49] | 0.29 | 0.77 | 0/3 | 5/5 |
| BIFURC-like classical pipeline | 0.48 [0.10, 0.59] | 0.45 | 0.49 | 0/3 | 4/5 |
| ACT encoder | 0.11 [0.01, 0.29] | 0.35 | 0.77 | 1/3 | 5/5 |
| Diffusion Policy encoder | 0.33 [0.18, 0.55] | 0.43 | 0.45 | 0/3 | 5/5 |
| GR00T-H, frozen | 0.14 [0.05, 0.29] | 0.15 | 0.91 | 1/3 | 5/5 |
| **GR00T-H, LoRA (ours)** | 0.24 [0.10, 0.46] | 0.14 | 0.89 | 1/3 | 5/5 |
| GR00T-H, full fine-tune | 0.13 [0.00, 0.40] | 0.10 | 0.85 | 0/3 | 5/5 |
<!-- AUTO:results:END -->

<sub>Session-held-out: trained on one recording session, tested on the other. Every row uses the same logistic head, the
same threshold chosen on the training session and the same detection rule. 95% intervals resample whole episodes; the
S2→S1 direction tests on a single episode and has no interval. "Views found" and "false alarms" come from replaying
every frame of the held-out episodes in time order, as a robot would (the time-only row uses the causal clock there).
Pilot data: S1 holds one labelled episode, so these numbers are preliminary; the six-session main study is being
recorded.</sub>

<table>
<tr>
<td width="50%"><img src="AIR2027/docs/readme/roc_pr.png" alt="ROC and precision-recall curves"><br><sub><b>Every detector, one plot.</b> The dashed time-only curve sits above every image-based detector.</sub></td>
<td width="50%"><img src="AIR2027/docs/readme/confound.png" alt="Timing structure of the pilot episodes"><br><sub><b>Why time wins.</b> Every pilot take lasts about 30 s, and the branch view (green) only ever appears in the second half.</sub></td>
</tr>
<tr>
<td><img src="AIR2027/docs/readme/heatmap.png" alt="Replayed scores of six detectors over every held-out episode"><br><sub><b>What a robot would experience.</b> Scores of six detectors over every held-out take (rows) and time (columns); cyan boxes are the operator's branch views. The image detectors light up for most of every take, including the five takes that never show the bifurcation.</sub></td>
<td><img src="AIR2027/docs/readme/degradation.png" alt="Same-session versus new-session AUROC"><br><sub><b>The session shortcut.</b>
<!-- AUTO:shortcut:START -->
Image features look excellent on **unseen episodes of a session they were trained on** (frozen GR00T-H: AUROC 0.91) and collapse on **a new session** (0.15). An episode-level split would have reported a working detector; the session-level split shows the opposite.
<!-- AUTO:shortcut:END -->
</sub><br><br><img src="AIR2027/docs/readme/pca.png" alt="PCA of GR00T-H features"><br><sub>The dominant directions of the GR00T-H feature space separate <i>sessions</i>, not labels.</sub></td>
</tr>
</table>

## How the benchmark works

```mermaid
flowchart LR
    A["B-mode frame<br/>(wrist camera blanked)"] --> B["Encoder<br/>GR00T-H frozen · LoRA · full · action-FT<br/>ACT · Diffusion Policy · CNN · pixels<br/>BIFURC-like · time-only"]
    B --> C["Pooled feature φ"]
    C --> D["One shared head<br/>(standardise + logistic regression)"]
    D --> E["Score p_t"]
    E --> F["Threshold θ from the<br/>TRAINING session only<br/>+ 1 s refractory"]
    F --> G["Detection events"]
    G --> H["Frame metrics<br/>AUROC · AUPRC · ECE"]
    G --> I["Robot replay<br/>success · wrong-vein FP · FP/min"]
    H & I --> J["Episode bootstrap +<br/>paired permutation tests"]
```

Four rules make the comparison fair and hard to fool:

1. **Only the encoder changes.** One head, one threshold rule and one detection rule for every row.
2. **Sessions, not frames or episodes, are held out.** Takes recorded on the same day share gel, gain, phantom
   placement and the operator's routine.
3. **A time-only control sits in every table.** A detector that cannot beat a model that sees no image has not shown
   that it reads anatomy.
4. **The threshold is fixed on the training session** and never re-chosen on the test session.

<details>
<summary><b>Inside GR00T-H: what we read out, and why the wrist camera is blanked</b></summary>

```mermaid
flowchart LR
    W["wrist slot<br/>(black frame)"] --> V["Vision encoder<br/>24 blocks"]
    U["B-mode<br/>256×256"] --> V
    V --> M["2×2 merge<br/>64 tokens per image"]
    M --> L["Language model, 16 layers<br/>causal attention<br/>[prefix | wrist | ultrasound | text]"]
    L --> P["φ = mean of the 64<br/>ultrasound hidden states"]
    L -.not used.-> X["DiT action head"]
```

- **LoRA** (rank 16) sits on the attention of both transformers: 6,029,312 trainable parameters, 0.4% of the backbone.
- **Causal attention has two consequences.** Text placed after the image cannot change the image tokens, so the
  instruction cannot affect φ (measured cosine similarity: 1.0). Ultrasound tokens *can* attend to the wrist tokens,
  and the wrist camera sees where the probe is on the phantom. Its tokens alone outperform every ultrasound-only
  feature on branch view, so the main comparison blanks the wrist slot.

</details>

<details>
<summary><b>Faithfulness check: the source study is reproduced before anything new is claimed</b></summary>

<!-- AUTO:faith:START -->
The code base reproduces all 28 view-head results of the source study from its cached features (largest difference 0.0026 AUROC) before any new claim is made.
<!-- AUTO:faith:END -->
This includes its headline values: vessel identity 0.88, branch view 0.18 and the time-only control 0.87.

</details>

<details>
<summary><b>More pictures: the classical baseline, augmentation, replay timelines</b></summary>

<img src="AIR2027/docs/readme/bifurc.png" alt="BIFURC-like pipeline on a real frame"><br>
<sub>The BIFURC-like pipeline on a real positive frame: the Otsu threshold also picks up the acoustic shadow, so the two lumens are not found as separate components.</sub>

<img src="AIR2027/docs/readme/augment.png" alt="Ultrasound-specific augmentation"><br>
<sub>Ultrasound-specific augmentation used for LoRA training: speckle, gain/contrast, time-gain-compensation jitter, depth attenuation, elastic deformation.</sub>

<img src="AIR2027/docs/readme/timelines.png" width="420" alt="LoRA replay timelines"><br>
<sub>LoRA GR00T-H on three held-out takes: a true detection, false alarms on a take without the view, and a missed view.</sub>

</details>

## What is in this repository

```
Fine_groot/
├── AIR2027/                    the AIR 2027 submission
│   ├── src/bifdet/             labels, splits, encoders, heads, detection rule, metrics, statistics
│   ├── scripts/                one script per step: labels → features → training → evaluation → tables/figures
│   ├── configs/                encoders, heads, tasks, splits, data paths
│   ├── tests/                  29 tests (labels, splits, detection rule, metrics, protocol vocabulary)
│   ├── results/                the small result files behind every number (large caches are regenerated)
│   └── paper/
│       ├── main.tex, main.pdf            the paper (ACM sigconf)
│       └── companion/companion.pdf       47-page technical companion: every model, the maths, all results
└── sonata-groot/               the GR00T-H fine-tuning code the benchmark builds on
    ├── src/sonata_groot/       teleop-bag → LeRobot converter, GR00T-H training and evaluation wrapper
    ├── CAPTURE_PROTOCOL.md     capture protocol v2 for the main study
    └── capture_sheets/         printable session plans and pre-filled label sheets
```

📄 **Paper:** [`AIR2027/paper/main.pdf`](AIR2027/paper/main.pdf) · 📘 **Technical companion (47 pages, with the maths):** [`AIR2027/paper/companion/companion.pdf`](AIR2027/paper/companion/companion.pdf)

## Quick start

```bash
git clone https://github.com/shivarajpanishettar01-beep/Fine_groot.git && cd Fine_groot/AIR2027

# analysis environment (CPU): Python 3.14, scikit-learn 1.9, pandas, scikit-image, matplotlib
python -m pytest tests                        # 29 tests
python scripts/check_faithfulness.py          # must print PASS (needs the data drive)

# re-score rows from the stored labels and build a draft of Table 1
python scripts/evaluate_frame.py --methods time_only_frac pixels
python scripts/make_table1.py --draft
```

GR00T-H features and training run in the `sonata-groot` conda environment (Python 3.10, torch 2.7.1 with CUDA 12.8,
GR00T-H at commit `d8369db`); see [`sonata-groot/README.md`](sonata-groot/README.md). Keep `AIR2027/` and
`sonata-groot/` side by side. Data and checkpoints live on the data drive (`/media/user/Extreme SSD`; override with
`BIFDET_SSD_ROOT`).

| Step | Command (in `AIR2027/`) | Time on one RTX PRO 5000 |
|---|---|---|
| Frame cache | `python scripts/cache_frames.py` | ~1 min |
| Frozen GR00T-H features | `python scripts/train_groot.py frozen` | ~4 min |
| Hard negatives | `python scripts/mine_hard_negatives.py` | seconds |
| LoRA GR00T-H, 2 tasks × 2 directions | `python scripts/train_groot.py lora` | ~45 min |
| ACT / Diffusion Policy encoders | `python scripts/train_policy.py act` / `diffusion` | ~20 / ~45 min |
| Paper figures, tables, this README | `python scripts/make_paper_assets.py && python scripts/make_readme_assets.py` | ~1 min |

## Where this is going

- **Main study (in progress).** Six recording sessions in two blocks under a protocol that decorrelates the view's
  timing from elapsed time: takes that start at the bifurcation, revisit it, follow one branch only or stay on the
  wrong vein, with no fixed take length. Each session must pass four quality gates, including a within-session
  time-only AUROC of at most 0.65.
- **Better evaluation.** Time-stratified AUROC, the incremental value of the image over time, and
  leave-one-session-out evaluation.
- **Architectural ideas** (companion, chapter 6): confound-adversarial LoRA, a prompted read-out that lets the
  instruction reach the feature, attention pooling with a lumen-topology head supervised only by frame labels, and
  time-matched contrastive adaptation.

## Citation

```bibtex
@misc{fine_groot_bifurcation,
  title  = {VLA-Based Bifurcation-View Detection in Ultrasound: A Controlled Session-Held-Out Benchmark},
  author = {Author list to be added},
  note   = {In preparation for AIR 2027},
  year   = {2027}
}
```

<sub>Numbers in this README are written by <code>AIR2027/scripts/make_readme_assets.py</code> from the result files. Do not edit the AUTO blocks by hand; rerun the script.</sub>
