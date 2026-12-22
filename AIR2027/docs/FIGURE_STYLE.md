# Figure style for the result graphs

Written 2026-12-22 for the redraw of the five result graphs (done the same day; shared code in `scripts/figstyle.py`). The redraw changes how they look, not what they
say: same data, same numbers, same panels, same order in the paper. If a number changes, the redraw has a bug.

## What published papers do

| Source | Practice to copy |
|---|---|
| Fetal standard-plane detection in blind sweeps (arXiv 2608.27051, Figs. 2-4) | Closest task to ours. Score against frame index, true segments as a light band, threshold as a labelled line, binary detections as a separate strip. The PR plot has only three curves. |
| Cross-centre surgical phase recognition (arXiv 2611.38192, Figs. S1, S5) | One thin ribbon per recording, grouped by centre, with n in the header. Per-recording points joined by grey lines. |
| Real-robot policy benchmark (arXiv 2612.16633) | Rates printed with 95% intervals. |
| Weissgerber et al., PLOS Biology 2015 | With few samples, show the individual and paired values, not bars. |
| Nature figure guide | No background grid, drop shadows, patterns or decorative icons. Text 5-7 pt. Vector PDF. |

The arXiv papers were read as text and captions; their images could not be opened from the cloud session.

## Rules for all five

- Font: Linux Biolinum, as in the paper and the other figures (the graphs now use DejaVu Serif). Text at least 6.5 pt.
- Drawn at final size: 3.33 in for one column, 7.0 in for two.
- Left and bottom axes only, 0.5 pt. Data lines 0.8-1.0 pt. No grid, no frame, no rounded boxes.
- No titles inside the plot that repeat the caption. Panel letters only.
- Colours: time-only control purple `#6a3d9a`, GR00T-H LoRA blue `#3d6fa5`, branch view teal `#2a9d8f`, wrong vein
  orange `#e76f51`, everything else grey.
- Label lines directly where there is room. Use a legend only when there is not.
- Print n where a panel summarises episodes or frames.
- Real data only, drawn by a script from `results/`.

## Per figure

| Figure | Problem now | Redraw |
|---|---|---|
| `fig_confound` | Outlined bars in heavy greys; order mixes S1 and S2 | Thin ribbons grouped by session. Panel (b) keeps its values and prints the frame count per bin |
| `fig_episode` | Newest one, closest to the target | Align fonts and line weights with the rest |
| `fig_roc_pr` | Nine colours, two of them easily confused; LoRA is red here and blue elsewhere; long legend repeats Table 1 | Colour only the time-only control and LoRA. Others thin grey, labelled directly. PR drawn as steps, because tied scores now show as misleading diagonals |
| `fig_degradation` | Paired values drawn as bars; labels nearly touch | One row per method, two dots (same session, new session) joined by a line, chance marked |
| `fig_timelines` | Detections are small ticks that merge with the frame; threshold is hidden at the bottom edge | Same three episodes. True view as a light band, score in blue, labelled threshold, detections on their own strip |

## Source of the timeline curves

`fig_timelines` needs LoRA features on every frame (`results/features`), which are not in git. Without them the script
draws `paper/figures/source/timelines_lora.csv`, recovered from the vector paths of the original figure by
`scripts/recover_timeline_scores.py` and checked against `results/scores` on the task frames (95% of frames within
0.002, largest difference 0.07 on a steep edge). Use it for drawing only, not for metrics. With the features present,
the script uses them.
