# Results archive — 2026-09-13

A **separate, compact copy of every number this project has measured**, so that
losing `runs/` does not lose the record. 11 MB against the 1.4 GB of
`runs/eval`, because the per-chunk arrays are deliberately excluded: they are
reproducible from a checkpoint, and the numbers are not.

## What is here

| path | what |
|---|---|
| `ALL_RESULTS.csv` | **start here.** One row per scored model, sorted best first: trans/rot/endpoint, ratios to `copy_last` and `zero_delta`, and both baselines' own values |
| `<eval-dir>/<model>/val.json` | the full metric record for each eval (overall, per phase, per sub-task, per step, diagnostics) |
| `<eval-dir>/<model>/val/episodes.csv` | **per-episode** rows for every method — the file the flaw analysis needs |
| `<eval-dir>/<model>/report.txt` | the human-readable report as printed at eval time |
| `<eval-dir>/<model>/runconfig.json` | the frozen configuration that produced it |
| `profiles/` | every `configs/profiles/<name>/` at this date |
| `paper-tables/` | the generated LaTeX fragments |

## What is NOT here

Per-chunk arrays (`val/chunks.csv`, `val/episodes/`) and model weights. Those
live in `runs/` and in `checkpoints/best/`.

## Headline state at this date

| model | eval | trans | vs `copy_last` |
|---|---|---|---|
| vision-only co-train (TUM+HKBU) | TUM val, 44 eps / 4,309 chunks | 10.419 mm | **0.694x** |
| vision-only co-train | HKBU val, 1,056 eps / 6,942 chunks | 8.306 mm | **0.763x** |
| E7 TUM-only state arm, ckpt-20000 | TUM val, same split | 14.624 mm | 0.974x |
| rig v2 vision-only fine-tune, ckpt-2000 | rig val, 363 chunks | 0.797 mm | 1.77x (beats `zero_delta` by 34.7%) |

The measured flaw: the policy loses to `zero_delta` on exactly the episodes
where the probe moves least (7/44 for E7; median displacement 18.05 mm on the
losses against 32.13 mm on the wins). Present in both models, so it is a
property of predicting motion from one B-mode frame. See the paper chapter
"What the ultrasound image can and cannot support".

## Regenerating

`ALL_RESULTS.csv` is derived from `runs/eval/*/*/val.json`; nothing here is
transcribed by hand.
