# Results archive — 2026-09-14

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
| **E8 TUM-only, wrist + ultrasound** | TUM val, 44 eps / 4,309 chunks | **9.361 mm** | **0.623x** |
| E2 vision-only co-train (TUM+HKBU) | TUM val, same split | 10.419 mm | 0.694x |
| E2 vision-only co-train | HKBU val, 1,056 eps / 6,942 chunks | 8.306 mm | 0.763x |
| E7 TUM-only, ultrasound only | TUM val, same split | 14.624 mm | 0.974x |
| rig v2 vision-only fine-tune | rig val, 363 chunks | 0.797 mm | 1.77x (beats `zero_delta` by 34.7%) |

E8 adds a probe-mounted camera and changes nothing else against E7. It is the
best result in the project and uses LESS data than the co-train it displaces.
Episode-level failures fall 7 -> 2 of 44; the worst episode 71.0 -> 35.7 mm.
`e8_summary.json` carries the pre-registered predictions and how they scored
(1 held, 2 failed, 3 held).

The measured flaw that motivated it: the policy loses to `zero_delta` on exactly
the episodes where the probe moves least. See the paper chapter "What the
ultrasound image can and cannot support".

## Regenerating

`ALL_RESULTS.csv` is derived from `runs/eval/*/*/val.json`; nothing here is
transcribed by hand.
