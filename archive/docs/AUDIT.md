# Auditing a run — is the evaluation correct?

The training and evaluation happen on the workstation, where the dataset and
checkpoints live (≈120 GB). None of that has to move. Everything needed to
judge whether a run is *correct* is a few KB of text the run already wrote:

    runs/sonata-vision-only/runconfig.json     the frozen config + provenance
    runs/sonata-vision-only/train_config.yaml  what GR00T-H was actually told
    runs/sonata-vision-only/checkpoint-*/       which steps got saved
    runs/sonata-vision-only/console.log         everything the run printed
    runs/sonata-vision-only/env_snapshot.txt    pip freeze, nvidia-smi, flash-attn
    runs/eval/<name>/report.txt                 the results tables + diagnostics
    runs/eval/<name>/runconfig.json             config + model.safetensors sha256
    runs/eval/<name>/<split>/manifest.json      per-split integrity + model hash

## The one command to run on the workstation

From `~/workspace/shiv/Groot-Open-H/sonata-groot`:

```bash
{ echo "### CHECKPOINTS"; ls -lt runs/sonata-vision-only/ | grep -i checkpoint;
  echo; echo "### RUNCONFIG"; cat runs/sonata-vision-only/runconfig.json;
  echo; echo "### TRAIN_CONFIG"; cat runs/sonata-vision-only/train_config.yaml;
  echo; echo "### EVAL RUNS"; ls -1 runs/eval/ 2>/dev/null;
  echo; echo "### EVAL REPORTS"; for f in runs/eval/*/report.txt; do echo "----- $f -----"; cat "$f"; done;
} 2>&1 | tee /tmp/sonata_audit.txt; wc -l /tmp/sonata_audit.txt
```

It writes everything to `/tmp/sonata_audit.txt` and prints it. Paste that text
back into the chat — it is small, and it carries every fact the audit needs.

## What "correct" looks like — the checklist

Judged against these. Any NO is worth stopping on.

**Wiring (must all pass, or the numbers mean nothing):**
- [ ] The `oracle` row is **exactly 0.000** in every table. It returns ground
      truth; anything but 0 means the conversion or alignment is broken and the
      whole table is suspect.
- [ ] `runconfig.json` shows `recipe_deviations` with **only `initialization`**
      (GR00T-H vs N1.6). Any other deviation is an unintended departure from the
      published recipe.
- [ ] Trainable parameters ≈ **48%** (≈1.42B of 2.94B). That is the frozen
      backbone — projector + DiT only. 100% means the backbone was not frozen.
- [ ] Training used **1677 episodes** (the full train split), and you ran
      `verify_dataset.py --fix-splits` on this dataset copy so no episode sits
      in two splits.
- [ ] State dropout **1.0** (vision-only) and horizon **50** in runconfig.

**Result (does the model beat the floor):**
- [ ] Model **trans MAE < `copy_last`** on the same split. On `--phantom arm`
      the bar is ~**16.6 mm**; on `--phantom all` it is higher (abdomen drags it
      up) but the baseline rows are printed right there for comparison.
- [ ] Model **sign agreement > `copy_last`** (arm bar ≈ 0.806). Sign agreement
      is the hardest baseline to beat and the most meaningful.
- [ ] The **per-step table** improves late in the chunk, not only at step 1.
      `copy_last` is strong at step 1 and converges to `zero_delta` by step 50,
      so a model that beats it at **step 25–50** has learned genuine control,
      not just momentum.
- [ ] Errors concentrate in `approach`, less in `sweeping` — expected, and a
      sanity check that the phase split is working.

**Action diagnostics (the magnitude/direction story scalar MAE hides):**
Each report now ends with an `action diagnostics` block per learned method and
per `copy_last`. Read it as the vision-only audit read it:
- [ ] **Direction is recovered** — per-axis `pearson_r` 0.7–0.9, per-phase
      `dir_cos` high. A model that beats `copy_last` on MAE but has low cosine
      moved the wrong way; that is worse, not better.
- [ ] **Magnitude is damped** — per-axis `slope` below 1 (vision-only sat
      ~0.75, lowest on **z**, the withheld force-regulated depth axis). A
      refinement works when the z slope climbs toward 1.
- [ ] **Contact onset over-travels** — `mag_ratio` at `contact_onset` above 1
      (~1.19 vision-only) while `sweeping` is below 1. The pre-registered
      Phase 1 target is this ratio falling toward 1.0.

## Choosing the checkpoint (P0.1)

Do not settle finish-vs-stop from the training loss. Score the neighbouring
checkpoints on the same split and read the diagnostics trend:

```bash
for step in 15000 16000 17000; do
  python scripts/run_eval.py \
    --model runs/sonata-vision-only/checkpoint-$step \
    --model-name groot_h --phantom arm \
    --output-dir runs/eval/ckpt-sweep-$step
done
```

Each run writes its own `runconfig.json` with the checkpoint's
`model.safetensors` sha256 and `global_step`, and every `manifest.json` carries
the same hash, so the winning number is tied to one immutable set of bytes.
Pick the best by the **`val` split** metric, not by recency. Re-running a step
reproduces the same tables from the same hash.

## Where runs commonly go wrong

- **Oracle ≠ 0** → conversion/alignment bug; do not read any other number.
- **Model ≈ copy_last everywhere** → undertrained (17000 of 20000 is 85%, so
  possible), wrong normalization stats, or the projector barely moved. Check the
  loss trend across checkpoints.
- **Model worse than zero_delta** → something is inverted (units, frame, or the
  model output was not converted back to reference-relative). Real, and worth
  catching before drawing conclusions.
- **Model good on arm, collapses on abdomen/thyroid** → not a bug. Those use a
  different probe geometry and more rotation; it is the actual finding.
- **`recipe_deviations` shows image size / lr / dropout** → a config drifted
  from Table S2; note it before comparing to anything.

## What to paste back for a deeper look

The audit text above is enough for the verdict. If the numbers look off and we
want to dig, these are small and safe to add:

```bash
head -30 runs/eval/*/manifest.json
head -20 runs/eval/*/episodes.csv
```

`episodes.csv` is one row per episode — pasteable, and it locates *which*
episodes drive the error so the next fine-tune can target them.
