#!/usr/bin/env bash
# Train + score the bifurcation v2 models (bif2_s42/43/44) on us_teleop_bif2, one at a time.
# Copy of queue_bif_np.sh, except the FIRST run prepares the dataset (modality check + stats on the
# train split), because a freshly converted dataset has none. Later runs reuse those stats.
#
#   setsid nohup ./scripts/queue_bif2.sh > runs/bif2_queue.log 2>&1 &
#
# Per run: train 10k steps (save_total_limit 1) -> strip optimizer/scheduler/rng from the
# final checkpoint -> delete the run-root weight copy if byte-identical -> score the final
# checkpoint on `test` (and `failure`, separately). A finished run is skipped on re-run
# (marker: <run>/QUEUE_DONE). Keeping only the single best model happens AFTER all six are
# scored, by hand, not here.
set -uo pipefail
cd "$(dirname "$0")/.."
export SONATA_ROOT=../data/lerobot
PY="conda run --no-capture-output -n sonata-groot python"
RUNS="${RUNS:-bif2_s42 bif2_s43 bif2_s44}"

echo "=== queue start $(date -Is)  runs: $RUNS"
if [ ! -f runs/eval/bif2-baselines-test/QUEUE_DONE ]; then
  $PY scripts/run_eval.py --config-dir configs/profiles/bif2_s42 --baselines-only \
      --splits test failure --seed 0 --output-dir runs/eval/bif2-baselines-test \
      && touch runs/eval/bif2-baselines-test/QUEUE_DONE
fi

for P in $RUNS; do
  OUT="runs/$P"
  if [ -f "$OUT/QUEUE_DONE" ]; then echo "=== $P already done, skipping"; continue; fi
  free_gb=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt 45 ]; then echo "QUEUE_ABORT $P: only ${free_gb} GB free"; exit 3; fi

  echo "=== RUN_START $P $(date -Is)"
  RESUME=""; ls -d "$OUT"/checkpoint-* >/dev/null 2>&1 && RESUME="--resume"
  # Stats are made once, by the first run, from the train split only.
  PREP="--skip-prepare"; [ -f ../data/lerobot/us_teleop_bif2/meta/temporal_stats.json ] || PREP=""   # no flag = make the stats, then train (--prepare would exit before training)
  $PY scripts/run_train.py --config-dir "configs/profiles/$P" --output-dir "$OUT" \
      $PREP --allow-dirty $RESUME 2>&1 | tee -a "$OUT.console.log"
  code=${PIPESTATUS[0]}
  if [ "$code" -ne 0 ]; then echo "QUEUE_ABORT $P: training exit $code"; exit 4; fi

  CK=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)
  [ -n "$CK" ] || { echo "QUEUE_ABORT $P: no checkpoint"; exit 5; }
  rm -f "$CK"/optimizer.pt "$CK"/scheduler.pt "$CK"/rng_state.pth
  for f in "$OUT"/model-*.safetensors; do
    [ -f "$f" ] && cmp -s "$f" "$CK/$(basename "$f")" && rm -f "$f"
  done
  echo "=== RUN_TRAINED $P -> $CK ($(du -sh "$CK" | cut -f1)) $(date -Is)"

  $PY scripts/run_eval.py --config-dir "configs/profiles/$P" --model "$CK" \
      --splits test failure --seed 0 --output-dir "runs/eval/$P-final" \
      2>&1 | tail -40 | tee -a "$OUT.console.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "QUEUE_ABORT $P: eval failed"; exit 6; fi
  touch "$OUT/QUEUE_DONE"
  echo "=== RUN_DONE $P $(date -Is)"
done
echo "=== QUEUE_COMPLETE $(date -Is)"
