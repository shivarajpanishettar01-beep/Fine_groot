#!/usr/bin/env bash
# Train + score the rss27 prelim runs (B1 x3, B2 x2, B3 x2) on the prelim session split, one at a time.
#
#   setsid nohup ./scripts/queue_prelim.sh > runs/prelim_queue.log 2>&1 &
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
RUNS="${RUNS:-prelim_B1_s42 prelim_B1_s43 prelim_B1_s44 prelim_B2_s42 prelim_B2_s43 prelim_B3_s42 prelim_B3_s43}"

echo "=== queue start $(date -Is)  runs: $RUNS"
echo "=== waiting for option-C evals (post_usv12) to free the GPU"
while pgrep -f "scripts/post_usv12[.]sh" >/dev/null; do sleep 60; done
# B2 memory/speed probe: 40 steps of the exact B2 config, nothing kept. Fails loudly before B2's real turn.
if [ ! -f runs/_probe_B2/PROBE_DONE ]; then
  rm -rf configs/profiles/_probe_B2 && cp -r configs/profiles/prelim_B2_s42 configs/profiles/_probe_B2
  sed -i 's/^max_steps: .*/max_steps: 40/; s/^save_steps: .*/save_steps: 100000/; s#^output_dir: .*#output_dir: runs/_probe_B2#' configs/profiles/_probe_B2/train.yaml
  $PY scripts/run_train.py --config-dir configs/profiles/_probe_B2 --output-dir runs/_probe_B2 --skip-prepare --allow-dirty 2>&1 \
     | tr '\r' '\n' | grep -E "peak VRAM|/40 \[|Error|Traceback|out of memory" | tail -6
  echo "=== B2_PROBE exit ${PIPESTATUS[0]}"
  rm -rf runs/_probe_B2/checkpoint-* runs/_probe_B2/model-*.safetensors; mkdir -p runs/_probe_B2; touch runs/_probe_B2/PROBE_DONE
fi
if [ ! -f runs/eval/prelim-baselines-test/QUEUE_DONE ]; then
  $PY scripts/run_eval.py --config-dir configs/profiles/prelim_B1_s42 --baselines-only \
      --splits test failure --seed 0 --output-dir runs/eval/prelim-baselines-test \
      && touch runs/eval/prelim-baselines-test/QUEUE_DONE
fi

for P in $RUNS; do
  OUT="runs/$P"
  if [ -f "$OUT/QUEUE_DONE" ]; then echo "=== $P already done, skipping"; continue; fi
  free_gb=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt 45 ]; then echo "QUEUE_ABORT $P: only ${free_gb} GB free"; exit 3; fi

  echo "=== RUN_START $P $(date -Is)"
  RESUME=""; ls -d "$OUT"/checkpoint-* >/dev/null 2>&1 && RESUME="--resume"
  $PY scripts/run_train.py --config-dir "configs/profiles/$P" --output-dir "$OUT" \
      --skip-prepare --allow-dirty $RESUME 2>&1 | tee -a "$OUT.console.log"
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
