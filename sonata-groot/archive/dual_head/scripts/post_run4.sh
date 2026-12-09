#!/usr/bin/env bash
# Exports for the rss27 bifurcated-vein runs (copy of post_prelim.sh; held-out session vein_2/session_20261125).
#
#   setsid nohup ./scripts/post_run4.sh > runs/run4_post.log 2>&1 &
#
# For every prelim run with QUEUE_DONE:
#   1. decode passthrough (CPU): scripts/check_decode_roundtrip_quat.py -> must PASS
#   2. K=8 draws on the held-out session (vein_3/session_20261126, test + failure splits), GPU capped at 20%
# Concurrency rule: start an export next to training ONLY while the running run is B1/B3 (35 GB) and started
# < 2 h ago, so the export (~1 h) ends before that run does. Never next to B2 (37 GB). After the queue ends,
# exports run freely.
set -uo pipefail
cd "$(dirname "$0")/.."
export SONATA_ROOT=../data/lerobot
PY="conda run --no-capture-output -n sonata-groot python"
RUNS="prelim_bif_lang_B1_s42 prelim_bif_lang_B1_s43 prelim_bif_lang_B1_s44"
QLOG=runs/run4_queue.log

safe_now() {
  pgrep -f "queue_run4[.]sh" >/dev/null || return 0                 # queue over: always safe
  local last; last=$(grep "=== RUN_START" "$QLOG" | tail -1)
  [ -z "$last" ] && return 1
  echo "$last" | grep -qE "prelim_bif_lang_B1_" || return 1
  return 0   # bif: B1 training (~35 GB) + one capped export (~10 GB) fit in 48 GB at any point of the run
}

mkdir -p runs/export
echo "=== post_run4 start $(date -Is)"
while true; do
  pending=0
  for P in $RUNS; do
    OUT=runs/export/$P.npz
    [ -f "$OUT" ] && continue
    [ -f "runs/export/$P.failed" ] && continue      # failed once: needs a human/Claude look, no blind retry
    pending=1
    [ -f "runs/$P/QUEUE_DONE" ] || continue
    safe_now || continue
    CK=$(ls -d runs/$P/checkpoint-* | sort -V | tail -1)
    echo "--- $P passthrough $(date -Is)"
    CUDA_VISIBLE_DEVICES="" $PY scripts/check_decode_roundtrip_quat.py --checkpoint "$CK" \
        --config-dir "configs/profiles/$P" --split test --chunks 200 --out "runs/export/$P-roundtrip" \
        2>&1 | grep -E "lossless|LOSSLESS"
    echo "--- $P export $(date -Is)"
    if $PY scripts/export_k_draws.py --config-dir "configs/profiles/$P" --model "$CK" \
         --splits test failure --session vein_2/session_20261125 --k 8 --stride 5 \
         --max-gpu-frac 0.2 --out "$OUT.partial.npz" 2>&1 | grep -E "chunks|Traceback|Error|out of memory"; then
      [ -f "$OUT.partial.npz" ] && mv "$OUT.partial.npz" "$OUT" && echo "=== EXPORTED $P $(date -Is)"
    fi
    [ -f "$OUT" ] || { echo "POST_FAIL $P"; touch "runs/export/$P.failed"; }
    break   # re-evaluate safety before the next one
  done
  [ "$pending" = 0 ] && break
  pgrep -f "queue_run4[.]sh" >/dev/null || [ "$pending" = 1 ] || break
  sleep 60
done
echo "=== POST_RUN4_COMPLETE $(date -Is)"
