#!/usr/bin/env bash
# Part C exports for the rss27 prelim runs, as each finishes (alongside training when safe).
#
#   setsid nohup ./scripts/post_prelim.sh > runs/prelim_post.log 2>&1 &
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
RUNS="prelim_B1_s42 prelim_B1_s43 prelim_B1_s44 prelim_B2_s42 prelim_B2_s43 prelim_B3_s42 prelim_B3_s43"
QLOG=runs/prelim_queue.log

safe_now() {
  pgrep -f "queue_prelim[.]sh" >/dev/null || return 0                 # queue over: always safe
  local last; last=$(grep "=== RUN_START" "$QLOG" | tail -1)
  [ -z "$last" ] && return 1
  echo "$last" | grep -qE "prelim_B(1|3)_" || return 1
  local t; t=$(echo "$last" | awk '{print $4}')
  local age=$(( $(date +%s) - $(date -d "$t" +%s) ))
  [ "$age" -lt 7200 ]
}

mkdir -p runs/export
echo "=== post_prelim start $(date -Is)"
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
         --splits test failure --session vein_3/session_20261126 --k 8 --stride 5 \
         --max-gpu-frac 0.2 --out "$OUT.partial.npz" 2>&1 | grep -E "chunks|Traceback|Error|out of memory"; then
      [ -f "$OUT.partial.npz" ] && mv "$OUT.partial.npz" "$OUT" && echo "=== EXPORTED $P $(date -Is)"
    fi
    [ -f "$OUT" ] || { echo "POST_FAIL $P"; touch "runs/export/$P.failed"; }
    break   # re-evaluate safety before the next one
  done
  [ "$pending" = 0 ] && break
  pgrep -f "queue_prelim[.]sh" >/dev/null || [ "$pending" = 1 ] || break
  sleep 60
done
echo "=== POST_PRELIM_COMPLETE $(date -Is)"
