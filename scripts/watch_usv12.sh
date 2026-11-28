#!/usr/bin/env bash
# Token-free watchdog for queue_usv12.sh. Silent while healthy; prints ONE line and exits on:
#   a new RUN_DONE / QUEUE_COMPLETE, QUEUE_ABORT, Traceback, CUDA OOM, NaN loss,
#   a disk-guard action (GUARD: line), the queue process dying, GPU idle > IDLE_MIN minutes, or free disk < 20 GB.
cd "$(dirname "$0")/.."
LOG="${QLOG:-runs/usv12_queue.log}"   # QLOG=runs/prelim_queue.log for the prelim queue
IDLE_MIN="${IDLE_MIN:-20}"
# grep -c prints 0 AND exits 1 on no match; "|| echo 0" once doubled it and the watchdog never fired.
cnt() { local n; n=$(grep -cE "$1" "$2" 2>/dev/null); echo "${n:-0}"; }
start_done=$(cnt "RUN_DONE" "$LOG")
start_bad=$(cnt "QUEUE_ABORT|Traceback|CUDA out of memory|'loss': nan" "$LOG")
DLOG=runs/usv12_disk.log
start_guard=$(cnt "GUARD:" "$DLOG")
idle=0
while true; do
  sleep 60
  d=$(cnt "RUN_DONE" "$LOG"); b=$(cnt "QUEUE_ABORT|Traceback|CUDA out of memory|'loss': nan" "$LOG")
  if grep -q "QUEUE_COMPLETE" "$LOG"; then echo "WATCH: queue complete"; exit 0; fi
  if [ "$b" -gt "$start_bad" ]; then echo "WATCH: problem: $(grep -E "QUEUE_ABORT|Traceback|CUDA out of memory|'loss': nan" "$LOG" | tail -1 | cut -c1-200)"; exit 1; fi
  if [ "$d" -gt "$start_done" ]; then echo "WATCH: $(grep RUN_DONE "$LOG" | tail -1)"; exit 0; fi
  g=$(cnt "GUARD:" "$DLOG")
  if [ "$g" -gt "$start_guard" ]; then echo "WATCH: disk guard: $(grep GUARD: "$DLOG" | tail -1)"; exit 0; fi
  if ! pgrep -f "queue_(usv12|prelim)[.]sh" >/dev/null; then echo "WATCH: queue process gone without QUEUE_COMPLETE"; exit 1; fi
  free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 20 ]; then echo "WATCH: disk low (${free} GB free)"; exit 1; fi
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  if [ "${u:-0}" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  if [ "$idle" -ge "$IDLE_MIN" ]; then echo "WATCH: GPU idle ${IDLE_MIN} min (last: $(tail -c 200 "$LOG" | tr '\r\n' '  '))"; exit 1; fi
done
