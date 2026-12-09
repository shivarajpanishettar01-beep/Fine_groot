#!/usr/bin/env bash
# Run the remaining depth-chapter GPU work, in order, with gates.
#
#   ./scripts/queue_depth_chapter.sh            # run it (detached by caller)
#   ./scripts/queue_depth_chapter.sh --dry-run  # print the plan and exit
#
# ORDER, and why it is this order:
#   1. wait for any eval holding the GPU
#   2. V3 (last-12) train           ~9 h   <- the arm that was asked for
#   3. V3 score + prune to top-2    ~2 h   <- MUST run before 4: two full runs
#                                             at 231 GB each do not fit in the
#                                             445 GB free. Pruning drops a
#                                             finished run to ~33 GB.
#   4. seed-43 replicate train      ~8 h   <- makes 2 interpretable at all
#   5. seed-43 score + prune        ~2 h
#
# WHY 4 IS NOT OPTIONAL. The depth series is n=1 per arm. Pairing over
# episodes tests whether two networks differ, not whether DEPTH caused it --
# the episodes are pseudo-replicates for that question. Without a measured
# between-run spread, a V3 result is another uninterpretable number, which is
# exactly what V2 produced (docs/AUDIT_AND_ROADMAP.md 2b). If this queue is
# interrupted, run the seed-43 arm before quoting any V3 number.
#
# Every stage gates on the one before. A failed train does not get scored; a
# run that did not reach max_steps does not get read (RUN_STATUS.json).
set -uo pipefail
cd "$(dirname "$0")/.."
export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"
PY="$HOME/anaconda3/envs/sonata-groot/bin/python"
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"
LOG_DIR=runs/logs; mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/queue-depth-chapter-$(date +%Y%m%d-%H%M%S).log"

say() { echo "[$(date -Is)] $*" | tee -a "$QLOG"; }

if [ "${1:-}" = "--dry-run" ]; then
  sed -n '3,25p' "$0"; echo; echo "free disk: $(df -BG --output=avail . | tail -1)"; exit 0
fi

# --- 1. wait for the GPU, and for any eval that is between splits ----------
#
# Memory alone is not enough: a multi-split eval (run_eval.py --splits test val)
# dips to near zero between splits, and starting a 9-hour train into that gap
# puts two jobs on one 48 GB card. Wait for BOTH: no live run_eval/train
# python process, and memory actually low.
gpu_busy() {
  local pid exe
  for pid in $(pgrep -f "run_eval\.py\|groot_entrypoint\.py train" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null) || continue
    case "$exe" in *python*) return 0 ;; esac
  done
  return 1
}
say "waiting for the GPU: no live eval/train process, and <2000 MiB used"
while gpu_busy || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 2000 ]; do
  sleep 120
done
say "GPU free"

run_arm() {
  local profile="$1" run="$2" label="$3"
  say "=== $label: training ($profile -> $run) ==="
  ./scripts/train_visual.sh "$profile" "$run" >> "$QLOG" 2>&1
  if [ $? -ne 0 ]; then say "$label: LAUNCH REFUSED -- stopping queue"; return 1; fi
  # train_visual.sh detaches; wait for the watchdog to write a terminal status.
  sleep 60
  while [ ! -f "$run/RUN_STATUS.json" ] \
     || [ "$($PY -c "import json;print(json.load(open('$run/RUN_STATUS.json'))['status'])" 2>/dev/null)" = "RUNNING" ]; do
    sleep 300
  done
  local st
  st=$($PY -c "import json;print(json.load(open('$run/RUN_STATUS.json'))['status'])")
  say "$label: training finished with status $st"
  [ "$st" = "COMPLETED" ] || { say "$label: did NOT complete -- not scoring it"; return 1; }

  say "=== $label: scoring + pruning ==="
  ./scripts/after_training_visual.sh "$profile" "$run" --apply >> "$QLOG" 2>&1
  say "$label: post-training exit $?; disk now $(df -BG --output=avail . | tail -1)"
}

run_arm v3_visual_last12   runs/V3-visual-last12      "V3 (last-12)" \
  && run_arm v1_visual_last4_seed43 runs/V1-visual-last4-seed43 "seed-43 replicate"

say "queue finished; disk $(df -BG --output=avail . | tail -1)"
