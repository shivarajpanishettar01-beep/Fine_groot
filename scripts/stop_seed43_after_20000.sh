#!/usr/bin/env bash
# Let seed-43 score through checkpoint-20000, then skip 4000/6000/8000.
#
# Killing a single run_eval does NOT stop the chain: the scoring loop catches
# the failure (`|| echo "  FAILED $ck"`) and moves to the next checkpoint. So
# this waits for 20000's val.json, then kills each eval that starts on a
# SKIPPED checkpoint until the loop has passed all three. The chain then
# proceeds to selection, archiving and pruning on the seven it has.
#
# WHAT THIS COSTS, recorded so it is not rediscovered:
#   - prune_checkpoints.py KEEPS a checkpoint with no val score ("never
#     guessed"), so 4000/6000/8000 survive the prune: ~66 GB stays committed
#     and the run settles near 99 GB instead of ~33 GB.
#   - the matched-step seed comparison drops from 10 paired points to 7.
# Neither changes the SELECTED checkpoint: early checkpoints lose on the
# contact axis too (V1: 3.733 mm at step 2000 against 2.857 at 20000).
set -uo pipefail
cd "$(dirname "$0")/.."
SKIP="4000 6000 8000"
LOG=runs/logs/stop-seed43-$(date +%Y%m%d-%H%M%S).log
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

say "waiting for checkpoint-20000 to finish scoring"
until ls runs/eval/v1_visual_last4_seed43-checkpoint-20000-val/*/val.json >/dev/null 2>&1; do
  sleep 60
done
say "checkpoint-20000 scored. Now skipping: $SKIP"

deadline=$(( $(date +%s) + 1800 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  # chain gone -> nothing left to skip
  pgrep -f "after_training_visual\.sh v1_visual_last4_seed43" >/dev/null 2>&1 || {
    say "chain exited"; break; }
  for pid in $(pgrep -f "run_eval\.py --config-dir configs/profiles/v1_visual_last4_seed43" 2>/dev/null); do
    cl=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    for s in $SKIP; do
      case "$cl" in
        *"checkpoint-$s "*|*"checkpoint-$s/"*)
          say "killing eval on checkpoint-$s (pid $pid)"
          kill -9 "$pid" 2>/dev/null
          rm -rf "runs/eval/v1_visual_last4_seed43-checkpoint-$s-val"
          ;;
      esac
    done
  done
  # stop once the loop has moved past scoring entirely
  if grep -q "### 2b\. selecting" runs/logs/seed43-chain-retry.log 2>/dev/null; then
    say "chain reached selection -- skipping done"; break
  fi
  sleep 10
done
say "watcher finished. Scored: $(ls runs/eval/v1_visual_last4_seed43-checkpoint-*-val/*/val.json 2>/dev/null | wc -l)/10"
say "NOTE 4000/6000/8000 remain on disk unscored and the prune will keep them."
