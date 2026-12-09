#!/usr/bin/env bash
# After post_bif.sh logs POST_BIF_COMPLETE: run the rss27 pi_k analysis (Part C) on vein_2/session_20261125.
#   setsid nohup ./scripts/finish_bif.sh > runs/bif_finish.log 2>&1 &
# Waits on a log marker (not pgrep). Seeds whose export is missing are left out and named in the log.
set -uo pipefail
cd "$(dirname "$0")/.."
SG="$(pwd)"
RSS="/media/user/Extreme SSD/code/rss27-intent-main"
export USINTENT_DATA="/media/user/Extreme SSD"
until grep -q "POST_BIF_COMPLETE" runs/bif_post.log; do sleep 120; done
echo "=== finish_bif start $(date -Is)"
ARGS=()
for s in 42 43 44; do
  P=prelim_bif_B1_s$s
  if [ -f "runs/export/$P.npz" ]; then
    ARGS+=(--export "s$s=$SG/runs/export/$P.npz" --roundtrip "s$s=$SG/runs/export/$P-roundtrip" --eval "s$s=$SG/runs/eval/$P-final")
  else
    echo "MISSING export for $P"
  fi
done
cd "$RSS"
conda run --no-capture-output -n base python scripts/run_policy_hazard.py --label bif \
  --session vein_2/session_20261125 --sessions-root "$USINTENT_DATA/us_teleop" \
  --dataset "$USINTENT_DATA/lerobot/us_teleop_bif" "${ARGS[@]}" \
  --twist-topic /teleop/twist --pose-topic /robot/tcp_pose --wrench-topic /robot/wrench \
  --cache-dir results/hold_extraction_ws/cache
echo "=== FINISH_BIF exit $? $(date -Is)"
