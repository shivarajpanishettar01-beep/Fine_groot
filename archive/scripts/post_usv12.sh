#!/usr/bin/env bash
# Extra evaluations for the six usv12 models, run AFTER queue_usv12.sh finishes (GPU free).
#
#   setsid nohup ./scripts/post_usv12.sh > runs/usv12_post.log 2>&1 &
#
# Per finished run (final checkpoint):
#   1. held-out vein_3: run_eval on us_teleop_v3_heldout (test + failure)
#   2a. momentum test: perturb pose_delta by 0.667 mm/step (= 10 mm/s, one teleop speed step)
#   2b. force test:    perturb force_torque by 3 N
#   2c. image swap:    images from another test episode of the same vein (all + per stream)
# Each output dir gets a DONE marker; a re-run skips finished pieces.
set -uo pipefail
cd "$(dirname "$0")/.."
export SONATA_ROOT=../data/lerobot
PY="conda run --no-capture-output -n sonata-groot python"
RUNS="${RUNS:-usv12_A_s42 usv12_B_s42 usv12_C_s42 usv12_A_s43 usv12_B_s43 usv12_C_s43}"

echo "=== post: waiting for the training queue $(date -Is)"
while pgrep -f queue_usv12.sh >/dev/null; do sleep 60; done
grep -q QUEUE_COMPLETE runs/usv12_queue.log || echo "!! queue ended without QUEUE_COMPLETE; scoring what finished"

step() {  # step <outdir> <cmd...>
  local out=$1; shift
  [ -f "$out/DONE" ] && { echo "--- skip $out"; return 0; }
  echo "--- $out $(date -Is)"
  if "$@"; then mkdir -p "$out"; touch "$out/DONE"; else echo "POST_FAIL $out"; fi
}

for P in $RUNS; do
  [ -f "runs/$P/QUEUE_DONE" ] || { echo "--- $P not finished, skipping"; continue; }
  CK=$(ls -d runs/$P/checkpoint-* | sort -V | tail -1)
  ARM=${P#usv12_}; ARM=${ARM%%_*}
  step "runs/eval/$P-vein3" $PY scripts/run_eval.py --config-dir "configs/profiles/usv3_eval_$ARM" \
       --model "$CK" --splits test failure --seed 0 --output-dir "runs/eval/$P-vein3"
  step "runs/eval/$P-perturb-posedelta" $PY scripts/eval_perturbation.py --config-dir "configs/profiles/$P" \
       --model "$CK" --split test --max-episodes 50 --stride 40 --max-samples 300 \
       --state-key pose_delta --offset-mm 0.6667 --out "runs/eval/$P-perturb-posedelta"
  step "runs/eval/$P-perturb-force" $PY scripts/eval_perturbation.py --config-dir "configs/profiles/$P" \
       --model "$CK" --split test --max-episodes 50 --stride 40 --max-samples 300 \
       --state-key force_torque --offset-mm 3000 --out "runs/eval/$P-perturb-force"
  step "runs/eval/$P-imageswap" $PY scripts/eval_image_swap.py --config-dir "configs/profiles/$P" \
       --model "$CK" --split test --stride 25 --max-samples 600 --out "runs/eval/$P-imageswap"
done
echo "=== POST_COMPLETE $(date -Is)"
