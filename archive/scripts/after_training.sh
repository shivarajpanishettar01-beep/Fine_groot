#!/usr/bin/env bash
# Everything that happens once E9 finishes. Runs unattended.
#
#   1. score all ten checkpoints on val (seed 0, the split E8 was scored on)
#   2. paired per-episode comparison against E8, with a per-axis split
#   3. prune, gated on the scores -- never before. "Useful" is not knowable
#      until a checkpoint is scored, and this project deleted its best model
#      twice by deciding otherwise.
#   4. build the standalone E9 report PDF
#   5. rebuild paper/main.pdf
#
# Stays inside /home/user/workspace/shiv/fine_Gr00t. No root, no sudo.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"
PY="$HOME/anaconda3/envs/sonata-groot/bin/python"

echo "### waiting for training to exit"
while pgrep -f "groot_entrypoint.py train" > /dev/null; do sleep 60; done
echo "### training exited at $(date -Is)"

echo "### 1. scoring ten checkpoints on val"
for ck in 2000 4000 6000 8000 10000 12000 14000 16000 18000 20000; do
  d=runs/e9-wrist-us-stagenorm/checkpoint-$ck
  [ -d "$d" ] || d=../checkpoint-archive/e9-wrist-us-stagenorm/checkpoint-$ck
  [ -d "$d" ] || { echo "MISSING checkpoint-$ck"; continue; }
  out=runs/eval/e9_wrist_us_stagenorm-checkpoint-$ck-val
  compgen -G "$out/*/val.json" > /dev/null && { echo "SKIP $ck"; continue; }
  echo "--- scoring checkpoint-$ck"
  $PY scripts/run_eval.py \
    --config-dir configs/profiles/e9_wrist_us_stagenorm \
    --model "$d" --model-name "e9_stagenorm_ckpt$ck" \
    --splits val --seed 0 --output-dir "$out" 2>&1 | tail -4 || echo "FAILED $ck"
done

echo "### 2. best checkpoint, then pair against E8"
best=$($PY scripts/_best_e9.py)
if [ -n "$best" ]; then
  echo "best E9 checkpoint: $best"
  $PY scripts/compare_episodes.py \
    --a "runs/eval/e9_wrist_us_stagenorm-checkpoint-$best-val" --a-name E9 \
    --b runs/eval/tum_wrist_us-checkpoint-20000-val          --b-name E8 \
    --split val --out results/E9_vs_E8 2>&1 | tail -14
  echo "### full validation curve, E9 vs E8"
  $PY scripts/compare_checkpoints.py \
    --profile e9_wrist_us_stagenorm --against tum_wrist_us 2>&1 | tail -30
else
  echo "NO E9 SCORES -- skipping comparison and pruning"
fi

echo "### 3. pruning (score-gated)"
if [ -n "$best" ]; then bash scripts/prune_e9_after_scoring.sh 2>&1 | tail -25; fi

echo "### 4. building the E9 report"
$PY scripts/make_e9_report.py 2>&1 | tail -6

echo "### 5. rebuilding paper/main.pdf"
( cd paper && tectonic -X compile main.tex 2>&1 | tail -3 )

echo "### free space: $(df -h . | tail -1 | awk '{print $4}')"
echo "AFTER_TRAINING_COMPLETE"
