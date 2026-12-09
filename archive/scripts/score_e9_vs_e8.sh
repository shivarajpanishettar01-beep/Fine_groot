#!/usr/bin/env bash
# Wait for the E9 run to finish, score every checkpoint on val, compare to E8.
#
# Naming matters: compare_checkpoints.py globs
# runs/eval/<profile>-checkpoint-<N>-val/*/val.json, so the output directories
# must be named for the profile or the comparison finds nothing.
#
# val only. E8's control curve is on val, selection is not complete, and test
# was already spent once for the E7/E8 pair -- scoring E9 on test now would
# turn it back into a selection set.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"

while pgrep -f "groot_entrypoint.py train" > /dev/null; do sleep 60; done
echo "=== training exited; scoring ==="

for ck in 2000 4000 6000 8000 10000 12000 14000 16000 18000 20000; do
  d=runs/e9-wrist-us-stagenorm/checkpoint-$ck
  [ -d "$d" ] || d=../checkpoint-archive/e9-wrist-us-stagenorm/checkpoint-$ck
  [ -d "$d" ] || { echo "MISSING checkpoint-$ck"; continue; }
  out=runs/eval/e9_wrist_us_stagenorm-checkpoint-$ck-val
  compgen -G "$out/*/val.json" > /dev/null && { echo "SKIP $ck"; continue; }
  echo "=== scoring checkpoint-$ck ==="
  python scripts/run_eval.py \
    --config-dir configs/profiles/e9_wrist_us_stagenorm \
    --model "$d" --model-name "e9_stagenorm_ckpt$ck" \
    --splits val --seed 0 --output-dir "$out" 2>&1 | tail -5 \
    || echo "FAILED $ck"
done

echo "=== E9 vs E8, validation curve ==="
python scripts/compare_checkpoints.py \
  --profile e9_wrist_us_stagenorm --against tum_wrist_us 2>&1 | tail -40
echo "E9_SCORING_COMPLETE"
