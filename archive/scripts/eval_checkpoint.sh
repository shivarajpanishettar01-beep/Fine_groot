#!/usr/bin/env bash
# Evaluate ONE checkpoint on val, with a distinct model name and output dir so
# several runs can be compared afterwards with compare_experiments.py.
#
#   ./scripts/eval_checkpoint.sh 18000
#   ./scripts/eval_checkpoint.sh 20000
#   ./scripts/eval_checkpoint.sh final                       # the run root
#   ./scripts/eval_checkpoint.sh 20000 hkbu_state --denoising-steps 8 --max-episodes 40
#
# Note: the run root (runs/<profile>) and the highest checkpoint-N hold the SAME
# weights -- training writes the final model to both. Evaluating "final" and the
# last checkpoint gives identical numbers; the reason to name the step is that
# it labels the row and the output directory.
#
# Selection is always on val. Leave test alone until a checkpoint is chosen.
set -euo pipefail
cd "$(dirname "$0")/.."

# The environment's interpreter, resolved rather than assumed. `python` only
# exists on PATH when the conda env happens to be activated, and every script
# here failed with "python: command not found" when it was not. Override with
# PY_BIN=... for a different env.
PY_BIN="${PY_BIN:-/home/user/anaconda3/envs/sonata-groot/bin/python}"
[ -x "$PY_BIN" ] || { echo "no interpreter at $PY_BIN (set PY_BIN=...)"; exit 2; }

STEP="${1:?usage: eval_checkpoint.sh <step|final|path> [profile] [extra run_eval args...]}"
PROFILE="${2:-hkbu_state}"
if [ "$#" -ge 2 ]; then shift 2; else shift 1; fi

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

CFG="configs/profiles/${PROFILE}"
[ -d "$CFG" ] || { echo "no such profile: $CFG"; ls configs/profiles; exit 2; }

# Resolve the checkpoint: an explicit path, the run root, or checkpoint-<step>.
if [ -d "$STEP" ]; then
  MODEL="$STEP"; TAG="$(basename "$STEP")"
elif [ "$STEP" = "final" ]; then
  MODEL="runs/${PROFILE}"; TAG="final"
else
  MODEL="runs/${PROFILE}/checkpoint-${STEP}"; TAG="ckpt${STEP}"
fi

[ -f "$MODEL/model.safetensors.index.json" ] || {
  echo "no model weights in $MODEL"
  echo "available:"; ls -d "runs/${PROFILE}" "runs/${PROFILE}"/checkpoint-* 2>/dev/null
  exit 2; }

OUT="runs/eval/${PROFILE}-${TAG}-val"
echo "=== profile=${PROFILE}  model=${MODEL}  out=${OUT}"
echo "=== SONATA_ROOT=${SONATA_ROOT}"

"$PY_BIN" scripts/run_eval.py \
  --config-dir "$CFG" \
  --model "$MODEL" \
  --model-name "groot_h_${TAG}" \
  --splits val \
  --output-dir "$OUT" \
  "$@"

echo
echo "=== done: ${OUT}"
echo "compare several runs with:"
echo "  python scripts/compare_experiments.py --split val --out runs/eval/comparison.md"
