#!/usr/bin/env bash
# Score every checkpoint of a run on val, then print the curve.
#
#   ./scripts/score_checkpoints.sh tum_usonly_state runs/tum-usonly-state
#   SPLITS="val test" ./scripts/score_checkpoints.sh <profile> <run>
#
# Eval directories are PREFIXED WITH THE PROFILE NAME. Without that, two arms of
# the same comparison both write runs/eval/checkpoint-2000-val and the second
# silently overwrites the first -- which would make a tune_visual A/B
# uninterpretable and look like a result.
#
# Arrays and per-episode output are KEPT. scripts/audit_chunks.py needs them,
# and an aggregate error is not sufficient grounds to accept a model: a 0.797 mm
# validation aggregate once hid a failed episode and a 4.6% rate of 20-30 mm
# commanded motions on the contact axis.
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="${1:?usage: score_checkpoints.sh <profile> <run_dir>}"
OUT="${2:?usage: score_checkpoints.sh <profile> <run_dir>}"
CFG="configs/profiles/${PROFILE}"
SPLITS="${SPLITS:-val}"
# MAX_EPISODES subsamples the split. TUM's val is 4,309 chunks over 44
# episodes; scoring ten checkpoints on all of it is several hours. A seeded
# subset is fine for SELECTING among checkpoints -- every checkpoint sees the
# same episodes at --seed 0 -- but it is NOT fine for reporting: a 75-chunk
# eval once reported 6% when the truth was 23%. Re-score the winner on the
# full split before quoting a number.
MAX_EPISODES="${MAX_EPISODES:-}"
EXTRA=""
[ -n "$MAX_EPISODES" ] && EXTRA="--max-episodes $MAX_EPISODES"
[ -d "$CFG" ] || { echo "no such profile: $CFG"; ls configs/profiles; exit 2; }
[ -d "$OUT" ] || { echo "no such run: $OUT"; exit 2; }

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

echo "=== scoring checkpoints of ${OUT} under profile ${PROFILE}, splits: ${SPLITS}${MAX_EPISODES:+, max-episodes $MAX_EPISODES}"
for M in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  [ -f "$M/model.safetensors.index.json" ] || continue
  TAG=$(basename "$M")
  DEST="runs/eval/${PROFILE}-${TAG}-val"
  if [ -f "$DEST"/*/val.json ] 2>/dev/null; then
    echo "--- $TAG  (already scored, skipping)"; continue
  fi
  echo "--- $TAG"
  python scripts/run_eval.py --config-dir "$CFG" --model "$M" \
    --model-name "${PROFILE}_${TAG}" --splits $SPLITS --seed 0 $EXTRA \
    --output-dir "$DEST" >/dev/null 2>&1 \
    || { echo "    eval failed for $TAG"; continue; }
done

echo
echo "=== ${PROFILE}: validation curve"
python scripts/compare_checkpoints.py --profile "$PROFILE"
