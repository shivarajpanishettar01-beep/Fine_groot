#!/usr/bin/env bash
# Leave-one-episode-out over the 6 clp episodes, end to end.
#
#   ./scripts/run_loeo.sh loeo-usonly          # all six folds, one arm
#   FOLDS="0 1" ./scripts/run_loeo.sh loeo-usonly     # a subset
#   SKIP_TRAIN=1 ./scripts/run_loeo.sh loeo-usonly    # re-score existing runs
#   DRY=1 ./scripts/run_loeo.sh loeo-usonly           # print the plan only
#
# Six folds x ~37 min = ~3.7 h per arm, plus evaluation. Run under tmux.
#
# The step budget is FIXED in the template's train.yaml and is not tuned per
# fold: there is no val split, and selecting a checkpoint on the held-out
# episode would be selecting on test. See docs/EXPERIMENT_PLAN.md sections 2 and 5a.
#
# Arrays and per-episode output are kept on every eval. scripts/audit_chunks.py
# needs them, and an aggregate error is not sufficient grounds to accept a
# policy -- a 0.797 mm validation aggregate once hid a failed episode and a
# 4.6% rate of 20-30 mm commanded motions on the contact axis.
set -euo pipefail
cd "$(dirname "$0")/.."

ARM="${1:?usage: run_loeo.sh <loeo-usonly|loeo-state>}"
TEMPLATE="configs/profiles/${ARM}"
[ -d "$TEMPLATE" ] || { echo "!! no such template: $TEMPLATE"; ls configs/profiles; exit 2; }

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"
SRC="${SRC:-../data/DATA-US-POS}"
FOLDS="${FOLDS:-0 1 2 3 4 5}"
DATA_ROOT="$SONATA_ROOT/Ultrasound"

BASE=$(grep -E "^base_model:" "$TEMPLATE/embodiment.yaml" | awk '{print $2}')
echo "=== arm=$ARM  folds=[$FOLDS]"
echo "=== base_model=$BASE"
[ -n "${DRY:-}" ] || [ -f "$BASE/model.safetensors.index.json" ] || {
  echo "!! base model not found: $BASE"
  echo "!! run stage 1 first:  ./scripts/train_profile.sh rig-stage1"
  echo "!! and point $TEMPLATE/embodiment.yaml:base_model at its checkpoint dir"
  exit 2; }

# --- 1. build the six fold datasets, once -----------------------------------
if [ ! -d "$DATA_ROOT/rig_loeo_fold0" ]; then
  echo "=== building LOEO fold datasets"
  [ -n "${DRY:-}" ] || python scripts/convert_rig_bags.py --src "$SRC" --fps 18 \
      --require-wrench --loeo vascular_phantom \
      --out "$DATA_ROOT/rig_loeo" >/dev/null
else
  echo "=== fold datasets already present, reusing"
fi

for N in $FOLDS; do
  DS="$DATA_ROOT/rig_loeo_fold${N}"
  PROF="configs/profiles/${ARM}-fold${N}"
  OUT="runs/${ARM}-fold${N}"
  EVAL="runs/eval/${ARM}-fold${N}-test"
  HELD=$(python - "$DS" <<'PY'
import json, os, sys
f = f"{sys.argv[1]}/meta/episodes.jsonl"
if not os.path.exists(f):
    print("(dataset not built yet)")
else:
    for l in open(f):
        j = json.loads(l)
        if j["split"] == "test":
            print(j["source_bag"]); break
PY
)
  echo
  echo "=========== fold $N   held out: ${HELD}"
  [ -n "${DRY:-}" ] || [ -d "$DS" ] || { echo "!! missing dataset $DS"; exit 3; }

  # --- 2. per-fold profile: the template with `subset` rewritten ------------
  if [ -z "${DRY:-}" ]; then
    mkdir -p "$PROF"
    for f in embodiment.yaml train.yaml eval.yaml; do cp "$TEMPLATE/$f" "$PROF/$f"; done
    sed -e "s|^subset: .*|subset: Ultrasound/rig_loeo_fold${N}|" \
        "$TEMPLATE/dataset.yaml" > "$PROF/dataset.yaml"
    sed -i -e "s|^output_dir: .*|output_dir: ${OUT}|" "$PROF/train.yaml"

    # --- 3. dataset prep: modality, split notation, statistics -------------
    python -c "
from sonata_groot.modality import write_modality_json, RIG_STATE_GROUPS, RIG_ACTION_GROUPS
write_modality_json('$DS', streams=['ultrasound'], state_groups=RIG_STATE_GROUPS,
                    action_groups=RIG_ACTION_GROUPS, overwrite=True)" >/dev/null
    python scripts/verify_dataset.py --config-dir "$PROF" --fix-splits >/dev/null 2>&1 || true
    # The EVALUATOR needs stats.json too, not just training -- a missing one is
    # what killed the first v2 transfer eval.
    [ -f "$DS/meta/temporal_stats.json" ] || \
      python scripts/run_train.py --config-dir "$PROF" --output-dir "$OUT" --prepare >/dev/null
  fi

  # --- 4. train ------------------------------------------------------------
  if [ -z "${SKIP_TRAIN:-}" ]; then
    if ls -d "$OUT"/checkpoint-* >/dev/null 2>&1; then
      echo "!! $OUT already holds checkpoints; training would rotate them away."
      echo "!! pass SKIP_TRAIN=1 to score them, or remove the directory."
      exit 3
    fi
    echo "--- training -> $OUT"
    [ -n "${DRY:-}" ] || python scripts/run_train.py --config-dir "$PROF" --output-dir "$OUT"
  fi

  # --- 5. score the held-out episode, WITH arrays --------------------------
  CKPT=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
  if [ -z "${DRY:-}" ] && [ -n "$CKPT" ]; then
    echo "--- scoring $CKPT on the held-out episode"
    python scripts/run_eval.py --config-dir "$PROF" --model "$CKPT" \
      --model-name "${ARM}_fold${N}" --splits test --seed 0 \
      --output-dir "$EVAL" >/dev/null 2>&1 || echo "    !! eval failed for fold $N"
    python scripts/audit_chunks.py --run "$EVAL" --split test \
      --json "$EVAL/audit.json" || true
  fi
done

echo
echo "=== aggregate"
[ -n "${DRY:-}" ] || python scripts/aggregate_loeo.py --arm "$ARM" \
    --json "runs/eval/${ARM}-AGGREGATE.json" || true
cat <<'EOF'

Next: run the other arm, then the paired comparison --

  ./scripts/run_loeo.sh loeo-state
  python scripts/aggregate_loeo.py --arm loeo-usonly --against loeo-state

An arm is better only if it wins in >=5 of 6 folds AND its mean paired
difference exceeds the fold spread. Otherwise the result is "no difference
detected", and that is a finding.
EOF
