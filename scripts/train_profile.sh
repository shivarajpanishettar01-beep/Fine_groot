#!/usr/bin/env bash
# Train one profile end to end on the workstation.
#
#   ./scripts/train_profile.sh hkbu_state
#   ./scripts/train_profile.sh hkbu_state runs/my-run
#
# A "profile" is a directory under configs/profiles/ holding dataset.yaml and
# embodiment.yaml (train.yaml and eval.yaml are symlinks to the shared ones), so
# a variant runs without overwriting the defaults.
#
# Steps: preflight -> dedup check -> normalisation stats -> train.
# Everything is idempotent; stats are skipped if already present.
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="${1:?usage: train_profile.sh <profile> [output_dir]}"
CFG="configs/profiles/${PROFILE}"
[ -d "$CFG" ] || { echo "no such profile: $CFG"; ls configs/profiles; exit 2; }
: "${SONATA_ROOT:?set SONATA_ROOT to your data root first}"

OUT="${2:-runs/${PROFILE}}"
echo "=== profile=${PROFILE}  out=${OUT}  SONATA_ROOT=${SONATA_ROOT}"

# --- 0. preflight -----------------------------------------------------------
python scripts/check_env.py || echo "!! check_env reported problems (continuing)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || {
  echo "!! no GPU visible -- training will be ~100x slower or fail"; exit 1; }

DS=$(python - "$CFG" <<'PY'
import sys; from sonata_groot import runconfig as R
print(R.load_all_configs(sys.argv[1])["dataset"].root)
PY
)
SUB=$(python - "$CFG" <<'PY'
import sys; from sonata_groot import runconfig as R
c=R.load_all_configs(sys.argv[1])["dataset"]; print(f"{c.root}/{c.subset}")
PY
)
echo "=== dataset: ${SUB}"
[ -d "$SUB" ] || { echo "dataset not found: $SUB"; exit 2; }

# --- 1. dedup (TUM only; harmless elsewhere) --------------------------------
# The gate used to require info.json.predup, which apply_dedup only writes when
# there is something to drop -- so a dataset with NO duplicates (HKBU, the rig)
# could never pass it and this script looped forever. Accept "checked, none
# found" as done: run the dry run and read its count.
if [ ! -f "${SUB}/meta/info.json.predup" ]; then
  echo "=== dedup (byte-identical episodes across splits)"
  PLAN=$(python scripts/verify_dataset.py --config-dir "$CFG" --dedup-dry-run 2>&1 || true)
  echo "$PLAN" | grep -A6 "duplicate episodes" || true
  if echo "$PLAN" | grep -qE "episodes to drop: +0\b"; then
    echo ">>> no duplicates; nothing to apply"
  else
    echo ">>> review the plan above, then run:  python scripts/verify_dataset.py --config-dir $CFG --dedup"
    echo ">>> re-run this script afterwards. Refusing to auto-delete split data."
    exit 3
  fi
fi

# --- 2. normalisation statistics -------------------------------------------
if [ ! -f "${SUB}/meta/temporal_stats.json" ]; then
  echo "=== generating stats + temporal_stats (horizon-dependent)"
  python scripts/run_train.py --config-dir "$CFG" --output-dir "$OUT" --prepare
else
  echo "=== temporal_stats.json present, skipping prepare"
  echo "    (regenerate with --force-stats if the horizon changed)"
fi

# --- 3. train ---------------------------------------------------------------
echo "=== training -> ${OUT}"
python scripts/run_train.py --config-dir "$CFG" --output-dir "$OUT"
echo "=== done. Next: evaluate checkpoints on val, then prune."
echo "  for c in ${OUT}/checkpoint-*; do"
echo "    python scripts/run_eval.py --config-dir ${CFG} --model \"\$c\" --splits val \\"
echo "        --output-dir runs/eval/\$(basename \"\$c\")-val; done"
echo "  python scripts/prune_checkpoints.py --run ${OUT} --eval-root runs/eval \\"
echo "      --eval-suffix -val --apply --strip-optimizer"
