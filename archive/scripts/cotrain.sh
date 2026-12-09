#!/usr/bin/env bash
# TUM + HKBU co-training, end to end: preflight -> stats -> train.
#
#   ./scripts/cotrain.sh                                   # the state arm (default)
#   ./scripts/cotrain.sh configs/cotrain_tum_hkbu.yaml      # the vision-only control
#
# Run it under tmux -- this is a ~7 hour job and an SSH drop kills it:
#   tmux new -s cotrain './scripts/cotrain.sh 2>&1 | tee runs/cotrain.log'
#
# Steps 2 and 3 are `run_cotrain.py --execute`, so the commands actually run are
# the same ones that script prints -- there is no second copy of them here to
# drift out of date.
set -euo pipefail
cd "$(dirname "$0")/.."

SPEC="${1:-configs/cotrain_tum_hkbu_state.yaml}"
[ -f "$SPEC" ] || { echo "no such spec: $SPEC"; ls configs/cotrain_*.yaml; exit 2; }

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

echo "=== spec=${SPEC}"
echo "=== SONATA_ROOT=${SONATA_ROOT}"
echo "=== GROOT_H_ROOT=${GROOT_H_ROOT}"

# --- 0. preflight -----------------------------------------------------------
python scripts/check_env.py || echo "!! check_env reported problems (continuing)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || {
  echo "!! no GPU visible -- refusing to start a multi-hour run"; exit 1; }

# Provenance. runconfig.json records HEAD beside the checkpoints; an uncommitted
# tree records "<sha>-dirty" and two runs stop being distinguishable. Warn, do
# not block -- committing on someone's behalf is not this script's business.
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo
  echo "!! working tree is dirty -- this run will be stamped <sha>-dirty and"
  echo "!! will not be reproducible. Commit first if that matters:"
  echo "!!     git add -A && git commit -m 'cotrain TUM+HKBU'"
  echo
  if [ "${COTRAIN_ASSUME_YES:-0}" = "1" ]; then
    echo "!! COTRAIN_ASSUME_YES=1 -- proceeding on a dirty tree without asking."
  else
    read -r -p "continue anyway? [y/N] " reply
    [ "$reply" = "y" ] || [ "$reply" = "Y" ] || { echo "stopped."; exit 3; }
  fi
fi

# Disk. Four retained checkpoints at ~23 GB plus the final model.
AVAIL_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "=== disk available: ${AVAIL_GB} GB (need ~110 GB for 4 checkpoints + final)"
[ "$AVAIL_GB" -ge 130 ] || {
  echo "!! under 130 GB free. Lower save_total_limit in $SPEC or free space."; exit 4; }

# --- 1-3. stats then training ----------------------------------------------
python scripts/run_cotrain.py --spec "$SPEC" --execute
