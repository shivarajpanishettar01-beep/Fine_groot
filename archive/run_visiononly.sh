#!/usr/bin/env bash
# Launch the VISION-ONLY co-train (TUM + HKBU, state masked) -- no tmux.
#
#   ./run_visiononly.sh
#
# The job is started detached (nohup) and this script then tails its log, so
# you watch it in this terminal but closing the terminal does NOT kill it.
# Ctrl-C stops the tail only; training keeps running.
set -euo pipefail
cd "$(dirname "$0")"

REPO="$PWD"
ENVBIN=/home/user/anaconda3/envs/sonata-groot/bin
[ -x "$ENVBIN/python" ] || { echo "no interpreter at $ENVBIN/python"; exit 2; }

export PATH="$ENVBIN:$PATH"
export SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
export GROOT_H_ROOT="$REPO/GR00T-H"
export COTRAIN_ASSUME_YES=1          # tree is deliberately uncommitted

SPEC=configs/cotrain_tum_hkbu.yaml
OUT=runs/cotrain-tum-hkbu-usonly
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="runs/cotrain-usonly-${STAMP}.log"

# Refuse to reuse an output directory -- save_total_limit rotates checkpoints
# out and has already destroyed a best model once.
[ -e "$OUT" ] && { echo "!! $OUT already exists. Move it aside or pick a new name."; exit 3; }

# Source snapshot. Standing in for a commit: without it, this run and the state
# arm both stamp "<sha>-dirty" and become indistinguishable in the record.
mkdir -p runs
SNAP="runs/cotrain-usonly-${STAMP}-src.tar.gz"
tar czf "$SNAP" src configs scripts tests 2>/dev/null
echo "=== source snapshot: $SNAP ($(du -h "$SNAP" | cut -f1))"

echo "=== spec: $SPEC"
echo "=== out:  $OUT"
echo "=== log:  $LOG"
echo

nohup ./scripts/cotrain.sh "$SPEC" > "$LOG" 2>&1 &
PID=$!
echo "$PID" > runs/cotrain-usonly.pid
echo "=== started, pid $PID (saved to runs/cotrain-usonly.pid)"
echo "=== tailing; Ctrl-C stops the tail, NOT the training"
echo
sleep 2
tail -f "$LOG"
