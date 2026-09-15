#!/usr/bin/env bash
# Validation battery for the VISION-ONLY co-train (runs/cotrain-tum-hkbu-usonly).
#
#   ./scripts/validate_usonly.sh [run_dir]
#
# Order matters. Step 1 is the owed regression check from HANDOFF.md 4a -- a
# cheap seeded subset whose only job is to catch the state_unit_factor bug
# before any expensive eval is trusted. If it reports thousands of millimetres,
# everything after it is meaningless, so we stop.
set -euo pipefail
cd "$(dirname "$0")/.."

PY_BIN="${PY_BIN:-/home/user/anaconda3/envs/sonata-groot/bin/python}"
[ -x "$PY_BIN" ] || { echo "no interpreter at $PY_BIN"; exit 2; }
export PATH="$(dirname "$PY_BIN"):$PATH"
export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

RUN="${1:-runs/cotrain-tum-hkbu-usonly}"
[ -f "$RUN/model.safetensors.index.json" ] || {
  echo "no model weights in $RUN"; ls -d "$RUN"/checkpoint-* 2>/dev/null; exit 2; }

# Its own output dir: run_eval.py mkdirs with exist_ok=True, so without this
# the full val in step 2 would overwrite the sanity check and the record would
# lose the gate that let it proceed.
SANITY_DIR=runs/eval/hkbu-usonly-SANITY-60ep
echo "############ 1. sanity check (HANDOFF 4a) -- 60 episodes, seed 0"
./scripts/eval_checkpoint.sh "$RUN" hkbu --seed 0 --max-episodes 60 --output-dir "$SANITY_DIR"

SANE=$("$PY_BIN" - <<'PY'
import json,glob,sys
g=sorted(glob.glob('runs/eval/hkbu-usonly-SANITY-60ep/*/val.json'))
if not g:
    print("INSANE:no-eval-written"); raise SystemExit
j=json.load(open(g[-1])); m=j['methods']
k=[x for x in m if x.startswith('groot_h')][0]
v=m[k]['overall']['trans_mae_mm']
print("SANE" if v < 100 else f"INSANE:{v}")
PY
)
echo "=== sanity verdict: $SANE"
case "$SANE" in
  INSANE*) echo "!! unit factor is wrong again -- see evaluate.state_unit_factor / --model-unit-scale."
           echo "!! stopping before spending time on evals that cannot be trusted."; exit 4;;
esac

echo
echo "############ 2. FULL HKBU val (1,056 episodes), seed 0 -- the headline"
./scripts/eval_checkpoint.sh "$RUN" hkbu --seed 0

echo
echo "############ 3. TUM val -- the REAL-ultrasound head, seed 0"
./scripts/eval_checkpoint.sh "$RUN" tum_usonly --seed 0 || \
  echo "!! TUM eval failed (non-fatal, HKBU numbers stand)"

echo
echo "############ 4. tail plateau curve -- surviving checkpoints, 60-ep subset"
for ck in $(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  echo "--- $ck"
  ./scripts/eval_checkpoint.sh "$ck" hkbu --seed 0 --max-episodes 60 || echo "!! $ck failed"
done

echo
echo "############ done. Build the report with:"
echo "  $PY_BIN scripts/report_usonly.py"
