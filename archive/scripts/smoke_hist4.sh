#!/usr/bin/env bash
# Measure peak VRAM for a T=4 / tune_visual co-train at a given batch size.
#
#   ./scripts/smoke_hist4.sh 2 16      # global_batch=2, grad_accum=16
#
# Runs ~30 training steps into a throwaway directory and reports peak GPU
# memory, so the batch size in cotrain_tum_hkbu_hist4_tunevisual.yaml is a
# measurement rather than a guess. Delete the throwaway dir afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."

BS="${1:-2}"; GA="${2:-16}"
PY_BIN=/home/user/anaconda3/envs/sonata-groot/bin/python
export PATH="$(dirname "$PY_BIN"):$PATH"
export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"
export COTRAIN_ASSUME_YES=1

OUT="runs/SMOKE-hist4-bs${BS}-ga${GA}"
rm -rf "$OUT"
SPEC="/tmp/smoke_hist4_${BS}_${GA}.yaml"
$PY_BIN - "$SPEC" "$OUT" "$BS" "$GA" <<'PYEOF'
import sys, yaml
spec_path, out, bs, ga = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = yaml.safe_load(open("configs/cotrain_tum_hkbu_hist4_tunevisual.yaml"))
d["output_dir"] = out
d["train_overrides"].update({"max_steps": 30, "save_total_limit": 1,
                             "save_steps": 100000,
                             "global_batch_size": bs,
                             "gradient_accumulation_steps": ga})
yaml.safe_dump(d, open(spec_path, "w"))
print(f"smoke spec -> {spec_path} (bs={bs} ga={ga} eff={bs*ga})")
PYEOF

# sample GPU memory while it runs
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 5; done ) > "/tmp/gpu_${BS}_${GA}.txt" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

set +e
$PY_BIN scripts/run_cotrain.py --spec "$SPEC" --execute > "runs/smoke-hist4-bs${BS}-ga${GA}.log" 2>&1
CODE=$?
set -e
kill $SAMPLER 2>/dev/null || true

PEAK=$(sort -n "/tmp/gpu_${BS}_${GA}.txt" | tail -1)
echo "=== exit=${CODE}  peak GPU = ${PEAK} MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) MiB"
if [ "$CODE" -ne 0 ]; then
  echo "=== failure tail:"; grep -vE "it/s\]|s/it\]" "runs/smoke-hist4-bs${BS}-ga${GA}.log" | tail -15
fi
