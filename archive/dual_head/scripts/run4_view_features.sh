#!/usr/bin/env bash
# rss27 RUN4 Run 1: extract GR00T-H image-token features on the labelled frames (base backbone + bif B1 seeds).
#   setsid nohup ./scripts/run4_view_features.sh > runs/run4_view.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
RSS="/media/user/Extreme SSD/code/run4/rss27-intent-main"
FEAT="$RSS/results/view_head_vla/features"
LAB="/media/user/Extreme SSD/us_vein2_openh_submit"
BASE=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GR00T-H-N1.7/snapshots/*/ | head -1)
PY="conda run --no-capture-output -n sonata-groot python"
run() {  # name config model [extra]
  local name=$1 cfg=$2 model=$3; shift 3
  if [ -f "$FEAT/$name.npz" ]; then echo "=== $name exists"; return 0; fi
  for try in 1 2 3; do
    echo "=== FEAT_START $name try $try $(date -Is)"
    $PY scripts/export_view_features.py --config-dir "$cfg" --model "$model" "$@" --labelled "$LAB" \
        --frames "$FEAT/frame_list.npz" --out "$FEAT/$name.npz" 2>&1 | grep -v -E "Flash Attention|warn|fetch_version" | tail -8
    [ -f "$FEAT/$name.npz" ] && { echo "=== FEAT_DONE $name $(date -Is)"; return 0; }
    echo "FEAT_RETRY $name"; sleep 120
  done
  echo "FEAT_FAIL $name"
}
run base configs/profiles/prelim_bif_B1_s42 runs/prelim_bif_B1_s42/checkpoint-10000 --base-backbone "$BASE"
for s in 42 43 44; do
  run bif_B1_s$s configs/profiles/prelim_bif_B1_s$s runs/prelim_bif_B1_s$s/checkpoint-10000
done
echo "=== VIEW_FEATURES_COMPLETE $(date -Is)"
