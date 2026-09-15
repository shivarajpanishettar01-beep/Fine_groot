#!/usr/bin/env bash
# Transfer test: apply a TUM+HKBU checkpoint to the real UR rig, and put the
# number beside the rig's own baselines.
#
#   ./scripts/rig_transfer.sh                                    # the cotrain checkpoint
#   ./scripts/rig_transfer.sh runs/cotrain-.../checkpoint-38000  # a specific one
#   ./scripts/rig_transfer.sh <model> rig18 test                 # one split only
#
# THE UNIT, which is the whole reason this script exists rather than a bare
# run_eval call. The rig inherits GR00T-H's NEW_EMBODIMENT head, and in this
# study that head is trained on HKBU -- native MILLIMETRES. The rig reader works
# in metres (its own pose_unit_scale is 1.0). So the conversion factor here is
# HKBU's 0.001, NOT the rig's 1.0, and passing the rig's would difference a
# millimetre prediction against a metre reference: a silent 1000x that reads as
# a diverged model rather than a unit error. It has already happened once.
#
# The same factor is applied to the translational STATE inputs in the other
# direction (rig metres -> checkpoint millimetres) inside GrootPredictor, so the
# checkpoint's normaliser sees in-range eef_pose and a non-zero pose_delta. The
# first transfer run predated that and fed the head ~zero motion; its 22.2 mm
# (docs/PROJECT_REVIEW.md 2.5) is superseded by whatever this prints now.
#
# Override MODEL_UNIT_SCALE=1.0 if you ever point this at a checkpoint whose
# NEW_EMBODIMENT head was trained on metric data (e.g. after a rig fine-tune).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-runs/cotrain-tum-hkbu-usonly-state}"
PROFILE="${2:-rig18}"
SPLITS="${3:-train val test}"
MODEL_UNIT_SCALE="${MODEL_UNIT_SCALE:-0.001}"

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

CFG="configs/profiles/${PROFILE}"
[ -d "$CFG" ] || { echo "no such profile: $CFG"; ls configs/profiles; exit 2; }
[ -f "$MODEL/model.safetensors.index.json" ] || {
  echo "no model weights in $MODEL"; exit 2; }

TAG="$(basename "$MODEL")"
OUT="runs/eval/${PROFILE}-transfer-${TAG}"
echo "=== model=${MODEL}"
echo "=== profile=${PROFILE}  splits=${SPLITS}"
echo "=== model_unit_scale=${MODEL_UNIT_SCALE}  (HKBU-trained head -> metres)"
echo

# The model run also recomputes the baselines over the SAME chunks in the same
# pass, so the comparison below cannot drift onto different frames.
# shellcheck disable=SC2086
python scripts/run_eval.py \
  --config-dir "$CFG" \
  --model "$MODEL" \
  --model-name "transfer_${TAG}" \
  --model-unit-scale "$MODEL_UNIT_SCALE" \
  --seed 0 \
  --splits $SPLITS \
  --figures \
  --output-dir "$OUT"

echo
echo "=== transfer vs the rig's own baselines"
python - "$OUT" $SPLITS <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
for split in sys.argv[2:]:
    hits = list(out.glob(f"*/{split}.json"))
    if not hits:
        continue
    j = json.load(open(hits[0]))
    base = j["methods"].get("copy_last", {}).get("overall")
    print(f"\n{split}: {j['n_episodes']} episodes, {j['n_samples']} chunks")
    print(f"  {'method':22} {'trans/mm':>10} {'rot/deg':>9} {'endpt/mm':>10} "
          f"{'sign':>6}  {'vs copy_last':>12}")
    for name, m in j["methods"].items():
        o = m["overall"]
        rel = (f"{o['trans_mae_mm']/base['trans_mae_mm']:.3f}"
               if base and base["trans_mae_mm"] else "-")
        print(f"  {name:22} {o['trans_mae_mm']:10.4f} {o['rot_mae_deg']:9.4f} "
              f"{o['endpoint_drift_mm']:10.4f} {o['sign_agreement']:6.3f} {rel:>12}")
PY

cat <<'EOF'

Reading this: `copy_last` is the bar, and on this rig it is unusually strong --
the probe moves slowly and smoothly, so "keep going" is nearly right. Beating it
here is a much harder test than on TUM or HKBU. `zero_delta` is the equal-footing
baseline for a vision-only policy; this head sees `pose_delta`, so `copy_last` is
equal-footing for it.

Force is NOT an input: the checkpoint's NEW_EMBODIMENT head was trained with
`pose_delta` alone, and the checkpoint defines the contract regardless of what
embodiment_rig.yaml declares. This is a pose-only transfer result. Report it as
such.
EOF
