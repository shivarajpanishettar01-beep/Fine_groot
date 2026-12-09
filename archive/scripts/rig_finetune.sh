#!/usr/bin/env bash
# Rig fine-tune, end to end: train -> evaluate every checkpoint on val ->
# print them beside the rig's own baselines.
#
#   ./scripts/rig_finetune.sh runs/rig18-finetune-2k          # train into a NEW dir
#   SKIP_TRAIN=1 ./scripts/rig_finetune.sh runs/rig18-finetune-2k   # re-score it
#
# The output dir is REQUIRED and must be new -- see the guard in step 1.
#
# ~1 hour at the ~1.6 it/s this box holds. Run under tmux if that matters:
#   tmux new -s rigft './scripts/rig_finetune.sh 2>&1 | tee runs/rigft.log'
#
# Continues from the TUM+HKBU cotrain checkpoint (set as base_model in
# configs/profiles/rig18/embodiment.yaml) and adapts it to the real UR rig.
# Raw transfer without this step measured ~22 mm val translation MAE against a
# copy_last bar of 0.50 mm; 2000 fine-tune steps brought that to 1.76 mm.
#
# No --model-unit-scale anywhere below: the fine-tuned head is trained on rig
# data, which is natively metric (rig pose_unit_scale 1.0), so the evaluator's
# default is already right. That flag is only for evaluating an HKBU-trained
# head, which emits millimetres.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:?usage: rig_finetune.sh <NEW output dir>   (e.g. runs/rig18-finetune-2k)}"
PROFILE="${PROFILE:-rig18}"
CFG="configs/profiles/${PROFILE}"

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

BASE=$(grep -E "^base_model:" "$CFG/embodiment.yaml" | awk '{print $2}')
STEPS=$(grep -E "^max_steps:" "$CFG/train.yaml" | awk '{print $2}')
echo "=== profile=${PROFILE}  out=${OUT}"
echo "=== base_model=${BASE}"
echo "=== max_steps=${STEPS}"
[ -f "$BASE/model.safetensors.index.json" ] || {
  echo "!! base model not found: $BASE"
  echo "!! it must be a CHECKPOINT dir (processor files flat), not a run root"; exit 2; }

nvidia-smi --query-gpu=memory.free --format=csv,noheader || {
  echo "!! no GPU visible"; exit 1; }

# --- 1. train ---------------------------------------------------------------
if [ -z "${SKIP_TRAIN:-}" ]; then
  # Refuse to train into a directory that already holds checkpoints. Training
  # writes save_total_limit checkpoints and ROTATES OLDER ONES OUT -- a second
  # run into the same directory deleted the best rig checkpoint ever measured
  # (1.762 mm, 2000 steps) while writing a worse 10k run over it. Name a new
  # directory per run; SKIP_TRAIN=1 re-scores an existing one.
  if ls -d "$OUT"/checkpoint-* >/dev/null 2>&1; then
    echo "!! $OUT already contains checkpoints:"
    ls -d "$OUT"/checkpoint-*
    echo "!! training here would rotate them away. Pass a NEW output dir as \$1,"
    echo "!! or SKIP_TRAIN=1 to score what is there."
    exit 3
  fi
  python scripts/run_train.py --config-dir "$CFG" --output-dir "$OUT"
else
  echo "=== SKIP_TRAIN set, scoring the existing run"
fi

# --- 2. score every checkpoint on val ---------------------------------------
# Selection is always on val. test is one episode here -- keep it untouched
# until a checkpoint is chosen, or it stops meaning anything.
echo
echo "=== evaluating checkpoints on val"
for M in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n) "$OUT"; do
  [ -f "$M/model.safetensors.index.json" ] || continue
  TAG=$(basename "$M"); [ "$TAG" = "$(basename "$OUT")" ] && TAG=final
  echo "--- $TAG"
  # Arrays and per-episode output are KEPT deliberately. They cost ~3.7 MB per
  # checkpoint against 88 kB without -- and dropping them once made it
  # impossible to see that an aggregate 0.797 mm val MAE hid a total failure on
  # one held-out episode, plus a 4.6% rate of 20-30 mm commanded motions on the
  # contact axis while the probe was stationary. scripts/audit_chunks.py needs
  # them. Never add --no-arrays here to save megabytes.
  python scripts/run_eval.py --config-dir "$CFG" --model "$M" \
    --model-name "ft_${TAG}" --splits val --seed 0 \
    --output-dir "runs/eval/${PROFILE}-${TAG}-val" >/dev/null 2>&1 \
    || { echo "    eval failed for $TAG"; continue; }
done

# --- 3. the table -----------------------------------------------------------
echo
echo "=== rig val: fine-tuned checkpoints vs the rig's own baselines"
python - "$PROFILE" <<'PY'
import json, glob, sys
prof = sys.argv[1]
rows, base = [], None
for f in sorted(glob.glob(f"runs/eval/{prof}-*-val/*/val.json")):
    j = json.load(open(f)); m = j["methods"]
    if base is None:
        base = m["copy_last"]["overall"]
        print(f"{'method':16} {'trans/mm':>9} {'rot/deg':>9} {'endpt/mm':>9} "
              f"{'sign':>7} {'vs copy_last':>13}")
        for n in ("zero_delta", "copy_last", "constant_velocity"):
            o = m[n]["overall"]
            print(f"{n:16} {o['trans_mae_mm']:9.4f} {o['rot_mae_deg']:9.4f} "
                  f"{o['endpoint_drift_mm']:9.4f} {o['sign_agreement']:7.3f} "
                  f"{o['trans_mae_mm']/base['trans_mae_mm']:13.3f}")
        print("-" * 68)
    for n, mm in m.items():
        if not n.startswith("ft_"):
            continue
        o = mm["overall"]
        rows.append((o["trans_mae_mm"], n, o))
for t, n, o in sorted(rows):
    print(f"{n:16} {o['trans_mae_mm']:9.4f} {o['rot_mae_deg']:9.4f} "
          f"{o['endpoint_drift_mm']:9.4f} {o['sign_agreement']:7.3f} "
          f"{t/base['trans_mae_mm']:13.3f}")
if rows:
    best = sorted(rows)[0]
    print(f"\nbest on val: {best[1]} at {best[0]:.4f} mm "
          f"({best[0]/base['trans_mae_mm']:.2f}x copy_last)")
    print("if the best is the LAST checkpoint, the run was still improving -- "
          "raise max_steps in configs/profiles/rig18/train.yaml and rerun.")
PY

# --- 4. per-chunk audit of the best checkpoint -------------------------------
# The aggregate table above is NOT sufficient to accept a model: it hid a total
# failure on one held-out episode and a 4.6% rate of 20-30 mm commanded motions
# on the contact axis. Always read the audit before trusting the table.
BEST=$(python scripts/_best_checkpoint.py "$PROFILE" 2>/dev/null || true)
if [ -n "$BEST" ]; then
  echo
  echo "=== per-chunk audit of the best checkpoint (${BEST})"
  python scripts/audit_chunks.py --run "runs/eval/${PROFILE}-${BEST}-val" \
      --split val --json "runs/eval/${PROFILE}-${BEST}-val/audit.json" || true
fi

cat <<'EOF'

copy_last is the bar and it is unusually strong on this rig: the probe moves
slowly and smoothly, so "keep going" is nearly right. zero_delta -- predict no
motion -- is the floor a policy must at minimum clear.
EOF
