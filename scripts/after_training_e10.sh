#!/usr/bin/env bash
# E10 (rotation control) post-training: score, three-way compare, prune, rebuild.
#
# The comparison this completes:
#                    A.Rotate ON        A.Rotate OFF
#   marginal norm    E8  9.361 mm       E10 <- this run
#   per-stage norm   --                 E9  9.782 mm
#
#   E8 -> E10  the rotation augmentation's effect
#   E10 -> E9  per-stage normalisation, isolated at last
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"
PY="$HOME/anaconda3/envs/sonata-groot/bin/python"

echo "### waiting for E10 training to exit"
while pgrep -f "groot_entrypoint.py train" > /dev/null; do sleep 60; done
echo "### training exited at $(date -Is)"

echo "### 1. scoring ten checkpoints on val"
for ck in 2000 4000 6000 8000 10000 12000 14000 16000 18000 20000; do
  d=runs/e10-wrist-us-norot/checkpoint-$ck
  [ -d "$d" ] || d=../checkpoint-archive/e10-wrist-us-norot/checkpoint-$ck
  [ -d "$d" ] || { echo "MISSING checkpoint-$ck"; continue; }
  out=runs/eval/e10_wrist_us_norot-checkpoint-$ck-val
  compgen -G "$out/*/val.json" > /dev/null && { echo "SKIP $ck"; continue; }
  echo "--- scoring checkpoint-$ck"
  $PY scripts/run_eval.py --config-dir configs/profiles/e10_wrist_us_norot \
    --model "$d" --model-name "e10_norot_ckpt$ck" \
    --splits val --seed 0 --output-dir "$out" 2>&1 | tail -4 || echo "FAILED $ck"
done

best=$($PY - <<'PY'
import glob, json
best, bv = None, float("inf")
for f in glob.glob("runs/eval/e10_wrist_us_norot-checkpoint-*-val/*/val.json"):
    try:
        d = json.load(open(f))["methods"]
        k = [x for x in d if "e10_norot" in x]
        if not k: continue
        v = d[k[0]]["overall"]["trans_mae_mm"]
        ck = f.split("checkpoint-")[1].split("-val")[0]
        if v < bv: best, bv = ck, v
    except Exception: pass
print(best or "")
PY
)
if [ -n "$best" ]; then
  echo "### 2. best E10 checkpoint: $best"
  echo "--- E10 vs E8 (isolates the rotation removal)"
  $PY scripts/compare_episodes.py \
    --a "runs/eval/e10_wrist_us_norot-checkpoint-$best-val" --a-name E10 \
    --b runs/eval/tum_wrist_us-checkpoint-20000-val         --b-name E8 \
    --split val --out results/E10_vs_E8 2>&1 | tail -12
  echo "--- E9 vs E10 (isolates per-stage normalisation)"
  $PY scripts/compare_episodes.py \
    --a runs/eval/e9_wrist_us_stagenorm-checkpoint-20000-val --a-name E9 \
    --b "runs/eval/e10_wrist_us_norot-checkpoint-$best-val"  --b-name E10 \
    --split val --out results/E9_vs_E10 2>&1 | tail -12

  echo "### 3. pruning E10 (score-gated)"
  for c in runs/e10-wrist-us-norot/checkpoint-*; do
    ck=$(basename "$c" | sed 's/checkpoint-//')
    [ "$ck" = "$best" ] && { echo "  KEEP $ck (best)"; continue; }
    [ "$ck" = "20000" ] && { echo "  KEEP $ck (latest, resumable)"; continue; }
    compgen -G "runs/eval/e10_wrist_us_norot-checkpoint-$ck-val/*/val.json" >/dev/null \
      || { echo "  REFUSING $ck: not scored"; continue; }
    sz=$(du -sh "$c" | cut -f1); rm -rf "$c"; echo "  deleted checkpoint-$ck ($sz)"
  done
  for m in ../checkpoint-archive/e10-wrist-us-norot/checkpoint-*; do
    [ -d "$m" ] || continue
    ck=$(basename "$m" | sed 's/checkpoint-//')
    { [ "$ck" = "$best" ] || [ "$ck" = "20000" ]; } && { echo "  KEEP mirror $ck"; continue; }
    sz=$(du -sh "$m" | cut -f1); rm -rf "$m"; echo "  dropped mirror $ck ($sz)"
  done
else
  echo "NO E10 SCORES -- skipping comparison and pruning"
fi

echo "### 4. rebuilding the report with all three arms"
$PY scripts/make_e9_report.py 2>&1 | tail -5
echo "### 5. rebuilding paper/main.pdf"
( cd paper && tectonic -X compile main.tex 2>&1 | tail -2 )
echo "### free: $(df -h . | tail -1 | awk '{print $4}')"
echo "E10_CHAIN_COMPLETE"
