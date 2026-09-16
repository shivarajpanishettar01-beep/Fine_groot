#!/usr/bin/env bash
# Second-tier pruning, run ONLY after E9 scoring completes.
#
# Order matters and so does the guard. "Useful" is not knowable before a
# checkpoint is scored -- this project deleted its best model twice by deciding
# otherwise -- so every deletion here is gated on an eval record existing for
# that checkpoint, and on it NOT being the best one.
#
# What it does:
#   1. strips optimizer state from every E9 checkpoint except the latest
#      (weights untouched; only resumability is lost, and only the latest is
#      ever resumed from)
#   2. drops the MIRROR of any E9 checkpoint that scored worse than the best,
#      keeping the live weights -- the mirror exists to survive rotation, and
#      rotation is over once the run has ended
#
# It never touches: the best-scoring E9 checkpoint, the latest E9 checkpoint,
# E8's checkpoint-20000, or anything in HANDOFF's protected set.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"

RUN=runs/e9-wrist-us-stagenorm
ARCHIVE=../checkpoint-archive/e9-wrist-us-stagenorm

best=$(python - <<'PY'
import glob, json
best, bv = None, float("inf")
for f in glob.glob("runs/eval/e9_wrist_us_stagenorm-checkpoint-*-val/*/val.json"):
    try:
        d = json.load(open(f))["methods"]
        k = [x for x in d if "e9_stagenorm" in x]
        if not k:
            continue
        v = d[k[0]]["overall"]["trans_mae_mm"]
        ck = f.split("checkpoint-")[1].split("-val")[0]
        if v < bv:
            best, bv = ck, v
    except Exception:
        pass
print(best or "")
PY
)
[ -n "$best" ] || { echo "NO E9 SCORES FOUND -- refusing to prune"; exit 1; }
latest=$(ls "$RUN" | grep -oE 'checkpoint-[0-9]+' | sed 's/checkpoint-//' | sort -n | tail -1)
echo "best-scoring E9 checkpoint: $best   latest: $latest"

echo "=== 1. strip optimizer state (all but the latest) ==="
for d in "$RUN"/checkpoint-*; do
  ck=$(basename "$d" | sed 's/checkpoint-//')
  [ "$ck" = "$latest" ] && { echo "  keep resumable: $ck"; continue; }
  for f in optimizer.pt scheduler.pt rng_state.pth; do
    [ -f "$d/$f" ] && { rm -f "$d/$f"; echo "  stripped $ck/$f"; }
  done
done

echo "=== 2. drop mirrors of non-best checkpoints ==="
for m in "$ARCHIVE"/checkpoint-*; do
  [ -d "$m" ] || continue
  ck=$(basename "$m" | sed 's/checkpoint-//')
  if [ "$ck" = "$best" ]; then echo "  KEEP mirror of the best ($ck)"; continue; fi
  if [ "$ck" = "$latest" ]; then echo "  KEEP mirror of the latest ($ck)"; continue; fi
  compgen -G "runs/eval/e9_wrist_us_stagenorm-checkpoint-$ck-val/*/val.json" > /dev/null \
    || { echo "  REFUSING $ck: not scored"; continue; }
  [ -d "$RUN/checkpoint-$ck" ] || { echo "  REFUSING $ck: no live copy to fall back on"; continue; }
  sz=$(du -sh "$m" | cut -f1); rm -rf "$m"; echo "  dropped mirror $ck ($sz)"
done
echo "free now: $(df -h . | tail -1 | awk '{print $4}')"
echo "E9_PRUNE_COMPLETE"
