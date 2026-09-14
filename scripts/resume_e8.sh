#!/usr/bin/env bash
# Resume E8 (tum_wrist_us) from checkpoint-20000, extended to 40,000 steps.
#
#   ./scripts/resume_e8.sh                 # train, then score every checkpoint
#   SKIP_SCORE=1 ./scripts/resume_e8.sh    # train only
#
# Why resume rather than start something new: E8's validation curve had not
# converged (9.582 / 9.413 / 9.361 mm at 16k / 18k / 20k). This is the same
# config with optimizer and RNG state restored -- no new variables, and the
# comparison against the 20k checkpoint stays clean.
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE=tum_wrist_us_resume
FROM=runs/tum-wrist-us/checkpoint-20000
OUT=runs/tum-wrist-us-resume

export SONATA_ROOT="${SONATA_ROOT:-$PWD/../data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$PWD/GR00T-H}"

# --- preflight -------------------------------------------------------------
[ -d "configs/profiles/$PROFILE" ] || { echo "missing profile: $PROFILE"; exit 2; }
for f in optimizer.pt scheduler.pt rng_state.pth trainer_state.json; do
  [ -f "$FROM/$f" ] || { echo "!! $FROM/$f missing -- this checkpoint cannot be resumed."; \
                         echo "   (strip_optimizer removes exactly these.)"; exit 2; }
done
# Never train into a directory that already holds checkpoints.
if compgen -G "$OUT/checkpoint-*" >/dev/null; then
  echo "!! $OUT already holds checkpoints. Refusing to reuse a training output dir."
  echo "   Pick a new OUT, or delete that directory deliberately."
  exit 3
fi
FREE=$(df -BG --output=avail /home/user | tail -1 | tr -dc '0-9')
[ "$FREE" -ge 250 ] || { echo "!! only ${FREE} GB free; 10 checkpoints need ~220 GB"; exit 4; }

echo "=== resuming $PROFILE"
echo "    from : $FROM"
echo "    into : $OUT   (source checkpoint is left untouched)"
echo "    steps: 20000 -> 40000"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader

# --- train -----------------------------------------------------------------
python scripts/run_train.py --config-dir "configs/profiles/$PROFILE" \
       --output-dir "$OUT" --resume-from "$FROM"

# --- the one thing to check before trusting the run ------------------------
echo
echo "=== first learning rates after resume (expect ~1e-5, NOT ~1e-10)"
grep -o "'learning_rate': [0-9.e-]*" "$OUT/console.log" | head -3 || true
echo "    If these are ~1e-10 the cosine schedule was restored exhausted and"
echo "    this run trained nothing. See the profile banner for the fix."

# --- score -----------------------------------------------------------------
if [ "${SKIP_SCORE:-0}" != "1" ]; then
  echo
  echo "=== scoring every checkpoint on val (~3.5 h)"
  ./scripts/score_checkpoints.sh "$PROFILE" "$OUT"
  python scripts/episode_report.py --profile "$PROFILE"
fi

echo
echo "=== done. Compare against the 20k checkpoint before keeping anything:"
echo "    E8 ckpt-20000 val = 9.361 mm (0.623x copy_last), test = 9.699 mm (0.645x)"
echo "    Do NOT score the resumed model on test -- that split is already spent."
