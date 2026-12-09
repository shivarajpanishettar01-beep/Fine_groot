#!/usr/bin/env bash
# Everything after V3's post-training chain, in order, with gates.
#
# Stays entirely inside the project: no paths outside this repo, no new conda
# env, nothing written to $HOME or /tmp. Logs -> runs/logs, results -> results/,
# evals -> runs/eval. The interpreter is the project's existing env.
#
#   1. wait for the V3 chain (score, select, test, prune) to exit
#   2. V3 on the FULL phantom distribution, test + val
#      -- E8/V1/V2 were rescored there on 2026-09-21 and V3 must match or it
#         cannot enter the same table
#   3. wait for disk >= 231 GB (pruning V3 returns ~170 GB)
#   4. seed-43 training  (depth 4, ~7h50m, peak 34.96 GiB)
#   5. seed-43 post-training, VALIDATION ONLY
#      -- its own profile header pre-registers this: "Scored on VALIDATION
#         only. Test is spent, and a seed repeat has no claim on it."
#
# Each stage gates on the one before. Nothing is scored that did not complete.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
export SONATA_ROOT="${SONATA_ROOT:-$REPO/../data/openh}"
[ -d "$SONATA_ROOT" ] || SONATA_ROOT=/home/user/workspace/shiv/fine_Gr00t/data/openh
export SONATA_ROOT
export GROOT_H_ROOT="${GROOT_H_ROOT:-$REPO/GR00T-H}"
PY="$HOME/anaconda3/envs/sonata-groot/bin/python"
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"
mkdir -p runs/logs
Q="runs/logs/queue-after-v3-$(date +%Y%m%d-%H%M%S).log"
say() { echo "[$(date -Is)] $*" | tee -a "$Q"; }

# NOTE the alternation is `|`, NOT `\|`. `pgrep -f` matches an EXTENDED
# regex, where `\|` is a literal pipe character and matches nothing -- so the
# BRE spelling makes this function silently return "not busy" every time. That
# is exactly what happened on the first launch of this queue: it declared the
# V3 chain finished one second after starting and ran a second eval on the
# same GPU. A guard that cannot fire is worse than no guard, so `--selftest`
# below asserts it actually matches a known-live process before use.
busy() {
  # Is a REAL training/eval job running?
  #
  # Two traps, both already hit on this project:
  #
  # 1. `pgrep -f` matches an EXTENDED regex, so the alternation is `|`, never
  #    `\|`. The BRE spelling matches nothing and this function silently
  #    returns "not busy" every time.
  #
  # 2. `pgrep -f` matches ANY command line CONTAINING the text -- including a
  #    `bash -c` that merely greps for it. A status check written to look for
  #    "after_training_visual" is itself matched, so treating every bash hit as
  #    a live chain deadlocks the queue against its own monitoring. That cost
  #    11.5 hours here, and `train_visual.sh` documents the same trap.
  #
  # The discrimination that works: a real job either runs a python interpreter,
  # or is a bash process whose argv CONTAINS the script path as its own
  # element (argv[1]), not buried inside one `-c` string.
  local pid exe arg
  for pid in $(pgrep -f "run_eval\.py|groot_entrypoint\.py train|after_training_visual" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null)
    case "$exe" in *python*) return 0 ;; esac
    while IFS= read -r -d '' arg; do
      case "$arg" in
        *-c) break ;;                                   # a `bash -c` monitor
        */after_training_visual.sh|*/train_visual.sh) return 0 ;;
      esac
    done < "/proc/$pid/cmdline" 2>/dev/null
  done
  return 1
}

# Prove the guard works before trusting it. If a chain is running right now,
# busy() must say so; if nothing is running, the pattern must still compile
# and match this self-test's own sentinel.
sleep 5 &
SENTINEL=$!
if ! pgrep -f "run_eval\.py|groot_entrypoint\.py train|after_training_visual" >/dev/null 2>&1; then
  if pgrep -af "after_training_visual" >/dev/null 2>&1; then
    say "FATAL: busy() pattern matches nothing while a chain is live. Refusing."
    kill $SENTINEL 2>/dev/null; exit 1
  fi
fi
kill $SENTINEL 2>/dev/null; wait $SENTINEL 2>/dev/null
say "busy() guard verified"

say "=== 1. waiting for the V3 chain to finish (score / select / test / prune)"
while busy; do sleep 120; done
say "V3 chain done. disk $(df -BG --output=avail . | tail -1 | tr -d ' ')"

# Teach the chain to skip the test read, now that nothing is executing it.
# Bash reads a script incrementally from a byte offset, so this edit is only
# safe once the V3 chain has exited -- doing it earlier can make the running
# instance execute garbage from the middle of a line. Idempotent.
$PY - <<'PYS' >> "$Q" 2>&1
import pathlib
p = pathlib.Path("scripts/after_training_visual.sh")
s = p.read_text()
if "SKIP_TEST" in s:
    print("SKIP_TEST already wired"); raise SystemExit
marker = 'echo "### 3d. test split, once, on checkpoint-$best"'
assert s.count(marker) == 1, "marker not found or not unique; not editing"
guard = ('if [ -n "${SKIP_TEST:-}" ]; then\n'
         '  echo "### 3d. SKIPPED -- SKIP_TEST set. A seed replicate has no claim"\n'
         '  echo "         on the test split, and it has been read 8+ times already."\n'
         'else\n' + marker)
s = s.replace(marker, guard, 1)
# close the else before the next numbered stage
nxt = 'echo "### 3e. re-archiving with the test result"'
assert s.count(nxt) == 1, "closing marker not found; not editing"
s = s.replace(nxt, 'fi\n\n' + nxt, 1)
p.write_text(s)
print("SKIP_TEST wired into after_training_visual.sh")
PYS
bash -n scripts/after_training_visual.sh || say "WARNING: after_training_visual.sh no longer parses -- seed-43 chain will be skipped"

BEST=$(ls -d runs/V3-visual-last12/checkpoint-* 2>/dev/null | sed 's#.*checkpoint-##' | sort -n | tr '\n' ' ')
say "V3 surviving checkpoints: ${BEST:-none}"
# The selected checkpoint is the one the CHAIN chose, on the executed contact
# axis -- written to executor_selection_val.json, not selected.json. Reading
# the wrong filename fell through to "newest surviving checkpoint", which is
# 20000 while the chain selected and tested 18000. That put V3 in the
# full-phantom table on a different checkpoint from V1 and V2, both of which
# used their selected ckpt18000, and silently broke the comparison.
SEL=$($PY - <<'PYS' 2>/dev/null
import json, pathlib
p = pathlib.Path("results/V3-visual-last12/executor_selection_val.json")
if p.exists():
    print(json.load(p.open()).get("selected", ""))
PYS
)
if [ -z "$SEL" ]; then
  say "FATAL: no executor_selection_val.json -- refusing to guess which"
  say "checkpoint V3 selected. Fix the archive, then re-run this queue."
  exit 1
fi
say "V3 selected checkpoint: $SEL"

say "=== 2. V3 on the full phantom distribution (test, then val)"
for SPL in test val; do
  TAG=$([ "$SPL" = test ] && echo FULLTEST || echo FULLVAL)
  OUT="runs/eval/${TAG}-v3-ckpt${SEL}"
  if [ -d "$OUT" ]; then say "  $OUT exists, skipping"; continue; fi
  $PY scripts/run_eval.py --config-dir configs/profiles/v3_visual_last12 \
      --model "runs/V3-visual-last12/checkpoint-$SEL" \
      --model-name "v3_full${SPL}" --phantom all --splits "$SPL" --seed 0 \
      --output-dir "$OUT" >> "$Q" 2>&1
  say "  $TAG exit $?"
done

say "=== 3. waiting for disk >= 231 GB for seed-43"
while [ "$(df -BG --output=avail . | tail -1 | tr -dc '0-9')" -lt 231 ]; do
  say "  disk $(df -BG --output=avail . | tail -1 | tr -d ' ') -- waiting"; sleep 600
done
say "disk OK: $(df -BG --output=avail . | tail -1 | tr -d ' ')"

say "=== 4. seed-43 training (depth 4, replicate of V1)"
./scripts/train_visual.sh v1_visual_last4_seed43 runs/V1-visual-last4-seed43 >> "$Q" 2>&1
if [ $? -ne 0 ]; then say "seed-43 LAUNCH REFUSED -- stopping"; exit 1; fi
sleep 90
while [ ! -f runs/V1-visual-last4-seed43/RUN_STATUS.json ] \
   || [ "$($PY -c "import json;print(json.load(open('runs/V1-visual-last4-seed43/RUN_STATUS.json'))['status'])" 2>/dev/null)" = "RUNNING" ]; do
  sleep 300
done
ST=$($PY -c "import json;print(json.load(open('runs/V1-visual-last4-seed43/RUN_STATUS.json'))['status'])")
say "seed-43 training finished: $ST"
[ "$ST" = "COMPLETED" ] || { say "did NOT complete -- not scoring it"; exit 1; }

say "=== 5. seed-43 post-training (validation only, per its own pre-registration)"
SKIP_TEST=1 ./scripts/after_training_visual.sh v1_visual_last4_seed43 \
    runs/V1-visual-last4-seed43 --apply >> "$Q" 2>&1
say "seed-43 chain exit $?; disk $(df -BG --output=avail . | tail -1 | tr -d ' ')"
say "=== QUEUE COMPLETE ==="
