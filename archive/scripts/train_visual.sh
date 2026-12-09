#!/usr/bin/env bash
# Launch a visual-adaptation-depth run. ~7.6 h at last-4, single GPU.
#
#   ./scripts/train_visual.sh                              V1 (last-4), detached
#   ./scripts/train_visual.sh v2_visual_last8 runs/V2-visual-last8
#   ./scripts/train_visual.sh <profile> <run> --check       preflight only
#   ./scripts/train_visual.sh <profile> <run> --foreground  stay attached
#
# The profile's own `visual_freeze.unfreeze_last_n` is what gets checked, so
# this script does not need to know which arm it is launching. What it will not
# do is let a profile and an output directory disagree about that -- V2's
# weights landing in V1's directory is unrecoverable confusion.
#
# Detached by default because the run is longer than a working day and a closed
# terminal must not kill it: training is started with setsid + nohup, so it is
# reparented to init and survives the shell, the SSH session and a logout.
#
# What it refuses to do, and why each one has bitten this project:
#   - start while another training process is alive  (two runs, one 48 GB GPU)
#   - write into an existing runs/V1-visual-last4    (hard constraint: never
#     overwrite a run directory -- a half-overwritten run is unattributable)
#   - start with less than the run needs on disk     (a full disk mid-run loses
#     the run AND every checkpoint it had written)
#   - start with the GPU already occupied
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

PROFILE="${1:-v1_visual_last4}"
RUN="${2:-runs/V1-visual-last4}"
NEED_GB=231               # 10 x 22 GB checkpoints + the 11 GB run-root copy
MODE="${3:-}"
# Allow the flag in first position for the bare-V1 form.
case "$PROFILE" in --*) MODE="$PROFILE"; PROFILE=v1_visual_last4; RUN=runs/V1-visual-last4 ;; esac

export SONATA_ROOT="${SONATA_ROOT:-/home/user/workspace/shiv/fine_Gr00t/data/openh}"
export GROOT_H_ROOT="${GROOT_H_ROOT:-$REPO/GR00T-H}"
CONDA_ENV=sonata-groot
PY="$HOME/anaconda3/envs/$CONDA_ENV/bin/python"
export PATH="$HOME/anaconda3/envs/$CONDA_ENV/bin:$PATH"

fail() { echo "REFUSING TO START: $*" >&2; exit 1; }

# PIDs of real training processes.
#
# `pgrep -f groot_entrypoint.py train` alone is not enough: it matches ANY
# command line containing that text, including the shell that invoked this
# script, a grep of the log, or an editor with the file open. That false
# positive refuses a legitimate launch, which is worse than the check.
# The real thing is always a python interpreter (train_profile.sh ->
# run_train.py -> torchrun -> groot_entrypoint.py), so require that.
training_pids() {
  local pid exe hits=()
  for pid in $(pgrep -f "groot_entrypoint\.py train" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null) || continue
    case "$exe" in *python*) hits+=("$pid") ;; esac
  done
  printf '%s\n' ${hits[@]+"${hits[@]}"}
}

echo "=== preflight: $PROFILE -> $RUN ================================"

# --- the environment actually exists -------------------------------------
[ -x "$PY" ] || fail "no python at $PY -- is the '$CONDA_ENV' env installed?"
[ -d "$SONATA_ROOT" ] || fail "SONATA_ROOT does not exist: $SONATA_ROOT"
[ -d "$GROOT_H_ROOT/gr00t" ] || fail "GROOT_H_ROOT has no gr00t/: $GROOT_H_ROOT"
[ -d "configs/profiles/$PROFILE" ] || { echo "no profile configs/profiles/$PROFILE"; ls configs/profiles; exit 1; }
echo "  env        $CONDA_ENV  ($($PY -c 'import torch;print("torch",torch.__version__)'))"
echo "  dataset    $SONATA_ROOT"
echo "  GR00T-H    $GROOT_H_ROOT"

# --- nothing else is training --------------------------------------------
RUNNING=$(training_pids)
if [ -n "$RUNNING" ]; then
  ps -o pid,etime,cmd -p $RUNNING >&2
  fail "another training process is already running (above). One 48 GB GPU
  does not fit two of these runs."
fi
echo "  processes  no training running"

# --- the run directory is free -------------------------------------------
if [ -e "$RUN" ]; then
  fail "$RUN already exists. Never overwrite a run directory -- a mixed run
  cannot be attributed to either config. Move it aside or pick a new output dir:
      mv $RUN ${RUN}-$(date +%Y%m%d-%H%M%S)"
fi
echo "  profile    $PROFILE"
echo "  output     $RUN (free)"

# --- disk ----------------------------------------------------------------
FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
if [ "$FREE_GB" -lt "$NEED_GB" ]; then
  fail "only ${FREE_GB} GB free; the run needs ~${NEED_GB} GB
  (10 checkpoints x 22 GB + an 11 GB run-root copy). Free space first --
  a disk that fills mid-run loses the run and everything it had written."
fi
echo "  disk       ${FREE_GB} GB free, need ~${NEED_GB} GB"

# --- GPU -----------------------------------------------------------------
command -v nvidia-smi > /dev/null || fail "no nvidia-smi -- training needs a GPU"
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
GPU_TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$GPU_USED" -gt 2000 ]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  fail "GPU already holds ${GPU_USED} MiB (above). The run peaks at ~35 GiB
  reserved of ${GPU_TOT} MiB; starting now risks an OOM hours in."
fi
echo "  GPU        ${GPU_USED} MiB used of ${GPU_TOT} MiB"

# --- the config is the experiment we think it is -------------------------
PROFILE="$PROFILE" RUN="$RUN" $PY - <<'PYCHK' || fail "profile check failed"
import os, sys, yaml
prof, run = os.environ["PROFILE"], os.environ["RUN"]
cfg = yaml.safe_load(open(f"configs/profiles/{prof}/train.yaml"))
vf = cfg.get("visual_freeze") or {}
n = vf.get("unfreeze_last_n")
problems = []
if not cfg.get("tune_visual"):
    problems.append("tune_visual is false -- the tower would be fully frozen")
if not vf.get("enabled"):
    problems.append("visual_freeze is not enabled -- this would be a FULL "
                    "407 M-parameter backbone unfreeze")
if not isinstance(n, int) or n < 1:
    problems.append(f"visual_freeze.unfreeze_last_n is {n!r}, not a positive int")
# The run directory must name the same depth as the config. V2 weights landing
# in V1's directory is unrecoverable confusion, and it is one typo away.
import re
m = re.search(r"last(\d+)", run)
if m and n is not None and int(m.group(1)) != n:
    problems.append(f"output dir says last-{m.group(1)} but the profile trains "
                    f"last-{n}. One of them is wrong.")
if cfg.get("output_dir") and cfg["output_dir"] != run:
    problems.append(f"profile output_dir is {cfg['output_dir']!r} but this run "
                    f"targets {run!r}; pass the matching directory")
for split in ("val", "test"):
    if split in (cfg.get("include_splits") or []):
        problems.append(f"include_splits contains {split}")
for pr in problems:
    print(f"  !! {pr}")
print(f"  variable   last {n} of {vf.get('expect_blocks')} vision blocks, "
      f"lr_scale {vf.get('lr_scale')}")
print(f"  schedule   {cfg['max_steps']} steps, batch "
      f"{cfg['global_batch_size']} x {cfg['gradient_accumulation_steps']} "
      f"= {cfg['global_batch_size'] * cfg['gradient_accumulation_steps']}, "
      f"lr {cfg['learning_rate']}, seed {cfg['seed']}")
print(f"  splits     trains on {cfg.get('include_splits')}")
sys.exit(1 if problems else 0)
PYCHK

# --- the repo's own pose conversions are lossless -------------------------
#
# Tier 1 only, and seconds on CPU: `from_relative_chunk` -> `relative_to`, the
# half of the decode written in this repo. Tier 2 -- GR00T-H's real
# apply_action/unapply_action -- needs a checkpoint's statistics.json, which
# this run does not have until it has written one, so it runs in
# after_training_visual.sh against the run's OWN statistics rather than
# against a guess here.
echo
$PY scripts/check_decode_roundtrip.py --synthetic --chunks 32 \
    --config-dir "configs/profiles/$PROFILE" 2>/dev/null \
  | sed -n 's/^  worst:/  decode    tier-1 worst:/p' \
  || echo "  decode    tier-1 check failed to run"

echo "=== preflight OK ==============================================="
[ "$MODE" = "--check" ] && { echo "--check given; not starting."; exit 0; }

# The depth the profile actually trains, read from the profile rather than
# assumed, so the log name and the gradient-check hint below cannot describe
# a different run than the one starting. V2's log landing under V1's name is
# the same class of mistake as V2's weights landing in V1's directory.
UNFREEZE_N=$(PROFILE="$PROFILE" $PY - <<'PYN'
import os, yaml
cfg = yaml.safe_load(open(f"configs/profiles/{os.environ['PROFILE']}/train.yaml"))
print(int((cfg.get("visual_freeze") or {})["unfreeze_last_n"]))
PYN
) || fail "could not read unfreeze_last_n from configs/profiles/$PROFILE/train.yaml"
EXPECT_BLOCKS=$(python3 -c "n=$UNFREEZE_N; print(list(range(24-n,24)))")

mkdir -p runs/logs
LOG="runs/logs/$(basename "$RUN")-$(date +%Y%m%d-%H%M%S).log"

if [ "$MODE" = "--foreground" ]; then
  echo "running in the FOREGROUND -- closing this terminal kills the run."
  exec ./scripts/train_profile.sh "$PROFILE" "$RUN"
fi

# Read max_steps so the watchdog can tell "finished" from "died quietly".
MAX_STEPS=$("$PY" - <<PYN
import sys, yaml
try:
    cfg = yaml.safe_load(open("configs/profiles/$PROFILE/train.yaml")) or {}
except Exception:
    sys.exit(1)
v = cfg.get("max_steps") or (cfg.get("training") or {}).get("max_steps")
print(int(v) if v else 0)
PYN
) || MAX_STEPS=0

# WATCHDOG. E10 died at step 594 of 20,000 and sat unnoticed for four days,
# because a detached run that dies leaves a run directory that looks exactly
# like a run still going. Nothing said FAILED. Now something does: the training
# command is wrapped so that whatever happens -- clean exit, crash, SIGTERM,
# OOM -- a RUN_STATUS.json lands in the run directory saying which, and how far
# it got. `after_training_visual.sh` and any human both read one file.
setsid nohup bash -c '
  RUN="$1"; PROFILE="$2"; MAX_STEPS="$3"
  mkdir -p "$RUN"
  printf "%s\n" "{\"status\": \"RUNNING\", \"profile\": \"$PROFILE\", \"max_steps\": $MAX_STEPS, \"started\": \"$(date -Is)\", \"pid\": $$}" > "$RUN/RUN_STATUS.json"
  ./scripts/train_profile.sh "$PROFILE" "$RUN"
  rc=$?
  last=$(ls -d "$RUN"/checkpoint-* 2>/dev/null | sed "s#.*checkpoint-##" | sort -n | tail -1)
  last=${last:-0}
  if [ "$rc" -eq 0 ] && [ "$MAX_STEPS" -gt 0 ] && [ "$last" -ge "$MAX_STEPS" ]; then
    st=COMPLETED
  elif [ "$rc" -eq 0 ] && [ "$MAX_STEPS" -eq 0 ]; then
    st=EXITED_CLEAN_UNVERIFIED
  else
    st=FAILED
  fi
  printf "%s\n" "{\"status\": \"$st\", \"profile\": \"$PROFILE\", \"exit_code\": $rc, \"last_checkpoint\": $last, \"max_steps\": $MAX_STEPS, \"finished\": \"$(date -Is)\"}" > "$RUN/RUN_STATUS.json"
  echo "WATCHDOG: $st (exit $rc, last checkpoint $last of $MAX_STEPS)"
' _ "$RUN" "$PROFILE" "$MAX_STEPS" > "$LOG" 2>&1 < /dev/null &
PID=$!
sleep 2
echo
echo "started, detached.  pid $PID"
echo "log: $LOG"
cat <<EOF

It is reparented to init, so closing this terminal or logging out will not
stop it. To stop it deliberately:   pkill -f 'groot_entrypoint.py train'

WATCH IT
  tail -f $LOG
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 30

THE ONE THING TO CHECK, ~1 MINUTE IN
  grep -m1 'gradient check step 0' $LOG
Expect $UNFREEZE_N non-zero grad norms for blocks $EXPECT_BLOCKS. If it says
FAILED, stop the run -- the blocks are not adapting and it is not the
experiment $PROFILE describes.
  ./scripts/train_visual.sh is safe to re-run after you fix it AND move $RUN aside.

WHEN IT FINISHES (~7.6 h, then ~2.8 h of scoring)
  ./scripts/after_training_visual.sh "$PROFILE" "$RUN" --apply
scores all ten checkpoints on val, compares against E8, and prunes to the
top two. Start it now in another terminal if you like -- it waits.
EOF
