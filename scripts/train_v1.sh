#!/usr/bin/env bash
# Launch the V1 run (last-4 visual-block adaptation). ~7.6 h, single GPU.
#
#   ./scripts/train_v1.sh              detach and return the terminal (default)
#   ./scripts/train_v1.sh --foreground stay attached and watch it
#   ./scripts/train_v1.sh --check      run the preflight checks and stop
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

PROFILE=v1_visual_last4
RUN=runs/V1-visual-last4
NEED_GB=231               # 10 x 22 GB checkpoints + the 11 GB run-root copy
MODE="${1:-}"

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

echo "=== V1 preflight ==============================================="

# --- the environment actually exists -------------------------------------
[ -x "$PY" ] || fail "no python at $PY -- is the '$CONDA_ENV' env installed?"
[ -d "$SONATA_ROOT" ] || fail "SONATA_ROOT does not exist: $SONATA_ROOT"
[ -d "$GROOT_H_ROOT/gr00t" ] || fail "GROOT_H_ROOT has no gr00t/: $GROOT_H_ROOT"
[ -d "configs/profiles/$PROFILE" ] || fail "no profile configs/profiles/$PROFILE"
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
$PY - <<'PYCHK' || fail "profile check failed"
import sys, yaml
cfg = yaml.safe_load(open("configs/profiles/v1_visual_last4/train.yaml"))
vf = cfg.get("visual_freeze") or {}
problems = []
if not cfg.get("tune_visual"):
    problems.append("tune_visual is false -- the tower would be fully frozen")
if not vf.get("enabled"):
    problems.append("visual_freeze is not enabled -- this would be a FULL "
                    "316 M-parameter backbone unfreeze, not V1")
if vf.get("unfreeze_last_n") != 4:
    problems.append(f"unfreeze_last_n is {vf.get('unfreeze_last_n')}, not 4 -- "
                    f"that is V2/V3, and it needs its own run directory")
if "test" in (cfg.get("include_splits") or []):
    problems.append("include_splits contains test")
if "val" in (cfg.get("include_splits") or []):
    problems.append("include_splits contains val")
for p in problems:
    print(f"  !! {p}")
print(f"  variable   last {vf.get('unfreeze_last_n')} of "
      f"{vf.get('expect_blocks')} vision blocks, lr_scale {vf.get('lr_scale')}")
print(f"  schedule   {cfg['max_steps']} steps, batch "
      f"{cfg['global_batch_size']} x {cfg['gradient_accumulation_steps']} "
      f"= {cfg['global_batch_size'] * cfg['gradient_accumulation_steps']}, "
      f"lr {cfg['learning_rate']}, seed {cfg['seed']}")
print(f"  splits     trains on {cfg.get('include_splits')}")
sys.exit(1 if problems else 0)
PYCHK

echo "=== preflight OK ==============================================="
[ "$MODE" = "--check" ] && { echo "--check given; not starting."; exit 0; }

mkdir -p runs/logs
LOG="runs/logs/V1-visual-last4-$(date +%Y%m%d-%H%M%S).log"

if [ "$MODE" = "--foreground" ]; then
  echo "running in the FOREGROUND -- closing this terminal kills the run."
  exec ./scripts/train_profile.sh "$PROFILE" "$RUN"
fi

setsid nohup ./scripts/train_profile.sh "$PROFILE" "$RUN" > "$LOG" 2>&1 < /dev/null &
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
Expect four non-zero grad norms for blocks [20, 21, 22, 23]. If it says
FAILED, stop the run -- the blocks are not adapting and it is not V1.
  ./scripts/train_v1.sh is safe to re-run after you fix it AND move $RUN aside.

WHEN IT FINISHES (~7.6 h, then ~2.8 h of scoring)
  ./scripts/after_training_v1.sh --apply
scores all ten checkpoints on val, compares against E8, and prunes to the
top two. Start it now in another terminal if you like -- it waits.
EOF
