#!/usr/bin/env bash
# V1 (last-4 visual-block adaptation) post-training: score, compare, prune.
#
#   ./scripts/after_training_visual.sh                      V1, dry-run prune
#   ./scripts/after_training_visual.sh --apply               V1, prune for real
#   ./scripts/after_training_visual.sh v2_visual_last8 runs/V2-visual-last8 --apply
#
# Waits for the training process to exit first, so it can be started at any
# time -- including before the run, in another terminal.
#
# The comparison this completes:
#   E8  runs/tum-wrist-us/checkpoint-20000   9.361 mm val, frozen vision
#   V1  this run                             same everything, blocks 20-23 free
#
# PRUNING POLICY: keep the top TWO checkpoints by validation translation MAE,
# delete the rest. Two rather than one because on a 2,000-step save schedule
# the top two are routinely inside the run-to-run noise floor of each other,
# and the runner-up is what you reach for if the best turns out to have been
# scored against a stale eval -- which has happened on this project once
# already (docs/EVAL_PITFALLS.md).
#
# A checkpoint with no val score on disk is NEVER deleted. The prune tool
# refuses to guess, and so does this script.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/anaconda3/envs/sonata-groot/bin:$PATH"
PY="$HOME/anaconda3/envs/sonata-groot/bin/python"

PROFILE_NAME="${1:-v1_visual_last4}"
RUN="${2:-runs/V1-visual-last4}"
APPLY=""
case "$PROFILE_NAME" in
  --apply) APPLY="--apply"; PROFILE_NAME=v1_visual_last4; RUN=runs/V1-visual-last4 ;;
esac
[ "${3:-}" = "--apply" ] && APPLY="--apply"
fail() { echo "REFUSING TO CONTINUE: $*" >&2; exit 1; }

PROFILE="configs/profiles/$PROFILE_NAME"
TAG="$PROFILE_NAME"
RESULTS="results/$(basename "$RUN")"
[ -d "$PROFILE" ] || { echo "no profile $PROFILE"; exit 2; }
echo "### profile=$PROFILE_NAME  run=$RUN  results=$RESULTS  ${APPLY:-(dry run)}"

# Real training processes only. A bare `pgrep -f groot_entrypoint.py train`
# also matches the shell that launched this, a grep of the log, or an editor
# with the file open -- and this loop would then wait forever on them.
training_pids() {
  local pid exe hits=()
  for pid in $(pgrep -f "groot_entrypoint\.py train" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null) || continue
    case "$exe" in *python*) hits+=("$pid") ;; esac
  done
  printf '%s\n' ${hits[@]+"${hits[@]}"}
}

echo "### waiting for V1 training to exit"
while [ -n "$(training_pids)" ]; do sleep 60; done
echo "### training exited at $(date -Is)"

# ---------------------------------------------------------------------------
# 0a. Did it FINISH, or did it die? Ask before anything else.
# ---------------------------------------------------------------------------
# E10 died at step 594 of 20,000 and was not noticed for four days: a dead
# detached run leaves a directory indistinguishable from a live one. The
# launcher's watchdog now writes RUN_STATUS.json on exit whatever happens.
echo
echo "### 0a. did the run complete?"
if [ -f "$RUN/RUN_STATUS.json" ]; then
  $PY - <<PY
import json, sys
d = json.load(open("$RUN/RUN_STATUS.json"))
st = d.get("status")
print(f"  status: {st}  last checkpoint {d.get('last_checkpoint')} of {d.get('max_steps')}")
if st != "COMPLETED":
    print(f"  STOP. The run did not complete (exit {d.get('exit_code')}).")
    print("  Scoring a partial run and reporting it as the experiment is how")
    print("  E10 became four days of nothing. Fix the run or scope the claim.")
    sys.exit(1)
PY
  [ $? -ne 0 ] && exit 1
else
  echo "  no RUN_STATUS.json (run predates the watchdog, or was launched by hand)."
  echo "  Verify by hand that the final checkpoint exists before trusting any score."
fi

# ---------------------------------------------------------------------------
# 0. Did the vision blocks actually move? Ask before reading any score.
# ---------------------------------------------------------------------------
echo
echo "### 0. gradient check -- did blocks 20-23 train?"
if [ -f "$RUN/diagnostics/gradient_check.json" ]; then
  $PY - <<PY
import json, sys
d = json.load(open("$RUN/diagnostics/gradient_check.json"))
print(f"  pass: {d['pass']}  over {len(d['steps'])} optimizer step(s)")
for s in d["steps"]:
    warm = [(b["block"], round(b["grad_norm"], 6))
            for b in s["per_block"] if b["requires_grad"]]
    print(f"    step {s['global_step']}: {warm}")
if not d["pass"]:
    print("  STOP. The last four blocks did not receive the training signal.")
    print("  Whatever the scores say, this run is not the V1 experiment.")
    sys.exit(1)
PY
  [ $? -ne 0 ] && exit 1
else
  echo "  MISSING $RUN/diagnostics/gradient_check.json -- cannot confirm the"
  echo "  blocks trained. Do not report this run as V1 until you can."
  exit 1
fi

# ---------------------------------------------------------------------------
# 1. Score every checkpoint on VAL. Never test -- selection happens here.
# ---------------------------------------------------------------------------
echo
echo "### 1. scoring checkpoints on val"
for c in "$RUN"/checkpoint-*; do
  [ -d "$c" ] || continue
  ck=$(basename "$c" | sed 's/checkpoint-//')
  out="runs/eval/$TAG-checkpoint-$ck-val"
  compgen -G "$out/*/val.json" > /dev/null && { echo "  SKIP $ck (already scored)"; continue; }
  echo "--- scoring checkpoint-$ck"
  $PY scripts/run_eval.py --config-dir "$PROFILE" \
    --model "$c" --model-name "${TAG}_ckpt$ck" \
    --splits val --seed 0 --output-dir "$out" 2>&1 | tail -4 || echo "  FAILED $ck"
done

echo
echo "### 2. val scores"
TAG="$TAG" $PY - <<'PY'
import glob, json, os
MODELTAG = os.environ["TAG"]
rows = []
for f in glob.glob("runs/eval/" + MODELTAG + "-checkpoint-*-val/*/val.json"):
    try:
        methods = json.load(open(f))["methods"]
        k = [x for x in methods if MODELTAG in x]
        if not k:
            continue
        step = int(f.split("checkpoint-")[1].split("-val")[0])
        rows.append((step, methods[k[0]]["overall"]["trans_mae_mm"],
                     methods["copy_last"]["overall"]["trans_mae_mm"]))
    except Exception:
        pass
rows.sort(key=lambda r: r[1])
print(f"  {'step':>7}  {'trans MAE':>10}  {'x copy_last':>12}")
for step, v, cl in rows:
    print(f"  {step:>7}  {v:>9.3f} mm  {v / cl:>11.3f}")
print("\n  E8 control: 9.361 mm, 0.623x copy_last (44 episodes / 4,309 chunks)")
PY

# ---------------------------------------------------------------------------
# 2b. SELECTION, by what the controller executes.
# ---------------------------------------------------------------------------
# Selection used to be the open-loop chunk mean. It should not be, and this
# project has now measured why twice. A receding-horizon controller at stride 5
# plays the first five steps of a chunk and replans; the policy loses to
# `copy_last` on translation until step 14 and to `zero_delta` on ROTATION
# until step 7, so the chunk mean is dominated by a part of the prediction the
# robot never executes. On test the chunk metric separates the frozen-vision
# control from depth 8 by 0.377 mm at p = 4.4e-09 and the executor separates
# them by 0.007 mm.
#
# `select_by_executor.py` replays every scored checkpoint through the same
# RecedingHorizonExecutor the rig loop uses, from the arrays run_eval already
# wrote. No GPU, no re-inference. The open-loop number is still computed,
# archived and printed -- it is the comparable number against every earlier
# experiment in this project -- but it no longer decides.
echo
echo "### 2b. selecting on the EXECUTED CONTACT axis"
# Contact, not the 3D executed total, and not the chunk mean. Measured reasons,
# in order of weight:
#
#   It is the axis that learns. Over ten checkpoints the in-plane component
#   moves 2.3% (V1) and 2.6% (V2); contact moves 23.5% and 30.5%.
#
#   It is the axis that discriminates. Spread across V2's checkpoints: contact
#   44.7% of its best, executed total 5.1%, in-plane 2.7%. A metric with a 5%
#   spread is close to not selecting at all.
#
#   It is the axis that matters. Contact is probe pressure -- acoustic
#   coupling, image quality, patient safety -- and the one a momentum
#   extrapolator cannot model, since contact force is not a smooth
#   continuation of recent motion. Executed, the policy sits ~42% below
#   `copy_last` there and ~60% below `zero_delta`.
#
# The 3D total is a norm dominated by in-plane magnitude (~17.6 mm against
# contact's ~2.9), so selecting on it dilutes the only axis that is moving by
# roughly six to one. All four rankings are printed; only this one decides.
$PY scripts/select_by_executor.py --pattern "$TAG-checkpoint-*-val" \
  --split val --stride "${EXEC_STRIDE:-5}" --rank-by "${SELECT_AXIS:-contact}" \
  --out "$RESULTS" 2>&1 | tail -24 \
  || echo "  executor selection failed -- falling back to the chunk metric below"

best=$(RESULTS="$RESULTS" $PY - <<'PY'
import json, os, pathlib
f = pathlib.Path(os.environ["RESULTS"]) / "executor_selection_val.json"
print(json.load(open(f))["selected"] if f.exists() else "")
PY
)

# Fall back to the chunk metric only if the executor pass produced nothing, so
# a missing arrays.npz degrades to the old behaviour instead of to no run.
if [ -z "$best" ]; then
  echo "  !! no executor selection; falling back to open-loop chunk MAE"
  best=$(TAG="$TAG" $PY - <<'PY'
import glob, json, os
MODELTAG = os.environ["TAG"]
best, bv = None, float("inf")
for f in glob.glob("runs/eval/" + MODELTAG + "-checkpoint-*-val/*/val.json"):
    try:
        methods = json.load(open(f))["methods"]
        k = [x for x in methods if MODELTAG in x]
        if not k:
            continue
        v = methods[k[0]]["overall"]["trans_mae_mm"]
        ck = f.split("checkpoint-")[1].split("-val")[0]
        if v < bv:
            best, bv = ck, v
    except Exception:
        pass
print(best or "")
PY
)
fi
if [ -z "$best" ]; then
  echo "NO SCORES AT ALL -- stopping before any comparison or pruning"
  exit 1
fi

# ---------------------------------------------------------------------------
# 3. This arm vs E8, paired over the same episodes.
# ---------------------------------------------------------------------------
echo "### 3. best $TAG checkpoint: $best  -- paired against E8"
$PY scripts/compare_episodes.py \
  --a "runs/eval/$TAG-checkpoint-$best-val" --a-name "$TAG" \
  --b runs/eval/tum_wrist_us-checkpoint-20000-val      --b-name E8-frozen \
  --split val --out results/${TAG}_vs_E8 2>&1 | tail -14

echo
echo "### 3a. decode round-trip on the selected checkpoint's own statistics"
# The floor under every per-step number printed above. `oracle` at 0.000 mm in
# those tables proves prediction and target are ALIGNED and nothing about the
# transformation the model's output passes through; this pushes ground truth
# through that transformation -- GR00T-H's real apply_action/unapply_action,
# with THIS checkpoint's statistics -- and reports what comes back. CPU,
# seconds, no weights loaded.
#
# It does not gate anything. A non-zero result here is not a reason to discard
# the run: it is the number that says which part of the error is the policy's
# and which part was never winnable. Read it before attributing a near-field
# error to the model.
$PY scripts/check_decode_roundtrip.py \
  --checkpoint "$RUN/checkpoint-$best" \
  --config-dir "$PROFILE" \
  --split val --chunks 400 \
  --out "$RUN/diagnostics" 2>&1 | sed -n '/TIER 2/,$p' | head -40
# NO `|| echo "did not run"` here. The script exits 1 when ground truth does
# not survive the decode, and on this dataset it does not -- 3.5% of chunks hit
# the [-5,5] clip. That is a real finding, reported above, with the JSON
# written; calling it "did not run" contradicted the output directly beneath
# it. The pipeline's exit status is the sed's, so a genuine crash still shows
# as an empty TIER 2 block rather than as a false reassurance.

echo
echo "### 3b. chunk audit on the selected checkpoint"
$PY scripts/audit_chunks.py --run "runs/eval/$TAG-checkpoint-$best-val" \
  --split val 2>&1 | tail -8

echo
echo "### 3b2. ground truth, per episode: actions and poses (val)"
# The archive directory is created at 3c, one step later, and --json-out does
# not create its parent. On V2 that lost episodes_val.json to a FileNotFoundError
# while the console output went through fine, which is the worst shape for a
# failure: the numbers looked complete and the machine-readable copy was gone.
mkdir -p "$RESULTS"
# The chunk-weighted aggregate has concealed the deciding fact twice on this
# project. These two views are the ones that did not:
#
#   ACTIONS -- episode_report.py reads <eval>/<model>/val/episodes.csv and
#   reports the DISTRIBUTION: win rate against zero_delta (the equal-footing
#   bar), median and IQR rather than a tail-dragged mean, and the worst episode
#   BY NAME so it can be watched rather than averaged away.
#
#   POSES -- check_ground_truth_episodes.py composes the 3D path from those
#   same chunks and scores it against the recorded path, with endpoint error
#   split into the in-plane and contact axes, per episode and per phase, and
#   the chunk-weighted and episode-weighted aggregates printed side by side.
#   That is pose space; the chunk tables above are action space. run_eval does
#   NOT write this -- only one trajectory_3d file existed on disk before now,
#   produced by hand for E8.
$PY scripts/episode_report.py --eval "runs/eval/$TAG-checkpoint-$best-val" \
  --split val --json-out "$RESULTS/episodes_val.json" 2>&1 | tail -25 \
  || echo "  episode report failed -- aggregates above are unaffected"

$PY scripts/check_ground_truth_episodes.py \
  --eval "runs/eval/$TAG-checkpoint-$best-val" --split val --out "$RESULTS" \
  2>&1 | tail -32 || echo "  pose-space check failed -- action-space tables above stand"

# ---------------------------------------------------------------------------
# 3c. ARCHIVE EVERYTHING, before a single checkpoint is deleted.
# ---------------------------------------------------------------------------
# Once eight of ten are gone, this directory is the only record that they
# existed and what they scored. "We kept the best" is not a result without the
# nine numbers it beat.
echo
echo "### 3c. archiving all checkpoint results -> $RESULTS/"
$PY scripts/v1_collect_results.py --run "$RUN" --pattern "$TAG-checkpoint-*-val" --out "$RESULTS" 2>&1 | tail -5

# ---------------------------------------------------------------------------
# 3d. TEST -- read ONCE, on the val-selected checkpoint only.
# ---------------------------------------------------------------------------
# Selection is complete by this point and happened entirely on val. Scoring the
# ONE selected checkpoint on test is reporting, not selection; scoring several
# would turn test back into a selection set, which is what spends it.
TESTDIR="runs/eval/$TAG-checkpoint-$best-TEST"
echo
# The profile may forbid the test read itself, so the guarantee does not depend
# on whoever launches the chain remembering an environment variable. It did
# once, and the variable was forgotten on a hand-restart.
PROFILE_READ_TEST=$($PY - <<PYRT 2>/dev/null
import yaml
try:
    cfg = yaml.safe_load(open("$PROFILE/eval.yaml")) or {}
except Exception:
    cfg = {}
print("" if cfg.get("read_test", True) else "no")
PYRT
)
if [ -n "${SKIP_TEST:-}" ] || [ "$PROFILE_READ_TEST" = "no" ]; then
  echo "### 3d. SKIPPED -- the profile sets read_test: false, or SKIP_TEST"
  echo "         is set. A seed replicate has no claim"
  echo "         on the test split, and it has been read 8+ times already."
else
echo "### 3d. test split, once, on checkpoint-$best"
if compgen -G "$TESTDIR/*/test.json" > /dev/null; then
  echo "  SKIP (already scored -- test is read once and only once)"
else
  $PY scripts/run_eval.py --config-dir "$PROFILE" \
    --model "$RUN/checkpoint-$best" --model-name "${TAG}_ckpt$best" \
    --splits test --seed 0 --output-dir "$TESTDIR" 2>&1 | tail -12 \
    || echo "  TEST FAILED -- val results are already archived, nothing is lost"
fi

echo
echo "### 3d2. ground truth, per episode: actions and poses (test)"
$PY scripts/episode_report.py --eval "$TESTDIR" \
  --split test --json-out "$RESULTS/episodes_test.json" 2>&1 | tail -25 \
  || echo "  episode report failed -- aggregates above are unaffected"

$PY scripts/check_ground_truth_episodes.py \
  --eval "$TESTDIR" --split test --out "$RESULTS" \
  2>&1 | tail -32 || echo "  pose-space check failed -- action-space tables above stand"

echo
fi

echo "### 3e. re-archiving with the test result"
$PY scripts/v1_collect_results.py --run "$RUN" --pattern "$TAG-checkpoint-*-val" --out "$RESULTS" --test-eval "$TESTDIR" 2>&1 | tail -4

# ---------------------------------------------------------------------------
# 4. Keep the top two by val; delete the rest.
# ---------------------------------------------------------------------------
echo
if [ ! -f $RESULTS/RESULTS.md ]; then
  echo "REFUSING TO PRUNE: $RESULTS/RESULTS.md does not exist."
  echo "Deleting eight checkpoints with no archive of what they scored turns a"
  echo "10-point curve into one number and no way to check it."
  exit 1
fi
echo "### 4. pruning to the top 2 by val ${APPLY:-(dry run -- pass --apply to delete)}"
# The retention policy is ONE metric wide and there are four. On V2 the contact
# axis, the executed total, the in-plane axis and the chunk mean each picked a
# DIFFERENT checkpoint, and the contact winner (16000) had already been deleted
# by a prune ranked on the executed total. The margin was 0.015 mm so nothing
# of value was lost, but the structure allows losing something. If a run's four
# winners disagree and the margins are not inside the noise floor, widen
# --keep-best or keep the union by hand BEFORE running this with --apply.
RESULTS="$RESULTS" $PY - <<'PY' || true
import json, os, pathlib
f = pathlib.Path(os.environ["RESULTS"]) / "executor_selection_val.json"
if f.exists():
    sel = json.load(open(f)).get("selected_by") or {}
    if len(set(v for v in sel.values() if v)) > 1:
        print("  !! the four metrics disagree: " +
              ", ".join(f"{k}={v}" for k, v in sel.items()))
        print("     the prune below keeps the top two by the SELECTING axis "
              "only; check the margins before --apply.")
PY
# Scores come from the ARCHIVE, not from --eval-root. Two reasons, both
# measured on this run:
#   1. `--eval-suffix -val` is parsed by argparse as another OPTION, because the
#      value begins with a dash. Every documented invocation of this tool in the
#      repo had that form and died with `expected one argument`. The `=` form
#      works, but:
#   2. `_scores_from_eval_root` looks for
#      <eval_root>/checkpoint-<step><suffix>/val.json, and these eval dirs are
#      <profile>-checkpoint-<step>-val/<model>/val.json. It finds nothing, and
#      then correctly KEEPS every checkpoint rather than guessing -- so the
#      prune silently does nothing at all.
# The archive already has every step's score, exactly as scored. Use it.
# RESULTS travels through the ENVIRONMENT, not through the heredoc. The
# heredoc stays quoted so that nothing in this python -- or in the JSON it
# prints -- is expanded by the shell; with it unquoted a `$` or a backtick in a
# checkpoint name would be executed. An earlier version had a quoted heredoc
# AND "$RESULTS" inside it, which the shell therefore did NOT expand: the
# script died with FileNotFoundError on the literal path '$RESULTS/...', left
# SCORES empty, and the prune did nothing. That is why V1 had to be pruned by
# hand. Pinned by a --check run before launch.
SCORES=$(RESULTS="$RESULTS" $PY - <<'PYS'
import json, os, pathlib
# Rank by the metric that SELECTED, or the kept pair can disagree with the
# chosen checkpoint. Executed error where it exists, chunk MAE otherwise.
root = pathlib.Path(os.environ["RESULTS"])
ex = root / "executor_selection_val.json"
if ex.exists():
    d = json.load(open(ex))
    field = {"contact": "contact_mm", "executed": "executed_mm",
             "inplane": "inplane_mm"}[d.get("rank_by", "contact")]
    print(json.dumps({str(r["step"]): r[field] for r in d["checkpoints"]}))
else:
    rows = json.load(open(root / "checkpoints_val.json"))
    print(json.dumps({str(r["step"]): r["trans_mae_mm"] for r in rows}))
PYS
) || fail "could not read $RESULTS/checkpoints_val.json -- refusing to prune
  without the scores that justify it"
[ -n "$SCORES" ] || fail "empty score map from $RESULTS/checkpoints_val.json --
  refusing to prune without the scores that justify it"
$PY scripts/prune_checkpoints.py --run "$RUN" \
  --scores-json "$SCORES" \
  --keep-best 2 --keep-last 0 $APPLY --strip-optimizer 2>&1 | tail -30

if [ -n "$APPLY" ]; then
  # HuggingFace writes a final copy of the weights at the run root. For E8 and
  # E9 it was sha256-identical to the last checkpoint; verify rather than
  # assume, because it was NOT for rig18v2-usonly-finetune, whose root copy is
  # the final step while the kept checkpoint is step 2000.
  echo
  echo "### 5. run-root weight copy"
  $PY - <<PY
import glob, hashlib, os
from pathlib import Path
run = Path("$RUN")
roots = sorted(run.glob("model-*.safetensors"))
if not roots:
    print("  none present")
else:
    ckpts = sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest()
    for c in ckpts:
        pairs = [(r, c / r.name) for r in roots if (c / r.name).exists()]
        if pairs and all(sha(a) == sha(b) for a, b in pairs):
            size = sum(r.stat().st_size for r in roots) / 2**30
            print(f"  root copy is byte-identical to {c.name}: {size:.1f} GB redundant")
            print(f"  delete with:  rm {run}/model-*.safetensors {run}/model.safetensors.index.json")
            break
    else:
        print("  root copy does NOT match any surviving checkpoint -- it is a")
        print("  distinct model. Score it before deciding.")
PY
fi

echo
echo "### free: $(df -h . | tail -1 | awk '{print $4}')"
echo "V1_CHAIN_COMPLETE"
