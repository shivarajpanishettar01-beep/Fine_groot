#!/usr/bin/env bash
# rss27 RUN4 finisher: watchdog for the Run 2 queue/exports, then Run 1 analysis, Run 2 scoring, report + bundle.
#   setsid nohup ./scripts/run4_finish.sh > runs/run4_finish.log 2>&1 &
# Waits on log markers (not on its own pgrep pattern). Every step logs a === marker.
set -uo pipefail
cd "$(dirname "$0")/.."
SG="$(pwd)"
RSS="/media/user/Extreme SSD/code/run4/rss27-intent-main"
export USINTENT_DATA="/media/user/Extreme SSD" PYTHONPATH="$RSS"
PYB="conda run --no-capture-output -n base python"
echo "=== run4_finish start $(date -Is)"
restarts_q=0; restarts_p=0; run1_done=0
while :; do
  # Run 1 as soon as the features exist (CPU only, 12 workers so training keeps its dataloader cores)
  if [ $run1_done = 0 ] && grep -q "VIEW_FEATURES_COMPLETE" runs/run4_view.log; then
    F=()
    for n in base bif_B1_s42 bif_B1_s43 bif_B1_s44; do
      f="$RSS/results/view_head_vla/features/$n.npz"
      [ -f "$f" ] && { [ $n = base ] && F+=(--features "base=$f") || F+=(--features "ft_${n##*_}=$f"); } || echo "MISSING features $n"
    done
    echo "=== RUN1_START $(date -Is)"
    (cd "$RSS" && $PYB scripts/run_view_head_vla.py --dataset us_vein2_openh_submit "${F[@]}" --jobs 12) > runs/run4_run1.log 2>&1
    echo "=== RUN1_EXIT $? $(date -Is)"; run1_done=1
  fi
  if grep -q "POST_RUN4_COMPLETE" runs/run4_post.log; then break; fi
  # watchdog: restart the queue / exporter if they died before finishing (each is restartable)
  if ! grep -q "QUEUE_COMPLETE" runs/run4_queue.log && ! pgrep -f "queue_run4[.]sh" >/dev/null; then
    if [ $restarts_q -lt 2 ]; then restarts_q=$((restarts_q+1)); echo "=== WATCHDOG restart queue ($restarts_q) $(date -Is)"
      tail -5 runs/run4_queue.log; Q=scripts/queue_run4; setsid nohup ./$Q.sh >> runs/run4_queue.log 2>&1 < /dev/null &
    fi
  fi
  if ! pgrep -f "post_run4[.]sh" >/dev/null; then
    if [ $restarts_p -lt 2 ]; then restarts_p=$((restarts_p+1)); echo "=== WATCHDOG restart exporter ($restarts_p) $(date -Is)"
      S=scripts/post_run4; setsid nohup ./$S.sh >> runs/run4_post.log 2>&1 < /dev/null &
    fi
  fi
  sleep 300
done
until [ $run1_done = 1 ] || grep -q "VIEW_FEATURES_COMPLETE" runs/run4_view.log; do sleep 120; done
if [ $run1_done = 0 ]; then echo "Run 1 not yet run; it runs in the report step"; fi

echo "=== RUN2_SCORE_START $(date -Is)"
ARGS=(); EV=()
for s in 42 43 44; do P=prelim_bif_lang_B1_s$s
  if [ -f "runs/export/$P.npz" ]; then
    ARGS+=(--export "s$s=$SG/runs/export/$P.npz" --roundtrip "s$s=$SG/runs/export/$P-roundtrip" --eval "s$s=$SG/runs/eval/$P-final")
    EV+=(--eval-dir "s$s=$SG/runs/eval/$P-final")
  else echo "MISSING export for $P"; fi
done
(cd "$RSS" && $PYB scripts/run_policy_hazard.py --label biflang --session vein_2/session_20261125 \
   --sessions-root "$USINTENT_DATA/us_teleop" --dataset "$USINTENT_DATA/lerobot/us_teleop_bif_lang" "${ARGS[@]}" \
   --twist-topic /teleop/twist --pose-topic /robot/tcp_pose --wrench-topic /robot/wrench \
   --cache-dir results/hold_extraction_ws/cache) > runs/run4_run2.log 2>&1
echo "=== RUN2_HAZARD_EXIT $? $(date -Is)"
(cd "$RSS" && $PYB scripts/make_vla_more_data.py --b1 results/policy_hazard/policy_hazard_bif/policy_hazard_bif.json \
   --new results/policy_hazard/biflang/policy_hazard_biflang.json --new-label biflang "${EV[@]}") >> runs/run4_run2.log 2>&1
echo "=== RUN2_SUMMARY_EXIT $? $(date -Is)"
if [ $run1_done = 0 ]; then
  echo "=== RUN1_START $(date -Is)"
  (cd "$RSS" && $PYB scripts/run_view_head_vla.py --dataset us_vein2_openh_submit \
     $(for n in base bif_B1_s42 bif_B1_s43 bif_B1_s44; do f="$RSS/results/view_head_vla/features/$n.npz"; [ -f "$f" ] && { [ $n = base ] && echo "--features base=$f" || echo "--features ft_${n##*_}=$f"; }; done) --jobs 24) > runs/run4_run1.log 2>&1
  echo "=== RUN1_EXIT $? $(date -Is)"
fi
echo "=== REPORT_START $(date -Is)"
(cd "$RSS" && $PYB scripts/make_workstation_run4.py --sonata "$SG") > runs/run4_report.log 2>&1
echo "=== REPORT_EXIT $? $(date -Is)"
echo "=== RUN4_FINISH_COMPLETE $(date -Is)"
