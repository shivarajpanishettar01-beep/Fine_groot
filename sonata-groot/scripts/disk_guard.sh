#!/usr/bin/env bash
# Disk guard for the usv12 training queue. Token-free; logs to runs/usv12_disk.log.
#
#   setsid nohup ./scripts/disk_guard.sh > /dev/null 2>&1 &
#
# Every 15 s it records free space and flags checkpoint saves as they happen. When space
# runs low it acts in tiers, and it NEVER deletes the only copy of anything:
#
#   free < MOVE_GB  (60): move the oldest FINISHED run (has QUEUE_DONE, already scored) to
#                         the Extreme SSD, verify every file byte-for-byte, then replace the
#                         NVMe copy with a symlink -- paths keep working, nothing is lost.
#   free < PAUSE_GB (25): pause training (SIGSTOP) so a checkpoint write cannot fill the
#                         disk; resume (SIGCONT) automatically once free >= RESUME_GB (35).
#
# Lines starting "GUARD:" are actions; watch_usv12.sh wakes Claude on them.
cd "$(dirname "$0")/.."
LOG=runs/usv12_disk.log
SSD="/media/user/Extreme SSD"
DEST="$SSD/sonata-groot-runs"
MOVE_GB="${MOVE_GB:-60}"; PAUSE_GB="${PAUSE_GB:-25}"; RESUME_GB="${RESUME_GB:-35}"
paused=0; declare -A seen

free_gb() { df --output=avail -BG . | tail -1 | tr -dc 0-9; }
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trainer_pids() { pgrep -f "gr00t/experiment/launch_train.py|scripts/run_train.py" ; }

move_oldest_done() {
  mountpoint -q "$SSD" || { log "GUARD: low space but the Extreme SSD is not mounted; cannot move"; return 1; }
  # Two drives share the label "Extreme SSD"; whichever is plugged in first gets this path.
  # Only the data SSD already has sonata-groot-runs/, so never create it here (2026-12-07).
  [ -d "$DEST" ] || { log "GUARD: $DEST does not exist -- the drive at $SSD is not the data SSD; cannot move"; return 1; }
  for d in $(ls -dtr runs/usv12_*/ runs/prelim_*/ runs/bif_lang_np_*/ runs/bif2_*/ 2>/dev/null); do
    d=${d%/}
    [ -L "$d" ] && continue                      # already moved
    [ -f "$d/QUEUE_DONE" ] || continue           # only finished + scored runs
    name=$(basename "$d")
    log "GUARD: moving $name ($(du -sh "$d" | cut -f1)) to SSD"
    rsync -a "$d/" "$DEST/$name/" || { log "GUARD: rsync failed for $name; left in place"; return 1; }
    if diff -rq "$d" "$DEST/$name" >/dev/null; then
      rm -rf "$d" && ln -s "$DEST/$name" "$d"
      log "GUARD: moved $name -> $DEST/$name (verified, symlinked); free now $(free_gb) GB"
      return 0
    fi
    log "GUARD: verify FAILED for $name; NVMe copy kept"; return 1
  done
  return 1
}

log "guard start: move<${MOVE_GB} pause<${PAUSE_GB} resume>=${RESUME_GB} GB, free $(free_gb) GB"
n=0
while pgrep -f "queue_(usv12|prelim)[.]sh" >/dev/null || [ "$paused" = 1 ]; do
  f=$(free_gb)
  # flag checkpoint saves (new checkpoint dir appearing) and record space around them
  for c in runs/usv12_*/checkpoint-* runs/prelim_*/checkpoint-*; do
    [ -d "$c" ] || continue
    if [ -z "${seen[$c]:-}" ]; then seen[$c]=1; log "save: $c appeared (free $f GB)"; fi
  done
  if [ "$f" -lt "$PAUSE_GB" ] && [ "$paused" = 0 ]; then
    move_oldest_done || true; f=$(free_gb)
    if [ "$f" -lt "$PAUSE_GB" ]; then
      for p in $(trainer_pids); do kill -STOP "$p" 2>/dev/null; done
      paused=1; log "GUARD: PAUSED training at ${f} GB free (nothing deleted). Free space to resume."
    fi
  elif [ "$paused" = 1 ] && [ "$f" -ge "$RESUME_GB" ]; then
    for p in $(trainer_pids); do kill -CONT "$p" 2>/dev/null; done
    paused=0; log "GUARD: RESUMED training at ${f} GB free"
  elif [ "$f" -lt "$MOVE_GB" ]; then
    move_oldest_done || true
  fi
  n=$((n+1)); [ $((n % 20)) -eq 0 ] && log "free ${f} GB"   # heartbeat every ~5 min
  sleep 15
done
log "guard exit (queue finished), free $(free_gb) GB"
