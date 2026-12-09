#!/usr/bin/env bash
# One-screen disk view for the usv12 training. Live:  watch -n 5 ./scripts/disk_status.sh
cd "$(dirname "$0")/.."
echo "== NVMe:  $(df -h --output=avail,size,pcent . | tail -1 | awk '{print $1" free of "$2" ("$3" used)"}')"
SSD="/media/user/Extreme SSD"
mountpoint -q "$SSD" && echo "== SSD:   $(df -h --output=avail,size,pcent "$SSD" | tail -1 | awk '{print $1" free of "$2" ("$3" used)"}')"
echo; echo "== runs (-> = moved to SSD)"
for d in runs/usv12_*/ runs/prelim_*/ runs/bif_lang_np_*/ runs/bif2_*/; do
  d=${d%/}; [ -e "$d" ] || continue
  tag=""; [ -L "$d" ] && tag=" -> SSD"; [ -f "$d/QUEUE_DONE" ] && tag="$tag [done]"
  printf "  %-14s %6s%s\n" "$(basename "$d")" "$(du -shL "$d" 2>/dev/null | cut -f1)" "$tag"
  for c in "$d"/checkpoint-*; do [ -d "$c" ] && printf "      %-18s %6s\n" "$(basename "$c")" "$(du -sh "$c" | cut -f1)"; done
done
echo; echo "== training: $(tr '\r' '\n' < ${QLOG:-runs/bif2_queue.log} 2>/dev/null | grep -E '/10000 \[' | tail -1 | sed 's/^ *//' | cut -c1-70)"
echo; echo "== disk guard (last 5)"; tail -5 runs/usv12_disk.log 2>/dev/null | sed 's/^/  /'
