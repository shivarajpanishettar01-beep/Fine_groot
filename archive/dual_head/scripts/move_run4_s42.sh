#!/usr/bin/env bash
# After post_run4.sh logs POST_RUN4_COMPLETE (all exports read their checkpoints), move runs/prelim_bif_lang_B1_s42
# (trained on the NVMe) to the SSD and leave a symlink. Copies, checks names and sizes, then deletes.
set -uo pipefail
cd "$(dirname "$0")/.."
DST="/media/user/Extreme SSD/sonata-groot-runs"; n=prelim_bif_lang_B1_s42
until grep -q "POST_RUN4_COMPLETE" runs/run4_post.log; do sleep 120; done
[ -L runs/$n ] && { echo "already a link"; exit 0; }
cp -r runs/$n "$DST/$n" || { echo "MOVE_FAIL copy"; exit 1; }
a=$(cd runs/$n && find . -type f -printf '%P %s\n' | sort | md5sum); b=$(cd "$DST/$n" && find . -type f -printf '%P %s\n' | sort | md5sum)
[ "$a" = "$b" ] || { echo "MOVE_FAIL mismatch"; exit 2; }
rm -rf runs/$n && ln -s "$DST/$n" runs/$n
echo "$(date -Is) moved runs/$n -> $DST/$n (after exports)" | tee -a runs/usv12_disk.log
echo "MOVE_DONE"
