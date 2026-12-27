#!/bin/bash
# Safe stop of the rice_master run before the computer is disconnected (written 2026-12-01).
# From 12:00 it waits for the ensemble to finish a category (saved in output/ensemble/cache/),
# then stops at once, so no work is lost. At 12:30 it stops anyway (losing at most the category in progress).
# Start:  nohup setsid bash ~/rice_pipeline/safe_stop_1230.sh > /dev/null 2>&1 &
# Log:    ~/rice_pipeline/logs/safe_stop.log      Cancel: pkill -f safe_stop_1230.sh
# Resume later (CPU only): bash ~/rice_pipeline/resume_cpu.sh
RP=$HOME/rice_pipeline
LOG=$RP/logs/safe_stop.log
CACHE=$RP/output/ensemble/cache
TODAY=$(date +%F)
WATCH_FROM=$(date -d "$TODAY 12:00" +%s)
DEADLINE=$(date -d "$TODAY 12:30" +%s)
say() { echo "[$(date '+%F %H:%M:%S')] $*" >> "$LOG"; }
running() { pgrep -f 'bash rice_master.sh' > /dev/null; }

say "armed: watch from 12:00, hard stop at 12:30 (pid $$)"
[ "$(date +%s)" -ge "$DEADLINE" ] && { say "it is already past 12:30: stopping now"; }
while [ "$(date +%s)" -lt "$WATCH_FROM" ]; do
  running || { say "no run is going any more: nothing to stop"; exit 0; }
  sleep 60
done
mark=$(mktemp); touch "$mark"
say "12:00 window open: stopping right after the next category is saved, or at 12:30"
why="12:30 deadline"
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  running || { say "no run is going any more: nothing to stop"; rm -f "$mark"; exit 0; }
  new=$(find "$CACHE" -name '*.pkl' -newer "$mark" 2>/dev/null | head -1)
  if [ -n "$new" ]; then
    sleep 30                                    # let the file be written completely
    why="category saved: $(basename "$new")"
    break
  fi
  sleep 20
done
rm -f "$mark"
say "stopping ($why)"
cd "$RP" && bash rice_master.sh stop >> "$LOG" 2>&1
for i in $(seq 1 12); do                        # up to 2 min for every process to end
  pgrep -f 'rice_master.sh|rice_ensemble.py|rice_layer2.py|rice_final.py|rice_omics_check.py|rice_figures.R|rice_examples_excel.py|rice_source_data.py' > /dev/null || break
  sleep 10
done
left=$(pgrep -f 'rice_master.sh|rice_ensemble.py|rice_layer2.py|rice_final.py|rice_omics_check.py|rice_figures.R|rice_examples_excel.py|rice_source_data.py')
if [ -n "$left" ]; then say "still running after 2 min, killing: $left"; kill -KILL $left 2>/dev/null; fi
sync
say "stopped. Finished categories: $(find "$CACHE" -name '*.pkl' -newer "$RP/logs/2_contribution.log" | wc -l) of 76 from this run. Safe to disconnect."
cat "$RP/master_status.txt" >> "$LOG"
