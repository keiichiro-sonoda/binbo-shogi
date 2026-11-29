#!/usr/bin/env bash
# Task 265: start t265_run.sh once the GPU is Task 265's (Codex 1st round: decide from Task 262's autostart's own records,
# not from a missing log). Task 262's autostart (logs/t262_autostart.log) writes "322 rc=N" after Task 260's verdict; on
# rc 0 it runs choose-base and, if that passes, `scripts/detached.sh t262 ...` (a "detached: tag=t262 ... log=<path>"
# line), then "autostart_rc=N". So:
#   - "322 rc=" not 0: Task 262 does not start; go on.
#   - "autostart_rc=" written with a "detached: tag=t262" line: wait for T262_RUN_EXIT in that run's log.
#   - "autostart_rc=" written without it (choose-base refused, e.g. Task 260 STRONGER): Task 262 is not running; go on.
#     (If Task 262 is launched by hand later, check T265_LOCAL_DONE first: reports/task265_tatara512.md §6.)
# Then 10 straight minutes with no GPU process. The runner itself waits for disk space (NEED_GB) and stops on a busy GPU.
# Launch: scripts/detached.sh t265_autostart bash experiments/alphazero/t265_autostart.sh
set -u
cd "$(dirname "$0")/../.."
D=$HOME/binbo-shogi-data
A=$D/logs/t262_autostart.log
trap 'echo "T265_AUTOSTART_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T265_AUTOSTART_WAIT $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
until grep -q '^322 rc=' "$A"; do sleep 120; done
rc=$(grep '^322 rc=' "$A" | tail -1 | sed -E 's/^322 rc=([0-9]+).*/\1/')
echo "Task 260 decide rc=$rc $(date '+%F %T')"
if [ "$rc" = 0 ]; then
  until grep -q '^autostart_rc=' "$A"; do sleep 60; done
  line=$(grep 'detached: tag=t262 ' "$A" | tail -1)
  if [ -n "$line" ]; then
    L=$(echo "$line" | sed -E 's/.* log=([^ ]+).*/\1/')
    echo "Task 262 started; waiting for T262_RUN_EXIT in $L"
    until grep -q 'T262_RUN_EXIT' "$L"; do sleep 120; done
    echo "Task 262's GPU part ended: $(grep 'T262_RUN_EXIT' "$L" | tail -1)"
  else
    echo "Task 262 did not start (choose-base refused); going on"
  fi
fi
free=0
while [ "$free" -lt 10 ]; do
  if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
echo "GPU is free $(date '+%F %T'); starting Task 265"
bash experiments/alphazero/t265_run.sh
