#!/usr/bin/env bash
# Task 314 (reports/task314_deep1536.md): Task 309's SFNN 1536 nets against Task 295's DK nets (same seed) in direct
# games, both sides at 100k and at 400k nodes, on the frame's 24 opening seeds, on the Xeon queue (one job, then pieces
# for SPRT-stopped chunks); then the reading (a description).
#   scripts/detached.sh t314_run experiments/alphazero/t314_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T314_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t314_deep.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do   # the 96 chunks and their pieces, then the reading
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T314_ALL_QUEUED $(date "+%F %T")"
