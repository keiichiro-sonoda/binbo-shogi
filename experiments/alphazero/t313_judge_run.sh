#!/usr/bin/env bash
# Task 313 section 3.1 (reports/task313_sfnn_full.md): the yardstick verdict of the SFNN 1536 eval against the adopted
# eval on the Xeon queue (one job for the 192 chunks and their fills, then the verdict). The adopted side is Task 302's
# frame, not played again.
#   scripts/detached.sh t313_judge experiments/alphazero/t313_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T313J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t313_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T313J_ALL_QUEUED $(date "+%F %T")"
