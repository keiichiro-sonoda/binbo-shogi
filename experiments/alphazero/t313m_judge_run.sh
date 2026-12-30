#!/usr/bin/env bash
# Task 313 section 17 (reports/task313_sfnn_full.md): the same SFNN 1536 eval at 61,200 nodes (the 28-thread speed ratio 0.612) against the adopted
# eval at 100k on the Xeon queue (one job for the 192 chunks and their fills, then the description, no verdict word). The adopted side is Task 302's
# frame, not played again.
#   scripts/detached.sh t313m_judge experiments/alphazero/t313m_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T313M_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t313m_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T313M_ALL_QUEUED $(date "+%F %T")"
