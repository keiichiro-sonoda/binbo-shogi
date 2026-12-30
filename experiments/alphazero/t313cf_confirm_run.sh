#!/usr/bin/env bash
# Task 313 section 3.3 (reports/task313_sfnn_full.md): the confirmation before adoption (cf858, three yardsticks) of the
# SFNN 1536 eval against the adopted eval on the Xeon queue (one job for the 24 chunks and their fills, then the
# verdict). The adopted side is Task 302's cf858, not played again. A copy of t313_judge_run.sh (names changed; CPUs 16-27, as 12-15 is the GPU training's).
#   scripts/detached.sh t313cf_confirm experiments/alphazero/t313cf_confirm_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T313CF_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 16-27 nice -n 19 "$VENV_PY" experiments/alphazero/t313cf_confirm.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T313CF_ALL_QUEUED $(date "+%F %T")"
