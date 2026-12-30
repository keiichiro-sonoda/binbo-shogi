#!/usr/bin/env bash
# Task 322 section 3.1 (reports/task322_resume1536.md): the yardstick verdict of the resumed SFNN 1536 eval against the
# adopted eval on the Xeon queue (one job for the 192 chunks and their fills). The adopted side is Task 318's frame
# stage, not played again. The verdict (561) follows the games (the queue runs 560 then 561); its results file is
# opened only after the post-run check is committed (report section 10).
#   scripts/detached.sh t322_judge experiments/alphazero/t322_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T322J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t322_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T322J_ALL_QUEUED $(date "+%F %T")"
