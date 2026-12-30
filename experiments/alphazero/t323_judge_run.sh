#!/usr/bin/env bash
# Task 323 section 3.1 (reports/task323_nofinish1536.md): the yardstick verdict of the adopted eval's base without its
# finish against the adopted eval on the Xeon queue (one job for both sides' 192 chunks and their fills, on the new sets
# cf885 .. cf890). The verdict (571) follows the games (the queue runs 570 then 571); its results file is opened only
# after the post-run check is committed (report section 9).
#   scripts/detached.sh t323_judge experiments/alphazero/t323_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T323J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t323_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T323J_ALL_QUEUED $(date "+%F %T")"
