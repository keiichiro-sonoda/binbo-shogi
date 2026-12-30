#!/usr/bin/env bash
# Task 315 sections 3.1 and 3.2 (reports/task315_full512.md): the yardstick verdicts of the HalfKP 512 eval on the whole
# self-relabelled data (main: against the adopted eval, both played on cf859 .. cf870; shape: Task 313's eval minus
# this one) on the Xeon queue (one job for the 384 chunks and their fills, then the verdicts). A copy of
# t313cf_confirm_run.sh (names changed).
#   scripts/detached.sh t315_judge experiments/alphazero/t315_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T315J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 16-27 nice -n 19 "$VENV_PY" experiments/alphazero/t315_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T315J_ALL_QUEUED $(date "+%F %T")"
