#!/usr/bin/env bash
# Task 324 stage (c), section 9.4 (reports/task324_half_state1536.md): the verdict of the half-precision eight-epoch base
# on the Xeon queue: one games job (the candidate's 96 chunks on cf885 .. cf890 and their fills; the base = Task 323's
# files, read only) then its decide. Queue it only after t324_c_run.sh printed T324C_EXPORTED and a T324C_LOSS label
# other than C_INCOMPLETE / C_STOP_CLIP / C_STOP_NONFINITE, and after adding t324c_ to work/monitor/sealed_prefixes.txt.
# The results file is opened only after the post-run check of the report is committed.
#   scripts/detached.sh t324c_judge experiments/alphazero/t324_c_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T324CJ_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t324_c_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T324CJ_ALL_QUEUED $(date "+%F %T")"
