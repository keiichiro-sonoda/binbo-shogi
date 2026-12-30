#!/usr/bin/env bash
# Task 327 (reports/task327_all_rows.md, section 3): the verdict of the base on all the rows (the same updates)
# on the Xeon queue: one games job (the candidate's 96 chunks on cf885 .. cf890 and their fills; the base = Task 323's
# files, read only) then its decide. Queue it only after t327_run.sh printed T327_TRAIN_DONE (and T327_RUN_EXIT rc=0),
# after 597 ended with 0 and work/task327/judge/AFTER_596_OK was put by hand after its post-run check (or
# work/task327/judge/NO_596 when 596 / 597 will not run), and after adding t327_ to work/monitor/sealed_prefixes.txt.
# The results file is opened only after the post-run check of the report is committed.
#   scripts/detached.sh t327_judge experiments/alphazero/t327_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T327J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t327_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T327J_ALL_QUEUED $(date "+%F %T")"
