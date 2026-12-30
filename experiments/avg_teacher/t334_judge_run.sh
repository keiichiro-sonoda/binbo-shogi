#!/usr/bin/env bash
# A copy for the public repository of the tool that was run (it runs the copy beside it).
# Task 334 (reports/task334_avg_full.md, section 3): the verdict of the full-size run with the averaged values against the
# adopted eval on the Xeon queue: one games job (6400: the candidate's 96 chunks on cf885 .. cf890 and their fills; the
# base = Task 323's files, read only), then its decide (6401). A copy of t327_judge_run.sh. Queue it only after
# t334_run.sh printed T334_TRAIN_DONE (and T334_RUN_EXIT rc=0), its post-run check is committed, t334_ is in
# work/monitor/sealed_prefixes.txt, and work/task334/judge/XEON_OK is put by hand (no other games on the Xeon).
# The results file is opened only after the post-run check of the report (section 6) is committed.
#   scripts/detached.sh t334_judge experiments/avg_teacher/t334_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T334J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/avg_teacher/t334_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T334J_ALL_QUEUED $(date "+%F %T")"
