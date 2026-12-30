#!/usr/bin/env bash
# A copy for the public repository of the tool that was run (it runs the copy beside it).
# Task 334 section 3.3 (reports/task334_avg_full.md): the confirmation (cf898, three yardsticks, both sides) on the Xeon
# queue: one games job (6402: the candidate's 24 chunks, the adopted eval's 24, their fills), then its decide (6403).
# Only after the verdict's record (STRONGER) and this tool are committed and reviewed, t334cf_ is in
# work/monitor/sealed_prefixes.txt, and work/task334/confirm/XEON_OK is put by hand. The results file is opened after the
# post-run check is committed. A copy of t323cf_confirm_run.sh (names; CPUs 12-15 as t334_judge_run.sh).
#   scripts/detached.sh t334cf_confirm experiments/avg_teacher/t334cf_confirm_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T334CF_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/avg_teacher/t334cf_confirm.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T334CF_ALL_QUEUED $(date "+%F %T")"
