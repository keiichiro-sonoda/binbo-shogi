#!/usr/bin/env bash
# Task 326 section 3 (reports/task326_finish1536_retune.md): the verdict of one arm (s1 first; s2 only after s1's
# results file says GO_SEED2) on the Xeon queue: one games job (the candidate's 96 chunks on cf885 .. cf890 and their
# fills; the base = Task 323's files, read only) then its decide. The results file is opened only after the post-run
# check of the report is committed.
#   scripts/detached.sh t326_judge_s1 experiments/alphazero/t326_judge_run.sh s1
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
arm="${1:-}"
case "$arm" in s1|s2) ;; *) echo "T326J_RUN_USAGE give the arm: s1 or s2"; exit 2;; esac
trap 'echo "T326J_RUN_EXIT arm=$arm rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t326_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" "$arm" start || exit $?
for job in games decide; do
  "${R[@]}" "$arm" enqueue "$job" || exit $?
done
echo "T326J_ALL_QUEUED arm=$arm $(date "+%F %T")"
