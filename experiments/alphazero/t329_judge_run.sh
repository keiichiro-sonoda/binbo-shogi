#!/usr/bin/env bash
# Task 329 (reports/task329_cont_avg.md, section 3): the games of the two continued arms (dk, av: 96 chunks each on
# cf885 .. cf890 and their fills; the adopted eval's side = Task 323's files, read only) and the verdict, on the Xeon
# queue: 6290 (dk's games), 6291 (av's games), 6299 (decide). Queue it only after t329_run.sh printed T329_TRAIN_DONE
# (and T329_RUN_EXIT rc=0), and after adding t329_ to work/monitor/sealed_prefixes.txt.
# The results file is opened only after the post-run check of the report is committed.
#   scripts/detached.sh t329_judge experiments/alphazero/t329_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T329J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/alphazero/t329_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games_dk games_av decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T329J_ALL_QUEUED $(date "+%F %T")"
