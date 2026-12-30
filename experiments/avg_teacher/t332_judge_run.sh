#!/usr/bin/env bash
# A copy for the public repository of the tool that was run (it runs the copy beside it).
# Task 332 (reports/task332_avg1536_scratch.md, section 3): the games of one size's two arms (dk, av: 96 chunks each on
# cf885 .. cf890 and their fills; the adopted eval's side = Task 323's files, read only), on the Xeon queue:
# size 4: 6320 (dk's games), 6321 (av's games); size 8: 6380, 6381. decide is NOT queued: it is run by hand, once,
# after the post-run check is committed and work/task332/s<size>/judge/INSPECTED is put (size 8's decide also makes the
# combined reading, so size 4's decide comes first).
# Queue it only after t332_run.sh SIZE printed T332_TRAIN_DONE size=SIZE (and T332_RUN_EXIT size=SIZE rc=0), and after t332_ is in
# work/monitor/sealed_prefixes.txt.
#   scripts/detached.sh t332_judge4 experiments/avg_teacher/t332_judge_run.sh 4
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
S="${1:-}"
case "$S" in 4|8) ;; *) echo "T332J_USAGE t332_judge_run.sh 4|8"; exit 2 ;; esac
trap 'echo "T332J_RUN_EXIT size=$S rc=$? $(date "+%F %T")"' EXIT
grep -qx 't332_' "$DATA_ROOT/work/monitor/sealed_prefixes.txt" || { echo "T332J_NOT_SEALED add t332_ to work/monitor/sealed_prefixes.txt first"; exit 2; }
R=(taskset -c 12-15 nice -n 19 "$VENV_PY" experiments/avg_teacher/t332_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" "$S" start || exit $?
for job in games_dk games_av; do
  "${R[@]}" "$S" enqueue "$job" || exit $?
done
echo "T332J_ALL_QUEUED size=$S $(date "+%F %T")"
