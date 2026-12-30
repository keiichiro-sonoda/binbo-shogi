#!/usr/bin/env bash
# Task 323 section 3.2 (reports/task323_nofinish1536.md): the confirmation before adoption (cf884, three yardsticks) of
# the adopted eval's base without its finish against the adopted eval on the Xeon queue (one job for the 24 chunks and
# their fills, then the verdict). The adopted side is Task 318's cf884, not played again. The verdict (575) follows the
# games (the queue runs 574 then 575); its results file is opened only after the post-run check is committed.
# A copy of t313cf_confirm_run.sh / t323_judge_run.sh (names changed; CPUs 4-11).
#   scripts/detached.sh t323cf_confirm experiments/alphazero/t323cf_confirm_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T323CF_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 4-11 nice -n 19 "$VENV_PY" experiments/alphazero/t323cf_confirm.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T323CF_ALL_QUEUED $(date "+%F %T")"
