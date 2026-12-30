#!/usr/bin/env bash
# Task 316 section 3.1 (reports/task316_half512.md): the data's worth d_data = Elo(Task 315's eval) - Elo(this eval) on
# the Xeon queue (one job for this eval's 192 chunks on Task 315's verdict's openings and their fills, then the
# reading against Task 315's candidate games, read as they are). A copy of t315_judge_run.sh (names changed; the light
# local work on CPU 0-3, as the main machine's 4-27 may be in a clock match). Run only after Task 315's verdict was
# opened and recorded (the tool checks its report's section 10) and after t316_ was added to sealed_prefixes.txt.
#   scripts/detached.sh t316_judge experiments/alphazero/t316_judge_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T316J_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 0-3 nice -n 19 "$VENV_PY" experiments/alphazero/t316_judge.py)
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
for job in games decide; do
  "${R[@]}" enqueue "$job" || exit $?
done
echo "T316J_ALL_QUEUED $(date "+%F %T")"
