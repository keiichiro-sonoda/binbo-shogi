#!/usr/bin/env bash
# Task 293: train two bases on both thinnings of Task 290 at once (one row per position and |score| <= 3000, 7
# epochs) on the GPU one after another, queue each arm's games as it is exported, then queue the reading of the
# fourteen arms (reports/task293_thin_both.md).
#   scripts/detached.sh t293_run experiments/alphazero/t293_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T293_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T293_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t293_thin_both.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t293_thin_both.py start || exit $?
for arm in BT_s1 BT_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t293_thin_both.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t293_thin_both.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t293_thin_both.py enqueue decide || exit $?
echo "T293_ALL_TRAINED $(date "+%F %T")"
