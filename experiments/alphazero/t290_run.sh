#!/usr/bin/env bash
# Task 290: train the six arms on the GPU one after another (all rows x 3 epochs, one row per position x 5,
# |score| <= 3000 x 4; two seeds each), queue each arm's games as it is exported, then queue the reading (reports/task290_thin_data.md).
#   scripts/detached.sh t290_run experiments/alphazero/t290_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T290_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T290_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t290_thin_data.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t290_thin_data.py start || exit $?
for arm in AL_s1 DD_s1 CT_s1 AL_s2 DD_s2 CT_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t290_thin_data.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t290_thin_data.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t290_thin_data.py enqueue decide || exit $?
echo "T290_ALL_TRAINED $(date "+%F %T")"
