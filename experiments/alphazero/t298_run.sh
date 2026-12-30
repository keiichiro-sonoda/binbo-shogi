#!/usr/bin/env bash
# Task 298: train two bases on a random part of Task 295's DK rows (367,712,500 rows, E8), seeds s1, s2, eight epochs,
# on the GPU one after another; queue each arm's games as it is exported, then queue the reading
# (reports/task298_epochs.md). A base is not started after LATEST_START (16:50:00, a fixed limit for the day of the run;
# exit 4, T298_DEFER). T298_NO_LATEST=1 overrides it (a trained arm is not trained again).
#   scripts/detached.sh t298_run experiments/alphazero/t298_run.sh
#   T298_NO_LATEST=1 scripts/detached.sh t298_run experiments/alphazero/t298_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T298_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T298_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t298_epochs.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t298_epochs.py start || exit $?
for arm in E8_s1 E8_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t298_epochs.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t298_epochs.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t298_epochs.py enqueue decide || exit $?
echo "T298_ALL_TRAINED $(date "+%F %T")"
