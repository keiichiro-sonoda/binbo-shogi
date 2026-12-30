#!/usr/bin/env bash
# Task 297: train two bases on half and half of Task 293's BT rows (the current data de-duplicated and cut at 3000) and
# Task 295's DK rows (MX), seeds s1, s2, 4 epochs, on the GPU one after another; queue each arm's games as it is exported,
# then queue the reading (reports/task297_mix.md). A base is not started after LATEST_START (15:50:00, a fixed
# limit for the day of the run; exit 4, T297_DEFER). T297_NO_LATEST=1 overrides it (a trained arm is not trained again).
#   scripts/detached.sh t297_run experiments/alphazero/t297_run.sh
#   T297_NO_LATEST=1 scripts/detached.sh t297_run experiments/alphazero/t297_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T297_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T297_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t297_mix.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t297_mix.py start || exit $?
for arm in MX_s1 MX_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t297_mix.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t297_mix.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t297_mix.py enqueue decide || exit $?
echo "T297_ALL_TRAINED $(date "+%F %T")"
