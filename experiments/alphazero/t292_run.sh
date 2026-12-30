#!/usr/bin/env bash
# Task 292: train Task 290's three kinds of base with two more seeds (s3, s4) on the GPU one after another (all rows
# x 3 epochs, one row per position x 5, |score| <= 3000 x 4), queue each arm's games as it is exported, then
# queue the reading of the twelve arms (reports/task292_thin_seeds.md).
#   scripts/detached.sh t292_run experiments/alphazero/t292_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T292_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T292_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t292_thin_seeds.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t292_thin_seeds.py start || exit $?
for arm in AL_s3 DD_s3 CT_s3 AL_s4 DD_s4 CT_s4; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t292_thin_seeds.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t292_thin_seeds.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t292_thin_seeds.py enqueue decide || exit $?
echo "T292_ALL_TRAINED $(date "+%F %T")"
