#!/usr/bin/env bash
# Task 296: train four bases on Task 295's DK rows with the rows whose raw DL score is above 3000 removed (CK) and with
# as many rows removed at random (RK), seeds s1, s2, 4 epochs, on the GPU one after another; queue each arm's games as
# it is exported, then queue the reading (reports/task296_dl_cut.md).
#   scripts/detached.sh t296_run experiments/alphazero/t296_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T296_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T296_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t296_dl_cut.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t296_dl_cut.py start || exit $?
for arm in CK_s1 RK_s1 CK_s2 RK_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t296_dl_cut.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t296_dl_cut.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t296_dl_cut.py enqueue decide || exit $?
echo "T296_ALL_TRAINED $(date "+%F %T")"
