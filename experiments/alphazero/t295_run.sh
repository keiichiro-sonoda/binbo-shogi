#!/usr/bin/env bash
# Task 295: train four bases on the public DL Suisho 15b data (two files; as they are and with the scores divided by
# 1.75; seeds s1, s2) on the GPU one after another, queue each arm's games as it is exported, then queue the reading
# of the sixteen arms (DF: DL's nets played at FV_SCALE 28, queued right after DL's games) (reports/task295_teacher_dl.md).
#   scripts/detached.sh t295_run experiments/alphazero/t295_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T295_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T295_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py start || exit $?
for arm in DL_s1 DK_s1 DL_s2 DK_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py enqueue "$arm" || exit $?
  case $arm in DL_*) taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py enqueue "DF_${arm#DL_}" || exit $?;; esac
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t295_teacher_dl.py enqueue decide || exit $?
echo "T295_ALL_TRAINED $(date "+%F %T")"
