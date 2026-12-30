#!/usr/bin/env bash
# Task 311: four bases (Suisho 5's values S5 and our own DL Suisho 15b relabel / 1.75 DK on the same rows; seeds s1, s2)
# on the GPU one after another, each arm's games queued as it is exported, then the reading (reports/task311_teacher_value.md).
# Stopped in between, the same command goes on: trained arms are skipped, a base in training resumes from its checkpoint.
#   scripts/detached.sh t311_run experiments/alphazero/t311_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T311_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T311_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t311_teacher_value.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t311_teacher_value.py start || exit $?
for arm in S5_s1 DK_s1 S5_s2 DK_s2; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t311_teacher_value.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t311_teacher_value.py enqueue "$arm" || exit $?
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t311_teacher_value.py enqueue decide || exit $?
echo "T311_ALL_TRAINED $(date "+%F %T")"
