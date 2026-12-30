#!/bin/bash
# Task 282 (reports/task282_all_data_two_epochs.md): selftest, the Xeon prep job (the adopted eval on the twelve
# sets; it waits in the queue behind Task 281's jobs), then base + finish on the fast trainer path, pinned to CPU 12-15.
# train enqueues the xeon and decide jobs.
#   scripts/detached.sh t282_run experiments/alphazero/t282_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T282_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t282_all_data.py selftest
"$VENV_PY" experiments/alphazero/t282_all_data.py enqueue-prep
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t282_all_data.py train
