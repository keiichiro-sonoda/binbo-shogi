#!/bin/bash
# Task 283 (reports/task283_all_data_four_epochs.md): selftest, the local preflight, the Xeon prep job (the adopted
# eval and Task 282's eval on the twelve new sets; it waits in the queue behind Task 282's jobs), then base + finish
# on the fast trainer path, pinned to CPU 12-15. train enqueues the xeon and decide jobs.
#   scripts/detached.sh t283_run experiments/alphazero/t283_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T283_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t283_all_data_x4.py selftest
"$VENV_PY" experiments/alphazero/t283_all_data_x4.py preflight --local
"$VENV_PY" experiments/alphazero/t283_all_data_x4.py enqueue-prep
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t283_all_data_x4.py train
