#!/bin/bash
# Task 279 (reports/task279_four_epochs_fast.md): selftest, the Xeon prep job (the two reference evals on the twelve
# sets), then base + finish on the fast trainer path, pinned to CPU 12-15. train enqueues the xeon and decide jobs.
#   scripts/detached.sh t279_run experiments/alphazero/t279_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T279_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t279_four_epochs_fast.py selftest
"$VENV_PY" experiments/alphazero/t279_four_epochs_fast.py enqueue-prep
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t279_four_epochs_fast.py train
