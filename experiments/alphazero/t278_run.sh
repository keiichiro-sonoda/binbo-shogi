#!/usr/bin/env bash
# Task 278: train Task 277's FU_s2 arm on the GPU (Task 277's code), then queue its games and Task 278's reading.
#   scripts/detached.sh t278_run experiments/alphazero/t278_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T278_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
"$VENV_PY" experiments/alphazero/t278_fused_second.py selftest || exit $?
T278_REGISTERED=1 taskset -c 12-15 "$VENV_PY" experiments/alphazero/t277_fused_check.py train FU_s2 || exit $?
"$VENV_PY" experiments/alphazero/t278_fused_second.py enqueue
