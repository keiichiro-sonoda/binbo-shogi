#!/usr/bin/env bash
# Task 277: train one arm (base, finish, exports) on the GPU, then queue its games and reading on the Xeon queue.
#   scripts/detached.sh t277_run experiments/alphazero/t277_run.sh FU_s1
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
arm="${1:?arm}"
trap 'echo "T277_RUN_EXIT arm=$arm rc=$? $(date "+%F %T")"' EXIT
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t277_fused_check.py train "$arm" || exit $?
"$VENV_PY" experiments/alphazero/t277_fused_check.py enqueue "$arm"
