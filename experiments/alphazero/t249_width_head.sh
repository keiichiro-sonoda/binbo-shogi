#!/usr/bin/env bash
# Task 249: t249_width_head.py を E コアで回す (事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。
# 起動: scripts/detached.sh t249_width_head bash experiments/alphazero/t249_width_head.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
trap 'echo "T249_WH_EXIT rc=$? $(date "+%F %T")"' EXIT
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 taskset -c 22-27 nice -n 19 "$VENV_PY" -B experiments/alphazero/t249_width_head.py
