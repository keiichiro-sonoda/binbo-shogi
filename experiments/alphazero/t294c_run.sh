#!/usr/bin/env bash
# Task 294's confirmation before adoption, played here (reports/task294_thin_full.md §10):
# selftest, then `run`: `local` (preflight, the 48 chunks on CPU 4-11 and 16-27, the fills) and `decide` once in
# the same process; decide's output (the verdict) goes to work/task294/t294c_decide.out, not to this log.
#   scripts/detached.sh t294c_run experiments/alphazero/t294c_run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T294C_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T294C_RUN_META $(date '+%F %T') HEAD=$(git rev-parse --short HEAD) ==="
"$VENV_PY" experiments/alphazero/t294_confirm.py selftest
"$VENV_PY" experiments/alphazero/t294_confirm.py run
