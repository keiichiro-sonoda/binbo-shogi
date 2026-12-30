#!/bin/bash
# Task 285 (reports/task285_resume_from_weights.md): selftest, the local preflight, then the base (Task 282's base
# continued for two more epochs with the learning rate raised again) + finish on the fast trainer path, pinned to
# CPU 12-15. train enqueues the xeon and decide jobs (413, 414); no Xeon job is queued before the training ends.
#   scripts/detached.sh t285_run experiments/alphazero/t285_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T285_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t285_resume_x2p2.py selftest
"$VENV_PY" experiments/alphazero/t285_resume_x2p2.py preflight --local
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t285_resume_x2p2.py train
