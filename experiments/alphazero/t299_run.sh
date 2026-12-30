#!/bin/bash
# Task 299 (reports/task299_dl_full.md): selftest, the local preflight, the eight DK files' checks, the Xeon prep job
# (the adopted eval on the twelve new sets; queue job 470, which waits behind whatever is already pending with a
# smaller number), then base (the eight DK files, eight epochs) + finish on the fast trainer path, pinned to CPU
# 12-15. train enqueues the xeon and decide jobs (471, 472).
#   scripts/detached.sh t299_run experiments/alphazero/t299_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T299_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
taskset -c 4-11,16-27 "$VENV_PY" experiments/alphazero/t299_dl_full.py selftest
taskset -c 4-11,16-27 "$VENV_PY" experiments/alphazero/t299_dl_full.py preflight --local
# the eight DK files are this task's data (their records, and once their sha256 read back, about eight minutes)
# BEFORE the reference arm is queued: a wrong file stops here, with no Xeon games played for nothing
taskset -c 4-11,16-27 "$VENV_PY" experiments/alphazero/t299_dl_full.py data
taskset -c 4-11,16-27 "$VENV_PY" experiments/alphazero/t299_dl_full.py enqueue-prep
# A watcher that only reports: a non-finite loss in the trainer's log writes one line here and a flag file. It stops
# nothing (the report's section 6: stop the trainer by PID and look into it).
log="$LOGS_DIR/$("$VENV_PY" experiments/alphazero/t299_dl_full.py names | head -1).log"
flag="$DATA_ROOT/work/task299/NONFINITE"
mkdir -p "$DATA_ROOT/work/task299"
(
  while sleep 600; do
    if grep -q -i 'loss=nan\|loss=inf\|loss=-inf' "$log" 2>/dev/null; then
      echo "T299_NONFINITE $(date "+%F %T") a non-finite loss in $log"
      touch "$flag"
      exit 0
    fi
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T299_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t299_dl_full.py train
