#!/bin/bash
# Task 287 (reports/task287_resume_four_plus_four.md): selftest, the local preflight, the Xeon prep job (the adopted
# eval and Task 283's four-epoch eval on the twelve new sets; queue job 419, which waits behind whatever is already
# pending with a smaller number), then base (four more epochs from Task 283's weights) + finish on the fast trainer path, pinned to
# CPU 12-15. train enqueues the xeon and decide jobs (420, 421).
#   scripts/detached.sh t287_run experiments/alphazero/t287_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T287_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t287_resume_x4p4.py selftest
"$VENV_PY" experiments/alphazero/t287_resume_x4p4.py preflight --local
# prep (419) is queued only behind Task 283's confirmation jobs (411, 412). If they are not in the queue yet, the
# training starts anyway (it does not need the Xeon); queue prep by hand once they are in
# (`$VENV_PY experiments/alphazero/t287_resume_x4p4.py enqueue-prep`), or `train` queues it when the training ends.
"$VENV_PY" experiments/alphazero/t287_resume_x4p4.py enqueue-prep ||
  echo "T287_PREP_NOT_QUEUED $(date "+%F %T") prep is not queued; the training starts without it (report section 6)"
# A watcher that only reports: a non-finite loss in the trainer's log writes one line here and a flag file. It stops
# nothing (the report's section 6: stop the trainer by PID and look into it).
log="$LOGS_DIR/task287_base_c0-124x4p4-rs.log"
flag="$DATA_ROOT/work/task287/NONFINITE"
mkdir -p "$DATA_ROOT/work/task287"
(
  while sleep 600; do
    if grep -q -i 'loss=nan\|loss=inf\|loss=-inf' "$log" 2>/dev/null; then
      echo "T287_NONFINITE $(date "+%F %T") a non-finite loss in $log"
      touch "$flag"
      exit 0
    fi
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T287_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t287_resume_x4p4.py train
