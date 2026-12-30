#!/bin/bash
# Task 294 (reports/task294_thin_full.md): selftest, the local preflight, the Xeon prep job (the adopted eval and
# Task 283's four-epoch eval on the twelve new sets; queue job 446, which waits behind whatever is already pending
# with a smaller number), then base (the thinned rows, Task 283's number of updates) + finish on the fast trainer
# path, pinned to CPU 12-15. train enqueues the xeon and decide jobs (447, 448).
#   scripts/detached.sh t294_run experiments/alphazero/t294_run.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T294_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
set -e
"$VENV_PY" experiments/alphazero/t294_thin_full.py selftest
"$VENV_PY" experiments/alphazero/t294_thin_full.py preflight --local
# the thin file is this task's data (its record, and once its sha256 read back, about ten minutes) BEFORE the
# reference arms are queued: a wrong file stops here, with no Xeon games played for nothing
"$VENV_PY" experiments/alphazero/t294_thin_full.py data
# prep (419) is queued only behind Task 283's confirmation jobs (411, 412). If they are not in the queue yet, the
# training starts anyway (it does not need the Xeon); queue prep by hand once they are in
# (`$VENV_PY experiments/alphazero/t294_thin_full.py enqueue-prep`), or `train` queues it when the training ends.
"$VENV_PY" experiments/alphazero/t294_thin_full.py enqueue-prep ||
  echo "T294_PREP_NOT_QUEUED $(date "+%F %T") prep is not queued; the training starts without it (report section 6)"
# A watcher that only reports: a non-finite loss in the trainer's log writes one line here and a flag file. It stops
# nothing (the report's section 6: stop the trainer by PID and look into it).
log="$LOGS_DIR/$("$VENV_PY" experiments/alphazero/t294_thin_full.py names | head -1).log"
flag="$DATA_ROOT/work/task294/NONFINITE"
mkdir -p "$DATA_ROOT/work/task294"
(
  while sleep 600; do
    if grep -q -i 'loss=nan\|loss=inf\|loss=-inf' "$log" 2>/dev/null; then
      echo "T294_NONFINITE $(date "+%F %T") a non-finite loss in $log"
      touch "$flag"
      exit 0
    fi
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T294_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t294_thin_full.py train
