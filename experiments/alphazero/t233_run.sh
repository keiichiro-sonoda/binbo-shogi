#!/usr/bin/env bash
# Task 233 (reports/task233_wide_new_data.md): chunks 16-31 from the Xeon -> base + finish on the GPU -> the judge job
# into the Xeon queue (it runs after Task 232's job). Every step skips what exists, so a relaunch resumes.
#   fetch: E-cores, nice 19, in a memory-capped scope (41 GB through the page cache would push the desktop into swap)
#   train: the trainer on CPU 12-15 at nice 19 (as Task 223; pin_trainer.sh puts it there too)
# Launch: scripts/detached.sh t233 bash experiments/alphazero/t233_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T233_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T233_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
systemd-run --user --scope -q -p MemoryHigh=1G -p MemoryMax=2G taskset -c 16-27 nice -n 19 ionice -c3 \
  "$VENV_PY" -B experiments/alphazero/t233_wide_new.py fetch || exit 1
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t233_wide_new.py train || exit 2
"$VENV_PY" -B experiments/alphazero/t233_wide_new.py enqueue || exit 3
echo "=== T233_LOCAL_DONE $(date '+%F %T')"
