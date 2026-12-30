#!/usr/bin/env bash
# Task 242 (reports/task242_wide_c0-31.md): chunks 2-15 from the Xeon to the external drive -> base + finish on the GPU
# -> the judge job into the Xeon queue. Every step skips what exists, so a relaunch resumes.
#   fetch: E-cores, nice 19, in a memory-capped scope (36 GB through the page cache would push the desktop into swap)
#   train: the trainer on CPU 12-15 at nice 19 (as Task 233)
# Launch: scripts/detached.sh t242 bash experiments/alphazero/t242_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T242_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T242_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
systemd-run --user --scope -q -p MemoryHigh=1G -p MemoryMax=2G taskset -c 16-27 nice -n 19 ionice -c3 \
  "$VENV_PY" -B experiments/alphazero/t242_wide_c32.py fetch || exit 1
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t242_wide_c32.py train || exit 2
"$VENV_PY" -B experiments/alphazero/t242_wide_c32.py enqueue || exit 3
echo "=== T242_LOCAL_DONE $(date '+%F %T')"
