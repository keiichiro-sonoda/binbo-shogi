#!/usr/bin/env bash
# Task 258 (reports/task258_data4x_1ep.md): chunks 33-64 from the Xeon to the USB drive and all 64 chunks hashed ->
# the base (64 chunks x 1 epoch) and the finish on the GPU -> the Xeon queue jobs (answer after Task 257, decide).
# Every step skips what exists, so a relaunch resumes (the trainer resumes from its 10-minute checkpoint).
#   fetch: E-cores, nice 19, in a memory-capped scope (164 GB through the page cache would push the desktop into swap)
#   train: the trainer on CPU 12-15 at nice 19 (as Tasks 242 and 247)
# Launch: scripts/detached.sh t258 bash experiments/alphazero/t258_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T258_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T258_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
systemd-run --user --scope -q -p MemoryHigh=1G -p MemoryMax=2G taskset -c 16-27 nice -n 19 ionice -c3 \
  "$VENV_PY" -B experiments/alphazero/t258_data4x.py fetch || exit 1
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t258_data4x.py train || exit 2
echo "=== T258_LOCAL_DONE $(date '+%F %T')"
