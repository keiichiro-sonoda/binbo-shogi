#!/usr/bin/env bash
# Task 247 (reports/task247_factorial.md): chunks 0-31 hashed -> every base and finish on the GPU; each cell's judge
# goes into the Xeon queue as soon as its two arms exist, the decide job after the last. Every step skips what exists,
# so a relaunch resumes (the trainer resumes from its 10-minute checkpoint).
#   verify: E-cores, nice 19, in a memory-capped scope (82 GB through the page cache would push the desktop into swap)
#   train: the trainer on CPU 12-15 at nice 19 (as Task 242)
# Launch: scripts/detached.sh t247 bash experiments/alphazero/t247_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T247_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T247_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
systemd-run --user --scope -q -p MemoryHigh=1G -p MemoryMax=2G taskset -c 16-27 nice -n 19 ionice -c3 \
  "$VENV_PY" -B experiments/alphazero/t247_factorial.py verify || exit 1
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t247_factorial.py train || exit 2
echo "=== T247_LOCAL_DONE $(date '+%F %T')"
