#!/usr/bin/env bash
# Task 269 stage 1 (reports/task269_progress_buckets.md): the stacked base and its finish on the GPU, exports with the
# 0cp gate on the pb8 engine, then the Xeon queue jobs (350 answer, 351 decide).
#   Before launching: `t269_progress.py verify` (chunks 0-15 and the progress file hashed).
#   The trainer runs on CPU 12-15 at nice 19 (as Tasks 247, 258, 260 and 262). A relaunch resumes from the checkpoint.
#   After a forced stop (power, disk guard): remove what the dead run left under $DATA_ROOT/work/stream_scratch/
#   (up to about 2.4 GiB of decoded chunks; a resumed run makes a new directory) before relaunching.
# Launch: scripts/detached.sh t269 bash experiments/alphazero/t269_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T269_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T269_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t269_progress.py train || exit 2
echo "=== T269_LOCAL_DONE $(date '+%F %T')"
