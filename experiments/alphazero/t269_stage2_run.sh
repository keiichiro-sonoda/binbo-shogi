#!/usr/bin/env bash
# Task 269 stage 2's training (reports/task269_progress_buckets.md section 5): the control s1, the 8 stacks s2 and the
# control s2 bases with their finishes, one after another, each exported through the 0cp gate on the pb8 engine.
# Started ahead of stage 1's reading because the GPU is idle; stopped by PID and left unused if stage 1 reads STOP.
#   Before launching: `t269_progress.py make-ctl` (the control progress file) and `t269_progress.py selftest`.
#   The trainer runs on CPU 12-15 at nice 19. A relaunch resumes from the checkpoint and skips finished arms.
#   After a forced stop: remove what the dead run left under $DATA_ROOT/work/stream_scratch/ before relaunching.
# Launch: scripts/detached.sh t269s2 bash experiments/alphazero/t269_stage2_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T269S2_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T269S2_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t269_progress.py train2 || exit 2
echo "=== T269S2_LOCAL_DONE $(date '+%F %T')"
