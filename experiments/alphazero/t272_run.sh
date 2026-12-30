#!/usr/bin/env bash
# Task 272's training (reports/task272_lr_half_time.md): five new bases with their finishes, one after another.
#   Before launching: `t272_lr_half.py verify` and `t272_lr_half.py selftest`, and the code committed.
#   The trainer runs on CPU 12-15 at nice 19. A relaunch resumes from the checkpoint and skips finished arms.
# Launch: scripts/detached.sh t272 bash experiments/alphazero/t272_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T272_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T272_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t272_lr_half.py train || exit 2
echo "=== T272_LOCAL_DONE $(date '+%F %T')"
