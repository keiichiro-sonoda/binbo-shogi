#!/usr/bin/env bash
# Task 273's training (reports/task273_lr2x_two_epochs.md): two new bases (2 epochs, lr 1.2e-4) and their finishes.
#   Before launching: `t273_lr2x_two_epochs.py selftest`, and the code committed. Task 272's verify stamps are used.
#   The trainer runs on CPU 12-15 at nice 19. A relaunch resumes from the checkpoint and skips finished arms.
# Launch: scripts/detached.sh t273 bash experiments/alphazero/t273_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T273_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T273_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t273_lr2x_two_epochs.py train || exit 2
echo "=== T273_LOCAL_DONE $(date '+%F %T')"
