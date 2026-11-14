#!/usr/bin/env bash
# Task 266 (reports/task266_tatara_polish.md): Task 265's tatara base polished by our trainer on chunks 24-31 (one epoch),
# the adopted finish, the export -> the Xeon queue jobs (343 xeon, 344 decide). A relaunch resumes (the trainer resumes
# from its 10-minute checkpoint; a trained polish or finish is skipped).
#   train: the trainer on CPU 12-15 at nice 19 (as Tasks 242, 247, 258, 260 and 262)
# Launch: scripts/detached.sh t266 bash experiments/alphazero/t266_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T266_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T266_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t266_polish.py train || exit 2
echo "=== T266_LOCAL_DONE $(date '+%F %T')"
