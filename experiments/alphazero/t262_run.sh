#!/usr/bin/env bash
# Task 262 (reports/task262_finish_sp261.md): the 8 finishes on the GPU -> the Xeon queue jobs (331 xeon, 332 decide).
# Before launching: `t262_finish_sp.py choose-base t247|t260 '<why>'` once, by the rule of reports/task261 §5.
#   train: the trainer on CPU 12-15 at nice 19 (as Tasks 242, 247, 258 and 260). A relaunch resumes (trained arms are
#   skipped, a cut one resumes from its checkpoint).
# Launch: scripts/detached.sh t262 bash experiments/alphazero/t262_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T262_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T262_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t262_finish_sp.py train || exit 2
echo "=== T262_LOCAL_DONE $(date '+%F %T')"
