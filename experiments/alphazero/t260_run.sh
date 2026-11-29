#!/usr/bin/env bash
# Task 260 (reports/task260_time2x.md): the base (64 chunks x 2 epochs, from scratch) and the finish on the GPU ->
# the Xeon queue jobs (xeon, decide). No fetch: train checks every chunk's size and mtime against Task 258's
# work/task258/chunks.json, and the trainer hashes all 64 chunks into its run identity (check_base compares the
# hashes with docs/suisho5_chunks.tsv). A relaunch resumes (the trainer resumes from its 10-minute checkpoint).
#   train: the trainer on CPU 12-15 at nice 19 (as Tasks 242, 247 and 258)
# Launch: scripts/detached.sh t260 bash experiments/alphazero/t260_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T260_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T260_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t260_time2x.py train || exit 2
echo "=== T260_LOCAL_DONE $(date '+%F %T')"
