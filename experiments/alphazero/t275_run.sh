#!/usr/bin/env bash
# Task 275 (reports/task275_three_epochs_full.md): the base (64 chunks x 3 epochs, from scratch) and the finish on the
# GPU -> the Xeon queue jobs (xeon, decide). No fetch: train checks every chunk's size and mtime against Task 258's
# work/task258/chunks.json, and the trainer hashes all 64 chunks into its run identity (check_base compares the
# hashes with docs/suisho5_chunks.tsv). A relaunch resumes (the trainer resumes from its 10-minute checkpoint).
#   train: the trainer on CPU 12-15 at nice 19 (as Tasks 260 and 274)
# Launch: scripts/detached.sh t275 bash experiments/alphazero/t275_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T275_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T275_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t275_three_epochs_full.py train || exit 2
echo "=== T275_LOCAL_DONE $(date '+%F %T')"
