#!/usr/bin/env bash
# Task 258 (reports/task258_data4x_1ep.md §10): resume after a pause, without t258_run.sh's fetch.
# fetch would hash the 32 USB chunks and then all 64 again (~40 min); train checks every chunk's size and mtime
# against work/task258/chunks.json, and the trainer's --resume refuses the checkpoint unless its run identity
# (which holds every chunk's sha256) is unchanged, so a changed or moved chunk stops it before any update.
# Then the base resumes from models/task258_base_c64x1-lrdecay/train_state.pt; finish, export and enqueue follow.
# Launch: scripts/detached.sh t258 bash experiments/alphazero/t258_resume.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T258_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T258_RESUME $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
taskset -c 12-15 nice -n 19 "$VENV_PY" -B experiments/alphazero/t258_data4x.py train || exit 2
echo "=== T258_LOCAL_DONE $(date '+%F %T')"
