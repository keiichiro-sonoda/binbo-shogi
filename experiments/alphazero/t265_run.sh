#!/usr/bin/env bash
# Task 265 (reports/task265_tatara512.md): the tatara base (64 one-chunk runs), the conversion and its check, the adopted
# finish, the export -> the Xeon queue jobs (341 xeon, 342 decide). A relaunch resumes (recorded superbatches are
# skipped; tatara resumes from the last raw checkpoint; a trained finish is skipped).
#   train: tatara's loader on CPU 4-11, 16-27 (nice 5); our finish on CPU 12-15 at nice 19 (as Tasks 247-262)
# Launch: scripts/detached.sh t265 bash experiments/alphazero/t265_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export CUDA_HOME=/usr/local/cuda-12.5
trap 'echo "T265_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T265_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
"$VENV_PY" -B experiments/alphazero/t265_tatara512.py train || exit 2
echo "=== T265_LOCAL_DONE $(date '+%F %T')"
