#!/usr/bin/env bash
# Stage 1d of docs/new_positions_plan_2026-12-10.md (§10): DL Suisho 15b's value on every row of np_s1c.bin, home GPU,
# TensorRT fp16. Run via scripts/detached.sh, only after the GPU training is over (the tool also refuses to start while
# nvidia-smi lists a compute process: NP_S1D_GPU_BUSY, exit 6).
# CPU: the feature workers on NP_S1D_CPUS (default 12-15, the trainer's cores once it is over).
# touch ~/binbo-shogi-data/work/new_positions_s1d/STOP stops it before the next part (exit 3, NP_S1D_STOPPED);
# the same command goes on from there.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
REPO="$PWD"
CPUS="${NP_S1D_CPUS:-12-15}"
echo "NP_S1D_META $(date '+%F %T') HEAD=$(git rev-parse --short HEAD) cpus=$CPUS code_sha256=$(sha256sum experiments/new_positions/relabel_s1d.py experiments/new_positions/run_stage1d.sh experiments/teacher_dl/dl15b/relabel_dl15b.py experiments/teacher_dl/dl15b/trt_speed.py | cut -c1-12 | tr '\n' ' ')"
cd "$DATA_ROOT"   # not the repository (the tool is run with -I)
exec nice -n 10 taskset -c "$CPUS" "$VENV_PY" -I "$REPO"/experiments/new_positions/relabel_s1d.py "${1:-run}" --workers 4
