#!/usr/bin/env bash
# QAT fine-tuning of run3_c192b10 (reports/npu_k1_rounding.md 3.1). usage: run4_qat.sh <out_name> <steps> [extra args]
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "RUN4_QAT_EXIT rc=$? $(date "+%F %T")"' EXIT
D=$HOME/binbo-shogi-data
W=$D/work/npu_cnn
C0=$D/public/suisho5_chunks/suisho5_c000.bin
C1=$D/public/suisho5_chunks/suisho5_c001.bin
CPUS=4-11,16-27          # CPU 0-3 stay free for the desktop
out=$W/$1; steps=$2; shift 2
echo "RUN4_QAT_START $out steps=$steps $(date "+%F %T") HEAD $(git rev-parse --short HEAD)"
taskset -c $CPUS "$VENV_PY" -B experiments/npu_cnn/qat_cnn.py train \
    --init "$W/run3_c192b10/model.pt" --ref-dir "$W/run3_c192b10" \
    --psv "$C0" "$C0" "$C1" "$C1" "$C1" \
    --labels "$W/labels_c000_d7" "$W/labels_c000_d7_b" "$W/labels_c001_d7_a" "$W/labels_c001_d7_b" "$W/labels_c001_d7_c" \
    --val-psv "$C1" --val-labels "$W/labels_val_c001_d7" \
    --steps "$steps" --batch 1024 --workers 5 --export --out "$out" "$@"
