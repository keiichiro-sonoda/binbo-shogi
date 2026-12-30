#!/bin/bash
# run3 (more data than run1, and two larger nets): make the missing depth-7 move labels for the first 127.9M positions of the
# public data (c000 + c001, minus run1's validation and calibration positions), then train A, B, C in this order.
# Each stage is skipped when its end marker exists, so the script can be started again after a stop.
#   scripts/detached.sh npu_run3 experiments/npu_cnn/run3.sh
set -u
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "RUN3_EXIT rc=$? $(date "+%F %T")"' EXIT
D=$HOME/binbo-shogi-data
W=$D/work/npu_cnn
C0=$D/public/suisho5_chunks/suisho5_c000.bin
C1=$D/public/suisho5_chunks/suisho5_c001.bin
CPUS=4-11,16-27          # CPU 0-3 stay free for the desktop, 12-15 for the main-line trainer
RUN1_TOP1=0.3378         # run1's validation top-1 (its record is not published)

label() {  # name psv start count
    local out=$W/$1
    if [ -f "$out/DONE" ]; then echo "RUN3_LABEL_SKIP $1"; return 0; fi
    if [ -e "$out" ]; then echo "RUN3_LABEL_PARTIAL $out exists without DONE; look at it before starting again"; exit 2; fi
    echo "RUN3_LABEL_START $1 start=$3 count=$4 $(date "+%F %T")"
    # outer cap: twice the time at 2,000 positions/s (measured about 3,060/s) plus 10 minutes; timeout signals the whole group
    timeout -k 30 $(( $4 / 1000 + 600 )) "$VENV_PY" -B experiments/npu_cnn/label_moves.py --psv "$2" --start "$3" --count "$4" --depth 7 --cpus $CPUS \
        --out "$out" || { echo "RUN3_LABEL_FAIL $1"; exit 2; }
    date "+%F %T" > "$out/DONE"
    echo "RUN3_LABEL_END $1 $(date "+%F %T")"
}

train() {  # name ch blocks
    local out=$W/$1
    if [ -f "$out/summary.json" ] && grep -q '"stopped": "done"' "$out/summary.json"; then echo "RUN3_TRAIN_SKIP $1"; return 0; fi
    echo "RUN3_TRAIN_START $1 ch=$2 blocks=$3 $(date "+%F %T")"
    taskset -c $CPUS "$VENV_PY" -B experiments/npu_cnn/train_cnn.py \
        --psv "$C0" "$C0" "$C1" "$C1" "$C1" \
        --labels "$W/labels_c000_d7" "$W/labels_c000_d7_b" "$W/labels_c001_d7_a" "$W/labels_c001_d7_b" "$W/labels_c001_d7_c" \
        --val-psv "$C1" --val-labels "$W/labels_val_c001_d7" \
        --epochs 1 --batch 1024 --lr 1e-3 --wd 1e-4 --amp 1 --seed 1115 --workers 5 --eval-every 5000 \
        --ch "$2" --blocks "$3" --export --out "$out" || { echo "RUN3_TRAIN_FAIL $1"; exit 3; }
    grep -q '"stopped": "done"' "$out/summary.json" || { echo "RUN3_TRAIN_FAIL $1 (no finished summary)"; exit 3; }
    echo "RUN3_TRAIN_END $1 $(date "+%F %T")"
}

# c000: 0..10M was labelled for run1. c001: 50,000,000..50,002,000 is the calibration set and
# 60,000,000..60,022,000 the validation set of run1; they are left out of the training labels.
label labels_c000_d7_b "$C0" 10000000 53950000
label labels_c001_d7_a "$C1" 0 50000000
label labels_c001_d7_b "$C1" 50002000 9998000
label labels_c001_d7_c "$C1" 60022000 3928000

train run3_c64b8_big 64 8
# At the author's request: stop before B and C if 6x the data does not raise the match rate of A.
"$VENV_PY" - "$W/run3_c64b8_big/summary.json" $RUN1_TOP1 <<'EOF' || { echo "RUN3_A_NOT_BETTER: stop before B and C"; exit 4; }
import json, sys
top1 = json.load(open(sys.argv[1]))["val_top1"]
print(f"RUN3_A_TOP1 {top1} run1 {sys.argv[2]}")
sys.exit(0 if top1 > float(sys.argv[2]) else 1)
EOF
train run3_c128b10 128 10
train run3_c192b10 192 10
echo "RUN3_ALL_DONE $(date "+%F %T")"
