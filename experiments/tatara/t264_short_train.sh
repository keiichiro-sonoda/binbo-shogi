#!/usr/bin/env bash
# Task 264: tatara で幅 512 (HalfKP 512x2-8-96) を短く学習し, 変換器の確かめに使う重みを作る。
# 強さを見るためではない。学習 約 10 分 (GPU), 書き出しと検証の数値は tatara 自身が出す。
# 終わりの印: T264_TRAIN_EXIT rc=N (ログの最後)。
set -u
source "$(dirname "$0")/../../scripts/env.sh" >/dev/null
export CUDA_HOME=/usr/local/cuda-12.5
D=$HOME/binbo-shogi-data
TATARA=$D/ext/tatara/target/release/nnue-train
DATA=$D/public/suisho5_chunks/suisho5_c000.bin
HELDOUT=$D/public/nodchip_suisho5_depth9/shuffled.bin
WORK=$D/work/task264
TS=$(date '+%Y%m%d-%H%M%S')
LOG=$D/logs/tatara/t264_train_$TS.log
mkdir -p "$WORK" "$(dirname "$LOG")"
trap 'echo "T264_TRAIN_EXIT rc=$? $(date "+%F %T")" >> "$LOG"' EXIT
exec >>"$LOG" 2>&1
echo "=== T264_TRAIN_START $(date '+%F %T') tatara=$(git -C "$D/ext/tatara" rev-parse HEAD) binbo=$(git -C "$(dirname "$0")/../.." rev-parse --short HEAD)"
if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; then
  echo "GPU busy; not starting"; exit 3
fi
# 60 superbatch x 200 batch x 65,536 = 7.86 億局面 (c000 の 6,395 万局面を約 12 周)。
taskset -c 4-11,16-27 nice -n 5 "$TATARA" simple \
  --data "$DATA" --test-data "$HELDOUT" --test-positions 65536 \
  --feature-set halfkp --ft-factorize --arch 512x2-8-96 --activation crelu --scale 600 \
  --win-rate-model --score-drop-abs 32000 \
  --batch-size 65536 --batches-per-superbatch 200 --superbatches 60 --lr 0.000875 \
  --threads 16 --save-rate 20 --output "$WORK/run" --net-id t264-s512
echo "=== train rc=$? $(date '+%F %T')"
ls -la "$WORK/run"
