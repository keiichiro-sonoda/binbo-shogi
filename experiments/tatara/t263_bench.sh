#!/usr/bin/env bash
# Task 263: tatara の学習の速さを手元の GPU で測る (強さは測らない)。
# 使い方: bash experiments/tatara/t263_bench.sh
# 前提: ~/binbo-shogi-data/ext/tatara に tatara を置いて cargo build -p nnue-trainer --release 済み。
# GPU に他の計算がいれば始めない。各 case の前にも確かめ, いれば止める。
# CPU は 0〜3 を空け, データ読み込みは 4〜11・16〜27 (16 スレッド) と 4〜7 (4 スレッド, binbo の学習器と同じ 4 コア) で測る。
set -u
source "$(dirname "$0")/../../scripts/env.sh" >/dev/null 2>&1
D=$HOME/binbo-shogi-data
T=$D/ext/tatara
BIN=$T/target/release/nnue-train
HERE=$(cd "$(dirname "$0")" && pwd)
TS=$(date +%Y%m%d-%H%M%S)
OUT=$D/logs/tatara/bench_$TS
WORK=$D/work/task263
LOG=$OUT/run.log
mkdir -p "$OUT" "$WORK"
trap 'echo "T263_BENCH_EXIT rc=$? $(date "+%F %T")" >> "$LOG"' EXIT
exec >>"$LOG" 2>&1
echo "=== T263_BENCH_START $(date '+%F %T') tatara=$(git -C "$T" rev-parse HEAD) binbo=$(git -C "$HERE" rev-parse --short HEAD)"
export CUDA_HOME=/usr/local/cuda-12.5 PATH=/usr/local/cuda-12.5/bin:$PATH
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; }
if gpu_busy; then echo "GPU busy at start; not starting"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; exit 3; fi
# データ: 水匠5 の公開データの先頭チャンク (PSV, 6,395 万局面)。
DATA=$D/public/suisho5_chunks/suisho5_c000.bin
# LayerStack の bench-pos は進行度の係数のファイルを必ず求める。速さを測るだけなので, 正しい大きさの 0 のファイルで代える
# (全局面が同じ bucket に入る。本物の係数より bucket の散らばりが少ないぶん, わずかに速く出るかもしれない)。
PROG=$WORK/progress_zero.bin
head -c 1003104 /dev/zero > "$PROG"
mk_local() { # $1=file $2=threads
  cat > "$1" <<EOT
schema_version = 1
data = "$DATA"
data_id = "suisho5_c000"
progress_coeff = "$PROG"
progress_id = "zero-progress-speed-only"
threads = $2
lock_gpu_clock = false
work_dir = "$WORK/run"
EOT
}
mk_local "$OUT/local16.toml" 16
mk_local "$OUT/local4.toml" 4
run_case() { # $1=profile $2=local $3=case $4=cpus
  if gpu_busy; then echo "GPU busy before $3; stopping"; exit 4; fi
  echo "--- case $3 profile=$(basename "$1") local=$(basename "$2") cpus=$4 start $(date '+%F %T')"
  ( cd "$T" && taskset -c "$4" nice -n 5 "$BIN" bench-pos --profile "$1" --local-config "$2" --case "$3" --output-dir "$OUT/results" )
  echo "--- case $3 rc=$? end $(date '+%F %T') free=$(df -h --output=avail "$D" | tail -1)"
  rm -rf "$WORK/run"
}
C16=4-11,16-27
C4=4-7
M=$HERE/t263_bench_main.toml
B=$HERE/t263_bench_b1024.toml
for c in simple-halfkp-fp32 simple-halfkp-all-optim s512-fp32 s512-all-optim; do run_case "$M" "$OUT/local16.toml" "$c" "$C16"; done
run_case "$B" "$OUT/local16.toml" s512-fp32-b1024 "$C16"
run_case "$B" "$OUT/local16.toml" simple-halfkp-fp32-b1024 "$C16"
run_case "$M" "$OUT/local4.toml" s512-fp32 "$C4"
for c in layerstack-fp32 layerstack-all-optim; do run_case "$M" "$OUT/local16.toml" "$c" "$C16"; done
echo "=== T263_BENCH_DONE $(date '+%F %T')"
