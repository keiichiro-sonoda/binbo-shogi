#!/usr/bin/env bash
# Task 263: tatara の組み立てが通り, Task 260 の学習の実行役が終わった (GPU が空いた) ら, 速さの測りを始める。
# 待ち合わせはログの印で行う (プロセス名では待たない)。scripts/detached.sh から起動する。
set -u
D=$HOME/binbo-shogi-data
BUILD_LOG=${1:?build log}
T260_LOG=${2:?t260 run log}
trap 'echo "T263_AUTOSTART_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "T263_AUTOSTART_WAIT $(date '+%F %T') build=$BUILD_LOG t260=$T260_LOG"
until grep -q "TATARA_BUILD_EXIT" "$BUILD_LOG"; do sleep 60; done
if ! grep -q "TATARA_BUILD_EXIT rc=0" "$BUILD_LOG"; then echo "build failed; not starting"; exit 2; fi
[ -x "$D/ext/tatara/target/release/nnue-train" ] || { echo "binary missing; not starting"; exit 2; }
until grep -q "T260_RUN_EXIT" "$T260_LOG"; do sleep 60; done
echo "T260 done $(date '+%F %T'); $(grep T260_RUN_EXIT "$T260_LOG" | tail -1)"
sleep 120
cd "$(dirname "$0")/../.." && bash experiments/tatara/t263_bench.sh
echo "bench rc=$?"
