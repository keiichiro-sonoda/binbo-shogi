#!/usr/bin/env bash
# Task 340: 手の数で枝を刈る係数を設定 BinboLmpB で変えられるエンジンを作る (experiments/latest_yane/build.sh の latest-lf と同じ作り方 + 差分 0015)。
#   build.sh   出力 $DATA_ROOT/work/lmp_point_20261225/bin/lmp-avx2 と BUILD_INFO.tsv の 1 行。印: BUILD_OK / BUILD_NG
# ソースは Task 333 で固めた latest.tar (上流 6a8dc2bd, 無改変)。母艦の CPU 20〜27, nice 19。
# 差分 0015 は公開版に無いので, 公開版ではこのままでは作れない。
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; D=${DATA_ROOT:-$HOME/binbo-shogi-data}
W=$D/work/lmp_point_20261225; SRC=$D/work/latest_yane_20261223/src; P=$REPO/engines_patches/yaneuraou/0015-latest-lmp-coefficient-option.diff
(cd "$SRC" && grep ' latest.tar$' SHA256SUMS | sha256sum -c --quiet) || { echo "BUILD_NG latest.tar" >&2; exit 2; }
T=$W/trees/lmp-avx2; [ ! -e "$T" ] || { echo "BUILD_NG tree exists: $T" >&2; exit 2; }
mkdir -p "$T" "$W/bin" "$W/logs"; log=$W/logs/build-lmp-avx2.log
tar -x -C "$T" -f "$SRC/latest.tar"
(cd "$T/x" && patch -p2 --forward --batch --no-backup-if-mismatch < "$P") > "$log"
F="-DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET -DBINBO_LMP_OPTION"
(cd "$T/x/source" && taskset -c 20-27 nice -n 19 make -j8 normal COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 \
   YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3 "EXTRA_CPPFLAGS=$F") >> "$log" 2>&1 || { tail -20 "$log" >&2; echo "BUILD_NG" >&2; exit 1; }
cp "$T/x/source/YaneuraOu-by-gcc" "$W/bin/lmp-avx2"
printf 'lmp-avx2\t%s\t[%s]\tpatch=%s\t%s\t%s\n' "$(sha256sum "$W/bin/lmp-avx2" | cut -d' ' -f1)" "$F" "$(sha256sum "$P" | cut -d' ' -f1)" \
  "$(g++ -dumpfullversion)" "$(date '+%F %T')" | tee -a "$W/BUILD_INFO.tsv"
echo BUILD_OK
