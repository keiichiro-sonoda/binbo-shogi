#!/usr/bin/env bash
# やねうら王 820940e に A〜E の書き換え (patch_opt.py = engines_patches/yaneuraou/ の 0002〜0006, GPL-3.0) を入れてビルドする。
# reports/yane_speedup.md のときの手順 (手元の build_opt.sh・build_pgo.sh) を 1 本にまとめたもの (2026-12-30)。make の指定は同じ。
#   build.sh NAME KIND MODE
#     KIND  none (無改変) か A B AB ABC ABCD ABCDE
#     MODE  plain (make normal) か pgo (make pgo: profgen → bench → profuse)
#   YS_EDITION: 評価関数の形 (既定 NNUE_halfkp_512x2_8_96。例 SFNN_halfkahm2_1536_15_32_k3k3。A〜E は幅 512 用なので, ほかの形は KIND none で使う)
#   YS_TARGET (既定 AVXVNNI。Xeon 用は AVX2), YS_CPUS (既定 24-27), YS_JOBS (既定 4), YS_OUT (既定 $DATA_ROOT/work/yane_speedup/build)
#   YS_EVAL_DIR: pgo のときに bench が読む, 同じ形の評価関数のフォルダ (nn.bin)
# 出力: $YS_OUT/yane-NAME と BUILD_INFO.txt の 1 行。木 $YS_OUT/trees/NAME は残す (あれば止まる)。印: BUILD_OK
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source scripts/env.sh
name=${1:?name}; kind=${2:?kind}; mode=${3:?mode}
case $kind in none|A|B|AB|ABC|ABCD|ABCDE) ;; *) echo "bad kind $kind" >&2; exit 2;; esac
case $mode in plain) ;; pgo) [ -s "${YS_EVAL_DIR:?pgo needs YS_EVAL_DIR}/nn.bin" ] || { echo "no nn.bin in $YS_EVAL_DIR" >&2; exit 2; };; *) echo "bad mode $mode" >&2; exit 2;; esac
O=${YS_OUT:-$DATA_ROOT/work/yane_speedup/build}; T=$O/trees/$name; log=$O/log_$name.txt
[ ! -e "$T" ] || { echo "tree exists: $T" >&2; exit 2; }
mkdir -p "$T"
git -C "$YANE_DIR" archive 820940ee31762ad598a9156a615b4b896ab8b321 source | tar -x -C "$T"
[ "$kind" = none ] || python3 experiments/yane_speedup/patch_opt.py "$T/source" "$kind"
M=(COMPILER=g++ "TARGET_CPU=${YS_TARGET:-AVXVNNI}" PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_${YS_EDITION:-NNUE_halfkp_512x2_8_96}")
PIN=(taskset -c "${YS_CPUS:-24-27}" nice -n 19)
[ "$mode" = plain ] || { mkdir -p "$T/build"; ln -s "$(cd "$YS_EVAL_DIR" && pwd)" "$T/build/eval"; }   # make pgo の bench は ../build/eval を読む
(
  cd "$T/source"
  if [ "$mode" = plain ]; then "${PIN[@]}" make "-j${YS_JOBS:-4}" normal "${M[@]}"
  else
    "${PIN[@]}" make run_python_script "${M[@]}"   # 形のヘッダを作る (pgo は作らない)
    "${PIN[@]}" make "-j${YS_JOBS:-4}" pgo "${M[@]}" .DEFAULT_GOAL=YaneuraOu-by-gcc
  fi
) > "$log" 2>&1 || { tail -20 "$log" >&2; echo "BUILD_NG $name" >&2; exit 1; }
cp "$T/source/YaneuraOu-by-gcc" "$O/yane-$name"
echo "BUILD_OK $name $kind $mode ${YS_TARGET:-AVXVNNI} $(sha256sum "$O/yane-$name" | cut -d' ' -f1) g++ $(g++ -dumpfullversion) $(date '+%F %T')" | tee -a "$O/BUILD_INFO.txt"
