#!/usr/bin/env bash
# 上流の最新のやねうら王 (6a8dc2bd) を母艦 (14700KF) 向けに作る: AVX-VNNI, LTO, g++, PGO。使う CPU は LP_CPUS (既定 16-23) だけ。
#   build_pcore.sh OUT KIND MODE
#     KIND  L: 無改変 + 速くする印 3 つ (Task 333・335 の latest-lf と同じ印)
#           D: L + engines_patches/yaneuraou/0012-latest-dense-next-layer-on-pcore.diff, -DBINBO_DENSE
#           F: D + 0013-latest-parent-accumulator-once.diff, -DBINBO_PARENT_ACC=1 (12/25 の試し。計画も公開していない)
#           S: 同じ差分, -DBINBO_PARENT_ACC=2
#     LP_EXTRA (環境変数, plain のときだけ) は印の後ろに足す: 関数やループの揃えを変えた写し, 照らしの負の対照, 検査用
#     LP_EVAL_DIR (環境変数, pgo のときだけ使う): bench に読ませる評価関数。既定は 12/24 の D1 を作ったときの網 (task313)
#     MODE  plain: make normal (PGO なし) / pgo: 本番の版 (experiments/engine_speed/build_fast.sh) と同じ手順
#           (profgen (LTO なし) → bench を 2 回 → profuse (LTO あり))。上流の `make pgo` は FOR_TOURNAMENT を付けて探索を変えるので使わない。
#   本番の版は bench を P コア (CPU 8) と E コア (CPU 20) で 1 回ずつ流す。ここは CPU 22 で 2 回流し, 1 回目は sched_getcpu() が 8 を返す
#   差し込み (pcore_shim.c, LD_PRELOAD, bench のときだけ) を入れて, P コア用の道 (D の密な次の層) も学ばせる。
# 出力: $LP_WORK/bin/OUT, $LP_WORK/BUILD_INFO.tsv の 1 行 (名前, 種類, 作り方, sha256, ソースの指紋, 印, g++, 時刻)。印: BUILD_OK / BUILD_NG
# 木 $LP_WORK/trees/OUT は残す。既にあれば止まる。ソースは GPL-3.0。0013 (F と S) は公開版に無い試しの差分で, 公開版で作れるのは L と D (engines_patches/yaneuraou/README.md)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
D0=${DATA_ROOT:-$HOME/binbo-shogi-data}; W=${LP_WORK:-$D0/work/latest_yane_pcore_20261224}
EV=${LP_EVAL_DIR:-$D0/eval_dirs/task313_base_dk15b-full-sfnn1536-e8-ftperm}; [ "${3:-}" = plain ] || [ -f "$EV/nn.bin" ] || { echo "BUILD_NG eval $EV" >&2; exit 2; }
P12=$REPO/engines_patches/yaneuraou/0012-latest-dense-next-layer-on-pcore.diff; P13=$REPO/engines_patches/yaneuraou/0013-latest-parent-accumulator-once.diff
TAR_SHA=01079e6ab35415b95e6422cc8ae55f3202a5c806277d486a8fb28ba61559c819      # latest_yane/build.sh pack が作った latest.tar
out=${1:?}; kind=${2:?}; mode=${3:?}
flags="-DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET"
patches=("$P12")
case $kind in L) patches=();; D) flags="$flags -DBINBO_DENSE";; F) flags="$flags -DBINBO_DENSE -DBINBO_PARENT_ACC=1"; patches+=("$P13");;
  S) flags="$flags -DBINBO_DENSE -DBINBO_PARENT_ACC=2"; patches+=("$P13");; *) echo "BUILD_NG kind $kind" >&2; exit 2;; esac
case $mode in plain) flags="$flags${LP_EXTRA:+ $LP_EXTRA}";; pgo) [ -z "${LP_EXTRA:-}" ] || { echo "BUILD_NG LP_EXTRA with pgo" >&2; exit 2; };; *) echo "BUILD_NG mode $mode" >&2; exit 2;; esac
echo "$TAR_SHA  $W/src/latest.tar" | sha256sum -c --quiet || { echo "BUILD_NG source" >&2; exit 2; }
T=$W/trees/$out; [ ! -e "$T" ] || { echo "BUILD_NG tree exists: $T" >&2; exit 2; }
mkdir -p "$T" "$W/bin" "$W/logs"; log=$W/logs/build-$out.log
tar -x -C "$T" -f "$W/src/latest.tar"
for p in "${patches[@]}"; do (cd "$T/x" && patch -p2 --forward --batch --no-backup-if-mismatch < "$p"); done > "$W/logs/patch-$out.log"
src=$(cd "$T/x" && find source -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
exec 3>&1
waithold() { [ -e "${LP_HOLD:-/nonexistent}" ] || return 0; echo "TOOL_HOLD $1 $(date '+%F %T')" >&3; while [ -e "$LP_HOLD" ]; do sleep 15; done; echo "TOOL_HOLD_END $1 $(date '+%F %T')" >&3; }   # LP_HOLD のファイルがある間, 次の読み・本ビルドを始めない
PIN=(taskset -c "${LP_CPUS:-16-23}" nice -n 19); J=${LP_JOBS:-8}; M=(COMPILER=g++ TARGET_CPU=AVXVNNI PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3)
{
  cd "$T/x/source"
  if [ "$mode" = pgo ]; then
    waithold "$out"
    "${PIN[@]}" make run_python_script "${M[@]}"
    waithold "$out"
    "${PIN[@]}" make -j"$J" YaneuraOu-by-gcc "${M[@]}" "EXTRA_CPPFLAGS=$flags -fprofile-generate -lgcov" "EXTRA_LDFLAGS=-fprofile-generate -lgcov"
    gcc -shared -fPIC -O1 -o "$T/pcore_shim.so" "$HERE/pcore_shim.c"
    for shim in "$T/pcore_shim.so" ""; do
      waithold "$out"; echo "BENCH shim=[$shim]"
      printf '%s\n' "setoption name EvalDir value $EV" "setoption name USI_OwnBook value false" isready bench quit \
        | LD_PRELOAD=$shim taskset -c 22 nice -n 19 ./YaneuraOu-by-gcc > "$W/logs/bench-$out-${shim:+shim}.txt" 2>&1
      grep -q 'Nodes/second' "$W/logs/bench-$out-${shim:+shim}.txt"
    done
    [ "$(find .. -name '*.gcda' | wc -l)" -gt 10 ]
    find . -name '*.cpp' -o -name '*.h' | xargs touch
    flags2="$flags -fprofile-use -lgcov"; ld2="-fprofile-use -lgcov"
  else flags2=$flags; ld2=""; fi
  waithold "$out"
  "${PIN[@]}" make -j"$J" normal "${M[@]}" "EXTRA_CPPFLAGS=$flags2" "EXTRA_LDFLAGS=$ld2"
} > "$log" 2>&1 || { tail -5 "$log" | cut -c1-400 >&2; echo "BUILD_NG $out" >&2; exit 1; }
if grep -qi "corrupt\|profile count data file not found\|coverage mismatch" "$log"; then echo "BUILD_NG profile messages in $log" >&2; exit 1; fi
cp "$T/x/source/YaneuraOu-by-gcc" "$W/bin/$out"
printf '%s\t%s\t%s\t%s\t%s\t[%s]\t%s\t%s\n' "$out" "$kind" "$mode" "$(sha256sum "$W/bin/$out" | cut -d' ' -f1)" "$src" "$flags" \
  "$(g++ -dumpfullversion)" "$(date '+%F %T')" | tee -a "$W/BUILD_INFO.tsv"
echo "BUILD_OK $out"
