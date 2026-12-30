#!/usr/bin/env bash
# Task 333: 対局・照らし・速さの測りに使うエンジンを, 固めたソース (tar) から作る。母艦でも Xeon でも同じ手順。
#
#   build.sh pack                              母艦だけ: 2 つの写しから source と tools/build を git archive で固め, 差分と一緒に
#                                              $LY_WORK/src/ に置く (写しは変えない)
#   build.sh make OUT KIND TARGET CPUS JOBS    作る。OUT は $LY_WORK/bin/ の名前, TARGET は AVX2 か AVXVNNI
#     KIND  latest      上流の最新 6a8dc2bd (無改変, 速くする印なし)
#           latest-lf   同じソース + -DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET
#           latest-lfs  latest-lf + -DNNUE_FT_SPARSE8
#           cur         上流 820940e + combined-ABCDE-hm2-dx-speed.diff (本番の版と同じソース)
#           cur-tt      cur + 0010-reuse-tt-static-eval.diff + 0011-no-corrected-eval-in-tt.diff, -DBINBO_REUSE_TT_EVAL
#   どれも g++, make normal (LTO あり, PGO なし), SFNN_halfkahm2_1536_15_32_k3k3。
# 出力: $LY_WORK/bin/OUT, $LY_WORK/BUILD_INFO.tsv の 1 行 (名前, 種類, TARGET, sha256, ソースの指紋, 印, g++, 時刻)
# 印: BUILD_OK / BUILD_NG。ソースと差分は GPL-3.0 (差分と再現の手順は engines_patches/yaneuraou/README.md)。cur-tt の差分 2 つは公開版に無いので, 公開版では cur-tt は作れない。
# LY_LATEST_DIR: 上流の最新を含む写し (既定は $DATA_ROOT/engines/yaneuraou_latest_src_20261223)
set -euo pipefail
LY_WORK=${LY_WORK:-${DATA_ROOT:-$HOME/binbo-shogi-data}/work/latest_yane_20261223}
LATEST=6a8dc2bd18b89c38cea8b3f7c938d4a6d9668632; CUR=820940ee31762ad598a9156a615b4b896ab8b321
P5=combined-ABCDE-hm2-dx-speed.diff; P10=0010-reuse-tt-static-eval.diff; P11=0011-no-corrected-eval-in-tt.diff
S=$LY_WORK/src
case ${1:-} in
pack)
  REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; source "$REPO/scripts/env.sh"; mkdir -p "$S"
  git -C "${LY_LATEST_DIR:-$DATA_ROOT/engines/yaneuraou_latest_src_20261223}" archive --prefix=x/ "$LATEST" source tools/build > "$S/latest.tar"
  git -C "$YANE_DIR" archive --prefix=x/ "$CUR" source > "$S/cur.tar"
  have=(); for p in $P5 $P10 $P11; do [ -f "$REPO/engines_patches/yaneuraou/$p" ] || { echo "PACK_SKIP $p"; continue; }; cp "$REPO/engines_patches/yaneuraou/$p" "$S/"; have+=("$p"); done
  (cd "$S" && sha256sum latest.tar cur.tar "${have[@]}" | tee SHA256SUMS); echo "PACK_OK $(date '+%F %T')" ;;
make)
  out=${2:?}; kind=${3:?}; tgt=${4:?}; cpus=${5:?}; jobs=${6:?}; patches=(); flags=""
  (cd "$S" && sha256sum -c --quiet SHA256SUMS) || { echo "BUILD_NG source fingerprints differ" >&2; exit 2; }
  LF="-DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET"
  case $kind in
    latest) tar=latest;; latest-lf) tar=latest; flags=$LF;; latest-lfs) tar=latest; flags="$LF -DNNUE_FT_SPARSE8";;
    cur) tar=cur; patches=($P5);; cur-tt) tar=cur; patches=($P5 $P10 $P11); flags="-DBINBO_REUSE_TT_EVAL";;
    *) echo "BUILD_NG kind $kind" >&2; exit 2;;
  esac
  case $tgt in AVX2|AVXVNNI) ;; *) echo "BUILD_NG target $tgt" >&2; exit 2;; esac
  T=$LY_WORK/trees/$out; [ ! -e "$T" ] || { echo "BUILD_NG tree exists: $T (move it to $LY_WORK/old/ first)" >&2; exit 2; }
  mkdir -p "$T" "$LY_WORK/bin" "$LY_WORK/logs"; log=$LY_WORK/logs/build-$out.log; : > "$log"
  tar -x -C "$T" -f "$S/$tar.tar"
  for p in "${patches[@]}"; do (cd "$T/x" && patch -p1 --forward --batch --no-backup-if-mismatch < "$S/$p") >> "$log"; done
  src=$(cd "$T/x" && find source -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
  (cd "$T/x/source" && taskset -c "$cpus" nice -n 19 make "-j$jobs" normal COMPILER=g++ "TARGET_CPU=$tgt" PYTHON=python3 \
     YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3 "EXTRA_CPPFLAGS=$flags") >> "$log" 2>&1 \
     || { tail -20 "$log" >&2; echo "BUILD_NG $out" >&2; exit 1; }
  cp "$T/x/source/YaneuraOu-by-gcc" "$LY_WORK/bin/$out"
  printf '%s\t%s\t%s\t%s\t%s\t[%s]\t%s\t%s\n' "$out" "$kind" "$tgt" "$(sha256sum "$LY_WORK/bin/$out" | cut -d' ' -f1)" "$src" "$flags" \
    "$(g++ -dumpfullversion)" "$(date '+%F %T')" | tee -a "$LY_WORK/BUILD_INFO.tsv"
  echo "BUILD_OK $out" ;;
*) sed -n 2,17p "$0" >&2; exit 2;;
esac
