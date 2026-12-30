#!/usr/bin/env bash
# 判定の相手 (物差し) 3 本のエンジンを, 母艦で Windows 向けにビルドする (Dell のノートで判定の対局を指す準備。
# 2026-11-24。記録は reports/dell_engine.md)。
#
#   tools/yaneuraou_win/build_rulers.sh [tanuki] [aoba] [micro]        既定: 3 つとも
#
# どれも, 母艦と Xeon で判定に使っているビルドと同じソース・同じ make の指定に, build.sh と同じ 2 つ
# (COMPILER=x86_64-w64-mingw32-g++-posix, OS=Windows_NT) だけを足す。元のソースと今あるバイナリには手を入れない。
#
#   tanuki  やねうら王 820940e, YANEURAOU_ENGINE_NNUE (HalfKP 256x2-32-32)            -> std-win-avx2.exe
#           (母艦: engines/yaneuraou/source/YaneuraOu-by-gcc。ソースは build.sh と同じ作業ツリー $OUT/src)
#   micro   やねうら王 32165a8 (9.80git), YANEURAOU_ENGINE_SFNN_ka2_2048_8_64_progress8 -> micro-win-avx2.exe
#           (母艦: engines/yaneuraou980/source/YaneuraOu-SFNN_ka2_2048_8_64_progress8。作業ツリー $OUT/src980)
#   aoba    AobaNNUE 1.1 の配布物に入っているソース (git ではない), Makefile の既定の形
#           (YANEURAOU_ENGINE_NNUE_HALFKP_768X2_16_64)                                  -> aoba-win-avx2.exe
#           (母艦: engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc。ソースの写しを $OUT/src_aoba/source に作る)
#
# 変えられるもの (環境変数): WIN_OUT, WIN_JOBS (既定 8), WIN_BUILD_CPUS (既定 16-27), WIN_CXX。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

OUT="${WIN_OUT:-$DATA_ROOT/work/dell_engine/build}"
JOBS="${WIN_JOBS:-8}"
BUILD_CPUS="${WIN_BUILD_CPUS:-16-27}"
CXX="${WIN_CXX:-x86_64-w64-mingw32-g++-posix}"
PIN=(taskset -c "$BUILD_CPUS" nice -n 19)
WHICH=("$@"); [ "${#WHICH[@]}" -gt 0 ] || WHICH=(tanuki aoba micro)

YANE941="$YANE_DIR";                         C941=820940ee31762ad598a9156a615b4b896ab8b321
YANE980="$DATA_ROOT/engines/yaneuraou980";   C980=32165a8ded29e5fd1bcbd2fa5dbf2eeb6725bd0f
AOBA_SRC="$DATA_ROOT/engines/aobannue/AobaNNUE/source"

die() { echo "build_rulers.sh: $*" >&2; exit 1; }
trap 'echo "WIN_RULERS_EXIT rc=$? $(date "+%F %T")"' EXIT
command -v "$CXX" > /dev/null || die "no compiler: $CXX"
mkdir -p "$OUT/logs"
INFO="$OUT/BUILD_INFO_rulers.txt"
: > "$INFO.tmp"

# git の作業ツリー (この道具か build.sh が作ったものだけ使い回す。消さない)
worktree() {  # <upstream> <commit> <tree> <mark>
  local up="$1" commit="$2" tree="$3" mark="$4"
  [ "$(git -C "$up" rev-parse "$commit^{commit}" 2>/dev/null)" = "$commit" ] || die "$up does not have $commit"
  if [ -e "$tree" ]; then
    { [ -f "$mark" ] && [ "$(cat "$mark")" = "$(realpath -m "$tree")" ]; } || die "$tree exists but was not made by these scripts; not touching it"
    [ "$(git -C "$tree" rev-parse HEAD)" = "$commit" ] || die "$tree is not at $commit"
    git -C "$tree" diff --quiet "$commit" || die "$tree has changed tracked files"
  else
    git -C "$up" worktree add --detach "$tree" "$commit" > "$OUT/logs/worktree-$(basename "$tree").log" 2>&1
    realpath -m "$tree" > "$mark"
  fi
}

# ソースの指紋 (git でないもの用): .cpp .h .py と Makefile の「sha256  相対パス」を並べたものの sha256
tree_sha() { ( cd "$1" && find . -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.py' -o -name Makefile \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 ); }

build() {  # <name> <source dir> <make args...>
  local name="$1" src="$2"; shift 2
  local args=("COMPILER=$CXX" OS=Windows_NT TARGET_CPU=AVX2 "$@")
  local log="$OUT/logs/build-$name.log"
  if ! ( cd "$src" && "${PIN[@]}" make -j"$JOBS" clean "${args[@]}" && "${PIN[@]}" make -j"$JOBS" normal "${args[@]}" ) > "$log" 2>&1; then
    tail -n 30 "$log" >&2; die "build failed: $name (log: $log)"
  fi
  cp "$src/YaneuraOu-by-gcc.exe" "$OUT/$name"
  ( cd "$src" && make clean "${args[@]}" ) >> "$OUT/logs/clean-rulers.log" 2>&1 || true
  {
    echo "$name"
    echo "  source: $src"
    echo "  command: make -j$JOBS clean ${args[*]} && make -j$JOBS normal ${args[*]}"
    echo "  sha256: $(sha256sum "$OUT/$name" | cut -d' ' -f1)  ($(stat -c %s "$OUT/$name") bytes)"
    echo "  imported DLLs: $(x86_64-w64-mingw32-objdump -p "$OUT/$name" | sed -n 's/^\s*DLL Name: //p' | sort | tr '\n' ' ')"
  } >> "$INFO.tmp"
  echo "WIN_BUILT $name $(sha256sum "$OUT/$name" | cut -d' ' -f1) $(date "+%F %T")"
}

for w in "${WHICH[@]}"; do
  case "$w" in
    tanuki)
      worktree "$YANE941" "$C941" "$OUT/src" "$OUT/.win_build_tree"
      build std-win-avx2.exe "$OUT/src/source" PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE
      git -C "$OUT/src" diff --quiet "$C941" || die "tracked files changed during the build (src)"
      echo "  upstream: YaneuraOu $C941 (worktree, tracked files unchanged)" >> "$INFO.tmp" ;;
    micro)
      worktree "$YANE980" "$C980" "$OUT/src980" "$OUT/.win_build_tree980"
      build micro-win-avx2.exe "$OUT/src980/source" PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_ka2_2048_8_64_progress8
      git -C "$OUT/src980" diff --quiet "$C980" || die "tracked files changed during the build (src980)"
      echo "  upstream: YaneuraOu $C980 (worktree, tracked files unchanged)" >> "$INFO.tmp" ;;
    aoba)
      [ -f "$AOBA_SRC/Makefile" ] || die "no AobaNNUE source: $AOBA_SRC"
      want="$(tree_sha "$AOBA_SRC")"
      if [ -e "$OUT/src_aoba" ]; then
        [ -f "$OUT/.win_build_aoba" ] || die "$OUT/src_aoba exists but was not made by this script; not touching it"
      else
        mkdir -p "$OUT/src_aoba"
        # ソースだけを写す (今あるバイナリと .o は写さない)
        ( cd "$AOBA_SRC" && find . -type f ! -name 'YaneuraOu-by-gcc*' ! -name '*.o' ! -name '*.d' -print0 | cpio -0 -pdm --quiet "$OUT/src_aoba/source" )
        echo "$want" > "$OUT/.win_build_aoba"
      fi
      [ "$(tree_sha "$OUT/src_aoba/source")" = "$want" ] || die "the copy of the AobaNNUE source differs from $AOBA_SRC"
      build aoba-win-avx2.exe "$OUT/src_aoba/source"
      [ "$(tree_sha "$OUT/src_aoba/source")" = "$want" ] || die "AobaNNUE source files changed during the build"
      echo "  upstream: AobaNNUE 1.1 bundled source ($AOBA_SRC), source fingerprint $want (same before and after the build)" >> "$INFO.tmp" ;;
    *) die "unknown ruler: $w (tanuki | aoba | micro)" ;;
  esac
done

{
  echo "windows build of the yardstick engines (tools/yaneuraou_win/build_rulers.sh ${WHICH[*]})"
  echo "date: $(date "+%F %T %Z")"
  echo "compiler: $("$CXX" --version | head -1)   thread model: $("$CXX" -v 2>&1 | sed -n 's/^Thread model: //p')"
  echo "pinning: ${PIN[*]}   jobs: $JOBS"
  echo
  cat "$INFO.tmp"
} > "$INFO"
rm -f -- "$INFO.tmp"
cat "$INFO"
echo "WIN_RULERS_DONE out=$OUT"
