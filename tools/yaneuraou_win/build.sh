#!/usr/bin/env bash
# やねうら王 820940e (無改変) の binbo の形 (HalfKP 512x2-8-96) を, 母艦で Windows 向けにビルドする
# (Dell のノートで対局を指すため。2026-11-24。記録は reports/dell_engine.md)。
#
#   tools/yaneuraou_win/build.sh [TARGET_CPU ...]        既定: AVX2 ZEN3 AVX512VNNI
#
# 元のソース ($YANE_DIR, 820940e) と今あるバイナリには手を入れない。820940e の作業ツリーを $OUT/src に作り
# (前の回にこの道具が作ったものがあれば使い回す), 母艦の判定用のビルド (engines/yaneuraou_wide/wide-avx2,
# reports/task198_wide_prep.md) と同じ make の指定に, Windows 向けの 2 つだけを足してビルドする:
#
#   COMPILER=x86_64-w64-mingw32-g++-posix   Ubuntu の mingw-w64 (GCC 13, posix スレッドの版)
#   OS=Windows_NT                           やねうら王の Makefile の Windows の枝 (-static, スタック 25MB, .exe)
#
# -static なので, 実行ファイルは Windows に元からある DLL (KERNEL32, msvcrt など) だけで動く
# (読み込む DLL の一覧を BUILD_INFO.txt に書く)。PGO はしていない (ビルドした機械で実行できないため)。
# 出力は $OUT/wide-win-<target の小文字>.exe。
#
# 変えられるもの (環境変数): WIN_OUT (出力先), WIN_UPSTREAM (元のソース), WIN_JOBS (既定 8),
# WIN_BUILD_CPUS (既定 16-27。CPU 0-3 と学習器の 12-15 は使わない), WIN_CXX (コンパイラ)。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

UPSTREAM="${WIN_UPSTREAM:-$YANE_DIR}"
COMMIT=820940ee31762ad598a9156a615b4b896ab8b321
OUT="${WIN_OUT:-$DATA_ROOT/work/dell_engine/build}"
TREE="$OUT/src"
JOBS="${WIN_JOBS:-8}"
BUILD_CPUS="${WIN_BUILD_CPUS:-16-27}"
CXX="${WIN_CXX:-x86_64-w64-mingw32-g++-posix}"
PIN=(taskset -c "$BUILD_CPUS" nice -n 19)
EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96
TARGETS=("$@"); [ "${#TARGETS[@]}" -gt 0 ] || TARGETS=(AVX2 ZEN3 AVX512VNNI)

die() { echo "build.sh: $*" >&2; exit 1; }
trap 'echo "WIN_BUILD_EXIT rc=$? $(date "+%F %T")"' EXIT

command -v "$CXX" > /dev/null || die "no compiler: $CXX (Ubuntu: the mingw-w64 package)"
for t in "${TARGETS[@]}"; do [[ "$t" =~ ^[A-Z0-9]+$ ]] || die "bad TARGET_CPU: $t"; done
[ "$(git -C "$UPSTREAM" rev-parse "$COMMIT^{commit}" 2>/dev/null)" = "$COMMIT" ] \
  || die "$UPSTREAM does not have commit $COMMIT"

# この道具は, すでにあるディレクトリを消さない。$OUT/src がすでにあるときは, 前の回にこの道具が作った作業ツリー
# (印 $OUT/.win_build_tree が場所と一致) で, 820940e のまま, 追跡しているファイルが変わっていないときだけ使い回す。
MARK="$OUT/.win_build_tree"
mkdir -p "$OUT/logs"
if [ -e "$TREE" ]; then
  real="$(realpath -m "$TREE")"
  { [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$real" ]; } \
    || die "$TREE exists but was not made by this script (no matching $MARK); not touching it (choose another WIN_OUT)"
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$COMMIT" ] || die "$TREE is not at $COMMIT; not touching it"
  git -C "$TREE" diff --quiet "$COMMIT" || die "$TREE has changed tracked files; not touching it"
  echo "build.sh: reusing the worktree $TREE"
else
  git -C "$UPSTREAM" worktree add --detach "$TREE" "$COMMIT" > "$OUT/logs/worktree.log" 2>&1
  realpath -m "$TREE" > "$MARK"
  git -C "$TREE" diff --quiet "$COMMIT" || die "the fresh worktree differs from $COMMIT"
fi

COMMANDS=()
NAMES=()
for t in "${TARGETS[@]}"; do
  name="wide-win-${t,,}.exe"
  args=("COMPILER=$CXX" OS=Windows_NT "TARGET_CPU=$t" PYTHON=python3 "YANEURAOU_EDITION=$EDITION")
  log="$OUT/logs/build-$name.log"
  if ! ( cd "$TREE/source" \
         && "${PIN[@]}" make -j"$JOBS" clean "${args[@]}" \
         && "${PIN[@]}" make -j"$JOBS" normal "${args[@]}" ) > "$log" 2>&1; then
    tail -n 30 "$log" >&2
    die "build failed: $name (log: $log)"
  fi
  cp "$TREE/source/YaneuraOu-by-gcc.exe" "$OUT/$name"
  NAMES+=("$name")
  COMMANDS+=("$name:  make -j$JOBS clean ${args[*]} && make -j$JOBS normal ${args[*]}")
  echo "WIN_BUILT $name $(sha256sum "$OUT/$name" | cut -d' ' -f1) $(date "+%F %T")"
done
( cd "$TREE/source" && make clean "COMPILER=$CXX" OS=Windows_NT "TARGET_CPU=${TARGETS[0]}" PYTHON=python3 \
    "YANEURAOU_EDITION=$EDITION" ) > "$OUT/logs/clean.log" 2>&1 || true
git -C "$TREE" diff --quiet "$COMMIT" || die "tracked files changed during the build"

{
  echo "windows build (tools/yaneuraou_win/build.sh ${TARGETS[*]})"
  echo "date: $(date "+%F %T %Z")"
  echo "upstream commit: $COMMIT (YaneuraOu), source tree: worktree at that commit, tracked files unchanged (checked before and after the build), no patch"
  echo "edition: $EDITION"
  echo "compiler: $("$CXX" --version | head -1)   thread model: $("$CXX" -v 2>&1 | sed -n 's/^Thread model: //p')"
  echo "make: $(make --version | head -1)"
  echo "python3: $(python3 --version 2>&1)"
  echo "pinning: ${PIN[*]}   jobs: $JOBS"
  echo
  echo "commands (run in $TREE/source):"
  printf '  %s\n' "${COMMANDS[@]}"
  echo
  echo "sha256, size, imported DLLs:"
  for n in "${NAMES[@]}"; do
    echo "  $(sha256sum "$OUT/$n" | cut -d' ' -f1)  $n  ($(stat -c %s "$OUT/$n") bytes)  $(x86_64-w64-mingw32-objdump -p "$OUT/$n" | sed -n 's/^\s*DLL Name: //p' | sort | tr '\n' ' ')"
  done
} > "$OUT/BUILD_INFO.txt"

cat "$OUT/BUILD_INFO.txt"
echo "WIN_BUILD_DONE out=$OUT"
