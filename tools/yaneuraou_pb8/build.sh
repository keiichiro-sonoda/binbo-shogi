#!/usr/bin/env bash
# やねうら王 820940e に pb8 のパッチ (後ろの層を進行度で 8 組に分ける) を当ててビルドする (Task 269)。
#
#   tools/yaneuraou_pb8/build.sh
#
# 元のソース ($YANE_DIR, 820940e) と今あるバイナリには手を入れない (元の .git に作業ツリーの登録を書くだけ)。
# $OUT/src は, このスクリプトが作ったもの (印 $OUT/.pb8_build がある) だけを作り直す。ほかの物があれば止まる。
# 820940e の新しい作業ツリーを
# $OUT/src に作り, pb8.patch を当てて, 次の 4 つを TARGET_CPU=AVX2 でビルドして $OUT に置く:
#
#   wide-avx2-patched-base  パッチを当てたソースで, 印を付けずにビルドした 512x2-8-96 (今までと同じ動作のはず)
#   wide-avx2-pb8           EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8          (使う版。z は差分更新)
#   wide-avx2-pb8-simple    … + -DNNUE_PROGRESS_STACKS_SIMPLE                (z を評価のたびに数え直す版)
#   wide-avx2-pb8-verify    … + -DNNUE_PROGRESS_STACKS_VERIFY                (差分更新を評価のたびに確かめる版)
#
# 変えられるもの (環境変数): PB8_OUT (出力先), PB8_UPSTREAM (元のソース), PB8_JOBS (既定 8),
# PB8_BUILD_CPUS (既定 4-11,16-27。CPU 0-3 と学習器の 12-15 は使わない)。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

UPSTREAM="${PB8_UPSTREAM:-$YANE_DIR}"
COMMIT=820940ee31762ad598a9156a615b4b896ab8b321
OUT="$(realpath -m "${PB8_OUT:-$DATA_ROOT/engines/yaneuraou_pb8_build}")"
MARK="$OUT/.pb8_build"      # $OUT/src was made here
TREE="$OUT/src"
PATCH="$HERE/pb8.patch"
JOBS="${PB8_JOBS:-8}"
BUILD_CPUS="${PB8_BUILD_CPUS:-4-11,16-27}"
PIN=(taskset -c "$BUILD_CPUS" nice -n 10)
EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96
MAKE_ARGS=(COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=$EDITION")
REFERENCE="$DATA_ROOT/engines/yaneuraou_wide/wide-avx2"     # 今ある無改変のビルド (比べるだけ)

die() { echo "build.sh: $*" >&2; exit 1; }

[ -f "$PATCH" ] || die "no patch: $PATCH"
[ "$(git -C "$UPSTREAM" rev-parse "$COMMIT^{commit}" 2>/dev/null)" = "$COMMIT" ] \
  || die "$UPSTREAM does not have commit $COMMIT"

mkdir -p "$OUT/logs"

# --- 820940e の新しい作業ツリーを作って, パッチを当てる
if [ -e "$TREE" ]; then
  [ -f "$MARK" ] || die "$TREE exists and was not made by this script (no $MARK): move it or set PB8_OUT"
  git -C "$UPSTREAM" worktree remove --force "$TREE" 2>/dev/null || true
  [ ! -e "$TREE" ] || rm -rf -- "$OUT/src"
fi
git -C "$UPSTREAM" worktree add --force --detach "$TREE" "$COMMIT" > "$OUT/logs/worktree.log" 2>&1
touch "$MARK"
git -C "$TREE" apply --index "$PATCH"
git -C "$TREE" diff --cached --quiet "$COMMIT" && die "the patch changed nothing"
PATCH_SHA="$(sed -n '/^diff --git /,$p' "$PATCH" | sha256sum | cut -d' ' -f1)"      # without the notice at its head
TREE_DIFF_SHA="$(git -C "$TREE" diff --cached "$COMMIT" | sha256sum | cut -d' ' -f1)"

# --- ビルド
COMMANDS=()
build_one() {
  local name="$1"; shift
  local log="$OUT/logs/build-$name.log"
  if ! ( cd "$TREE/source" \
         && "${PIN[@]}" make -j"$JOBS" clean "${MAKE_ARGS[@]}" "$@" \
         && "${PIN[@]}" make -j"$JOBS" normal "${MAKE_ARGS[@]}" "$@" ) > "$log" 2>&1; then
    tail -n 30 "$log" >&2
    die "build failed: $name (log: $log)"
  fi
  cp "$TREE/source/YaneuraOu-by-gcc" "$OUT/$name"
  local extra=""
  [ "$#" -eq 0 ] || extra=" '$*'"
  COMMANDS+=("$name:  make -j$JOBS clean ${MAKE_ARGS[*]}$extra && make -j$JOBS normal ${MAKE_ARGS[*]}$extra")
  echo "BUILT $name $(sha256sum "$OUT/$name" | cut -d' ' -f1)"
}

build_one wide-avx2-patched-base
build_one wide-avx2-pb8        "EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8"
build_one wide-avx2-pb8-simple "EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8 -DNNUE_PROGRESS_STACKS_SIMPLE"
build_one wide-avx2-pb8-verify "EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8 -DNNUE_PROGRESS_STACKS_VERIFY"

# オブジェクトは残さない (ディスクを空ける)。ソースの作業ツリーは残す。
( cd "$TREE/source" && make clean "${MAKE_ARGS[@]}" ) > "$OUT/logs/clean.log" 2>&1 || true

# --- 記録
{
  echo "pb8 build (tools/yaneuraou_pb8/build.sh)"
  echo "date: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "upstream commit: $COMMIT (YaneuraOu)"
  echo "source tree: $TREE (fresh worktree of the commit + pb8.patch)"
  echo "patch sha256: $PATCH_SHA  (tools/yaneuraou_pb8/pb8.patch, from its first diff line)"
  echo "tree diff sha256: $TREE_DIFF_SHA  (git diff --cached $COMMIT in the tree; same as the patch: $([ "$PATCH_SHA" = "$TREE_DIFF_SHA" ] && echo yes || echo no))"
  echo "compiler: $(g++ --version | head -n 1)"
  echo "make: $(make --version | head -n 1)"
  echo "python3: $(python3 --version 2>&1)"
  echo "pinning: ${PIN[*]}   jobs: $JOBS"
  echo
  echo "commands (run in $TREE/source):"
  for c in "${COMMANDS[@]}"; do echo "  $c"; done
  echo
  echo "sha256:"
  for n in wide-avx2-patched-base wide-avx2-pb8 wide-avx2-pb8-simple wide-avx2-pb8-verify; do
    echo "  $(sha256sum "$OUT/$n" | cut -d' ' -f1)  $n  ($(stat -c %s "$OUT/$n") bytes)"
  done
  if [ -f "$REFERENCE" ]; then
    echo
    echo "reference (existing unpatched build, not modified): $REFERENCE"
    echo "  $(sha256sum "$REFERENCE" | cut -d' ' -f1)  wide-avx2  ($(stat -c %s "$REFERENCE") bytes)"
    echo "  bytes that differ between wide-avx2-patched-base and wide-avx2: $(cmp -l "$OUT/wide-avx2-patched-base" "$REFERENCE" 2>/dev/null | wc -l)"
    echo "  (a build id of 20 bytes and the compile date are expected to differ)"
  fi
} > "$OUT/BUILD_INFO.txt"

cat "$OUT/BUILD_INFO.txt"
echo "BUILD_DONE out=$OUT"
