#!/usr/bin/env bash
# Task 305 (評価関数の形, reports/task305_net_shape.md): やねうら王 820940e (無改変) を, 別の形の評価関数でビルドする。
#
#   experiments/net_shape/build.sh [EDITION ...]
#     EDITION の既定: NNUE_halfkp_512x2_8_96 NNUE_halfkahm2_512x2_8_96 NNUE_halfkp_1024x2_8_96
#     SFNN も可: SFNN_halfkahm2_<幅>_15_32_k3k3 (出力の名前は SFNN_... のまま)
#
# 1 つの形ごとに 2 本作る: 母艦で照らす用の Linux AVX2 (`<名前>-linux-avx2`) と, Dell で速さを測る用の Windows AVX2
# (`<名前>-win-avx2.exe`, tools/yaneuraou_win/build.sh と同じ mingw の指定)。ヘッダは上流の生成器 nnue_arch_gen.py が作る
# (ソースは変えない)。PGO はしない。820940e の作業ツリーは $NS_OUT/src に作り, 前の回にこの道具が作ったもの
# (印が一致, 820940e のまま, 追跡しているファイルが変わっていない) だけを使い回す。すでにあるものは消さない。
#
# 変えられるもの (環境変数): NS_OUT (出力先, 既定 $DATA_ROOT/work/net_shape/build), NS_JOBS (既定 4),
# NS_BUILD_CPUS (既定 24-27, nice 19。CPU 0-3 は使わない)。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

UPSTREAM="$YANE_DIR"
COMMIT=820940ee31762ad598a9156a615b4b896ab8b321
OUT="${NS_OUT:-$DATA_ROOT/work/net_shape/build}"
TREE="$OUT/src"
JOBS="${NS_JOBS:-4}"
BUILD_CPUS="${NS_BUILD_CPUS:-24-27}"
PIN=(taskset -c "$BUILD_CPUS" nice -n 19)
WINCXX=x86_64-w64-mingw32-g++-posix
EDITIONS=("$@"); [ "${#EDITIONS[@]}" -gt 0 ] || EDITIONS=(NNUE_halfkp_512x2_8_96 NNUE_halfkahm2_512x2_8_96 NNUE_halfkp_1024x2_8_96)

die() { echo "build.sh: $*" >&2; exit 1; }
trap 'echo "NS_BUILD_EXIT rc=$? $(date "+%F %T")"' EXIT

for e in "${EDITIONS[@]}"; do [[ "$e" =~ ^NNUE_[a-z0-9]+_[0-9]+x2_[0-9]+_[0-9]+$ || "$e" =~ ^SFNN_halfkahm2_[0-9]+_15_32_k3k3$ ]] || die "bad edition: $e"; done
command -v "$WINCXX" > /dev/null || die "no compiler: $WINCXX"
[ "$(git -C "$UPSTREAM" rev-parse "$COMMIT^{commit}" 2>/dev/null)" = "$COMMIT" ] || die "$UPSTREAM does not have $COMMIT"

MARK="$OUT/.net_shape_build_tree"
mkdir -p "$OUT/logs"
if [ -e "$TREE" ]; then
  real="$(realpath -m "$TREE")"
  { [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$real" ]; } || die "$TREE exists but was not made by this script; not touching it"
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$COMMIT" ] || die "$TREE is not at $COMMIT"
  git -C "$TREE" diff --quiet "$COMMIT" || die "$TREE has changed tracked files"
  echo "build.sh: reusing $TREE"
else
  git -C "$UPSTREAM" worktree add --detach "$TREE" "$COMMIT" > "$OUT/logs/worktree.log" 2>&1
  realpath -m "$TREE" > "$MARK"
  git -C "$TREE" diff --quiet "$COMMIT" || die "the fresh worktree differs from $COMMIT"
fi

COMMANDS=()
NAMES=()
for e in "${EDITIONS[@]}"; do
  short="${e#NNUE_}"
  for os in linux win; do
    if [ "$os" = linux ]; then
      args=(COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_$e"); src=YaneuraOu-by-gcc; name="$short-linux-avx2"
    else
      args=("COMPILER=$WINCXX" OS=Windows_NT TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_$e"); src=YaneuraOu-by-gcc.exe; name="$short-win-avx2.exe"
    fi
    log="$OUT/logs/build-$name.log"
    if ! ( cd "$TREE/source" && "${PIN[@]}" make -j"$JOBS" clean "${args[@]}" && "${PIN[@]}" make -j"$JOBS" normal "${args[@]}" ) > "$log" 2>&1; then
      tail -n 30 "$log" >&2
      die "build failed: $name (log: $log)"
    fi
    cp "$TREE/source/$src" "$OUT/$name"
    NAMES+=("$name")
    COMMANDS+=("$name:  make -j$JOBS clean ${args[*]} && make -j$JOBS normal ${args[*]}")
    echo "NS_BUILT $name $(sha256sum "$OUT/$name" | cut -d' ' -f1) $(date "+%F %T")"
  done
  # the generated header, for the record (the generator writes it into the tree; it is untracked)
  cp "$TREE/source/eval/nnue/architectures/$short.h" "$OUT/logs/$short.h" 2>/dev/null || true
done
( cd "$TREE/source" && make clean COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_${EDITIONS[0]}" ) > "$OUT/logs/clean.log" 2>&1 || true
git -C "$TREE" diff --quiet "$COMMIT" || die "tracked files changed during the build"

{
  echo "net_shape build (experiments/net_shape/build.sh ${EDITIONS[*]})"
  echo "date: $(date "+%F %T %Z")"
  echo "upstream commit: $COMMIT (YaneuraOu), worktree at that commit, tracked files unchanged before and after, no patch, no PGO"
  echo "compilers: $(g++ --version | head -1) / $("$WINCXX" --version | head -1)"
  echo "pinning: ${PIN[*]}   jobs: $JOBS"
  echo; echo "commands (run in $TREE/source):"; printf '  %s\n' "${COMMANDS[@]}"
  echo; echo "sha256:"
  for n in "${NAMES[@]}"; do echo "  $(sha256sum "$OUT/$n" | cut -d' ' -f1)  $n  ($(stat -c %s "$OUT/$n") bytes)"; done
} > "$OUT/BUILD_INFO.txt"
cat "$OUT/BUILD_INFO.txt"
echo "NS_BUILD_DONE out=$OUT"
