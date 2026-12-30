#!/usr/bin/env bash
# Task 305: やねうら王 820940e に binbo の書き換え (差分のファイル, GPL-3.0。engines_patches/yaneuraou/) を当てて, 別の形でビルドする。
# 速さの比を「同じ段の技術どうし」で測るため (今の形だけ速くしてから比べるのは不公平)。
#
#   experiments/net_shape/build_patched.sh VARIANT EDITION ...
#     VARIANT: abcde  = combined-ABCDE.diff (A〜E, 本番と同じ書き換え。A・C は HalfKP 決め打ち)
#              d      = 0005-sparse-layer-four-accumulators.diff だけ (次の層の足し込みを 4 本。形によらない)
#              abcdehm = combined-ABCDE-hm2.diff (A〜E の A・C・E を HalfKA_hm2 にも。HalfKP では A〜E と同じ式)
#              abcdehmx = combined-ABCDE-hm2-dx.diff (abcdehm + D を SFNN の fc_0 (AffineTransformSparseInputExplicit) にも, 12/2)
#     EDITION: 例 NNUE_halfkp_512x2_8_96 NNUE_halfkp_1024x2_8_96 NNUE_halfkahm2_512x2_8_96
#
# 820940e の source を git archive で $NS_OUT/src-<VARIANT> に取り出し (元のクローンは変えない), 差分を x/ で patch -p1 で
# 当てる (すでにあれば, この道具が作った印と差分の sha256 が一致するときだけ使い回す)。ビルドは experiments/net_shape/
# build.sh と同じ指定 (Linux AVX2 と Windows AVX2, PGO なし)。出力は $NS_OUT/<VARIANT>-<形>-{linux-avx2,win-avx2.exe}。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../scripts/env.sh
source "$REPO/scripts/env.sh"
VARIANT="${1:?variant}"; shift
[ "$#" -gt 0 ] || { echo "editions?" >&2; exit 2; }
case "$VARIANT" in
  abcde) PATCH="$REPO/engines_patches/yaneuraou/combined-ABCDE.diff" ;;
  d) PATCH="$REPO/engines_patches/yaneuraou/0005-sparse-layer-four-accumulators.diff" ;;
  abcdehm) PATCH="$REPO/engines_patches/yaneuraou/combined-ABCDE-hm2.diff" ;;   # A〜E with A・C・E for HalfKA_hm2 too
  abcdehmx) PATCH="$REPO/engines_patches/yaneuraou/combined-ABCDE-hm2-dx.diff" ;;  # + D on the SFNN fc_0
  *) echo "bad variant $VARIANT" >&2; exit 2 ;;
esac
COMMIT=820940ee31762ad598a9156a615b4b896ab8b321
OUT="${NS_OUT:-$DATA_ROOT/work/net_shape/build}"
TREE="$OUT/src-$VARIANT"
JOBS="${NS_JOBS:-4}"
PIN=(taskset -c "${NS_BUILD_CPUS:-24-27}" nice -n 19)
WINCXX=x86_64-w64-mingw32-g++-posix
trap 'echo "NS_PATCHED_EXIT rc=$? $(date "+%F %T")"' EXIT
want="$(sha256sum "$PATCH" | cut -d' ' -f1) $COMMIT"
mkdir -p "$OUT/logs"
if [ -e "$TREE" ]; then
  [ "$(cat "$TREE/.net_shape_patched" 2>/dev/null)" = "$want" ] || { echo "$TREE exists, not made by this script with this patch" >&2; exit 1; }
else
  mkdir -p "$TREE"
  git -C "$YANE_DIR" archive --prefix=x/ "$COMMIT" source | tar -x -C "$TREE"
  ( cd "$TREE/x" && patch -p1 --forward --batch --no-backup-if-mismatch < "$PATCH" ) > "$OUT/logs/patch-$VARIANT.log"
  echo "$want" > "$TREE/.net_shape_patched"
fi
for e in "$@"; do
  [[ "$e" =~ ^NNUE_[a-z0-9]+_[0-9]+x2_[0-9]+_[0-9]+$ || "$e" =~ ^SFNN_halfkahm2_[0-9]+_15_32_k3k3$ ]] || { echo "bad edition $e" >&2; exit 2; }
  short="${e#NNUE_}"
  for os in linux win; do
    if [ "$os" = linux ]; then
      args=(COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_$e"); src=YaneuraOu-by-gcc; name="$VARIANT-$short-linux-avx2"
    else
      args=("COMPILER=$WINCXX" OS=Windows_NT TARGET_CPU=AVX2 PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_$e"); src=YaneuraOu-by-gcc.exe; name="$VARIANT-$short-win-avx2.exe"
    fi
    log="$OUT/logs/build-$name.log"
    if ! ( cd "$TREE/x/source" && "${PIN[@]}" make -j"$JOBS" clean "${args[@]}" && "${PIN[@]}" make -j"$JOBS" normal "${args[@]}" ) > "$log" 2>&1; then
      tail -n 30 "$log" >&2; echo "build failed: $name" >&2; exit 1
    fi
    cp "$TREE/x/source/$src" "$OUT/$name"
    echo "NS_PATCHED_BUILT $name $(sha256sum "$OUT/$name" | cut -d' ' -f1) patch=$(basename "$PATCH") $(date "+%F %T")" | tee -a "$OUT/BUILD_INFO_patched.txt"
  done
done
echo "NS_PATCHED_DONE"
