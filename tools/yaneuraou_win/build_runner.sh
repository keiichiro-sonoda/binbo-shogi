#!/usr/bin/env bash
# 対局の進行役 (このリポジトリの binbo-shogi。判定で使う `yane-vs-yane-ex`) を, 母艦で Windows 向けにビルドする
# (Dell のノートの中で判定と同じ形の対局を流すため。2026-11-24。記録は reports/dell_engine.md)。
#
#   tools/yaneuraou_win/build_runner.sh
#
# ソース (src/, Cargo.toml, Cargo.lock) は変えない。ビルドの指定だけを環境変数で足す:
#   --target x86_64-pc-windows-gnu          Rust の Windows 向けの部品 (`rustup target add` で入れる)
#   リンカ x86_64-w64-mingw32-gcc           Ubuntu の mingw-w64
#   -C target-cpu=x86-64-v3                 リポジトリの .cargo/config.toml は target-cpu=native (母艦の CPU 向け) なので,
#                                           Windows 向けだけ, Dell の CPU でも動く指定に置き換える (AVX2 まで)
#   --locked --offline                      新しいダウンロードをしない (足りなければ失敗して止まる)
# 出力の置き場は $OUT (git の外)。リポジトリの target/ には触らない。
#
# 変えられるもの (環境変数): WIN_OUT, WIN_JOBS (既定 8), WIN_BUILD_CPUS (既定 16-27)。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

OUT="${WIN_OUT:-$DATA_ROOT/work/dell_engine/build}"
JOBS="${WIN_JOBS:-8}"
BUILD_CPUS="${WIN_BUILD_CPUS:-16-27}"
TRIPLE=x86_64-pc-windows-gnu
TDIR="$OUT/rust_target"
LINKER=x86_64-w64-mingw32-gcc

die() { echo "build_runner.sh: $*" >&2; exit 1; }
trap 'echo "WIN_RUNNER_EXIT rc=$? $(date "+%F %T")"' EXIT
command -v "$LINKER" > /dev/null || die "no linker: $LINKER"
rustup target list --installed | grep -qx "$TRIPLE" || die "the Rust target $TRIPLE is not installed (install it with: rustup target add $TRIPLE)"
mkdir -p "$OUT/logs"

log="$OUT/logs/build-runner.log"
if ! ( cd "$REPO" && \
       CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$LINKER" \
       CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-C target-cpu=x86-64-v3" \
       taskset -c "$BUILD_CPUS" nice -n 19 \
       cargo build --release --locked --offline --target "$TRIPLE" --target-dir "$TDIR" -j "$JOBS" ) > "$log" 2>&1; then
  tail -n 30 "$log" >&2
  die "build failed (log: $log)"
fi
cp "$TDIR/$TRIPLE/release/binbo-shogi.exe" "$OUT/binbo-shogi.exe"

{
  echo "windows build of the match runner (tools/yaneuraou_win/build_runner.sh)"
  echo "date: $(date "+%F %T %Z")"
  echo "repo: $(git -C "$REPO" rev-parse HEAD)  last commit touching src/ Cargo.toml Cargo.lock: $(git -C "$REPO" log -1 --format=%H -- src Cargo.toml Cargo.lock)"
  echo "uncommitted changes in src/ Cargo.toml Cargo.lock: $(git -C "$REPO" status --porcelain -- src Cargo.toml Cargo.lock | wc -l)"
  echo "rustc: $(rustc --version)   cargo: $(cargo --version)"
  echo "linker: $("$LINKER" --version | head -1)"
  echo "command: CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=$LINKER CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS='-C target-cpu=x86-64-v3' cargo build --release --locked --offline --target $TRIPLE --target-dir $TDIR -j $JOBS"
  echo "sha256: $(sha256sum "$OUT/binbo-shogi.exe" | cut -d' ' -f1)  binbo-shogi.exe  ($(stat -c %s "$OUT/binbo-shogi.exe") bytes)"
  echo "imported DLLs: $(x86_64-w64-mingw32-objdump -p "$OUT/binbo-shogi.exe" | sed -n 's/^\s*DLL Name: //p' | sort | tr '\n' ' ')"
  echo "linux runner for comparison (not modified): $(sha256sum "$REPO/target/release/binbo-shogi" 2>/dev/null | cut -d' ' -f1)  target/release/binbo-shogi"
} > "$OUT/BUILD_INFO_runner.txt"
cat "$OUT/BUILD_INFO_runner.txt"
echo "WIN_RUNNER_DONE out=$OUT"
