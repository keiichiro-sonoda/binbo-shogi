#!/usr/bin/env bash
# Build the sped-up YaneuraOu for the i7-14700KF (reports/engine_speed_1536.md).
#
#   experiments/engine_speed/build_fast.sh OUT_NAME EDITION EVAL_DIR [BENCH_CPUS] [EXTRA_CPPFLAGS]
#     EDITION   : SFNN_halfkahm2_1536_15_32_k3k3 or NNUE_halfkp_512x2_8_96 (others build, but were not measured)
#     EVAL_DIR  : a net of that shape, used only for the PGO training runs (bench)
#     BENCH_CPUS: CPUs on which `bench` runs once each (default "8,20": one P-core and one E-core, so that both kernels of
#                 the core-type dispatch get profiled)
#     EXTRA_CPPFLAGS: e.g. -DBINBO_PRIVATE_NET (network in private huge pages; faster for one process, slower with many)
#
# Source: upstream 820940e (git archive of $YANE_DIR, the clone is not changed) + the project's own
# combined-ABCDE-hm2-dx-speed.diff (engines_patches/yaneuraou/, GPL-3.0).
# Build: g++ 13.3, TARGET_CPU=AVXVNNI, LTO, PGO the same as `make pgo`
# (profgen -> bench -> touch -> profuse) but with the bench runs pinned. Compiles run on CPU 20-27 at nice 10.
# Output: $SPEED_WORK/bin/OUT_NAME (SPEED_WORK defaults to $DATA_ROOT/work/speed1536) and a line in BUILD_INFO.txt.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO/scripts/env.sh"
out=${1:?out name}; ed=${2:?edition}; ev=${3:?eval dir}; bc=${4:-8,20}; ex=${5:-}
W=${SPEED_WORK:-$DATA_ROOT/work/speed1536}
PATCH=$REPO/engines_patches/yaneuraou/combined-ABCDE-hm2-dx-speed.diff
COMMIT=820940ee31762ad598a9156a615b4b896ab8b321
[ -s "$ev/nn.bin" ] || { echo "no nn.bin in $ev" >&2; exit 2; }
B=$W/pgo_trees/$out; rm -rf "${B:?}"; mkdir -p "$B/build" "$W/bin" "$W/logs"
git -C "$YANE_DIR" archive --prefix=x/ "$COMMIT" source | tar -x -C "$B"
( cd "$B/x" && patch -p1 --forward --batch --no-backup-if-mismatch < "$PATCH" ) > "$W/logs/patch-$out.log"
ln -s "$(cd "$ev" && pwd)" "$B/x/build_eval"
log=$W/logs/build-$out.log
M=(COMPILER=g++ TARGET_CPU=AVXVNNI PYTHON=python3 "YANEURAOU_EDITION=YANEURAOU_ENGINE_$ed" "EXTRA_CPPFLAGS=$ex" .DEFAULT_GOAL=YaneuraOu-by-gcc)
PIN=(taskset -c 20-27 nice -n 10)
{
  cd "$B/x/source"
  "${PIN[@]}" make -j8 clean "${M[@]}"
  "${PIN[@]}" make run_python_script "${M[@]}"   # generates the architecture header (profgen/profuse do not)
  "${PIN[@]}" make -j8 profgen "${M[@]}"
  for c in ${bc//,/ }; do echo "BENCH on cpu $c"; taskset -c "$c" ./YaneuraOu-by-gcc EvalDir ../build_eval , bench , quit > /dev/null; done
  find . -name '*.cpp' -o -name '*.h' | xargs touch
  "${PIN[@]}" make -j8 profuse "${M[@]}"
} > "$log" 2>&1 || { tail -30 "$log"; exit 1; }
if grep -qi "corrupt\|profile count data file not found\|coverage mismatch" "$log"; then echo "WARN profile messages in $log"; fi
cp "$B/x/source/YaneuraOu-by-gcc" "$W/bin/$out"
echo "BUILT $out $(sha256sum "$W/bin/$out" | cut -d' ' -f1) edition=$ed bench_cpus=$bc flags=[$ex] patch=$(sha256sum "$PATCH" | cut -c1-16) $(date '+%F %T')" | tee -a "$W/BUILD_INFO.txt"
rm -rf "${B:?}"
