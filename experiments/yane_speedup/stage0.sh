#!/usr/bin/env bash
# Stage 0: where does search time go? (no engine change; measurement builds from engines/yaneuraou_prof/build.sh)
# usage: stage0.sh <out_dir> <rounds>
#  1 thread, CPU 4: yane-plain and yane-prof alternately (order rotates), go depth 17, 40 positions, usinewgame each
#  then yane-gprof once (gmon.out -> gprof flat profile), then yane-prof at 20 threads (CPU 4-11,16-27), movetime 1500, 2 runs
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
out="$1"; rounds="$2"
P="$DATA_ROOT/engines/yaneuraou_prof"
EV="$DATA_ROOT/eval_dirs/task294_fin_full-both-e10-fx"
S="$DATA_ROOT/work/nps_perm/speed40.sfen"
mkdir -p "$out"
trap 'echo STAGE0_EXIT rc=$?' EXIT
run() { local tag=$1 eng=$2 cpus=$3 thr=$4 lim=$5
  taskset -c "$cpus" "$VENV_PY" experiments/nps_perm/engine_run.py search --engine "$P/$eng" --eval-dir "$EV" --sfens "$S" \
    --threads "$thr" --hash 1024 --go "$lim" --newgame-each --log "$out/$tag.log" --stderr-file "$out/$tag.err" > "$out/$tag.json"
  echo "$tag done $(date +%T)"; }
arms=(yane-plain yane-prof)
for ((r = 0; r < rounds; r++)); do
  for ((k = 0; k < 2; k++)); do e="${arms[$(( (r + k) % 2 ))]}"; run "r${r}_${e}" "$e" 4 1 "depth 17"; done
done
rm -f "$P/gmon.out"
run gprof_t1 yane-gprof 4 1 "depth 17"
gprof -b -p "$P/yane-gprof" "$P/gmon.out" > "$out/gprof_flat.txt" 2>&1 || echo "gprof failed"
for r in 0 1; do run "t20_r${r}_yane-prof" yane-prof 4-11,16-27 20 "movetime 1500"; done
