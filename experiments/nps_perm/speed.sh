#!/usr/bin/env bash
# Alternate A/B speed measurement of eval dirs with the same engine and positions.
# usage: speed.sh <out_dir> <rounds> <threads> <cpus> <go-limit> <eval_dir>...
# Each round runs every eval dir once (order rotates each round), fresh process each,
# usinewgame before each position. Results: <out_dir>/r<round>_<name>.json
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
out="$1"; rounds="$2"; threads="$3"; cpus="$4"; limit="$5"; shift 5
dirs=("$@")
E="${SPEED_ENGINE:-$DATA_ROOT/engines/yaneuraou_wide/wide-avxvnni-pgo}"   # SPEED_ENGINE: another build (12/6, SFNN 1536)
S="$DATA_ROOT/work/nps_perm/speed40.sfen"
mkdir -p "$out"
trap 'echo SPEED_EXIT rc=$?' EXIT
n=${#dirs[@]}
for ((r = 0; r < rounds; r++)); do
  for ((k = 0; k < n; k++)); do
    d="${dirs[$(( (r + k) % n ))]}"
    name=$(basename "$d")
    taskset -c "$cpus" "$VENV_PY" experiments/nps_perm/engine_run.py search --engine "$E" --eval-dir "$d" \
      --sfens "$S" --threads "$threads" --hash 1024 --go "$limit" --newgame-each \
      --log "$out/r${r}_${name}.log" > "$out/r${r}_${name}.json"
    echo "round $r $name done $(date +%T)"
  done
done
