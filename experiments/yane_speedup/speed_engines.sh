#!/usr/bin/env bash
# Alternate speed measurement of engine builds with the same eval and positions (order rotates each round).
# usage: speed_engines.sh <out_dir> <rounds> <threads> <cpus> <go-limit> <engine>...   -> <out_dir>/r<round>_<name>.json
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
out="$1"; rounds="$2"; threads="$3"; cpus="$4"; limit="$5"; shift 5
engs=("$@"); n=${#engs[@]}
EV="${YS_EVAL_DIR:-$DATA_ROOT/eval_dirs/task294_fin_full-both-e10-fx}"   # YS_EVAL_DIR, YS_SPEED: your own files (engines_patches/yaneuraou/README.md)
S="${YS_SPEED:-$DATA_ROOT/work/nps_perm/speed40.sfen}"
PY="$VENV_PY"; [ -x "$PY" ] || PY=python3
mkdir -p "$out"
trap 'echo SPEED_EXIT rc=$?' EXIT
for ((r = 0; r < rounds; r++)); do
  for ((k = 0; k < n; k++)); do
    e="${engs[$(( (r + k) % n ))]}"; name=$(basename "$e")
    taskset -c "$cpus" "$PY" experiments/nps_perm/engine_run.py search --engine "$e" --eval-dir "$EV" --sfens "$S" \
      --threads "$threads" --hash 1024 --go "$limit" --newgame-each --log "$out/r${r}_${name}.log" > "$out/r${r}_${name}.json"
    echo "round $r $name done $(date +%T)"
  done
done
