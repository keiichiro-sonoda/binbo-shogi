#!/usr/bin/env bash
# Same-result check of a modified build against a reference build (reports/yane_speedup.md):
#  static eval of 5,000 positions, depth 22 search of 20 positions (1 thread, hash 256, usinewgame each), and,
#  where the maintainer's tool is present, the entering-king declaration boundary (kachi 7/7; not in the public repository).
#  exits non-zero unless everything compared matched.
# usage: check_same.sh <engine> <out_dir> <cpu> [<reference engine>]   -> prints CHECK_SAME <engine> static a/b search a/b kachi rc
#  With a reference engine its records are made in <out_dir> first. Without one, the records of the 11/25 production build are read.
#  YS_EVAL_DIR (HalfKP 512x2-8-96 nn.bin folder), YS_STATIC (5,000 sfens), YS_SEARCH (20 sfens): your own files.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
E="$1"; O="$2"; C="$3"; REF="${4:-}"; mkdir -p "$O"; n=$(basename "$E")
R="$DATA_ROOT/work/nps_perm/t294"
EV="${YS_EVAL_DIR:-$DATA_ROOT/eval_dirs/task294_fin_full-both-e10-fx}"; S5="${YS_STATIC:-$R/static5000.sfen}"; S20="${YS_SEARCH:-$R/search20.sfen}"
PY="$VENV_PY"; [ -x "$PY" ] || PY=python3
one() {   # one <engine> <tag>
  taskset -c "$C" "$PY" experiments/nps_perm/engine_run.py static --engine "$1" --eval-dir "$EV" --sfens "$S5" --log "$O/static_$2.log" > "$O/static_$2.json"
  taskset -c "$C" "$PY" experiments/nps_perm/engine_run.py search --engine "$1" --eval-dir "$EV" --sfens "$S20" --threads 1 --hash 256 --go "depth 22" --newgame-each --log "$O/search_$2.log" > "$O/search_$2.json"
}
if [ -n "$REF" ]; then one "$REF" ref; RS="$O/static_ref.json"; RR="$O/search_ref.json"; else RS="$R/static_orig.json"; RR="$R/search_orig.json"; fi
one "$E" "$n"
if [ -f tools/denryusen/check_kachi.py ]; then
  set +e; taskset -c "$C" python3 tools/denryusen/check_kachi.py --engine "$E" --evaldir "$EV" > "$O/kachi_$n.txt" 2>&1; krc=$?; set -e
  kok=$(grep -c "^# 7/7" "$O/kachi_$n.txt" || true)
else krc=skipped; kok=skipped; fi
# strict comparison (review 1, middle): row counts, required keys and rc are checked; missing values never count as equal
set +e
ss=$(python3 experiments/yane_speedup/compare_same.py static "$RS" "$O/static_$n.json" --expect 5000); rs=$?
sr=$(python3 experiments/yane_speedup/compare_same.py search "$RR" "$O/search_$n.json" --expect 20); rr=$?
set -e
ok=1; [ "$rs" = 0 ] && [ "$rr" = 0 ] || ok=0
[ "$krc" = skipped ] || { [ "$krc" = 0 ] && [ "$kok" = 1 ]; } || ok=0
echo "CHECK_SAME $n static $ss search $sr kachi_rc $krc kachi_7of7 $kok $([ $ok = 1 ] && echo ALL_SAME || echo NOT_SAME)"
[ $ok = 1 ]
