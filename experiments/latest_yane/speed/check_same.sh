#!/usr/bin/env bash
# 同じ結果かの照らし (E コアだけ, 速さは見ない)。評価関数は環境変数 LP_EVAL_DIR (既定は 12/24 の照らしの網 task313)。手本のエンジンと, 候補を「そのまま」と「P コアと答える差し込み (shim)」の 2 通りで比べる。
#   check_same.sh OUT CPU SHIM REF_ENGINE NAME=エンジン ...
#   1. 静的評価 5,000 局面  2. 24 局面 × 100 万ノード (1 スレッド, 256 MB)  3. 速さの測りの 38 局面 × 100 万ノード (同)  4. 深さ 16 の 20 局面
#   2 と 3 は指し手・評価値・ノード数・深さ・途中の読み筋の指紋, 4 は読み筋の行を全部。
# 最後の行は CHECK_SAME_OK か CHECK_SAME_NG。手本の記録 OUT/ref-*.json* は残る (38 局面の分は測りの 1 スレッドの手本に使う)。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
O=${1:?}; C=${2:?}; SHIM=${3:?}; REF=${4:?}; shift 4
D=${DATA_ROOT:-$HOME/binbo-shogi-data}; EV=${LP_EVAL_DIR:-$D/eval_dirs/task313_base_dk15b-full-sfnn1536-e8-ftperm}; P=$D/work/nps_perm
POS38=$D/work/search_change_20261223/run/speed38.sfen; mkdir -p "$O"; ok=1
exec 3>&1
waithold() { [ -e "${LP_HOLD:-/nonexistent}" ] || return 0; echo "TOOL_HOLD $1 $(date '+%F %T')" >&3; while [ -e "$LP_HOLD" ]; do sleep 15; done; echo "TOOL_HOLD_END $1 $(date '+%F %T')" >&3; }   # LP_HOLD のファイルがある間, 次の読みを始めない
one() {   # one 名前 エンジン 差し込み
  local n=$1 e=$2 s=$3; local R=(env LD_PRELOAD="$s" taskset -c "$C" nice -n 19 python3)
  waithold "$n"
  "${R[@]}" experiments/nps_perm/engine_run.py static --engine "$e" --eval-dir "$EV" --sfens "$P/static5000.sfen" --log "$O/$n-static.log" > "$O/$n-static.json"
  waithold "$n"
  "${R[@]}" tools/yaneuraou_win/usi_probe.py --engine "$e" --eval-dir "$EV" --positions "$D/work/task312/positions_24.txt" --nodes 1000000 --hash 256 --cpu "$C" --out "$O/$n-p24.jsonl" --tag "$n" > /dev/null
  waithold "$n"
  "${R[@]}" tools/yaneuraou_win/usi_probe.py --engine "$e" --eval-dir "$EV" --positions "$POS38" --nodes 1000000 --hash 256 --cpu "$C" --out "$O/$n-p38.jsonl" --tag "$n" > /dev/null
  waithold "$n"
  "${R[@]}" experiments/engine_speed/depth_probe.py --engine "$e" --eval-dir "$EV" --sfens "$P/search20.sfen" --depth 16 --cpu "$C" --out "$O/$n-d16.json" > /dev/null
}
compare() {   # compare 名前: 手本と照らす
  local n=$1 a b c d
  a=$(python3 experiments/yane_speedup/compare_same.py static "$O/ref-static.json" "$O/$n-static.json" --expect 5000 || true)
  b=$(python3 tools/yaneuraou_win/compare_probe.py "$O/ref-p24.jsonl" "$O/$n-p24.jsonl" | tail -1 || true)
  c=$(python3 tools/yaneuraou_win/compare_probe.py "$O/ref-p38.jsonl" "$O/$n-p38.jsonl" | tail -1 || true)
  d=$(python3 -c 'import json,sys
a,b=(json.load(open(f)) for f in sys.argv[1:]); r=a["results"]; s=b["results"]
print("same" if a["rc"]==b["rc"]==0 and len(r)==len(s)==20 and all(x["seq"] for x in r) and r==s else "DIFF")' "$O/ref-d16.json" "$O/$n-d16.json")
  echo "SAME $n static=$a p24=[$b] p38=[$c] depth16=$d"
  [ "$a" = 5000/5000 ] && [[ $b == *COMPARE_OK* ]] && [[ $c == *COMPARE_OK* ]] && [ "$d" = same ] || ok=0
}
[ -e "$O/ref-d16.json" ] || one ref "$REF" ""
for x in "$@"; do n=${x%%=*}; e=${x#*=}; for s in native shim; do one "$n-$s" "$e" "$([ $s = shim ] && echo "$SHIM" || true)"; compare "$n-$s"; done; done
[ $ok = 1 ] && echo CHECK_SAME_OK || { echo CHECK_SAME_NG; exit 1; }
