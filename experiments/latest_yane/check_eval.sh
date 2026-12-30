#!/usr/bin/env bash
# Task 333: 同じ評価関数で, 候補のエンジンの静的評価 5,000 局面が基準のエンジンと全部同じかを照らす (指し手の強さは見ない)。
#   check_eval.sh OUT CPU REF=エンジン NAME=エンジン ... -- EVAL_DIR ...
#   局面は $LY_SFENS (既定は $DATA_ROOT/work/nps_perm/static5000.sfen)。最後の行は CHECK_EVAL_OK か CHECK_EVAL_NG。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
O=${1:?}; C=${2:?}; shift 2; eng=(); while [ "${1:?-- がない}" != -- ]; do eng+=("$1"); shift; done; shift
mkdir -p "$O"; S=${LY_SFENS:-${DATA_ROOT:-$HOME/binbo-shogi-data}/work/nps_perm/static5000.sfen}; ok=1; ref=${eng[0]%%=*}
for ev in "$@"; do n=$(basename "$ev")
  for x in "${eng[@]}"; do taskset -c "$C" nice -n 19 python3 experiments/nps_perm/engine_run.py static --engine "${x#*=}" --eval-dir "$ev" \
      --sfens "$S" --log "$O/$n-${x%%=*}.log" > "$O/$n-${x%%=*}.json"; done
  for x in "${eng[@]:1}"; do r=$(python3 experiments/yane_speedup/compare_same.py static "$O/$n-$ref.json" "$O/$n-${x%%=*}.json" --expect 5000) || ok=0
    echo "STATIC $n $ref vs ${x%%=*}: $r"; done
done
[ $ok = 1 ] && echo CHECK_EVAL_OK || { echo CHECK_EVAL_NG; exit 1; }
