#!/usr/bin/env bash
# Task 249: 24 個の述語を, 直した順位相関 (同じ値に平均の順位, 両側の偏相関) と,
# 開発用と重なる局面を除いた試験用で測り直す (Codex の点検 03:27 を受けて)。述語は直さない。
# 出力: $LOGS_DIR/task249_rescore.txt (1 行 1 つの述語)
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
P=experiments/alphazero/t249_predicates
OUT="$DATA_ROOT/logs/task249_rescore.txt"
: > "$OUT"
run() {  # <target> <unit> <predicate>
  local r
  r=$(T249_TARGET="$1" OMP_NUM_THREADS=1 nice -n 19 "$VENV_PY" -B experiments/alphazero/t249_neuron_eval.py \
      score "$2" "$3" --final 2>&1 | grep -E '^unit' | tr '\n' ' ')
  echo "target=${1:-l1} unit=$2 pred=$(basename "$3") $r" >> "$OUT"
}
jobs_l1() { for k in 0 1 2 3 4 5 6; do run "" "$k" "$P/unit$k.py"; done; }
jobs_ft_a() { for f in "$P"/ft_cards/p_card*_ft*.py; do k=$(basename "$f" | sed -E 's/p_card([0-9]+)_.*/\1/'); run ft "$k" "$f"; done; }
jobs_ft_b() { for k in 6 7 8 9 10 11; do run ft "$k" "$P/ft_cards/card$k.py"; done; }
jobs_causal() { k=0; for f in p503 p68 p489 p349 p94; do run "ft:_causal" "$k" "$P/ft_cards_causal/$f.py"; k=$((k + 1)); done; }
taskset -c 16-18 bash -c "$(declare -f run jobs_l1); P=$P OUT=$OUT VENV_PY=$VENV_PY; jobs_l1" &
taskset -c 19-21 bash -c "$(declare -f run jobs_ft_a); P=$P OUT=$OUT VENV_PY=$VENV_PY; jobs_ft_a" &
taskset -c 22-24 bash -c "$(declare -f run jobs_ft_b); P=$P OUT=$OUT VENV_PY=$VENV_PY; jobs_ft_b" &
taskset -c 25-27 bash -c "$(declare -f run jobs_causal); P=$P OUT=$OUT VENV_PY=$VENV_PY; jobs_causal" &
wait
echo "T249_RESCORE_DONE $(date '+%F %T') lines=$(wc -l < "$OUT")"
