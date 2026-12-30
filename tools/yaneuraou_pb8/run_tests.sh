#!/usr/bin/env bash
# pb8 の確かめ (pb8_tests.py) を流して, 出力を作業フォルダの results/<名前>.log に残す。
#
#   tools/yaneuraou_pb8/run_tests.sh                 # fixtures te tb tc tf ta td を順に
#   tools/yaneuraou_pb8/run_tests.sh tb tc           # 選んだものだけ
#
# 先に build.sh でビルドしておく。trainer/progress.py が別の作業ツリーにあるときは
# PB8_TRAINER_ROOT=<リポジトリの根> を付ける。CPU は 4〜11 と 16〜27 のうち最大 6 個を使う
# (速さの測定 td は 1 個だけ)。GPU は使わない。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"
export PYTHONDONTWRITEBYTECODE=1          # trainer/ に __pycache__ を作らない
export PYTHONUNBUFFERED=1                 # 途中の行もすぐログに出す

WORK="${PB8_WORK:-$DATA_ROOT/work/task269/engine_test}"
mkdir -p "$WORK/results"

tests=("$@")
[ "${#tests[@]}" -gt 0 ] || tests=(fixtures te tb tc tf ta td)

rc=0
for t in "${tests[@]}"; do
  extra=()
  log="$t.log"
  if [ "$t" = td ]; then
    # 速さ: 繰り返しの数, 置く CPU, 結果の名前は変えられる (例: PB8_TD_CPU=26 PB8_TD_OUT=td_ecore.json)
    extra=(--reps "${PB8_TD_REPS:-8}" --cpu "${PB8_TD_CPU:-6}" --out "${PB8_TD_OUT:-td.json}")
    log="$(basename "${PB8_TD_OUT:-td.json}" .json).log"
  fi
  echo "=== $t  $(date '+%Y-%m-%d %H:%M:%S')"
  "$VENV_PY" "$HERE/pb8_tests.py" "$t" "${extra[@]}" 2>&1 | tee "$WORK/results/$log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "=== $t FAILED"; rc=1; }
done
echo "RUN_TESTS_DONE rc=$rc"
exit "$rc"
