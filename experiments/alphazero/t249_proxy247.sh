#!/usr/bin/env bash
# Task 249: Task 247 の 16 腕の nn.bin がそろったら, 判定 (236_t247_decide.sh) が終わる前に代理の値を計算する
# (事前登録 reports/task249_internals.md の 7.2)。対局の記録と結果は読まない。
# 起動: scripts/detached.sh t249_proxy247 bash experiments/alphazero/t249_proxy247.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
trap 'echo "T249_PROXY247_EXIT rc=$? $(date "+%F %T")"' EXIT
names=$("$VENV_PY" -B -c "import sys; sys.path.insert(0, 'experiments/alphazero'); import t249_internals as u; print(' '.join(u.t247_arms()[1]))")
echo "T249_PROXY247_WAIT $(date '+%F %T') HEAD=$(git rev-parse --short HEAD) arms: $names"
while :; do
  missing=0
  for n in $names; do [ -s "$DATA_ROOT/eval_dirs/$n/nn.bin" ] || missing=$((missing + 1)); done
  [ "$missing" -eq 0 ] && break
  if [ -s "$DATA_ROOT/work/queue/xeon/done/236_t247_decide.sh.rc" ]; then
    echo "T249_PROXY247_LATE decide finished before all nn.bin existed ($missing missing)"; exit 3
  fi
  sleep 600
done
if [ -s "$DATA_ROOT/work/queue/xeon/done/236_t247_decide.sh.rc" ]; then
  echo "T249_PROXY247_LATE decide already finished"; exit 3
fi
echo "T249_PROXY247_START $(date '+%F %T')"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 taskset -c 16-21 nice -n 19 \
  "$VENV_PY" -B experiments/alphazero/t249_internals.py proxy247 || exit 1
[ -s "$DATA_ROOT/work/queue/xeon/done/236_t247_decide.sh.rc" ] && echo "T249_PROXY247_LATE decide finished during the run"
echo "T249_PROXY247_DONE $(date '+%F %T') sha256=$(sha256sum "$DATA_ROOT/logs/task249_proxy.json" | cut -c1-16)"
