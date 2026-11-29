#!/usr/bin/env bash
# Task 249: 学習中の Task 247 の土台の途中保存を 15 分ごとに測り, 最初の隠れ層のユニットがいつ死ぬかを見る。
# 学習には触らない (train_state.pt を読むだけ)。11/4 09:40 で止める。
# 起動: scripts/detached.sh t249_snapshots bash experiments/alphazero/t249_snapshots.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
trap 'echo "T249_SNAPSHOTS_EXIT rc=$? $(date "+%F %T")"' EXIT
end=$(date -d '2026-11-04 09:40' +%s)
last=""
echo "T249_SNAPSHOTS_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
while [ "$(date +%s)" -lt "$end" ]; do
  f=$(ls -t "$DATA_ROOT"/models/task247_base_*/train_state.pt 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    stamp="$f $(stat -c %Y "$f")"
    if [ "$stamp" != "$last" ]; then
      OMP_NUM_THREADS=2 taskset -c 22-27 nice -n 19 ionice -c3 "$VENV_PY" -B experiments/alphazero/t249_internals.py \
        snapshot "$(dirname "$f")" 2>&1 | grep -E 'T249_SNAP|Error|error' || echo "T249_SNAP_FAILED $f"
      last="$stamp"
    fi
  fi
  sleep 900
done
