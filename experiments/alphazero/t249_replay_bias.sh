#!/usr/bin/env bash
# Task 249: 最初の隠れ層のバイアスを +0.5 で始めると, 512x2-8-96 の土台のユニットが落ちるのを防げるか
# (事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。t249_replay_warmup.sh と同じなぞりで 3,000 更新。
# 起動: scripts/detached.sh t249_replay_bias bash experiments/alphazero/t249_replay_bias.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
trap 'echo "T249_BIAS_EXIT rc=$? $(date "+%F %T")"' EXIT
D=$DATA_ROOT
run() {  # <名前> <seed> [足す引数...]
  local name=$1 seed=$2; shift 2
  local o=$D/work/task249/replay/$name
  rm -rf "$o"; mkdir -p "$o"
  T249_L0_BIAS=0.5 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 PYTHONPATH=. taskset -c 16-27 nice -n 19 "$VENV_PY" -B \
    experiments/alphazero/t249_train_bias.py \
    --out "$o" --psv-chunks "$D/public/nodchip_suisho5_depth9/train_first64m.bin:0:15987500" \
    --val-psv "$D/public/nodchip_suisho5_depth9/shuffled.bin:0:200000" --val-every-chunks 1 --epochs 1 \
    --mirror-cache "$D/caches/shared_8m_mirror_perm.npy" --qat --qat-tie --feature-dim 512 --hidden-dim 8 \
    --hidden-dim2 96 --batch 1024 --scale-cp 600 --lr 6e-5 --objective wdl --factorize --augment-mirror --fast \
    --lazy-ft-adam --device cpu --seed "$seed" --max-steps 3000 "$@" > "$o.log" 2>&1 || { echo "T249_BIAS_FAIL $name train"; FAILED=1; return 1; }
  echo "T249_BIAS_VAL $name $(grep -o 'chunk_validation.*' "$o.log" | tail -1) $(grep -o 't249_train_bias.*' "$o.log")"
  local m  # 測れたことを確かめてから消す (Codex の点検 06:27)
  m=$(OMP_NUM_THREADS=4 taskset -c 16-21 nice -n 19 "$VENV_PY" -B experiments/alphazero/t249_init_units.py dir "$o" "$name" \
    2>&1 | grep T249_INIT) || { echo "T249_BIAS_FAIL $name measure (kept $o)"; FAILED=1; return 1; }
  echo "$m"
  rm -rf "$o"
}
for s in 20260621 20260622 20260623; do
  lam=1.0; [ "$s" = 20260623 ] && lam=0.7
  run "b05_s${s: -2}_3000" "$s" --wdl-lambda "$lam"
done
[ "${FAILED:-0}" = 0 ] || exit 1
echo "T249_BIAS_DONE $(date '+%F %T')"
