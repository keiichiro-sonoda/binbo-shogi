#!/usr/bin/env bash
# Task 249: 512x2-8-96 の土台の学習の初めを CPU でなぞり, 最初の隠れ層のユニットがいつ動かなくなるかを見る
# (事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。D16w512 の最初のチャンクで, --max-steps で止めて重みを測る。
# 起動: scripts/detached.sh t249_replay bash experiments/alphazero/t249_replay.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh >/dev/null
trap 'echo "T249_REPLAY_EXIT rc=$? $(date "+%F %T")"' EXIT
D=$DATA_ROOT
run() {  # <名前> <seed> <更新> [足す引数...]
  local name=$1 seed=$2 steps=$3; shift 3
  local o=$D/work/task249/replay/$name
  rm -rf "$o"; mkdir -p "$o"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 PYTHONPATH=. taskset -c 16-27 nice -n 19 "$VENV_PY" -B -m trainer.train_nnue \
    --out "$o" --psv-chunks "$D/public/nodchip_suisho5_depth9/train_first64m.bin:0:15987500" \
    --val-psv "$D/public/nodchip_suisho5_depth9/shuffled.bin:0:200000" --val-every-chunks 1 --epochs 1 \
    --mirror-cache "$D/caches/shared_8m_mirror_perm.npy" --qat --qat-tie --feature-dim 512 --hidden-dim 8 \
    --hidden-dim2 96 --batch 1024 --scale-cp 600 --lr 6e-5 --objective wdl --factorize --augment-mirror --fast \
    --lazy-ft-adam --device cpu --seed "$seed" --max-steps "$steps" "$@" > "$o.log" 2>&1 || { echo "T249_REPLAY_FAIL $name train"; FAILED=1; return 1; }
  local m  # 測れたことを確かめてから消す (Codex の点検 06:27)
  m=$(OMP_NUM_THREADS=4 taskset -c 16-21 nice -n 19 "$VENV_PY" -B experiments/alphazero/t249_init_units.py dir "$o" "$name" \
    2>&1 | grep T249_INIT) || { echo "T249_REPLAY_FAIL $name measure (kept $o)"; FAILED=1; return 1; }
  echo "$m"
  rm -rf "$o"
}
run replay_s22_200 20260622 200 --wdl-lambda 1.0
run replay_s23_200 20260623 200 --wdl-lambda 0.7
for n in 25 50 100 1000; do run "replay_s21_$n" 20260621 "$n" --wdl-lambda 1.0; done
[ "${FAILED:-0}" = 0 ] || exit 1
echo "T249_REPLAY_DONE $(date '+%F %T')"
