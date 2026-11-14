#!/usr/bin/env bash
# Task 264: 変換した tatara の試しのネットに, 今の採用の仕上げ (Task 260 と同じ引数, F204 の作り方) をかける。
# 仕上げが量子化のずれを吸収するかを見るための試し (強さは見ない)。終わりの印: T264_FIN_EXIT rc=N。
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export PYTHONPATH=$PWD
D=$HOME/binbo-shogi-data
INIT=$D/work/task264/conv60/nnue_final.pt
OUT=$D/work/task264/fin60
LOG=$D/logs/tatara/t264_fin_$(date '+%Y%m%d-%H%M%S').log
trap 'echo "T264_FIN_EXIT rc=$? $(date "+%F %T")" >> "$LOG"' EXIT
exec >>"$LOG" 2>&1
echo "=== T264_FIN_START $(date '+%F %T') binbo=$(git rev-parse --short HEAD)"
if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; then
  echo "GPU busy; not starting"; exit 3
fi
taskset -c 12-15 "$VENV_PY" -m trainer.train_nnue --out "$OUT" "$D/caches/shared_64m_qs129" \
  --manifest "$D/work/task205/F204.json" --qat --qat-tie --feature-dim 512 --hidden-dim 8 --hidden-dim2 96 \
  --batch 1024 --scale-cp 600 --factorize --augment-mirror --mirror-cache "$D/caches/shared_8m_mirror_perm.npy" \
  --fast --lazy-ft-adam --objective wdl --wdl-lambda 1.0 --checkpoint-minutes 10 --resume --lr 1e-5 --epochs 2 \
  --init-weights "$INIT" --seed 20260625
echo "=== fin rc=$? $(date '+%F %T')"
"$VENV_PY" -B -m trainer.qat_eval "$OUT" "$D/work/task264/conv60/sfens1000.txt" --weights nnue_final.pt
