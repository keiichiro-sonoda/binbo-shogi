#!/usr/bin/env bash
# Task 276 (measurement): a real training of the adopted base recipe over the first N ranges of chunk 0 (one epoch),
# to see the wall time per chunk and where it goes (CHUNK_TIMING). The output directory is removed at the end.
#   experiments/alphazero/t276_e2e.sh <tag> <ranges> [trainer flags...]     e.g.  t276_e2e.sh fused 3 --fused-ft
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
tag="$1"; n="$2"; shift 2
data="${DATA_ROOT:-$HOME/binbo-shogi-data}"
out="$data/work/task276_speed/run_$tag"; log="$data/work/task276_speed/e2e_$tag.log"
c="$data/public/suisho5_chunks/suisho5_c000.bin"; specs=""
for i in $(seq 0 $((n - 1))); do specs+="${specs:+,}$c:$((i * 15987500)):$(((i + 1) * 15987500))"; done
trap 'rm -rf "$out"; echo "T276_E2E_EXIT tag=$tag rc=$?" >> "$log"' EXIT
rm -rf "$out"; mkdir -p "$out"
date '+T276_E2E_START %F %T' > "$log"
taskset -c 12-15 "$VENV_PY" -m trainer.train_nnue --out "$out" --psv-chunks "$specs" \
  --val-psv "$data/public/nodchip_suisho5_depth9/shuffled.bin:0:200000" --val-every-chunks "$n" --epochs 1 \
  --mirror-cache "$data/caches/shared_8m_mirror_perm.npy" --qat --qat-tie --batch 1024 --scale-cp 600 --lr 6e-5 \
  --objective wdl --wdl-lambda 1.0 --factorize --augment-mirror --fast --checkpoint-minutes 10 --resume \
  --lazy-ft-adam --feature-dim 512 --hidden-dim 8 --hidden-dim2 96 --lr-schedule wsd --lr-decay-frac 1 \
  --lr-min-frac 0.01 --seed 20260625 "$@" >> "$log" 2>&1
date '+T276_E2E_END %F %T' >> "$log"
