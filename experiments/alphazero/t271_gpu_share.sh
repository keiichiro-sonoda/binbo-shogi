#!/usr/bin/env bash
# Task 271 (measurement only): how much total training throughput does the GPU give when 1, 2 or 3 copies of the
# adopted base recipe (HalfKP 512x2-8-96, batch 1024, lazy Adam, PSV stream) train at the same time?
# Background: with lazy Adam the trainer's single launch thread is the limit (Task 199); on 11/11 the GPU read 99%
# utilisation at 91 W of 165 W with one CPU thread saturated. Nothing trained here is kept.
#   usage: t271_gpu_share.sh <copies> <steps> [extra trainer args...]
#   prints T271 copies=<k> steps=<n> wall_s=<..> per copy and the mean GPU power / utilisation over the run.
# Each copy gets its own two P cores (12-15, 8-11, 4-7); CPU 0-3 stay free. Run with nothing that re-pins the trainers.
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
K=$1; N=$2; shift 2
DATA=${DATA_ROOT:-$HOME/binbo-shogi-data}
WORK=$DATA/work/task271_speed
CPUS=(12-15 8-11 4-7)
mkdir -p "$WORK"
( while :; do nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 2; done ) \
  > "$WORK/smi_k${K}.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
pids=()
for i in $(seq 0 $((K - 1))); do
  out=$WORK/k${K}_c${i}
  rm -rf "$out"
  (
    t0=$(date +%s.%N)
    taskset -c "${CPUS[$i]}" nice -n 19 "$VENV_PY" -B -m trainer.train_nnue --out "$out" \
      --psv-chunks "$DATA/public/suisho5_chunks/suisho5_c00${i}.bin:0:15987500" \
      --val-psv "$DATA/public/nodchip_suisho5_depth9/shuffled.bin:0:200000" --val-every-chunks 32 --epochs 2 \
      --mirror-cache "$DATA/caches/shared_8m_mirror_perm.npy" --qat --qat-tie --batch 1024 --scale-cp 600 --lr 6e-5 \
      --objective wdl --wdl-lambda 1.0 --factorize --augment-mirror --fast --lazy-ft-adam \
      --feature-dim 512 --hidden-dim 8 --hidden-dim2 96 --lr-schedule wsd --lr-decay-frac 1 --lr-min-frac 0.01 \
      --seed $((20271000 + i)) --max-steps "$N" "$@" > "$WORK/k${K}_c${i}.log" 2>&1
    rc=$?
    t1=$(date +%s.%N)
    echo "T271 copies=$K copy=$i steps=$N rc=$rc wall_s=$(echo "$t1 - $t0" | bc)"
    rm -rf "$out"
  ) &
  pids+=($!)
done
wait "${pids[@]}"
kill $SMI 2>/dev/null
awk -F', ' -v k="$K" 'NR>5 {p+=$1; u+=$2; m=($3>m)?$3:m; n++} END {printf "T271 copies=%s gpu_power_mean=%.1f gpu_util_mean=%.1f gpu_mem_max=%d samples=%d\n", k, p/n, u/n, m, n}' \
  "$WORK/smi_k${K}.csv"
