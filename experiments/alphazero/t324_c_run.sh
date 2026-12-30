#!/usr/bin/env bash
# Task 324 stage (c) (reports/task324_half_state1536.md §9): continue stage (b1)'s half-precision arm h from its epoch-1
# checkpoint to the end of epoch 8 (the adopted recipe at full size, no finish), then the record checks, the export and
# gate, and the loss lines. The games are a separate step (t324_c_judge_run.sh, queued by hand afterwards).
# Launch (and resume after a pause or a failure: the same command): scripts/detached.sh t324_c experiments/alphazero/t324_c_run.sh
# It first WAITS (up to 48 h) until the GPU is free for this run: $DATA_ROOT/work/task324/c/GO exists, or a log of the
# finish redo (logs/t326_*.log, e.g. t326_s1_*) has its T326F_ALL_DONE line; and nvidia-smi shows no compute app twice, 60 s apart.
# Pause: touch $DATA_ROOT/work/task324/c/PAUSE (the trainer saves and stops within 200 updates; remove it to resume).
# Markers in the detached log: T324C_GO, T324C_TRAINED, T324C_EXPORTED, T324C_LOSS <label> (done); T324C_PAUSED,
# T324C_CLIPPED (a float16 m/v at the limit, a NaN, or a non-finite FT weight), T324C_FAILED <step>, T324C_WAIT_TIMEOUT, T324C_SELFTEST_FAILED; always T324C_RUN_EXIT rc=N.
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh
unset T324_B1_OUT T324C_OUT                    # the default places only (the trainer's --out is in its run identity)
O="$DATA_ROOT/work/task324/c"
mkdir -p "$O"
trap 'echo "T324C_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
PY=("$VENV_PY" -B experiments/alphazero/t324_c_train.py)

if [ -e "$O/PAUSE" ]; then echo "T324C_PAUSED (PAUSE present at start) $(date '+%F %T')"; exit 75; fi
CUDA_VISIBLE_DEVICES="" taskset -c 12-15 "${PY[@]}" selftest || { echo "T324C_SELFTEST_FAILED"; exit 6; }

go_ok() {
  [ -e "$O/GO" ] && return 0
  grep -qs '^T326F_ALL_DONE ' "$DATA_ROOT"/logs/t326_*.log   # the finish redo's runs (t326_s1_*, Codex r2 mid 4)
}
gpu_free() {   # a failed query is not free (Codex r1 mid 2)
  local out
  out=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
  [ -z "$out" ]
}
T0=$(date +%s)
until go_ok && gpu_free && sleep 60 && gpu_free; do
  if [ -e "$O/PAUSE" ]; then echo "T324C_PAUSED (while waiting) $(date '+%F %T')"; exit 75; fi
  if [ $(( $(date +%s) - T0 )) -ge $(( 48 * 3600 )) ]; then echo "T324C_WAIT_TIMEOUT $(date '+%F %T')"; exit 4; fi
  sleep 60
done
echo "T324C_GO $(date '+%F %T') (GO file: $([ -e "$O/GO" ] && echo yes || echo no))"

loss() { CUDA_VISIBLE_DEVICES="" taskset -c 12-15 "${PY[@]}" losses || { echo "T324C_FAILED losses"; exit 9; }; }
if [ -e "$O/CLIPPED" ]; then echo "T324C_CLIPPED (earlier run)"; loss; exit 0; fi
CUDA_VISIBLE_DEVICES="" taskset -c 12-15 "${PY[@]}" prepare >> "$O/train.log" 2>&1 || { echo "T324C_FAILED prepare"; exit 9; }

if CUDA_VISIBLE_DEVICES="" "${PY[@]}" trained; then
  echo "T324C_TRAIN_SKIP already trained (finish and losses only) $(date '+%F %T')"   # not a training start (Codex r1 mid 4)
  rc=0
else
  echo "T324C_TRAIN_START $(date '+%F %T')"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,memory.used \
    --format=csv,noheader -lms 5000 >> "$O/smi.csv" &
  smi=$!
  taskset -c 12-15 "${PY[@]}" run >> "$O/train.log" 2>&1
  rc=$?
  kill "$smi"
  echo "T324C_TRAIN_END rc=$rc $(date '+%F %T')"
fi
case "$rc" in
  0) echo "T324C_TRAINED" ;;
  10) echo "T324C_CLIPPED"; loss; exit 0 ;;
  75) echo "T324C_PAUSED $(date '+%F %T')"; exit 75 ;;
  *) echo "T324C_FAILED train rc=$rc $(date '+%F %T')"; exit 9 ;;
esac
CUDA_VISIBLE_DEVICES="" taskset -c 12-15 nice -n 19 "${PY[@]}" finish >> "$O/train.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "T324C_FAILED finish rc=$rc $(date '+%F %T')"; loss; exit 9; fi
grep '^T324C_EXPORTED ' "$O/train.log" | tail -1
loss
