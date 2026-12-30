#!/usr/bin/env bash
# Task 324 stage (b1) (reports/task324_half_state1536.md §7): the two one-epoch arms in a row on the GPU, then the
# fixed rules. h (float16 moments at m 2^25, v 2^34) first, then j (float32 rounding-only copy).
# Launch (and resume after a pause or a failure: the same command): scripts/detached.sh t324_b1 experiments/alphazero/t324_b1_run.sh
# Pause: touch $DATA_ROOT/work/task324/b1/PAUSE (the running arm saves and stops within 200 updates; remove it to resume)
# Markers in the detached log: T324_B1 <label> (done), T324_B1_PAUSED, T324_B1_FAILED, T324_B1_CAP, T324_B1_GPU_BUSY,
# T324_B1_SELFTEST_FAILED; always T324_B1_RUN_EXIT rc=N and DETACHED_DONE.
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh
export T324_B1_OUT="$DATA_ROOT/work/task324/b1"
O="$T324_B1_OUT"
mkdir -p "$O"
trap 'echo "T324_B1_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
T0=$(date +%s)
CAP_MIN=270      # the second arm does not start fresh after 4.5 hours (the first is expected to take about 2.7)

if [ -e "$O/PAUSE" ]; then echo "T324_B1_PAUSED (PAUSE present at start) $(date '+%F %T')"; exit 75; fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "T324_B1_GPU_BUSY $(date '+%F %T')"; exit 5
fi
"$VENV_PY" -B experiments/alphazero/t324_b1.py selftest || { echo "T324_B1_SELFTEST_FAILED b1"; exit 6; }
PYTHONPATH=. "$VENV_PY" -B trainer/test_sfnn_tail_cli.py >/dev/null 2>&1 || { echo "T324_B1_SELFTEST_FAILED cli"; exit 6; }

judge() {   # the label line, or a failure marker (review r1: a failed judge is not a clean end)
  "$VENV_PY" -B experiments/alphazero/t324_b1.py judge || { echo "T324_B1_FAILED judge"; exit 9; }
}
if [ -e "$O/h.CLIPPED" ]; then echo "T324_B1_CLIPPED h (earlier run)"; judge; exit 0; fi

for arm in h j; do
  if [ -e "$O/$arm.DONE" ]; then echo "T324_B1_ARM_SKIP $arm (done)"; continue; fi
  el=$(( ($(date +%s) - T0) / 60 ))
  if [ ! -e "$O/runs/$arm" ] && [ "$el" -ge "$CAP_MIN" ]; then echo "T324_B1_CAP before $arm (${el} min)"; exit 7; fi
  echo "T324_B1_ARM_START $arm $(date '+%F %T')"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,memory.used \
    --format=csv,noheader -lms 2000 >> "$O/$arm.smi.csv" &
  smi=$!
  taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/t324_b1.py run --arm "$arm" >> "$O/$arm.log" 2>&1
  rc=$?
  kill "$smi"
  echo "T324_B1_ARM_END $arm rc=$rc $(date '+%F %T')"
  case "$rc" in
    0) ;;
    10) echo "T324_B1_CLIPPED $arm"; judge; exit 0 ;;
    75) echo "T324_B1_PAUSED $arm $(date '+%F %T')"; exit 75 ;;
    *) echo "T324_B1_FAILED $arm rc=$rc $(date '+%F %T')"; exit 9 ;;
  esac
done
judge
