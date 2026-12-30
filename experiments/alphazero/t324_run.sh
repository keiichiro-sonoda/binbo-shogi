#!/usr/bin/env bash
# Task 324 stage (a) (reports/task324_half_state1536.md §3): four short runs of the real trainer at SFNN 1536 with
# Task 313's base command + the fast path (--sfnn-fused-tail --ft-warps 4,4,16,4), 24 chunks each, moments every
# 1000 updates, then the fixed rules. Measurement only (the weights are removed after each run).
#   j1: float32, lr 6.00001e-5 (rounding-only copy)  -> t324_stage_a.py scale picks the float16 scales from j1
#   h1: --ft-state-half at those scales, lr 6e-5
#   h2: the same, lr 6.00001e-5
#   j2: float32, lr 5.99999e-5 (rounding-only copy)
# Then t324_stage_a.py judge. Launch: scripts/detached.sh t324_a experiments/alphazero/t324_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh
export SPEED1536_OUT="$DATA_ROOT/work/task324"
mkdir -p "$SPEED1536_OUT"
trap 'echo "T324_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
T0=$(date +%s)
CAP_MIN=100      # no run starts after this many minutes (the GPU budget of stage (a) is 2 hours)
FAST="--extra=--sfnn-fused-tail --extra=--ft-warps --extra=4,4,16,4 --no-profile --chunks 24 --stats-every 1000"

if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "T324_GPU_BUSY"; exit 5
fi
"$VENV_PY" -B experiments/alphazero/t324_stage_a.py selftest || exit 6
"$VENV_PY" -B experiments/alphazero/speed1536_test.py >/dev/null 2>&1 || { echo "T324_PROBE_TEST_FAILED"; exit 6; }

run() {   # name, probe args
  local el=$(( ($(date +%s) - T0) / 60 ))
  if [ "$el" -ge "$CAP_MIN" ]; then echo "T324_CAP_REACHED before $1 (${el} min)"; exit 7; fi
  # shellcheck disable=SC2086
  bash experiments/alphazero/speed1536_run.sh "$1:$2"
  grep -q "^epoch=1 chunk=24/200 " "$SPEED1536_OUT/$1.log" || { echo "T324_RUN_SHORT $1"; exit 8; }
  echo "T324_RUN_DONE $1 $(date '+%F %T')"
}

run j1 "$FAST --lr 6.00001e-5"
"$VENV_PY" -B experiments/alphazero/t324_stage_a.py scale || exit 4
SV=$("$VENV_PY" -c "import json;print(json.load(open('$SPEED1536_OUT/t324_scale.json'))['v_scale_log2'])")
SM=$("$VENV_PY" -c "import json;print(json.load(open('$SPEED1536_OUT/t324_scale.json'))['m_scale_log2'])")
HALF="--half --half-v-scale-log2 $SV --half-m-scale-log2 $SM"
run h1 "$FAST $HALF"
run h2 "$FAST $HALF --lr 6.00001e-5"
run j2 "$FAST --lr 5.99999e-5"
"$VENV_PY" -B experiments/alphazero/t324_stage_a.py judge
