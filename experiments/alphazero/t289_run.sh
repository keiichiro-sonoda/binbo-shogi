#!/usr/bin/env bash
# Task 289: train the six new arms on the GPU one after another (four with --ft-state-half, two fused-path seeds),
# queue each arm's games as it is exported, then queue the reading (reports/task289_half_state.md).
#   scripts/detached.sh t289_run experiments/alphazero/t289_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T289_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T289_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py selftest || exit $?
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py start || exit $?
for arm in HF_s1 HF_s2 HF_s3 HF_s4 FU_s3 FU_s4; do
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py train "$arm" || exit $?
  taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py enqueue "$arm" || exit $?
  if [ "$arm" = HF_s2 ]; then   # report section 4: the early stop (exit 4 = HALF_NO, no more arms)
    taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py early || exit $?
  fi
done
taskset -c 12-15 "$VENV_PY" experiments/alphazero/t289_half_state.py enqueue decide || exit $?
echo "T289_ALL_TRAINED $(date "+%F %T")"
