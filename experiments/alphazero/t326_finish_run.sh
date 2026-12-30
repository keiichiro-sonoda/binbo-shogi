#!/usr/bin/env bash
# Task 326 (reports/task326_finish1536_retune.md): the finish made again (plan A) - inputs (CPU), relabel (home GPU,
# TensorRT), labels and manifest (CPU), the two finish seeds' training and export (home GPU, then CPU). Pinned to CPU
# 12-15. Every step resumes when started again with the same command (remove work/task326/STOP first if it was put on
# purpose). No game is played here: the verdict is t326_judge_run.sh, started after this ends with T326F_TRAIN_DONE.
#   scripts/detached.sh t326_finish experiments/alphazero/t326_finish_run.sh        (s1 only: inputs .. train s1)
#   scripts/detached.sh t326_finish_s2 experiments/alphazero/t326_finish_run.sh s2  (only after s1's GO_SEED2)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T326F_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t326_finish.py)
stopf="$DATA_ROOT/work/task326/STOP"
[ ! -e "$stopf" ] || { echo "T326F_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
gpu_free() {   # the GPU must have no compute process (the relabel tool checks again by itself)
  local busy
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || { echo "T326F_GPU_UNKNOWN nvidia-smi failed"; exit 3; }
  [ -z "$busy" ]
}
wait_gpu() {   # waits (5-minute steps) until no process is on the GPU; the stop file ends the wait (Codex r1 mid 1)
  local said=0
  until gpu_free; do
    [ "$said" = 1 ] || { echo "T326F_GPU_WAIT another process is on the GPU, waiting $(date "+%F %T")"; said=1; }
    [ ! -e "$stopf" ] || { echo "T326F_STOP_PRESENT $stopf"; exit 4; }
    sleep 300
  done
  [ "$said" = 0 ] || echo "T326F_GPU_FREE $(date "+%F %T")"
}
"${R[@]}" selftest || exit $?
if [ "${1:-}" = s2 ]; then   # the second seed: only after s1's verdict says GO_SEED2 (the tool checks)
  wait_gpu
  "${R[@]}" train s2 || exit $?
  "${R[@]}" status
  echo "T326F_S2_DONE $(date "+%F %T")"
  exit 0
fi
"${R[@]}" start || exit $?
nice -n 19 "${R[@]}" inputs || exit $?
wait_gpu
"${R[@]}" relabel || exit $?
nice -n 19 "${R[@]}" labels || exit $?
wait_gpu
"${R[@]}" train || exit $?
"${R[@]}" status
echo "T326F_ALL_DONE $(date "+%F %T")"
