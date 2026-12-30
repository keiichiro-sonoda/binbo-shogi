#!/usr/bin/env bash
# Task 325 (reports/task325_swap_gate.md): the swap gate's training. start (code and data), repro (REUSE: C is Task
# 311's DK; RETRAIN: C is trained too), then the arms to train on the GPU one after another (base, finish, export).
# No games are queued here (they are queued later by hand with `t325_swap_gate.py enqueue`).
# Stopped in between (touch work/task325/STOP: the trainer saves its state and exits 75), the same command goes on
# after removing the STOP file: trained arms are skipped, a base in training resumes from its checkpoint.
#   scripts/detached.sh t325_run experiments/alphazero/t325_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
trap 'echo "T325_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t325_swap_gate.py)
stopf="$DATA_ROOT/work/task325/STOP"
mkdir -p "$DATA_ROOT/work/task325"
exec 9>>"$DATA_ROOT/work/task325/run.lock"     # one run at a time (code r1 mid 5); released when this script ends
flock -n 9 || { echo "T325_ALREADY_RUNNING another t325_run.sh holds work/task325/run.lock: not started"; exit 5; }
echo "T325_RUN_START pid=$$ $(date "+%F %T")"
[ ! -e "$stopf" ] || { echo "T325_STOP_PRESENT $stopf (remove it to go on)"; exit 4; }
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T325_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
"${R[@]}" repro || exit $?
arms=$("${R[@]}" arms) || exit $?
echo "T325_ARMS $arms"
for arm in $arms; do
  [ ! -e "$stopf" ] || { echo "T325_STOP_PRESENT $stopf before $arm"; exit 4; }
  "${R[@]}" train "$arm" || exit $?
done
echo "T325_ALL_TRAINED $(date "+%F %T")"
