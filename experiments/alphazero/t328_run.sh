#!/usr/bin/env bash
# Task 328: the bases (DK = DL Suisho 15b / 1.75 and AV = the mean of DL Suisho 15b and AobaZero 2025 / 1.75 on Task
# 311's rows; AZ = AobaZero / 1.75 only with the plan's az = 1; seeds s1, s2) on the GPU one after another, each arm's
# games queued as it is exported, then the reading (reports/task328_teacher_avg.md §12).
# Before it: experiments/teacher_aoba/make_t328.py build (the data) and `t328_teacher_avg.py plan --pairs N --az 0|1`.
# Stopped in between, the same command goes on: trained arms are skipped, a base in training resumes from its checkpoint.
#   scripts/detached.sh t328_run experiments/alphazero/t328_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T328_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T328_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
PY=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t328_teacher_avg.py)
"${PY[@]}" selftest || exit $?
"${PY[@]}" start || exit $?
az=$("$VENV_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["az"])' "$DATA_ROOT/work/task328/plan.json") || exit $?
arms=(DK_s1 AV_s1 DK_s2 AV_s2)
[ "$az" = 1 ] && arms=(DK_s1 AV_s1 AZ_s1 DK_s2 AV_s2 AZ_s2)
for arm in "${arms[@]}"; do
  "${PY[@]}" train "$arm" || exit $?
  "${PY[@]}" enqueue "$arm" || exit $?
done
"${PY[@]}" enqueue decide || exit $?
echo "T328_ALL_TRAINED $(date "+%F %T")"
