#!/usr/bin/env bash
# Task 305: train the four arms (HalfKA_hm2 512 and HalfKP 1024 on Task 295's DK recipe, seeds s1, s2) on the GPU one
# after another, then measure the speed ratios on Dell with the trained nets (once, before any game), then queue the
# games of the eight roles (equal time, then equal nodes) and the reading (reports/task305_net_shape.md).
#   scripts/detached.sh t305_run experiments/alphazero/t305_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T305_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
if [ -n "$busy" ]; then echo "T305_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
R="taskset -c 12-15 $VENV_PY experiments/alphazero/t305_net_shape.py"
$R selftest || exit $?
$R start || exit $?
for arm in HM_s1 W_s1 HM_s2 W_s2; do
  $R train "$arm" || exit $?
done
echo "T305_ALL_TRAINED $(date "+%F %T")"
$R speed || exit $?
for role in HMn_s1 Wn_s1 HMn_s2 Wn_s2 HM_s1 W_s1 HM_s2 W_s2; do   # the verdicts' (equal nodes) first, as ROLES
  $R enqueue "$role" || exit $?
done
$R enqueue decide || exit $?
echo "T305_ALL_QUEUED $(date "+%F %T")"
