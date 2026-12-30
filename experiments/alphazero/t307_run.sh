#!/usr/bin/env bash
# Task 307: train the two SFNN 512 arms (Task 295's DK recipe + --halfka-hm --sfnn --feature-dim 512, seeds s1, s2) on
# the GPU one after the other, then measure the speed ratio on Dell with the trained nets (once, before any game), then
# wait (at most 48 h) for the mark of Task 305's HM_BUILD_OK, then queue the games of the four roles (equal
# nodes = the verdict's, then equal time) and the reading (reports/task307_sfnn512.md).
#   scripts/detached.sh t307_run experiments/alphazero/t307_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T307_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R="taskset -c 12-15 $VENV_PY experiments/alphazero/t307_sfnn512.py"
if ! $R trained; then   # the GPU check only while training remains (a restart after it goes on without the GPU)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T307_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
$R selftest || exit $?
$R start || exit $?
for arm in S_s1 S_s2; do
  $R train "$arm" || exit $?
done
echo "T307_ALL_TRAINED $(date "+%F %T")"
$R speed || exit $?
$R wait-t305 || exit $?   # the mark after Task 305's post-run check (HM_BUILD_OK); at most 48 h
for role in Sn_s1 Sn_s2 S_s1 S_s2; do   # the verdict's (equal nodes) first, as ROLES
  $R enqueue "$role" || exit $?
done
$R enqueue decide || exit $?
echo "T307_ALL_QUEUED $(date "+%F %T")"
