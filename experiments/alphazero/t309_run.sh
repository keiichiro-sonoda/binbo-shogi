#!/usr/bin/env bash
# Task 309: train the two SFNN 1536 arms (Task 295's DK recipe + --halfka-hm --sfnn --feature-dim 1536, seeds s1, s2)
# on the GPU one after the other, then measure the speed ratio on Dell with the trained nets (once, before any game),
# then wait (at most 48 h) for the mark (GO) after Task 307's post-run check, then queue the games of the four
# roles (equal nodes = the verdict's, then equal time) and the reading (reports/task309_sfnn1536.md). DRAFT.
#   scripts/detached.sh t309_run experiments/alphazero/t309_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
trap 'echo "T309_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
R="taskset -c 12-15 $VENV_PY experiments/alphazero/t309_sfnn1536.py"
if ! $R trained; then   # the GPU check only while training remains (a restart after it goes on without the GPU)
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T309_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
$R selftest || exit $?
$R start || exit $?
for arm in L_s1 L_s2; do
  $R train "$arm" || exit $?
done
echo "T309_ALL_TRAINED $(date "+%F %T")"
$R speed || exit $?
$R wait-prev || exit $?   # the mark (GO) after Task 307's post-run check; at most 48 h
for role in Ln_s1 Ln_s2 L_s1 L_s2; do   # the verdict's (equal nodes) first, as ROLES
  $R enqueue "$role" || exit $?
done
$R enqueue decide || exit $?
echo "T309_ALL_QUEUED $(date "+%F %T")"
