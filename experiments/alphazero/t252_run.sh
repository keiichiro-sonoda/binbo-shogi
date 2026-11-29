#!/usr/bin/env bash
# Task 252 (reports/task252_exam256.md): make the 10 exam models on the GPU, one after another. No games are played.
#   verify -> precheck -> for arm in drop3000cp lrdecay power25 half quarter: base, finish -> digest
# The trainer runs on CPU 12-15 (AGENTS.md: P-cores 12-15 belong to the trainer). Steps are idempotent: a relaunch
# reuses finished models (history.json) and resumes an interrupted base from its checkpoint (--resume).
# Launch: scripts/detached.sh t252 bash experiments/alphazero/t252_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T252_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
step() {
  # scripts/monitor/disk_guard.py puts run/DISK_LOW below 10 GB free: start no new step until it is gone (Codex R1)
  while [ -e "$DATA_ROOT/run/DISK_LOW" ]; do echo "T252_DISK_WAIT $* $(date '+%F %T')"; sleep 300; done
  echo "=== T252_STEP $* $(date '+%F %T')"
  taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/t252_exam.py "$@" || { echo "T252_FAILED $*"; exit 1; }
}
echo "=== T252_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
step verify
step precheck
for arm in drop3000cp lrdecay power25 half quarter; do
  step base "$arm"
  step finish "$arm"
done
step digest
echo "T252_DONE $(date '+%F %T')"
