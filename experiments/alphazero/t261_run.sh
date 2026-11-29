#!/usr/bin/env bash
# Task 261 (reports/task261_selfplay_adopted.md): the Xeon queue job. The generation on the Xeon (holds the Xeon's
# shared lock until the remote shell has written DONE), then the home step (bring home, assemble, compact) detached
# outside the queue, so Task 260's judging jobs (321, 322) need not wait for the local work.
# Enqueue: echo 'bash experiments/alphazero/t261_run.sh' > ~/binbo-shogi-data/work/queue/xeon/pending/330_t261_xeon.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
trap 'echo "T261_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== T261_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
"$VENV_PY" -B experiments/alphazero/t261_selfplay.py xeon || exit 2
# home: the local CPUs other than 0-3 (kept free) and 12-15 (Task 260's trainer)
scripts/detached.sh t261_home taskset -c 4-11,16-27 nice -n 10 "$VENV_PY" -B experiments/alphazero/t261_selfplay.py home
