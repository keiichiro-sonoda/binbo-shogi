#!/usr/bin/env bash
# Task 204: self-play of the adoption candidate (task202_D16_new vs itself, depth 9, to mate), 150k games, generated and
# quiescence-replaced on the Xeon (same recipe as Task 185), then brought home, assembled and compacted here.
# Purpose: the next finish (Task 202: finishing with the newest eval's own self-play was +24.6 over the older games).
# The Xeon's job lock (jobs/.busy) is held for the whole generation so the judging frames wait (memory).
set -euo pipefail
R=${BINBO_WORKER_ROOT:?set BINBO_WORKER_ROOT to the home directory on the worker}/binbo-work
WORKER=${BINBO_WORKER_HOST:-xeon-worker}   # ssh の接続先の別名 (~/.ssh/config で定義する)
W=$R/data/work/task204
EVAL=$R/data/eval_dirs/task202_D16_new
LOCK=$R/data/jobs/.busy
ENV="export DATA_ROOT=$R/data PYTHONPATH=$R/repo:$R/pylib YANE=$R/data/engines/yaneuraou/source/YaneuraOu-by-gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1"
GEN="python3 -B $R/repo/experiments/alphazero/t153_selfplay_gen.py"
until ssh "$WORKER" "mkdir -p $R/data/jobs && mkdir $LOCK" 2>/dev/null; do echo "T196 waiting for the Xeon lock"; sleep 120; done
rsync -a --relative "$HOME/binbo-shogi-data/./eval_dirs/task202_D16_new" "$WORKER:$R/data/"
ssh "$WORKER" "mkdir -p $W && cd $R/repo && setsid -f bash -c '$ENV; ($GEN gen --games 150000 --depth 9 --procs 48 --out $W --eval-limit 32000 --max-ply 320 --nodes-cap 10000000 --eval-dir $EVAL --seed 20272040 > $W/gen.log 2>&1 && $GEN qs --work $W --procs 48 --eval-dir $EVAL > $W/qs.log 2>&1); echo \$? > $W/DONE; rmdir $LOCK' > /dev/null 2>&1 < /dev/null"
echo "T204_STARTED $(date +%T)"
until ssh "$WORKER" "test -f $W/DONE" 2>/dev/null; do sleep 300; done
rc=$(ssh "$WORKER" "cat $W/DONE"); echo "T204_XEON_DONE rc=$rc $(date +%T)"; [ "$rc" = 0 ] || exit 1
L=$HOME/binbo-shogi-data/work/task204
avail=$(df -B1G --output=avail "$HOME/binbo-shogi-data" | tail -1)
[ "$avail" -ge 25 ] && [ ! -f "$HOME/binbo-shogi-data/run/DISK_LOW" ] || { echo "T204_DISK_STOP free=${avail}GB: not bringing the data home"; exit 1; }
mkdir -p "$L" && rsync -a "$WORKER:$W/" "$L/"
cd $HOME/GitHub/binbo-shogi && source scripts/env.sh
PYTHONPATH=$PWD "$VENV_PY" -B experiments/alphazero/t153_selfplay_gen.py assemble --work "$L" --out "$L/cache"
PYTHONPATH=$PWD "$VENV_PY" -B -m trainer.compact_cache "$L/cache" "$L/cache_compact"
echo "T204_DATA_READY $(python3 -c "import json;m=json.load(open('$L/cache/meta.json'));print(m['n_train'], m.get('counts'))")"
