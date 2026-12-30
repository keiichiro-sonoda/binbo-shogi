#!/usr/bin/env bash
# reports/trainer_speed_1536.md: the short speed runs at SFNN 1536 in a row on the GPU (measurement only).
# Each run: experiments/alphazero/speed1536_probe.py (the real trainer with Task 313's base command, stopped after a
# few chunks) on CPU 12-15, with nvidia-smi sampled every 0.5 s. The scratch weights / checkpoint are removed after
# each run. Output and logs: $DATA_ROOT/work/trainer_speed_1536/. Usage: speed1536_run.sh <name>:<probe args> ...
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh
O="${SPEED1536_OUT:-$DATA_ROOT/work/trainer_speed_1536}"   # the tail runs set SPEED1536_OUT=.../tail
export SPEED1536_OUT="$O"
mkdir -p "$O"
trap 'echo "SPEED1536_EXIT rc=$? $(date "+%F %T")"' EXIT
for spec in "$@"; do
  name=${spec%%:*}
  extra=${spec#*:}
  [ "$extra" = "$spec" ] && extra=""
  if [ -e "$O/runs/$name" ]; then   # a measurement never resumes, and another run's state is not removed here
    echo "RUN_REFUSED $name: $O/runs/$name exists $(date '+%F %T')"
    continue
  fi
  echo "RUN_START $name [$extra] $(date '+%F %T')"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,memory.used \
    --format=csv,noheader -lms 500 > "$O/$name.smi.csv" &
  smi=$!
  # shellcheck disable=SC2086
  taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/speed1536_probe.py --name "$name" $extra > "$O/$name.log" 2>&1
  rc=$?
  kill "$smi"
  [ "$rc" -ne 3 ] && rm -rf -- "${O:?}/runs/${name:?}"   # 3: the probe refused (runs/<name> existed)
  echo "RUN_DONE $name rc=$rc $(date '+%F %T')"
done
