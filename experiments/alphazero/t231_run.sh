#!/usr/bin/env bash
# Task 231 (reports/task231_d08_drop_decided.md): two lines side by side, meeting through marker files in $W.
#   GPU line   speed -> precheck -> base/finish s1 -> (stage 2 models ahead of time) base/finish n2, s2; CPU 12-15
#   judge line l8 s1 -> full s1 -> decide1 -> full n2 -> full s2 -> decide2; t231_d08.py puts its games on CPU
#              0-11 and 16-27 at nice 19 (the author's exception to the local 4-game rule, 10/30 night)
# The CPU-pinning helper pin_trainer.sh (not published) would move the games to the E-cores, so the caller stops it first;
# this script restarts it at the end (without the helper that line only writes an error to its log).
# Launch: scripts/detached.sh t231 bash experiments/alphazero/t231_run.sh
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
W="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/task231/run_$(date +%Y%m%d-%H%M%S)"   # fresh markers on every launch
mkdir -p "$W"
# step LINE ARGS...: exit 3 (NO_SPEEDUP), 4 (L8 drop), 5 (stage 1 ends the task) are planned ends -> END; any other
# non-zero exit is a failure -> FAIL. Steps are idempotent (finished models and games are reused), so a relaunch
# re-checks everything against the artifacts instead of trusting old markers.
step() {
  local line=$1 rc; shift
  echo "=== T231_STEP $* $(date '+%F %T')"
  if [ "$line" = gpu ]; then
    taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/t231_d08.py "$@"; rc=$?
  else
    "$VENV_PY" -B experiments/alphazero/t231_d08.py "$@"; rc=$?
  fi
  case $rc in
    0) return 0 ;;
    3|4|5) echo "$* rc=$rc" > "$W/END"; return 10 ;;
    *) echo "$* rc=$rc" > "$W/FAIL"; return 11 ;;
  esac
}
stopped() { [ -e "$W/END" ] || [ -e "$W/FAIL" ]; }
gpu() {
  step gpu speed || return
  for s in precheck "base s1" "finish s1"; do
    # shellcheck disable=SC2086
    step gpu $s || return
  done
  touch "$W/S1_READY"
  for a in n2 s2; do
    for s in base finish; do
      stopped && return 0
      step gpu "$s" "$a" || return
    done
  done
  touch "$W/S2_READY"
}
judge() {
  until stopped || [ -e "$W/S1_READY" ]; do sleep 60; done
  stopped && return 0
  for s in "l8 s1" "full s1" decide1; do
    # shellcheck disable=SC2086
    step judge $s || return
  done
  until stopped || [ -e "$W/S2_READY" ]; do sleep 60; done
  stopped && return 0
  for s in "full n2" "full s2" decide2; do
    # shellcheck disable=SC2086
    step judge $s || return
  done
}
echo "=== T231_START $(date '+%F %T') HEAD=$(git rev-parse --short HEAD)"
gpu > >(sed -u 's/^/[gpu] /') 2>&1 &
gp=$!
judge > >(sed -u 's/^/[judge] /') 2>&1 &
jp=$!
wait "$gp"; grc=$?
wait "$jp"; jrc=$?
setsid -f bash scripts/monitor/pin_trainer.sh > "${LOGS_DIR:-$DATA_ROOT/logs}/pin_trainer_after231.log" 2>&1 < /dev/null
echo "T231_LINES gpu rc=$grc judge rc=$jrc"
[ -e "$W/END" ] && echo "T231_PLANNED_END $(cat "$W/END")"
if [ -e "$W/FAIL" ]; then echo "T231_FAILED $(cat "$W/FAIL") $(date '+%F %T')"; exit 1; fi
echo "T231_RUN_FINISHED $(date '+%F %T')"
