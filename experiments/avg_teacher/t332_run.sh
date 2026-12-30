#!/usr/bin/env bash
# A copy for the public repository of the tool that was run (it runs the copy beside it).
# Task 332 (reports/task332_avg1536_scratch.md): the adopted recipe (SFNN 1536, eight epochs, no finish) trained from
# scratch on one size's rows (4: Task 328's 400 million rows; 8: residues 0 and 1, 800 million rows), in two arms that
# differ only in the rows' values (dk = DL Suisho 15b, the control; av = the DL Suisho 15b / AobaZero average), dk
# first, then the check that the two records differ only in the file read. Training and export only, on the home GPU,
# the trainer pinned to CPU 12-15; the games are t332_judge_run.sh.
# A copy of t329_run.sh; what changed: the size argument (names, work/task332/s<size>), the trainer script, the
# first-range line per arm from the file's target variance (t332_scratch1536.py limit, Task 327's line), the GPU cap
# per size over all starts (size 4: 8 hours = 28,800 s; size 8: 16 hours = 57,600 s). The slow line stays 4.2 ms an
# update (the arms run --sfnn-fused-tail at about 3.4-3.6 ms).
# Not started while a compute process is on the GPU (T332_GPU_BUSY, rc 3): the relabel of Task 331 is paused with its
# own STOP file at a part boundary first (never touched here). Resumes from the trainer's checkpoint when started again
# with the same command (remove work/task332/s<size>/STOP first if it was put on purpose; a STOP put by the watcher
# below means: look first, then report).
#   scripts/detached.sh t332_run4 experiments/avg_teacher/t332_run.sh 4
#   scripts/detached.sh t332_run8 experiments/avg_teacher/t332_run.sh 8
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
# watch_reason LOG FROM LIMIT [SKIP1]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only:
# the trainer's log is appended to on every start), comma-separated, empty when none. LIMIT: the arm's first-range line.
watch_reason() {
  local why="" first run
  # counts, not grep -q: under pipefail an early exit of grep -q can fail the writer
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" -v l="$3" 'BEGIN {exit !(x >= l)}'; then why="${why:+$why,}first_range"; fi
  # a range is slow when its whole time is above 4.2 ms x its updates (ceil(rows / 1024), the rows from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${4:-0}" '
        /^epoch=[0-9]+ chunk=[0-9]+\/[0-9]+ rows=/ {split($1, e, "="); split($2, c, "[=/]"); split($3, r, "=");
                                                    rows[e[2] "_" c[2]] = r[2]; next}
        /^CHUNK_TIMING/ {if (skip1 && !seen++) next;   # a resumed start: its first range is a part
                         split($2, e, "="); split($3, c, "="); k = e[2] "_" c[2]; if (!(k in rows)) next;
                         t = 0; for (i = 4; i <= NF; i++) {split($i, kv, "="); t += kv[2]}
                         lim = 0.0042 * int((rows[k] + 1023) / 1024);
                         if (t > lim) n++; else n = 0; if (n > m) m = n}
        END {print m + 0}')
  if [ "$run" -ge 3 ]; then why="${why:+$why,}slow"; fi
  echo "$why"
}
# lim_ok X: X is a finite positive number (the arm's first-range line; t332_scratch1536.py limit prints %.9f)
lim_ok() {
  [[ "$1" =~ ^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$ ]] && awk -v x="$1" 'BEGIN {exit !(x > 0 && x < 1e30)}'
}
# budget_over FILE T0 NOW: "budget" when the seconds of the finished starts (FILE: one line "<seconds> <start> <end>"
# each, written at every exit) plus this start's (NOW - T0) are above CAP; empty otherwise.
# A file that exists but cannot be read counts as over.
budget_over() {
  local prev
  if [ -e "$1" ]; then prev=$(awk '{s += $1} END {print s + 0}' "$1" 2>/dev/null) || { echo budget; return; }
  else prev=0; fi
  [[ "$prev" =~ ^[0-9]+$ ]] || { echo budget; return; }
  if [ $((prev + $3 - $2)) -gt "$CAP" ]; then echo budget; fi
}
# start_refused FILE T0 BOTH: "refused" when less than half an hour of the cap is left and training is left (BOTH = 0);
# with both arms exported (BOTH = 1) only the checks and T332_TRAIN_DONE run, so a start is never refused
start_refused() {
  [ "$3" = 1 ] && return 0
  [ -z "$(budget_over "$1" "$2" "$(($2 + 1800))")" ] || echo refused
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  CAP=28800
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/25 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 20 57; ep 2 15987500; tm 2 10 60; ep 3 15987500; tm 3 10 60; ep 4 15987500; tm 4 0 57; } > "$T"   # 77.3, 70.3 > 65.5746 x3
  [ "$(watch_reason "$T" 0 0.07 0)" = slow ] || { echo "T332_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 0.07 1)" ] || { echo "T332_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 60; ep 6 15987500; tm 6 0 57; ep 7 15987500; tm 7 10 60; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 1)" ] || { echo "T332_WATCHTEST_NG old lines"; exit 1; }
  # size 8's last range (15,927,452 rows, 15,555 updates: its line 65.331 s)
  n=$(wc -l < "$T"); { ep 48 15987500; tm 48 0 65.3; ep 49 15987500; tm 49 0 65.3; ep 50 15927452; tm 50 0 65.1; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.07 0)" = slow ] || { echo "T332_WATCHTEST_NG last range line"; exit 1; }   # 65.4 > 65.331
  n=$(wc -l < "$T"); { ep 48 15987500; tm 48 0 65.3; ep 49 15987500; tm 49 0 65.3; ep 50 15927452; tm 50 0 65.0; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0)" ] || { echo "T332_WATCHTEST_NG the last range below its line"; exit 1; }   # 65.3 < 65.331
  n=$(wc -l < "$T"); { ep 22 15987500; tm 22 0 65.2; ep 23 15987500; tm 23 0 65.2; ep 24 15987500; tm 24 0 65.2; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0)" ] || { echo "T332_WATCHTEST_NG a range at 65.5 s is not slow"; exit 1; }   # < 65.5746
  # the first range against the arm's line (0.0725 here); the filler passes the pipe buffer
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/25 rows=1 train_loss=0.0726"; echo "epoch=1 chunk=2/25 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.0725)" = "nonfinite,first_range" ] || { echo "T332_WATCHTEST_NG first/nonfinite"; exit 1; }
  n=$(wc -l < "$T"); echo "epoch=1 chunk=1/25 rows=1 train_loss=0.0724" >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.0725)" ] || { echo "T332_WATCHTEST_NG first range below the line"; exit 1; }
  [ "$(watch_reason "$T" "$n" 0.0724)" = first_range ] || { echo "T332_WATCHTEST_NG first range at the line"; exit 1; }
  B=$(mktemp); : > "$B"
  [ -z "$(budget_over "$B" 1000 29800)" ] || { echo "T332_WATCHTEST_NG budget at exactly 8 h"; exit 1; }
  [ "$(budget_over "$B" 1000 29801)" = budget ] || { echo "T332_WATCHTEST_NG budget one start"; exit 1; }
  echo "20000 a b" > "$B"; echo "7000 c d" >> "$B"
  [ "$(budget_over "$B" 0 1801)" = budget ] || { echo "T332_WATCHTEST_NG budget over starts"; exit 1; }
  [ -z "$(budget_over "$B" 0 1800)" ] || { echo "T332_WATCHTEST_NG budget under"; exit 1; }
  [ -z "$(budget_over "$B.none" 0 100)" ] || { echo "T332_WATCHTEST_NG budget no file"; exit 1; }
  mkdir "$B.dir"; [ "$(budget_over "$B.dir" 0 1)" = budget ] || { echo "T332_WATCHTEST_NG budget unreadable"; exit 1; }
  rmdir "$B.dir"
  echo "27400 a b" > "$B"   # 1,400 s of the cap left
  [ "$(start_refused "$B" 0 0)" = refused ] || { echo "T332_WATCHTEST_NG start with training left"; exit 1; }
  [ -z "$(start_refused "$B" 0 1)" ] || { echo "T332_WATCHTEST_NG start with both exported"; exit 1; }
  echo "26400 a b" > "$B"   # 2,400 s left
  [ -z "$(start_refused "$B" 0 0)" ] || { echo "T332_WATCHTEST_NG start with 40 min left"; exit 1; }
  CAP=57600; echo "57000 a b" > "$B"   # size 8's cap
  [ -z "$(budget_over "$B" 0 600)" ] && [ "$(budget_over "$B" 0 601)" = budget ] || { echo "T332_WATCHTEST_NG size 8 cap"; exit 1; }
  for x in 0.069216825 0.109000000 0.12 1.5 2e-2; do lim_ok "$x" || { echo "T332_WATCHTEST_NG limit $x refused"; exit 1; }; done
  for x in "" 0 0.000000000 -0.1 nan inf abc 0.1.2; do ! lim_ok "$x" || { echo "T332_WATCHTEST_NG limit '$x' accepted"; exit 1; }; done
  rm -f "$T" "$B" "$B.none"; echo "T332_WATCHTEST_OK"; exit 0
fi
S="${1:-}"
case "$S" in
  4) CAP=28800 ;;
  8) CAP=57600 ;;
  *) echo "T332_USAGE t332_run.sh 4|8|watchtest"; exit 2 ;;
esac
RS=(taskset -c 12-15 "$VENV_PY" experiments/avg_teacher/t332_scratch1536.py)
R=("${RS[@]}" "$S")
W="$DATA_ROOT/work/task332/s$S"
t0=$(date +%s); t0s=$(date "+%F %T")
spent="$W/gpu_seconds"; mkdir -p "$W"
on_exit() {   # every start's seconds go to the budget file (a start refused before the GPU check counts too: cheap)
  local rc=$1
  if ! echo "$(( $(date +%s) - t0 )) $t0s $(date "+%F_%T")" >> "$spent"; then
    echo "T332_BUDGET_WRITE_FAILED $spent"; [ "$rc" = 0 ] && rc=7
  fi
  [ -z "$(budget_over "$spent" 0 0)" ] || echo "T332_BUDGET_OVER the starts' seconds in $spent are above $CAP s (report)"
  echo "T332_RUN_EXIT size=$S rc=$rc $(date "+%F %T")"
  exit "$rc"
}
trap 'on_exit $?' EXIT
echo "T332_RUN_START size=$S cap=$CAP $(date "+%F %T")"
# not started when less than half an hour is left
both=0; { "${R[@]}" trained dk && "${R[@]}" trained av; } && both=1
[ -z "$(start_refused "$spent" "$t0" "$both")" ] || { echo "T332_BUDGET_SPENT $spent leaves less than 0.5 h of $CAP s with training left: not started (report)"; exit 6; }
stopf="$W/STOP"
[ ! -e "$stopf" ] || { echo "T332_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if [ "$both" = 0 ]; then   # both exported: only the checks and T332_TRAIN_DONE
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T332_GPU_BUSY another process is on the GPU (the relabel paused?): not started"; exit 3; fi
fi
"$0" watchtest || exit $?
"${RS[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above the arm's line, or three ranges
# in a row whose whole time (all CHUNK_TIMING parts) is above 4.2 ms per update in either arm's log -> a line here, the
# flag file, and the stop file (the trainer writes its checkpoint and exits). Every CHUNK_TIMING line is read in order.
flag="$W/FLAG"
NM=("$("${R[@]}" name dk)" "$("${R[@]}" name av)")
LIM=("$("${R[@]}" limit dk)" "$("${R[@]}" limit av)")
[ -n "${NM[0]}" ] && [ -n "${NM[1]}" ] && [ "${NM[0]}" != "${NM[1]}" ] || { echo "T332_NAMES_BAD ${NM[*]}"; exit 5; }
lim_ok "${LIM[0]}" && lim_ok "${LIM[1]}" || { echo "T332_LIMIT_BAD ${LIM[*]}"; exit 5; }
logs=(); froms=(); skips=()
for i in 0 1; do
  name="${NM[$i]}"
  l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
  k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1                # a checkpoint: this start resumes
  logs+=("$l"); froms+=("$f"); skips+=("$k")
  echo "T332_WATCH_FROM line=$f of $l resume=$k first_line=${LIM[$i]} $(date "+%F %T")"
done
(
  while sleep 60; do
    if [ -n "$(budget_over "$spent" "$t0" "$(date +%s)")" ]; then
      echo "T332_WATCH_STOP $(date "+%F %T") budget ($CAP GPU seconds over all starts; the stop file is put; report)"
      echo "budget $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
    fi
    for i in "${!logs[@]}"; do
      [ -f "${logs[$i]}" ] || continue
      why=$(watch_reason "${logs[$i]}" "${froms[$i]}" "${LIM[$i]}" "${skips[$i]}")
      if [ -n "$why" ]; then
        echo "T332_WATCH_STOP $(date "+%F %T") $why in ${logs[$i]} (the stop file is put; look, then report)"
        echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    done
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; on_exit "$rc"' EXIT
"${R[@]}" train dk || exit $?
"${R[@]}" train av || exit $?
"${R[@]}" done
