#!/usr/bin/env bash
# Task 329 (reports/task329_cont_avg.md): the adopted eval (Task 313's SFNN 1536 base) continued for two epochs on
# Task 328's one-eighth rows, in two arms that differ only in the rows' values (dk = DL Suisho 15b, the control; av =
# the DL Suisho 15b / AobaZero average), dk first, then the check that the two records differ only in the file read.
# Training and export only, on the home GPU, the trainer pinned to CPU 12-15; the games are t329_judge_run.sh.
# A copy of t322_run.sh; what changed: the names and the trainer script, two arms trained one after the other (two
# logs watched, as Task 322's base and finish), no checkstate (each arm's record is checked after it, before its
# export), the GPU cap 4 hours (14,400 s) over all starts. The slow line stays 4.2 ms an update (the arms run
# --sfnn-fused-tail at about 3.6 ms; at the line both arms take about 1.8 hours, under the cap).
# Resumes from the trainer's checkpoint when started again with the same command (remove work/task329/STOP first if it
# was put on purpose; a STOP put by the watcher below means: look first, then report).
#   scripts/detached.sh t329_run experiments/alphazero/t329_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t329_cont_teacher.py)
CAP=14400
# watch_reason LOG FROM [SKIP1]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only: the trainer's
# log is appended to on every start), comma-separated, empty when none
watch_reason() {
  local why="" first run
  # counts, not grep -q: under pipefail an early exit of grep -q can fail the writer
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" 'BEGIN {exit !(x >= 0.064192284)}'; then why="${why:+$why,}first_range"; fi
  # a range is slow when its whole time is above 4.2 ms x its updates (ceil(rows / 1024), the rows from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${3:-0}" '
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
# budget_over FILE T0 NOW: "budget" when the seconds of the finished starts (FILE: one line "<seconds> <start> <end>"
# each, written at every exit) plus this start's (NOW - T0) are above CAP (4 hours); empty otherwise.
# A file that exists but cannot be read counts as over.
budget_over() {
  local prev
  if [ -e "$1" ]; then prev=$(awk '{s += $1} END {print s + 0}' "$1" 2>/dev/null) || { echo budget; return; }
  else prev=0; fi
  [[ "$prev" =~ ^[0-9]+$ ]] || { echo budget; return; }
  if [ $((prev + $3 - $2)) -gt "$CAP" ]; then echo budget; fi
}
# start_refused FILE T0 BOTH: "refused" when less than half an hour of the cap is left and training is left (BOTH = 0);
# with both arms exported (BOTH = 1) only the checks and T329_TRAIN_DONE run, so a start is never refused (Codex r2 mid)
start_refused() {
  [ "$3" = 1 ] && return 0
  [ -z "$(budget_over "$1" "$2" "$(($2 + 1800))")" ] || echo refused
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/25 rows=$2 train_loss=0.0100"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 20 57; ep 2 15987500; tm 2 10 60; ep 3 15987500; tm 3 10 60; ep 4 15987500; tm 4 0 57; } > "$T"   # 77.3, 70.3 > 65.5746 x3
  [ "$(watch_reason "$T" 0 0)" = slow ] || { echo "T329_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 1)" ] || { echo "T329_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 60; ep 6 15987500; tm 6 0 57; ep 7 15987500; tm 7 10 60; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 1)" ] || { echo "T329_WATCHTEST_NG old lines"; exit 1; }
  # the last range (15,948,336 rows, 15,575 updates: its line 65.415 s)
  # (tm adds targets_order 0.3 s: train 65.3 -> 65.6 s, 65.15 -> 65.45 s, 65.1 -> 65.4 s, 65.2 -> 65.5 s)
  n=$(wc -l < "$T"); { ep 23 15987500; tm 23 0 65.3; ep 24 15987500; tm 24 0 65.3; ep 25 15948336; tm 25 0 65.15; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0)" = slow ] || { echo "T329_WATCHTEST_NG last range line"; exit 1; }   # 65.45 > 65.415
  n=$(wc -l < "$T"); { ep 23 15987500; tm 23 0 65.3; ep 24 15987500; tm 24 0 65.3; ep 25 15948336; tm 25 0 65.1; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0)" ] || { echo "T329_WATCHTEST_NG the last range below its line"; exit 1; }   # 65.4 < 65.415
  n=$(wc -l < "$T"); { ep 22 15987500; tm 22 0 65.2; ep 23 15987500; tm 23 0 65.2; ep 24 15987500; tm 24 0 65.2; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0)" ] || { echo "T329_WATCHTEST_NG a range at 65.5 s is not slow"; exit 1; }   # < 65.5746
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/25 rows=1 train_loss=0.0700"; echo "epoch=1 chunk=2/25 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n")" = "nonfinite,first_range" ] || { echo "T329_WATCHTEST_NG first/nonfinite"; exit 1; }
  n=$(wc -l < "$T"); echo "epoch=1 chunk=1/25 rows=1 train_loss=0.0641" >> "$T"
  [ -z "$(watch_reason "$T" "$n")" ] || { echo "T329_WATCHTEST_NG first range below the line"; exit 1; }
  B=$(mktemp); : > "$B"
  [ -z "$(budget_over "$B" 1000 15400)" ] || { echo "T329_WATCHTEST_NG budget at exactly 4 h"; exit 1; }
  [ "$(budget_over "$B" 1000 15401)" = budget ] || { echo "T329_WATCHTEST_NG budget one start"; exit 1; }
  echo "10000 a b" > "$B"; echo "3000 c d" >> "$B"
  [ "$(budget_over "$B" 0 1401)" = budget ] || { echo "T329_WATCHTEST_NG budget over starts"; exit 1; }
  [ -z "$(budget_over "$B" 0 1400)" ] || { echo "T329_WATCHTEST_NG budget under"; exit 1; }
  [ -z "$(budget_over "$B.none" 0 100)" ] || { echo "T329_WATCHTEST_NG budget no file"; exit 1; }
  mkdir "$B.dir"; [ "$(budget_over "$B.dir" 0 1)" = budget ] || { echo "T329_WATCHTEST_NG budget unreadable"; exit 1; }
  rmdir "$B.dir"
  echo "13000 a b" > "$B"   # 1,400 s of the cap left
  [ "$(start_refused "$B" 0 0)" = refused ] || { echo "T329_WATCHTEST_NG start with training left"; exit 1; }
  [ -z "$(start_refused "$B" 0 1)" ] || { echo "T329_WATCHTEST_NG start with both exported"; exit 1; }
  echo "12000 a b" > "$B"   # 2,400 s left
  [ -z "$(start_refused "$B" 0 0)" ] || { echo "T329_WATCHTEST_NG start with 40 min left"; exit 1; }
  rm -f "$T" "$B" "$B.none"; echo "T329_WATCHTEST_OK"; exit 0
fi
t0=$(date +%s); t0s=$(date "+%F %T")
spent="$DATA_ROOT/work/task329/gpu_seconds"; mkdir -p "$DATA_ROOT/work/task329"
on_exit() {   # every start's seconds go to the budget file (a start refused before the GPU check counts too: cheap)
  local rc=$1
  if ! echo "$(( $(date +%s) - t0 )) $t0s $(date "+%F_%T")" >> "$spent"; then
    echo "T329_BUDGET_WRITE_FAILED $spent"; [ "$rc" = 0 ] && rc=7
  fi
  [ -z "$(budget_over "$spent" 0 0)" ] || echo "T329_BUDGET_OVER the starts' seconds in $spent are above 4 h (report)"
  echo "T329_RUN_EXIT rc=$rc $(date "+%F %T")"
  exit "$rc"
}
trap 'on_exit $?' EXIT
# not started when less than half an hour is left
both=0; { "${R[@]}" trained dk && "${R[@]}" trained av; } && both=1
[ -z "$(start_refused "$spent" "$t0" "$both")" ] || { echo "T329_BUDGET_SPENT $spent leaves less than 0.5 h of 4 with training left: not started (report)"; exit 6; }
stopf="$DATA_ROOT/work/task329/STOP"
[ ! -e "$stopf" ] || { echo "T329_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if [ "$both" = 0 ]; then   # both exported: only the checks and T329_TRAIN_DONE
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T329_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
"$0" watchtest || exit $?
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above 2 x Task 299's (0.064192284),
# or three ranges in a row whose whole time (all CHUNK_TIMING parts) is above 4.2 ms per update (65.57 s for
# 15,987,500 rows) in either arm's log -> a line here, the flag file, and the stop file (the trainer writes its
# checkpoint and exits). Every CHUNK_TIMING line is read in order, not only the last three.
flag="$DATA_ROOT/work/task329/FLAG"
NM=("$("${R[@]}" name dk)" "$("${R[@]}" name av)")
[ -n "${NM[0]}" ] && [ -n "${NM[1]}" ] && [ "${NM[0]}" != "${NM[1]}" ] || { echo "T329_NAMES_BAD ${NM[*]}"; exit 5; }
logs=(); froms=(); skips=()
for name in "${NM[@]}"; do
  l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
  k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1                # a checkpoint: this start resumes
  logs+=("$l"); froms+=("$f"); skips+=("$k"); echo "T329_WATCH_FROM line=$f of $l resume=$k $(date "+%F %T")"
done
(
  while sleep 60; do
    if [ -n "$(budget_over "$spent" "$t0" "$(date +%s)")" ]; then
      echo "T329_WATCH_STOP $(date "+%F %T") budget (4 GPU hours over all starts; the stop file is put; report)"
      echo "budget $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
    fi
    for i in "${!logs[@]}"; do
      [ -f "${logs[$i]}" ] || continue
      why=$(watch_reason "${logs[$i]}" "${froms[$i]}" "${skips[$i]}")
      if [ -n "$why" ]; then
        echo "T329_WATCH_STOP $(date "+%F %T") $why in ${logs[$i]} (the stop file is put; look, then report)"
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
