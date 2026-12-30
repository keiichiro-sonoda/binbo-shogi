#!/usr/bin/env bash
# A copy for the public repository of the tool that was run (it runs the copy beside it).
# Task 334 (reports/task334_avg_full.md): the adopted eval's recipe (SFNN 1536, eight epochs, no finish) trained from
# scratch on the adopted eval's own rows in the same order (3.2 billion), with the values changed to the average of DL
# Suisho 15b and AobaZero and the FT Adam moments in float16 (Task 324). First 24 ranges with float32 moments (gate32),
# then the real run; its first 24 ranges are compared with those by the watcher (`gate`), once, without anyone looking:
# PASS goes on, STOP ends the run for good. Training and export only, on the home GPU, the trainer pinned to CPU 12-15; the games are
# t334_judge_run.sh.
# A copy of t332_run.sh; what changed: one run instead of two sizes of two arms (names, work/task334), the trainer
# script, the GPU cap over all starts (30 hours = 108,000 s), `prep` (the selftests, the code stamp and the data's
# checks alone: no GPU, seconds), the gate, and the clip lines (FT_HALF_CLIP, every 1,000 updates: a clipped or NaN
# moment stops the run). The slow line: 3.7 ms an update in the real run, 4.2 ms in the float32 part (as t332_run.sh).
# Not started while a compute process is on the GPU (T334_GPU_BUSY, rc 3). Resumes from the trainer's checkpoint when
# started again with the same command (remove work/task334/STOP first if it was put on purpose; a STOP put by the
# watcher below, with a line in work/task334/FLAG, means: look first, then report).
#   experiments/avg_teacher/t334_run.sh prep                                    # after make_t334.py's build
#   scripts/detached.sh t334_run experiments/avg_teacher/t334_run.sh            # the run, and every resume
#   touch ~/binbo-shogi-data/work/task334/STOP                                # pause (checkpoint, a few seconds)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
CAP=108000   # seconds over all starts (30 h)
# watch_reason LOG FROM LIMIT [SKIP1] [MS]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only:
# the trainer's log is appended to on every start), comma-separated, empty when none. LIMIT: the first range's line. MS: the slow line, milliseconds an update.
watch_reason() {
  local why="" first run
  # counts, not grep -q: under pipefail an early exit of grep -q can fail the writer
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" -v l="$3" 'BEGIN {exit !(x >= l)}'; then why="${why:+$why,}first_range"; fi
  # the float16 moments at the slot's maximum or NaN, at any of the trainer's points
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep '^FT_HALF_CLIP .* v_max=[^ ]*$' | grep -c -v 'm_at_max=0 m_nan=0 .*v_at_max=0 v_nan=0 ')" -gt 0 ]; then
    why="${why:+$why,}clip"; fi
  # a range is slow when its whole time is above MS x its updates (ceil(rows / 1024), the rows from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${4:-0}" -v ms="${5:-3.7}" '
        /^epoch=[0-9]+ chunk=[0-9]+\/[0-9]+ rows=/ {split($1, e, "="); split($2, c, "[=/]"); split($3, r, "=");
                                                    rows[e[2] "_" c[2]] = r[2]; next}
        /^CHUNK_TIMING/ {if (skip1 && !seen++) next;   # a resumed start: its first range is a part
                         split($2, e, "="); split($3, c, "="); k = e[2] "_" c[2]; if (!(k in rows)) next;
                         t = 0; for (i = 4; i <= NF; i++) {split($i, kv, "="); t += kv[2]}
                         lim = ms / 1000 * int((rows[k] + 1023) / 1024);
                         if (t > lim) n++; else n = 0; if (n > m) m = n}
        END {print m + 0}')
  if [ "$run" -ge 3 ]; then why="${why:+$why,}slow"; fi
  echo "$why"
}
# lim_ok X: X is a finite positive number (the first range's line; t334_avg_full.py limit prints %.9f)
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
# start_refused FILE T0 DONE: "refused" when less than half an hour of the cap is left and training is left (DONE = 0);
# with the export done (DONE = 1) only the checks and T334_TRAIN_DONE run, so a start is never refused
start_refused() {
  [ "$3" = 1 ] && return 0
  [ -z "$(budget_over "$1" "$2" "$(($2 + 1800))")" ] || echo refused
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/200 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 20 57; ep 2 15987500; tm 2 10 60; ep 3 15987500; tm 3 10 60; ep 4 15987500; tm 4 0 57; } > "$T"   # 77.3, 70.3 > 65.5746 x3
  [ "$(watch_reason "$T" 0 0.07 0 4.2)" = slow ] || { echo "T334_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 0.07 1 4.2)" ] || { echo "T334_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 60; ep 6 15987500; tm 6 0 57; ep 7 15987500; tm 7 10 60; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 1 4.2)" ] || { echo "T334_WATCHTEST_NG old lines"; exit 1; }
  # this file's last range (15,698,334 rows, 15,331 updates: its line 64.390 s)
  n=$(wc -l < "$T"); { ep 198 15987500; tm 198 0 65.3; ep 199 15987500; tm 199 0 65.3; ep 200 15698334; tm 200 0 64.2; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.07 0 4.2)" = slow ] || { echo "T334_WATCHTEST_NG last range line"; exit 1; }   # 64.5 > 64.390
  n=$(wc -l < "$T"); { ep 198 15987500; tm 198 0 65.3; ep 199 15987500; tm 199 0 65.3; ep 200 15698334; tm 200 0 64.0; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0 4.2)" ] || { echo "T334_WATCHTEST_NG the last range below its line"; exit 1; }   # 64.3 < 64.390
  n=$(wc -l < "$T"); { ep 22 15987500; tm 22 0 65.2; ep 23 15987500; tm 23 0 65.2; ep 24 15987500; tm 24 0 65.2; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0 4.2)" ] || { echo "T334_WATCHTEST_NG a range at 65.5 s is not slow"; exit 1; }   # < 65.5746
  # the first range against the line (0.0725 here); the filler passes the pipe buffer
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/200 rows=1 train_loss=0.0726"; echo "epoch=1 chunk=2/200 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.0725)" = "nonfinite,first_range" ] || { echo "T334_WATCHTEST_NG first/nonfinite"; exit 1; }
  n=$(wc -l < "$T"); echo "epoch=1 chunk=1/200 rows=1 train_loss=0.0724" >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.0725)" ] || { echo "T334_WATCHTEST_NG first range below the line"; exit 1; }
  [ "$(watch_reason "$T" "$n" 0.0724)" = first_range ] || { echo "T334_WATCHTEST_NG first range at the line"; exit 1; }
  # the real run's line, 3.7 ms: 57.77 s a range
  n=$(wc -l < "$T"); { ep 31 15987500; tm 31 0 57.6; ep 32 15987500; tm 32 0 57.6; ep 33 15987500; tm 33 0 57.6; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.07 0)" = slow ] || { echo "T334_WATCHTEST_NG 57.9 s is slow at 3.7 ms"; exit 1; }
  n=$(wc -l < "$T"); { ep 31 15987500; tm 31 0 57.4; ep 32 15987500; tm 32 0 57.4; ep 33 15987500; tm 33 0 57.4; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0)" ] || { echo "T334_WATCHTEST_NG 57.7 s is not slow at 3.7 ms"; exit 1; }
  # the clip lines, as the trainer writes them
  cl() { echo "FT_HALF_CLIP updates=$1 m_at_max=$2 m_nan=$3 m_max=4.50909e-05 v_at_max=$4 v_nan=$5 v_max=9.58971e-09"; }
  n=$(wc -l < "$T"); { cl 1000 0 0 0 0; cl 2000 0 0 0 0; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.07 0)" ] || { echo "T334_WATCHTEST_NG clean clip lines"; exit 1; }
  for c in "1 0 0 0" "0 2 0 0" "0 0 10 0" "0 0 0 1"; do
    n=$(wc -l < "$T"); { cl 1000 0 0 0 0; cl 2000 $c; cl 3000 0 0 0 0; } >> "$T"
    [ "$(watch_reason "$T" "$n" 0.07 0)" = clip ] || { echo "T334_WATCHTEST_NG clip $c"; exit 1; }
  done
  B=$(mktemp); : > "$B"
  [ -z "$(budget_over "$B" 1000 109000)" ] || { echo "T334_WATCHTEST_NG budget at exactly 30 h"; exit 1; }
  [ "$(budget_over "$B" 1000 109001)" = budget ] || { echo "T334_WATCHTEST_NG budget one start"; exit 1; }
  echo "90000 a b" > "$B"; echo "15600 c d" >> "$B"
  [ "$(budget_over "$B" 0 2401)" = budget ] || { echo "T334_WATCHTEST_NG budget over starts"; exit 1; }
  [ -z "$(budget_over "$B" 0 2400)" ] || { echo "T334_WATCHTEST_NG budget under"; exit 1; }
  [ -z "$(budget_over "$B.none" 0 100)" ] || { echo "T334_WATCHTEST_NG budget no file"; exit 1; }
  mkdir "$B.dir"; [ "$(budget_over "$B.dir" 0 1)" = budget ] || { echo "T334_WATCHTEST_NG budget unreadable"; exit 1; }
  rmdir "$B.dir"
  echo "106600 a b" > "$B"   # 1,400 s of the cap left
  [ "$(start_refused "$B" 0 0)" = refused ] || { echo "T334_WATCHTEST_NG start with training left"; exit 1; }
  [ -z "$(start_refused "$B" 0 1)" ] || { echo "T334_WATCHTEST_NG start with the export done"; exit 1; }
  echo "105600 a b" > "$B"   # 2,400 s left
  [ -z "$(start_refused "$B" 0 0)" ] || { echo "T334_WATCHTEST_NG start with 40 min left"; exit 1; }
  for x in 0.069216825 0.109000000 0.12 1.5 2e-2; do lim_ok "$x" || { echo "T334_WATCHTEST_NG limit $x refused"; exit 1; }; done
  for x in "" 0 0.000000000 -0.1 nan inf abc 0.1.2; do ! lim_ok "$x" || { echo "T334_WATCHTEST_NG limit '$x' accepted"; exit 1; }; done
  rm -f "$T" "$B" "$B.none"; echo "T334_WATCHTEST_OK"; exit 0
fi
R=(taskset -c 12-15 "$VENV_PY" experiments/avg_teacher/t334_avg_full.py)
if [ "${1:-}" = prep ]; then   # no GPU: the selftests, the code stamp, the data's record, sizes and block list
  "$0" watchtest && CUDA_VISIBLE_DEVICES="" "${R[@]}" selftest && CUDA_VISIBLE_DEVICES="" "${R[@]}" start; rc=$?
  echo "T334_PREP_EXIT rc=$rc $(date "+%F %T")"; exit "$rc"
fi
[ "$#" = 0 ] || { echo "T334_USAGE t334_run.sh [prep|watchtest]"; exit 2; }
W="$DATA_ROOT/work/task334"
t0=$(date +%s); t0s=$(date "+%F_%T")
spent="$W/gpu_seconds"; mkdir -p "$W"
exec 9>"$W/run.lock"
flock -n 9 || { echo "T334_TWICE another t334_run.sh runs"; exit 8; }
on_exit() {   # every start's seconds go to the budget file (a start refused before the GPU check counts too: cheap)
  local rc=$1
  if ! echo "$(( $(date +%s) - t0 )) $t0s $(date "+%F_%T")" >> "$spent"; then
    echo "T334_BUDGET_WRITE_FAILED $spent"; [ "$rc" = 0 ] && rc=7
  fi
  [ -z "$(budget_over "$spent" 0 0)" ] || echo "T334_BUDGET_OVER the starts' seconds in $spent are above $CAP s (report)"
  echo "T334_RUN_EXIT rc=$rc $(date "+%F %T")"
  exit "$rc"
}
trap 'on_exit $?' EXIT
echo "T334_RUN_START cap=$CAP $(date "+%F %T")"
done1=0; "${R[@]}" trained && done1=1   # the export is done: only the checks and T334_TRAIN_DONE
# not started when less than half an hour is left
[ -z "$(start_refused "$spent" "$t0" "$done1")" ] || { echo "T334_BUDGET_SPENT $spent leaves less than 0.5 h of $CAP s with training left: not started (report)"; exit 6; }
stopf="$W/STOP"
[ ! -e "$stopf" ] || { echo "T334_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if [ "$done1" = 0 ]; then
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T334_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
"$0" watchtest || exit $?
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s) of one log: a non-finite loss, the first range's train loss at or above the arm's line, a
# clipped or NaN moment, or three ranges in a row whose whole time (all CHUNK_TIMING parts) is above MS per update; in
# the real run also the gate, once its 24th range is logged -> a line here, the flag file, and the stop file (the
# trainer writes its checkpoint and exits). Every CHUNK_TIMING line is read in order.
flag="$W/FLAG"; watch=""
limit="$("${R[@]}" limit)" && lim_ok "$limit" || { echo "T334_LIMIT_BAD '$limit'"; exit 5; }
start_watch() {   # LOG CHECKPOINT MS GATE(0|1)
  local l="$1" f k=0 n24 gated=0
  f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )       # this start's lines begin after line f
  [ -f "$2" ] && k=1                                  # a checkpoint: this start resumes
  echo "T334_WATCH_FROM line=$f of $l resume=$k first_line=$limit ms=$3 gate=$4 $(date "+%F %T")"
  (
    exec 9>&-
    while sleep 60; do
      why=""
      if [ -n "$(budget_over "$spent" "$t0" "$(date +%s)")" ]; then why="budget"
      elif [ -f "$l" ]; then
        why=$(watch_reason "$l" "$f" "$limit" "$k" "$3")
        # the gate: every time the log holds another range-24 line than at the last look: in a start that finds one
        # already there (whatever range it resumes from) at once, and again when this start trains range 24 (again)
        n24=$(grep -c '^epoch=1 chunk=24/' "$l")
        if [ -z "$why" ] && [ "$4" = 1 ] && [ "$n24" != "$gated" ]; then
          gated=$n24; CUDA_VISIBLE_DEVICES="" "${R[@]}" gate || why="gate"
        fi
      fi
      if [ -n "$why" ]; then
        echo "T334_WATCH_STOP $(date "+%F %T") $why (cap $CAP s; log $l; the stop file is put; look, then report)"
        echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    done
  ) &
  watch=$!
}
stop_watch() { [ -z "$watch" ] || kill "$watch" 2>/dev/null || true; watch=""; }
trap 'rc=$?; stop_watch; on_exit "$rc"' EXIT
if [ ! -e "$W/gate32.json" ]; then
  start_watch "$LOGS_DIR/task334_gate32.log" "$W/gate32/model/train_state.pt" 4.2 0
  "${R[@]}" gate32 || exit $?
  stop_watch
fi
name="$("${R[@]}" name)" && [ -n "$name" ] || { echo "T334_NAME_BAD '$name'"; exit 5; }
start_watch "$LOGS_DIR/$name.log" "$DATA_ROOT/models/$name/train_state.pt" 3.7 1
"${R[@]}" train
