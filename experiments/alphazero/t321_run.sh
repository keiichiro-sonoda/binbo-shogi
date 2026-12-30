#!/usr/bin/env bash
# Task 321 (reports/task321_epochs1536.md): the adopted shape (SFNN 1536) and recipe on 60 of Task 313's 200 ranges,
# twice: 3 epochs (E3) then 6 epochs (E6), the same command but the epochs. A copy of t316_run.sh; what changed: the
# names and the trainer script, four logs (two bases, two finishes), checkstate for each base's first checkpoint (with
# the fast options), the slow line (4.2 ms an update: the bases run --sfnn-fused-tail at about 3.6 ms; the line keeps
# the whole run under the report's 12 GPU hours) and the watch test's numbers.
# Training only (bases, finishes, exports) on the home GPU, the trainer pinned to CPU 12-15.
# Resumes from the trainer's checkpoint when started again with the same command (remove work/task321/STOP first if it
# was put on purpose; a STOP put by the watcher below means: look first, then report).
#   scripts/detached.sh t321_run experiments/alphazero/t321_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t321_epochs1536.py)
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
# each, written at every exit) plus this start's (NOW - T0) are above 12 hours, the report's cap (code r1 mid 3: the
# cap holds over all starts, the resumed ones and their reads of the data included); empty otherwise
# A file that exists but cannot be read counts as over (code r2 mid 3).
budget_over() {
  local prev
  if [ -e "$1" ]; then prev=$(awk '{s += $1} END {print s + 0}' "$1" 2>/dev/null) || { echo budget; return; }
  else prev=0; fi
  [[ "$prev" =~ ^[0-9]+$ ]] || { echo budget; return; }
  if [ $((prev + $3 - $2)) -gt 43200 ]; then echo budget; fi
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/60 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 20 57; ep 2 15987500; tm 2 10 60; ep 3 15987500; tm 3 10 60; ep 4 15987500; tm 4 0 57; } > "$T"   # 77.3, 70.3 > 65.5746 x3
  [ "$(watch_reason "$T" 0 0)" = slow ] || { echo "T321_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 1)" ] || { echo "T321_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 60; ep 6 15987500; tm 6 0 57; ep 7 15987500; tm 7 10 60; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 1)" ] || { echo "T321_WATCHTEST_NG old lines"; exit 1; }
  n=$(wc -l < "$T"); { ep 57 15987500; tm 57 0 57; ep 58 15987500; tm 58 0 65.3; ep 59 15987500; tm 59 0 65.3; ep 60 15987500 ; tm 60 0 65.3; } >> "$T"
  [ "$(watch_reason "$T" "$n" 1)" = slow ] || { echo "T321_WATCHTEST_NG last range line"; exit 1; }   # 65.6 > 65.5746 three times; range 57 is not slow
  n=$(wc -l < "$T"); { ep 58 15987500; tm 58 0 65.2; ep 59 15987500; tm 59 0 65.2; ep 60 15987500 ; tm 60 0 65.2; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0)" ] || { echo "T321_WATCHTEST_NG a range at 65.5 s is not slow"; exit 1; }
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/60 rows=1 train_loss=0.0700"; echo "epoch=1 chunk=2/60 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n")" = "nonfinite,first_range" ] || { echo "T321_WATCHTEST_NG first/nonfinite"; exit 1; }
  B=$(mktemp); : > "$B"
  [ -z "$(budget_over "$B" 1000 44200)" ] || { echo "T321_WATCHTEST_NG budget at exactly 12 h"; exit 1; }
  [ "$(budget_over "$B" 1000 44201)" = budget ] || { echo "T321_WATCHTEST_NG budget one start"; exit 1; }
  echo "30000 a b" > "$B"; echo "10000 c d" >> "$B"
  [ "$(budget_over "$B" 0 3201)" = budget ] || { echo "T321_WATCHTEST_NG budget over starts"; exit 1; }
  [ -z "$(budget_over "$B" 0 3200)" ] || { echo "T321_WATCHTEST_NG budget under"; exit 1; }
  [ -z "$(budget_over "$B.none" 0 100)" ] || { echo "T321_WATCHTEST_NG budget no file"; exit 1; }
  mkdir "$B.dir"; [ "$(budget_over "$B.dir" 0 1)" = budget ] || { echo "T321_WATCHTEST_NG budget unreadable"; exit 1; }
  rmdir "$B.dir"
  rm -f "$T" "$B" "$B.none"; echo "T321_WATCHTEST_OK"; exit 0
fi
t0=$(date +%s); t0s=$(date "+%F %T")
spent="$DATA_ROOT/work/task321/gpu_seconds"; mkdir -p "$DATA_ROOT/work/task321"
on_exit() {   # every start's seconds go to the budget file (a start refused before the GPU check counts too: cheap)
  local rc=$1
  if ! echo "$(( $(date +%s) - t0 )) $t0s $(date "+%F_%T")" >> "$spent"; then
    echo "T321_BUDGET_WRITE_FAILED $spent"; [ "$rc" = 0 ] && rc=7     # code r2 mid 3: not a clean exit
  fi
  [ -z "$(budget_over "$spent" 0 0)" ] || echo "T321_BUDGET_OVER the starts' seconds in $spent are above 12 h (report)"
  echo "T321_RUN_EXIT rc=$rc $(date "+%F %T")"
  exit "$rc"
}
trap 'on_exit $?' EXIT
# not started when less than an hour is left: a start reads the data (about fifty minutes) before the trainer can stop
# at a range's end (code r2 mid 2)
[ -z "$(budget_over "$spent" "$t0" "$((t0 + 3600))")" ] || { echo "T321_BUDGET_SPENT $spent leaves less than 1 h of 12: not started (report)"; exit 6; }
stopf="$DATA_ROOT/work/task321/STOP"
[ ! -e "$stopf" ] || { echo "T321_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if ! "${R[@]}" trained; then      # both exports already done: train only re-runs the checks and prints T321_TRAIN_DONE
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T321_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
"$0" watchtest || exit $?
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above 2 x Task 299's (0.064192284),
# or three ranges in a row whose whole time (all CHUNK_TIMING parts: the read-ahead wait is in `prepare`) is above
# 4.2 ms per update (65.57 s for 15,987,500 rows) -> a line here, the flag file, and the stop file (the trainer writes
# its checkpoint at the end of the range and exits). Every CHUNK_TIMING line is read in order, not only the last three.
# The finishes' logs are watched the same way (they have no CHUNK_TIMING lines).
flag="$DATA_ROOT/work/task321/FLAG"
mapfile -t NM < <("${R[@]}" names)
[ "${#NM[@]}" = 4 ] || { echo "T321_NAMES_BAD ${NM[*]}"; exit 5; }
logs=(); froms=(); skips=()
for name in "${NM[@]}"; do
  l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
  k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1                # a checkpoint: this start resumes
  logs+=("$l"); froms+=("$f"); skips+=("$k"); echo "T321_WATCH_FROM line=$f of $l resume=$k $(date "+%F %T")"
done
# Each base's first checkpoint written after this start (train_state.pt newer than the mark below, about ten minutes
# into that base) holds the ranges' sha256 the trainer read at its start and its options: `checkstate E` compares them
# with the planned ranges and the fast options once per base; different (5) -> stop as above. 2 (no checkpoint yet),
# 3 (a failed read) or any other code -> the next minute.
states=("$DATA_ROOT/models/${NM[0]}/train_state.pt" "$DATA_ROOT/models/${NM[2]}/train_state.pt"); arms=(3 6)
smark="$DATA_ROOT/work/task321/state_mark"; mkdir -p "$(dirname "$smark")"; touch "$smark"
(
  checked=(0 0)
  while sleep 60; do
    for j in 0 1; do
      if [ "${checked[$j]}" = 0 ] && [ "${states[$j]}" -nt "$smark" ]; then
        "${R[@]}" checkstate "${arms[$j]}"; rc=$?
        if [ "$rc" = 0 ]; then checked[$j]=1
        elif [ "$rc" = 5 ]; then
          echo "T321_WATCH_STOP $(date "+%F %T") chunks/options in ${states[$j]} (the stop file is put; look, then report)"
          echo "chunks E${arms[$j]} $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
        fi
      fi
    done
    if [ -n "$(budget_over "$spent" "$t0" "$(date +%s)")" ]; then
      echo "T321_WATCH_STOP $(date "+%F %T") budget (12 GPU hours over all starts; the stop file is put; report)"
      echo "budget $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
    fi
    for i in "${!logs[@]}"; do
      [ -f "${logs[$i]}" ] || continue
      why=$(watch_reason "${logs[$i]}" "${froms[$i]}" "${skips[$i]}")
      if [ -n "$why" ]; then
        echo "T321_WATCH_STOP $(date "+%F %T") $why in ${logs[$i]} (the stop file is put; look, then report)"
        echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    done
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; on_exit "$rc"' EXIT
"${R[@]}" train
