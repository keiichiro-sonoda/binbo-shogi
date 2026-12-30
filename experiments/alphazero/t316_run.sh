#!/usr/bin/env bash
# Task 316 (reports/task316_half512.md): Task 315's run (the adopted shape HalfKP 512, the adopted recipe, Task 313's
# self-relabelled data) on half of its rows (the even ranges, the last one cut) for 16 epochs: the same updates as Task
# 315's base. A copy of t315_run.sh: only the names, the trainer script and the watch test's range counts differ.
# Training only (base, finish, export) on the home GPU, the trainer pinned to CPU 12-15. Not started while home clock
# games run (the report's section 4); started by hand.
# Resumes from the trainer's checkpoint when started again with the same command (remove work/task316/STOP first if it
# was put on purpose; a STOP put by the watcher below means: look first, then report).
#   scripts/detached.sh t316_run experiments/alphazero/t316_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t316_half512.py)
# watch_reason LOG FROM [SKIP1]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only: the trainer's
# log is appended to on every start, code r2 mid 1), comma-separated, empty when none
watch_reason() {
  local why="" first run
  # counts, not grep -q: under pipefail an early exit of grep -q can fail the writer (code r3 mid 1)
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" 'BEGIN {exit !(x >= 0.064192284)}'; then why="${why:+$why,}first_range"; fi
  # a range is slow when its whole time is above 3 ms x its updates (6 ms in Task 313's copy: HalfKP 512 runs about 1.5 ms an update, stats r1 mid 4) (ceil(rows / 1024), the rows from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line; code r3 mid 3)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${3:-0}" '
        /^epoch=[0-9]+ chunk=[0-9]+\/[0-9]+ rows=/ {split($1, e, "="); split($2, c, "[=/]"); split($3, r, "=");
                                                    rows[e[2] "_" c[2]] = r[2]; next}
        /^CHUNK_TIMING/ {if (skip1 && !seen++) next;   # a resumed start: its first range is a part (code r4/r5 mid)
                         split($2, e, "="); split($3, c, "="); k = e[2] "_" c[2]; if (!(k in rows)) next;
                         t = 0; for (i = 4; i <= NF; i++) {split($i, kv, "="); t += kv[2]}
                         lim = 0.003 * int((rows[k] + 1023) / 1024);
                         if (t > lim) n++; else n = 0; if (n > m) m = n}
        END {print m + 0}')
  if [ "$run" -ge 3 ]; then why="${why:+$why,}slow"; fi
  echo "$why"
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/100 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 10 85; ep 2 15987500; tm 2 10 85; ep 3 15987500; tm 3 10 85; ep 4 15987500; tm 4 0 40; } > "$T"   # 95.3 s > 46.8 x3
  [ "$(watch_reason "$T" 0 0)" = slow ] || { echo "T316_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 1)" ] || { echo "T316_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 85; ep 6 15987500; tm 6 0 40; ep 7 15987500; tm 7 10 85; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 1)" ] || { echo "T316_WATCHTEST_NG old lines"; exit 1; }
  n=$(wc -l < "$T"); { ep 97 15987500; tm 97 0 40; ep 98 15987500; tm 98 0 46.6; ep 99 15987500; tm 99 0 46.6; ep 100 15843116 ; tm 100 0 46.2; } >> "$T"
  [ "$(watch_reason "$T" "$n" 1)" = slow ] || { echo "T316_WATCHTEST_NG last range line"; exit 1; }   # 46.5 > 46.416 (the cut last range: 15,472 updates) and 46.9 > 46.839; range 97 is not slow, so the third is the last line
  n=$(wc -l < "$T"); { ep 98 15987500; tm 98 0 46.6; ep 99 15987500; tm 99 0 46.6; ep 100 15987500 ; tm 100 0 46.2; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0)" ] || { echo "T316_WATCHTEST_NG a full range at 46.5 s is not slow"; exit 1; }
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/100 rows=1 train_loss=0.0700"; echo "epoch=1 chunk=2/100 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n")" = "nonfinite,first_range" ] || { echo "T316_WATCHTEST_NG first/nonfinite"; exit 1; }
  rm -f "$T"; echo "T316_WATCHTEST_OK"; exit 0
fi
trap 'echo "T316_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
stopf="$DATA_ROOT/work/task316/STOP"
[ ! -e "$stopf" ] || { echo "T316_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if ! "${R[@]}" trained; then      # an export already done: train only re-runs the checks and prints T316_TRAIN_DONE
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T316_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above 2 x Task 299's (0.064192284),
# or three ranges in a row whose whole time (all CHUNK_TIMING parts: the read-ahead wait is in `prepare`) is above
# 3 ms per update (46.8 s for 15,987,500 rows) -> a line here, the flag file, and the stop file (the trainer writes its
# checkpoint at the end of the range and exits). Every CHUNK_TIMING line is read in order, not only the last three.
# The finish's log is watched the same way (its ranges have other sizes; their own rows give their lines).
flag="$DATA_ROOT/work/task316/FLAG"
logs=(); froms=()
skips=()
for name in $("${R[@]}" names); do
  l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
  k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1                # a checkpoint: this start resumes
  logs+=("$l"); froms+=("$f"); skips+=("$k"); echo "T316_WATCH_FROM line=$f of $l resume=$k $(date "+%F %T")"
done
# The base's first checkpoint written after this start (train_state.pt newer than the mark below, about ten minutes
# in) holds the ranges' sha256 the trainer read at its start: `checkstate` compares them with the planned half ranges of the data record and of
# Task 313's base's record once (code r1 mid 1); different (5) -> stop as above. 2 (no checkpoint yet), 3 (a failed read) or any
# other code -> the next minute (code r2 mid).
state="$DATA_ROOT/models/$("${R[@]}" names | head -n 1)/train_state.pt"
smark="$DATA_ROOT/work/task316/state_mark"; mkdir -p "$(dirname "$smark")"; touch "$smark"
(
  checked=0
  while sleep 60; do
    if [ "$checked" = 0 ] && [ "$state" -nt "$smark" ]; then
      "${R[@]}" checkstate; rc=$?
      if [ "$rc" = 0 ]; then checked=1
      elif [ "$rc" = 5 ]; then
        echo "T316_WATCH_STOP $(date "+%F %T") chunks in $state (the stop file is put; look, then report)"
        echo "chunks $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    fi
    for i in "${!logs[@]}"; do
      [ -f "${logs[$i]}" ] || continue
      why=$(watch_reason "${logs[$i]}" "${froms[$i]}" "${skips[$i]}")
      if [ -n "$why" ]; then
        echo "T316_WATCH_STOP $(date "+%F %T") $why in ${logs[$i]} (the stop file is put; look, then report)"
        echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    done
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T316_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
"${R[@]}" train
