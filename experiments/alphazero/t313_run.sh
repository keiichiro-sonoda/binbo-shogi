#!/usr/bin/env bash
# Task 313 (reports/task313_sfnn_full.md): SFNN 1536 on the whole self-relabelled data with the adopted recipe. Training
# only (base, finish, export) on the home GPU, the trainer pinned to CPU 12-15. Started once the data is made and the
# pre-run review passed, without waiting for Task 312 (the report's section 4: Task 312's games wait for the engine
# speed work; this run's own clock games come after the training).
# Resumes from the trainer's checkpoint when started again with the same command (remove work/task313/STOP first if it
# was put on purpose; a STOP put by the watcher below means: look first, then report).
#   scripts/detached.sh t313_run experiments/alphazero/t313_run.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t313_sfnn_full.py)
# watch_reason LOG FROM [SKIP1]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only: the trainer's
# log is appended to on every start, code r2 mid 1), comma-separated, empty when none
watch_reason() {
  local why="" first run
  # counts, not grep -q: under pipefail an early exit of grep -q can fail the writer (code r3 mid 1)
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" 'BEGIN {exit !(x >= 0.064192284)}'; then why="${why:+$why,}first_range"; fi
  # a range is slow when its whole time is above 6 ms x its updates (ceil(rows / 1024), the rows from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line; code r3 mid 3)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${3:-0}" '
        /^epoch=[0-9]+ chunk=[0-9]+\/[0-9]+ rows=/ {split($1, e, "="); split($2, c, "[=/]"); split($3, r, "=");
                                                    rows[e[2] "_" c[2]] = r[2]; next}
        /^CHUNK_TIMING/ {if (skip1 && !seen++) next;   # a resumed start: its first range is a part (code r4/r5 mid)
                         split($2, e, "="); split($3, c, "="); k = e[2] "_" c[2]; if (!(k in rows)) next;
                         t = 0; for (i = 4; i <= NF; i++) {split($i, kv, "="); t += kv[2]}
                         lim = 0.006 * int((rows[k] + 1023) / 1024);
                         if (t > lim) n++; else n = 0; if (n > m) m = n}
        END {print m + 0}')
  if [ "$run" -ge 3 ]; then why="${why:+$why,}slow"; fi
  echo "$why"
}
if [ "${1:-}" = watchtest ]; then   # the regression test of the watcher (no GPU, no network, about a second)
  T=$(mktemp)
  ep() { echo "epoch=1 chunk=$1/200 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 10 85; ep 2 15987500; tm 2 10 85; ep 3 15987500; tm 3 10 85; ep 4 15987500; tm 4 0 80; } > "$T"   # 95.3 s > 93.7 x3
  [ "$(watch_reason "$T" 0 0)" = slow ] || { echo "T313_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 1)" ] || { echo "T313_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 85; ep 6 15987500; tm 6 0 80; ep 7 15987500; tm 7 10 85; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 1)" ] || { echo "T313_WATCHTEST_NG old lines"; exit 1; }
  n=$(wc -l < "$T"); { ep 197 15987500; tm 197 0 99; ep 198 15987500; tm 198 0 93.5; ep 199 15987500; tm 199 0 93.5; ep 200 15698334 ; tm 200 0 91.8; } >> "$T"
  [ "$(watch_reason "$T" "$n" 1)" = slow ] || { echo "T313_WATCHTEST_NG last range line"; exit 1; }   # 92.1 > 91.986
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/200 rows=1 train_loss=0.0700"; echo "epoch=1 chunk=2/200 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n")" = "nonfinite,first_range" ] || { echo "T313_WATCHTEST_NG first/nonfinite"; exit 1; }
  rm -f "$T"; echo "T313_WATCHTEST_OK"; exit 0
fi
trap 'echo "T313_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
stopf="$DATA_ROOT/work/task313/STOP"
[ ! -e "$stopf" ] || { echo "T313_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
if ! "${R[@]}" trained; then      # an export already done: train only re-runs the checks and prints T313_TRAIN_DONE
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit $?
  if [ -n "$busy" ]; then echo "T313_GPU_BUSY another process is on the GPU: not started"; exit 3; fi
fi
"${R[@]}" selftest || exit $?
"${R[@]}" start || exit $?
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above 2 x Task 299's (0.064192284),
# or three ranges in a row whose whole time (all CHUNK_TIMING parts: the read-ahead wait is in `prepare`) is above
# 6 ms per update (93.7 s for 15,987,500 rows) -> a line here, the flag file, and the stop file (the trainer writes its
# checkpoint at the end of the range and exits). Every CHUNK_TIMING line is read in order, not only the last three.
# The finish's log is watched the same way (its ranges have other sizes; their own rows give their lines).
flag="$DATA_ROOT/work/task313/FLAG"
logs=(); froms=()
skips=()
for name in $("${R[@]}" names); do
  l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
  k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1                # a checkpoint: this start resumes
  logs+=("$l"); froms+=("$f"); skips+=("$k"); echo "T313_WATCH_FROM line=$f of $l resume=$k $(date "+%F %T")"
done
(
  while sleep 60; do
    for i in "${!logs[@]}"; do
      [ -f "${logs[$i]}" ] || continue
      why=$(watch_reason "${logs[$i]}" "${froms[$i]}" "${skips[$i]}")
      if [ -n "$why" ]; then
        echo "T313_WATCH_STOP $(date "+%F %T") $why in ${logs[$i]} (the stop file is put; look, then report)"
        echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
      fi
    done
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T313_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
"${R[@]}" train
