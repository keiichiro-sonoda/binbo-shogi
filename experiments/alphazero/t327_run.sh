#!/usr/bin/env bash
# Task 327 (reports/task327_all_rows.md): the adopted base's recipe on the adopted rows plus every row the 3000 line
# took out (DL Suisho 15b), the same number of updates as the adopted base. Training only (base, export) on the home
# GPU, the trainer pinned to CPU 12-15. The games are t327_judge_run.sh, queued by hand afterwards.
# Launch (and resume after a pause or a failure: the same command; remove work/task327/STOP first if it was put on
# purpose; a STOP put by the watcher below means: look first, then report):
#   scripts/detached.sh t327_run experiments/alphazero/t327_run.sh
# It runs the selftests and `start` (the code stamp; once, the data's sha256 read back, about an hour from the HDD), then
# WAITS (up to 48 h) until the GPU is free for this run: $DATA_ROOT/work/task327/GO exists, or a log of the half-precision
# run (the newest logs/t324_c_2*.log) has the line `T324C_RUN_EXIT rc=0`; and nvidia-smi shows no compute app twice, 60 s apart.
# While waiting, $DATA_ROOT/work/task327/STOP ends the wait (exit 75; the same command later waits again).
# Markers: T327_SELFTEST ok, T327_GO, T327_WATCH_FROM, T327_WATCH_STOP, T327_TRAIN_DONE; always T327_RUN_EXIT rc=N.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
R=(taskset -c 12-15 "$VENV_PY" experiments/alphazero/t327_all_rows.py)
# watch_reason LOG FROM LIMIT [SKIP1]: the reasons to stop seen in LOG's lines after line FROM (this start's lines only),
# comma-separated, empty when none. LIMIT: the first range's line (t327_all_rows.py limit). As t313_run.sh's otherwise.
watch_reason() {
  local why="" first run
  if [ "$(tail -n +"$(($2 + 1))" "$1" | grep -c -i 'loss=nan\|loss=inf\|loss=-inf')" -gt 0 ]; then why="nonfinite"; fi
  first=$(tail -n +"$(($2 + 1))" "$1" | grep '^epoch=1 chunk=1/' | tail -n 1 | sed -E 's/.*train_loss=([0-9.eE+-]+).*/\1/')
  if [ -n "$first" ] && awk -v x="$first" -v l="$3" 'BEGIN {exit !(x >= l)}'; then why="${why:+$why,}first_range"; fi
  # a range is slow when its whole time is above 6 ms x its updates (ceil(rows / 1024), from its own
  # `epoch=E chunk=C/N rows=R` line, which comes before its CHUNK_TIMING line)
  run=$(tail -n +"$(($2 + 1))" "$1" | awk -v skip1="${4:-0}" '
        /^epoch=[0-9]+ chunk=[0-9]+\/[0-9]+ rows=/ {split($1, e, "="); split($2, c, "[=/]"); split($3, r, "=");
                                                    rows[e[2] "_" c[2]] = r[2]; next}
        /^CHUNK_TIMING/ {if (skip1 && !seen++) next;   # a resumed start: its first range is a part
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
  ep() { echo "epoch=1 chunk=$1/281 rows=$2 train_loss=0.0300"; }
  tm() { echo "CHUNK_TIMING epoch=1 chunk=$1 prepare=$2 resident=0 targets_order=0.3 train=$3 validate_free=0 checkpoint=0"; }
  { ep 1 15987500; tm 1 10 85; ep 2 15987500; tm 2 10 85; ep 3 15987500; tm 3 10 85; ep 4 15987500; tm 4 0 80; } > "$T"
  [ "$(watch_reason "$T" 0 0.1 0)" = slow ] || { echo "T327_WATCHTEST_NG slow (a fresh start counts its first range)"; exit 1; }
  [ -z "$(watch_reason "$T" 0 0.1 1)" ] || { echo "T327_WATCHTEST_NG resumed (the first range is skipped)"; exit 1; }
  [ "$(watch_reason "$T" 0 0.03 1)" = first_range ] || { echo "T327_WATCHTEST_NG the first range at the line stops"; exit 1; }
  [ -z "$(watch_reason "$T" 0 0.0300001 1)" ] || { echo "T327_WATCHTEST_NG the first range below the line"; exit 1; }
  n=$(wc -l < "$T"); { ep 5 15987500; tm 5 10 85; ep 6 15987500; tm 6 0 80; ep 7 15987500; tm 7 10 85; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.1 1)" ] || { echo "T327_WATCHTEST_NG old lines"; exit 1; }
  # the sixth epoch's last range is cut at the cap (its own rows give its line)
  t6() { echo "CHUNK_TIMING epoch=6 chunk=$1 prepare=0 resident=0 targets_order=0 train=$2 validate_free=0 checkpoint=0"; }
  n=$(wc -l < "$T"); { echo "epoch=6 chunk=196/281 rows=15987500 train_loss=0.02"; t6 196 99
                       echo "epoch=6 chunk=197/281 rows=15987500 train_loss=0.02"; t6 197 93.8
                       echo "epoch=6 chunk=198/281 rows=7124992 train_loss=0.02"; t6 198 41.9; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.1 0)" = slow ] || { echo "T327_WATCHTEST_NG the cut range's line"; exit 1; }   # 41.9 > 41.748
  n=$(wc -l < "$T"); { echo "epoch=6 chunk=196/281 rows=15987500 train_loss=0.02"; t6 196 99
                       echo "epoch=6 chunk=197/281 rows=15987500 train_loss=0.02"; t6 197 93.8
                       echo "epoch=6 chunk=198/281 rows=7124992 train_loss=0.02"; t6 198 41.6; } >> "$T"
  [ -z "$(watch_reason "$T" "$n" 0.1 0)" ] || { echo "T327_WATCHTEST_NG the cut range below its line"; exit 1; }   # 41.6 < 41.748
  n=$(wc -l < "$T"); { echo "epoch=1 chunk=1/281 rows=1 train_loss=0.0700"; echo "epoch=1 chunk=2/281 rows=1 train_loss=nan"
                       for k in $(seq 1 20000); do echo "filler line $k with some padding to pass the pipe buffer"; done; } >> "$T"
  [ "$(watch_reason "$T" "$n" 0.06)" = "nonfinite,first_range" ] || { echo "T327_WATCHTEST_NG first/nonfinite"; exit 1; }
  rm -f "$T"; echo "T327_WATCHTEST_OK"; exit 0
fi
trap 'echo "T327_RUN_EXIT rc=$? $(date "+%F %T")"' EXIT
W="$DATA_ROOT/work/task327"
stopf="$W/STOP"
[ ! -e "$stopf" ] || { echo "T327_STOP_PRESENT $stopf (remove it to go on, after looking at why it is there)"; exit 4; }
"$0" watchtest || exit 6
CUDA_VISIBLE_DEVICES="" "${R[@]}" selftest || exit 6
CUDA_VISIBLE_DEVICES="" "${R[@]}" start || exit 7
go_ok() {
  [ -e "$W/GO" ] && return 0
  # only the newest run log of the half-precision run counts (an older run's rc=0 must not start this run);
  # only its exit line is read
  local last; last=$(ls -t "$DATA_ROOT"/logs/t324_c_2*.log 2>/dev/null | head -n 1)
  [ -n "$last" ] && grep -qs '^T324C_RUN_EXIT rc=0 ' "$last"
}
gpu_free() {   # a failed query is not free
  local out
  out=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
  [ -z "$out" ]
}
if ! "${R[@]}" trained; then        # an export already done: train only re-runs the checks and prints T327_TRAIN_DONE
  T0=$(date +%s)
  until go_ok && gpu_free && sleep 60 && gpu_free; do
    if [ -e "$stopf" ]; then echo "T327_STOPPED_WAITING $(date '+%F %T')"; exit 75; fi
    if [ $(( $(date +%s) - T0 )) -ge $(( 48 * 3600 )) ]; then echo "T327_WAIT_TIMEOUT $(date '+%F %T')"; exit 5; fi
    sleep 60
  done
  echo "T327_GO $(date '+%F %T') (GO file: $([ -e "$W/GO" ] && echo yes || echo no))"
fi
# a STOP put during the last 60 s of the wait: not going on to the trainer
if [ -e "$stopf" ]; then echo "T327_STOPPED_WAITING $(date '+%F %T') (after the GPU check)"; exit 75; fi
limit=$("${R[@]}" limit) || exit 7
# The watcher (every 60 s): a non-finite loss, the first range's train loss at or above the line, or three ranges in a
# row whose whole time is above 6 ms per update -> a line here, the flag file, and the stop file (the trainer writes
# its checkpoint at the update where it sees the file, also inside a range, and exits). Every CHUNK_TIMING line is read in order.
flag="$W/FLAG"
name=$("${R[@]}" names)
l="$LOGS_DIR/$name.log"; f=$( [ -f "$l" ] && wc -l < "$l" || echo 0 )   # this start's lines begin after line f
k=0; [ -f "$DATA_ROOT/models/$name/train_state.pt" ] && k=1             # a checkpoint: this start resumes
echo "T327_WATCH_FROM line=$f of $l resume=$k limit=$limit $(date "+%F %T")"
(
  while sleep 60; do
    [ -f "$l" ] || continue
    why=$(watch_reason "$l" "$f" "$limit" "$k")
    if [ -n "$why" ]; then
      echo "T327_WATCH_STOP $(date "+%F %T") $why in $l (the stop file is put; look, then report)"
      echo "$why $(date "+%F %T")" >> "$flag"; touch "$stopf"; exit 0
    fi
  done
) &
watch=$!
trap 'rc=$?; kill "$watch" 2>/dev/null || true; echo "T327_RUN_EXIT rc=$rc $(date "+%F %T")"' EXIT
"${R[@]}" train
