#!/usr/bin/env bash
# Task 301: experiments/book_mine/match/xeon_match.sh の写し (置き場・道具・腕のエンジン・出だしの一覧を替えた)
# Task 300 (reports/task300_book_match.md): the book match on the Xeon, driven from the mother ship.
#   xeon_match.sh push        copy the code (the same layout as the repository), the book and the openings list to the Xeon and
#                             compare their sha256 (refused while a run holds the stage A directory)
#   xeon_match.sh run <mode>  run_t300.sh <mode> on the Xeon in the foreground (selftest | dry | smoke | loadtest | health A)
#   xeon_match.sh startA [--ack-unclean]  run_t300.sh A on the Xeon, detached, a new log per start; waits for T301_START
#                             (--ack-unclean only to continue after a start left RUNNING: report §6)
#   xeon_match.sh stopA       put the STOP file (the games being played end first)
#   xeon_match.sh tail [n]    the log's last lines and the load (light; the log has no results)
#   xeon_match.sh verdict     run_t300.sh verdict A (once, after every game is played and the checks of the report §6 pass)
#   xeon_match.sh pull        copy the stage A directory and the log to $DATA_ROOT/work/book_match/ and compare sha256
# Set BINBO_WORKER_HOST (the ssh alias) and BINBO_WORKER_DATA (the data directory there) first.
set -euo pipefail
X=${BINBO_WORKER_HOST:?set BINBO_WORKER_HOST to the ssh alias of the worker}
R=${BINBO_WORKER_DATA:?set BINBO_WORKER_DATA to the data directory on the worker}
B=$R/work/yane_match
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
LOCAL="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/yane_match"
hide() { sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<IP>/g'; }
rsh() { timeout "${T:-120}" ssh "$X" "$@" 2>&1 | hide; return "${PIPESTATUS[0]}"; }
FILES=(experiments/yane_speedup/match/t301_match.py experiments/yane_speedup/match/t301_summary.py experiments/yane_speedup/match/run_t301.sh
       experiments/clock/clock_match.py experiments/clock/clock_rule.py experiments/book/fg_scripts.py experiments/book/book_probe.py
       experiments/clock/usi_opening_slowmover_proxy.py)
G=tools/denryusen; [ ! -f "$repo/$G/gen_config.py" ] || FILES+=("$G/gen_config.py")   # 本番の設定の作り手 (公開していない)。自己テストの照らしだけが読む
BOOK_SRC="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/yane_match/yane-latest-lazy-avx2"     # 腕のエンジン (Xeon で作り, 手元に写したもの)
OPEN_SRC="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/task288/openings_fg3600_ply4.json"

# push and startA hold one lock (flock on $B/.deploy) from the check until the copy is compared / the run holds its directory
case ${1:?push|run|startA|stopA|tail|verdict|pull} in
push)
  # the check and the mark that a copy is going on (a directory: a second push cannot make it again) are made under the deploy
  # lock; startA and run refuse while the mark is there; a push that failed leaves it (look, then rmdir it by hand)
  T=600 rsh "mkdir -p $B/code $B/work && flock -n $B/.deploy -c 'test ! -e $B/work/stageA/lock || flock -n $B/work/stageA/lock true; test \$? = 0 && mkdir $B/.deploy.pushing'" \
    || { echo "XMATCH_PUSH_REFUSED a run holds stage A, a push or a start is going on (or the Xeon did not answer)"; exit 3; }
  # rsync -c (--checksum): a file of the same size and time but other bytes is copied too (a retry after a mismatch)
  (cd "$repo" && nice -n 19 rsync -acR "${FILES[@]}" "$X:$B/code/")
  nice -n 19 rsync -ac "$BOOK_SRC" "$X:$B/yane-latest-lazy-avx2"
  nice -n 19 rsync -ac "$OPEN_SRC" "$X:$B/openings_fg3600_ply4.json"
  mine=$( (cd "$repo" && sha256sum "${FILES[@]}"; sha256sum "$BOOK_SRC" "$OPEN_SRC") | awk '{print $1}' | tr '\n' ' ')
  theirs=$(rsh "cd $B/code && sha256sum ${FILES[*]} $B/yane-latest-lazy-avx2 $B/openings_fg3600_ply4.json" | awk '{print $1}' | tr '\n' ' ')
  [ "$mine" = "$theirs" ] || { echo "XMATCH_PUSH_MISMATCH: the mark $B/.deploy.pushing stays; when no copy is going on, rmdir it on the Xeon and push again"; exit 4; }
  rsh "rmdir $B/.deploy.pushing" >/dev/null
  echo "XMATCH_PUSH ok $(date '+%F %T')"
  ;;
run)
  case ${2:-} in selftest|dry|smoke|loadtest) ;; health) [ "${3:-}" = A ] || { echo "health A"; exit 2; } ;; *) echo "bad mode"; exit 2 ;; esac
  T=1800 rsh "test ! -e $B/.deploy.pushing && bash $B/code/experiments/yane_speedup/match/run_t301.sh $2 ${3:-}"
  ;;
startA)
  # run_t300.sh startdet: under the deploy lock, a new log for this start (it begins with the boot time and boot id), detached;
  # waits for T301_START in that log
  case ${2:-} in "") ;; --ack-unclean) ;; *) echo "startA takes only --ack-unclean (a continuation after RUNNING was left)"; exit 2 ;; esac
  T=180 rsh "bash $B/code/experiments/yane_speedup/match/run_t301.sh startdet ${2:-}" \
    || { echo "XMATCH_START_NOT_SEEN (or STOP / a push is there): read the log named by XMATCH_LOG above (tail still shows the previous start)"; exit 5; }
  echo "XMATCH_START $(date '+%F %T') (look at the first minutes: xeon_match.sh tail)"
  ;;
stopA)
  rsh "touch $B/work/stageA/STOP" && echo "XMATCH_STOP asked $(date '+%F %T')"
  ;;
tail)
  # the match's log = the newest start's log that holds T301_START (a start that was refused leaves a log without it);
  # the newest attempt is shown beside it
  rsh "date -u '+%F %T UTC'; uptime -s; cat /proc/sys/kernel/random/boot_id; uptime; A=\$(ls $R/logs/yane_match_A_2*.log 2>/dev/null | tail -1); L=\$(grep -l T301_START $R/logs/yane_match_A_2*.log 2>/dev/null | tail -1); echo match_log=\$L newest_attempt=\$A; [ -n \"\$L\" ] && tail -n ${2:-6} \$L | cut -c1-300"
  ;;
verdict)
  T=600 rsh "bash $B/code/experiments/yane_speedup/match/run_t301.sh verdict A"
  ;;
pull)
  mkdir -p "$LOCAL"
  nice -n 19 rsync -a "$X:$B/work/stageA/" "$LOCAL/stageA/"
  nice -n 19 rsync -aL "$X:$R/logs/yane_match_A_*.log" "$LOCAL/"
  theirs=$(rsh "cd $B/work/stageA && find . -type f ! -name lock -print0 | sort -z | xargs -0 sha256sum" | sha256sum)
  mine=$(cd "$LOCAL/stageA" && find . -type f ! -name lock -print0 | sort -z | xargs -0 sha256sum | sha256sum)
  [ "$mine" = "$theirs" ] || { echo "XMATCH_PULL_DIFFERS (still running? pull again after it ended)"; exit 4; }
  echo "XMATCH_PULL ok -> $LOCAL"
  ;;
*) echo "unknown: $1"; exit 2 ;;
esac
