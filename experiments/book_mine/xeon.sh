#!/usr/bin/env bash
# Task 300 (reports/task300_book_mine.md): the mining job on the Xeon, driven from the mother ship.
#   xeon.sh push     copy the three code files flat into the Xeon's code/ and compare their sha256 (refused while a
#                    run holds the tree: the code a run reads is not changed under it)
#   xeon.sh start    start (or continue) the miner, detached; refused while the tree is held or its STOP file is there.
#                    BOOKMINE_STAGE (wide | book | finish | exits, default wide) and BOOKMINE_MAX_TREE (default 20000) choose
#                    the stage and the size the run ends at; BOOKMINE_EVAL (the eval folder's name under $R/eval_dirs, default
#                    task294_fin_full-both-e10-fx) and BOOKMINE_MAX_PLY (default 40) are passed to run and status (Task 304: task299, 60)
#   xeon.sh stop     put the STOP file (the engines are killed at once; what was read stays)
#   xeon.sh clear    remove the STOP file (before a continuation), only when no run holds the tree
#   xeon.sh unlock   remove a lock a reboot left behind (only when the lock is older than the Xeon's start)
#   xeon.sh status [N]  (N: of the tree's first N positions only)
#   xeon.sh status   the tree's counts and what mine.py status describes (loads the public book: about half a minute),
#                    the last lines of the log, the load
#   xeon.sh tail [n] the log's last lines, the number of result lines, the load (light)
#   xeon.sh pull     copy the tree (results, logs) to $DATA_ROOT/work/book_mine/<tree> and compare the results' sha256
# The tree is BOOKMINE_TREE (default white_v1). Set BINBO_WORKER_HOST (the ssh alias) and BINBO_WORKER_DATA (the data directory there) first. The Xeon's
# clock is UTC. Light on the mother ship (ssh and a small rsync, nice 19).
set -euo pipefail
X=${BINBO_WORKER_HOST:?set BINBO_WORKER_HOST to the ssh alias of the worker}
R=${BINBO_WORKER_DATA:?set BINBO_WORKER_DATA to the data directory on the worker}
W=$R/work/book_mine
TREE=${BOOKMINE_TREE:-white_v1}
case $TREE in *[!A-Za-z0-9_]*|"") echo "bad tree name"; exit 2;; esac
EVALN=${BOOKMINE_EVAL:-task294_fin_full-both-e10-fx}
MAXPLY=${BOOKMINE_MAX_PLY:-40}
case $EVALN in task294_fin_full-both-e10-fx|task299_fin_dl15b-k175-x8-e8-fx) ;; *) echo "bad eval"; exit 2;; esac
case $MAXPLY in *[!0-9]*|"") echo "bad max ply"; exit 2;; esac
case ${2:-0} in *[!0-9]*) echo "bad number"; exit 2;; esac
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
LOCAL="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/book_mine/$TREE"
hide() { sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<IP>/g'; }
rsh() { timeout 120 ssh "$X" "$@" 2>&1 | hide; return "${PIPESTATUS[0]}"; }

case ${1:?push|start|stop|clear|unlock|status|tail|pull} in
push)   # copied beside, then put in place under the lock a start also holds until its run has taken the tree
  rsh "mkdir -p $W/code $W/code.new"
  nice -n 19 rsync -a "$here/mine.py" "$repo/experiments/book/read_positions.py" "$repo/experiments/book/book_probe.py" "$X:$W/code.new/"
  rsh "flock -o $W/.deploy bash -c 'test ! -d $W/$TREE/lock || exit 3; cp -p $W/code.new/mine.py $W/code.new/read_positions.py $W/code.new/book_probe.py $W/code/'" \
    || { echo "XEON_PUSH_REFUSED a run holds $TREE (or the Xeon did not answer)"; exit 3; }
  mine=$(sha256sum "$here/mine.py" "$repo/experiments/book/read_positions.py" "$repo/experiments/book/book_probe.py" | awk '{print $1}' | tr '\n' ' ')
  theirs=$(rsh "sha256sum $W/code/mine.py $W/code/read_positions.py $W/code/book_probe.py" | awk '{print $1}' | tr '\n' ' ')
  [ "$mine" = "$theirs" ] || { echo "XEON_PUSH_MISMATCH"; exit 4; }
  echo "XEON_PUSH ok mine.py=${mine:0:16} $(date '+%F %T')"
  ;;
start)
  # the stage (which unread positions are read next: report §3, §14) and the size the run ends at
  STAGE=${BOOKMINE_STAGE:-wide}
  MAXTREE=${BOOKMINE_MAX_TREE:-20000}
  case $STAGE in wide|book|finish|exits) ;; *) echo "bad stage"; exit 2;; esac
  case $MAXTREE in *[!0-9]*|"") echo "bad max tree"; exit 2;; esac
  # under the deploy lock, and held until the run has taken the tree (its lock directory is there): a push cannot
  # change the code between the run's import and its lock
  rc=0
  rsh "flock -o $W/.deploy bash -c 'test ! -d $W/$TREE/lock && test ! -e $W/$TREE/STOP || exit 3; cd $W && setsid -f bash -c \"env BINBO_WORKER_DATA=$R BOOKMINE_PYLIB=${R%/data}/pylib python3 -I code/mine.py run --tree $W/$TREE --cpus 1-27,29-55 --stage $STAGE --max-tree $MAXTREE --eval-dir $R/eval_dirs/$EVALN --max-ply $MAXPLY --fg $W/inputs/fg_index.json --book $R/books/new_petabook233/user_book1.db >> $R/logs/bookmine_$TREE.log 2>&1\" < /dev/null > /dev/null 2>&1; for i in \$(seq 60); do test -d $W/$TREE/lock && exit 0; sleep 1; done; exit 5'" || rc=$?
  [ "$rc" = 3 ] && { echo "XEON_START_REFUSED the lock or the STOP file is there"; exit 3; }
  [ "$rc" = 0 ] || { echo "XEON_START_NOT_SEEN rc=$rc: the run did not take the tree within 60 s (look at the log: xeon.sh tail)"; exit 5; }
  echo "XEON_START the run holds tree=$TREE stage=$STAGE max_tree=$MAXTREE eval=$EVALN max_ply=$MAXPLY $(date '+%F %T') (look at the first minute: xeon.sh tail)"
  ;;
stop)
  rsh "test -d $W/$TREE && touch $W/$TREE/STOP" || { echo "XEON_STOP_FAILED"; exit 3; }
  echo "XEON_STOP asked tree=$TREE $(date '+%F %T')"
  ;;
clear)
  rsh "test ! -d $W/$TREE/lock && rm -f $W/$TREE/STOP" || { echo "XEON_CLEAR_REFUSED a run holds $TREE (or the Xeon did not answer)"; exit 3; }
  echo "XEON_CLEAR ok tree=$TREE"
  ;;
unlock)   # only a lock left by a reboot: the lock directory is older than the Xeon's start
  rsh "test -d $W/$TREE/lock && [ \$(stat -c %Y $W/$TREE/lock) -lt \$(date -d \"\$(uptime -s)\" +%s) ] && rmdir $W/$TREE/lock" \
    || { echo "XEON_UNLOCK_REFUSED no lock, or it is newer than the Xeon's start (a run may hold it)"; exit 3; }
  echo "XEON_UNLOCK removed a lock older than the Xeon's start, tree=$TREE"
  ;;
status)   # rc is the one of mine.py status (a tree that cannot be read is not a success)
  rsh "date -u '+%F %T UTC'; uptime -s; uptime; cd $W && env BINBO_WORKER_DATA=$R BOOKMINE_PYLIB=${R%/data}/pylib python3 -I code/mine.py status --tree $TREE --max-ply $MAXPLY --fg $W/inputs/fg_index.json --book $R/books/new_petabook233/user_book1.db ${2:+--first $2}; rc=\$?; echo XEON_STATUS rc=\$rc; exit \$rc"
  ;;
tail)     # light: the log's last lines and the load (no reading of the tree)
  rsh "date -u '+%F %T UTC'; uptime; ls $W/$TREE 2>/dev/null | tr '\n' ' '; echo; cat $W/$TREE/results/*.jsonl 2>/dev/null | wc -l; tail -n ${2:-6} $R/logs/bookmine_$TREE.log | cut -c1-420"
  ;;
pull)
  mkdir -p "$LOCAL"
  nice -n 19 rsync -a --exclude lock "$X:$W/$TREE/" "$LOCAL/"
  nice -n 19 rsync -a "$X:$R/logs/bookmine_$TREE.log" "$LOCAL.log"
  theirs=$(rsh "cd $W/$TREE/results && sha256sum *.jsonl" | sort)
  mine=$(cd "$LOCAL/results" && sha256sum -- *.jsonl | sort)
  # a running miner appends between the copy and the sums: then only the newest file may differ, and it says so
  [ "$mine" = "$theirs" ] && echo "XEON_PULL ok files=$(echo "$mine" | wc -l) lines=$(cat "$LOCAL"/results/*.jsonl | wc -l) -> $LOCAL" \
    || { echo "XEON_PULL_DIFFERS (a run that is still writing? pull again after it stopped)"; exit 4; }
  ;;
*) echo "unknown: $1"; exit 2 ;;
esac
