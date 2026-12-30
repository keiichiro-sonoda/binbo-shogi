#!/usr/bin/env bash
# Task 342: Xeon での対局を母艦から操る (experiments/lmp_point/xeon_lp.sh の写し。<段> の引数と, 空き時間に分けて流すための直しだけ)。
# 使う前に: export BINBO_WORKER_HOST=<ssh の接続先の別名> BINBO_WORKER_ROOT=<Xeon のホームの場所>。<段> = st か mt
#   xeon_lt.sh push                          道具・エンジン・評価関数・照らしの元を写し, sha256 を照らす (対局中は断る)
#   xeon_lt.sh selftest                      Xeon の上で前面で流す (数秒)
#   xeon_lt.sh gate <段> | smoke <段>        同じく (約 5 分 / st は最大 約 30 分, mt は約 10 分)
#   xeon_lt.sh start <段> "YYYY-MM-DD HH:MM" 切り離して始める。時刻 (日本時間) は今回 Xeon を空ける時刻。続きも同じ命令で, 新しい時刻を渡す (最初の起動から 96 時間を過ぎたら, どの時刻でも閉じるだけの起動になる)
#   xeon_lt.sh tail <段> [n] | status <段>   進み (勝敗は出ない)。tail は Xeon の起動の時刻も出す
#   xeon_lt.sh wait <段>                     終わりの印 (LT_PAUSED も。rc=0 なら 0, ほかは 8), Xeon の再起動 (6), 道具が消えた (9) まで待つ (10 分おき)
#   xeon_lt.sh pull                          記録を $DATA_ROOT/work/lmp_time_20261226/xeon/ に写し, sha256 を照らす
#   xeon_lt.sh games-sha <段> | verdict <段> <sha256>   終わったあと。verdict は点検をコミットしてから 1 回だけ
set -euo pipefail
X=${BINBO_WORKER_HOST:?}; R=${BINBO_WORKER_ROOT:?}/binbo-work/data; B=$R/work/lmp_time; T=experiments/lmp_time/lt_match.py
repo="$(cd "$(dirname "$0")/../.." && pwd)"; D="${DATA_ROOT:-$HOME/binbo-shogi-data}"; P=$D/work/lmp_point_20261225; W=$D/work/lmp_time_20261226   # P = Task 340 のエンジンと照らしの元
S=${2:-}; case ${1:-} in gate|smoke|start|tail|status|wait|games-sha|verdict) case $S in st|mt) ;; *) echo "LT_STAGE st か mt" >&2; exit 2 ;; esac ;; esac
hide() { sed -E 's/100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+/<TS>/g'; }
rsh() { timeout "${T_S:-120}" ssh "$X" "$@" 2>&1 | hide; return "${PIPESTATUS[0]}"; }
tool() { rsh "cd $B/code && taskset -c 1-27,29-41 python3 -B $T $*"; }
CODE=(experiments/lmp_time/lt_match.py tools/yaneuraou_win/usi_probe.py)
DATA=("bin/lmp-avx2=$P/bin/lmp-avx2" "bin/binbo-shogi=$D/work/xeon/target/release/binbo-shogi"
      "eval/nn.bin=$D/eval_dirs/task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst-ftperm/nn.bin" "positions_24.txt=$D/work/task312/positions_24.txt"
      "ref/b16.jsonl=$P/home/ref/b16.jsonl" "ref/b8.jsonl=$P/home/ref/b8.jsonl"
      "ref/pairs/p00000.tsv=$P/home/ref/pairs/p00000.tsv" "ref/pairs/p00001.tsv=$P/home/ref/pairs/p00001.tsv"
      "ref/pairs/p00002.tsv=$P/home/ref/pairs/p00002.tsv" "ref/pairs/p00003.tsv=$P/home/ref/pairs/p00003.tsv")
case ${1:-} in
push)
  rsh "mkdir -p $B/code $B/work $B/bin $B/eval $B/ref/pairs && flock -n $B/work/lock true" || { echo "LT_PUSH_REFUSED 対局中か, Xeon が答えない"; exit 3; }
  (cd "$repo" && nice -n 19 rsync -acR "${CODE[@]}" "$X:$B/code/")
  names=(); srcs=(); for d in "${DATA[@]}"; do names+=("$B/${d%%=*}"); srcs+=("${d#*=}"); nice -n 19 rsync -ac "${d#*=}" "$X:$B/${d%%=*}"; done
  mine=$( (cd "$repo" && sha256sum "${CODE[@]}" "${srcs[@]}") | awk '{print $1}'); theirs=$(rsh "cd $B/code && sha256sum ${CODE[*]} ${names[*]}" | awk '{print $1}')
  [ "$mine" = "$theirs" ] && echo "LT_PUSH_OK $(date '+%F %T')" || { echo LT_PUSH_MISMATCH; exit 4; } ;;
selftest) tool selftest ;;
gate|smoke) T_S=3600 tool "$1" "$S" "$B" ;;
start)
  free=$(TZ=Asia/Tokyo date -d "${3:?日本時間の YYYY-MM-DD HH:MM}" +%s)
  rsh "mkdir -p $R/logs; L=$R/logs/lmp_time_${S}_\$(date +%Y%m%d-%H%M%S).log; cd $B/code; setsid -f bash -c \"taskset -c 1-27,29-41 python3 -B $T run $S $B $free >> \$L 2>&1; echo DETACHED_DONE rc=\\\$? \\\$(date '+%F %T%z') >> \$L\" < /dev/null > /dev/null 2>&1; \
    for i in \$(seq 60); do grep -q 'LT_START\|DETACHED_DONE' \$L 2>/dev/null && break; sleep 1; done; echo log=\$(basename \$L); cat \$L; grep -q LT_START \$L" \
    || { echo "LT_START_NOT_SEEN もう一度始めずに tail で見る"; exit 5; } ;;
tail) rsh "date '+%F %T %Z'; uptime -s; uptime; L=\$(grep -l LT_START $R/logs/lmp_time_${S}_*.log | tail -1); [ \${#L} -gt 0 ] || { echo LT_NO_START; exit 0; }; basename \$L; tail -n ${3:-5} \$L" ;;
status) tool status "$S" "$B" ;;
wait)
  b0=$(rsh "L=\$(grep -l LT_START $R/logs/lmp_time_${S}_*.log | tail -1); [ \${#L} -gt 0 ] || exit 9; grep LT_START \$L" | grep -o 'boot_id=[0-9a-f-]*' | tail -1 | cut -d= -f2) || true; [ -n "$b0" ] || { echo LT_WAIT_NO_START; exit 5; }
  for i in $(seq 180); do      # 終わりの印 → 再起動 → 道具が消えた (錠が空いているのに終わりの印が無い), の順に見る
    out=$(rsh "free=no; flock -n $B/work/lock true && free=yes && sleep 5; L=\$(grep -l LT_START $R/logs/lmp_time_${S}_*.log | tail -1); echo free=\$free boot=\$(cat /proc/sys/kernel/random/boot_id); grep 'LT_LOOK\|LT_PAUSED\|LT_TOO_\|LT_ALL_DONE\|LT_ABORT\|DETACHED_DONE' \$L || true") \
      || { echo "LT_WAIT unreachable $(date '+%F %T')"; sleep 600; continue; }
    if grep -q DETACHED_DONE <<< "$out"; then echo "$out"; echo "LT_WAIT_ENDED $(date '+%F %T')"; grep -q 'DETACHED_DONE rc=0' <<< "$out" && exit 0 || exit 8; fi
    grep -q "boot=$b0" <<< "$out" || { echo "LT_WAIT_REBOOTED $(date '+%F %T') start を同じ引数でもう一度 (空ける時刻まで 1 時間 40 分なければ断られるので, 次の空き時間の時刻で)"; exit 6; }
    grep -q 'free=yes' <<< "$out" && { echo "$out"; echo "LT_WAIT_GONE $(date '+%F %T') 道具が終わりの印なしに消えた。start を同じ引数でもう一度 (空ける時刻まで 1 時間 40 分なければ断られるので, 次の空き時間の時刻で)"; exit 9; }
    sleep 600
  done; echo LT_WAIT_TIMEOUT; exit 7 ;;
pull)
  mkdir -p "$W/xeon"; nice -n 19 rsync -a --delete --exclude lock "$X:$B/work/" "$W/xeon/work/"; nice -n 19 rsync -a "$X:$R/logs/lmp_time_*.log" "$W/xeon/"
  F="find . -type f ! -name lock -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"
  theirs=$(rsh "cd $B/work && $F" | sha256sum); mine=$(cd "$W/xeon/work" && bash -c "$F" | sha256sum)
  [ "$mine" = "$theirs" ] && echo "LT_PULL_OK $(date '+%F %T')" || { echo LT_PULL_DIFFERS; exit 4; } ;;
games-sha) tool games-sha "$S" "$B" ;;
verdict) tool verdict "$S" "$B" "${3:?sha256}" ;;
*) sed -n 2,12p "$0" >&2; exit 2 ;;
esac
