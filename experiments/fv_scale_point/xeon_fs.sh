#!/usr/bin/env bash
# Task 341: Xeon での対局を母艦から操る (experiments/lmp_point/xeon_lp.sh の写し)。
# 使う前に: export BINBO_WORKER_HOST=<ssh の接続先の別名> BINBO_WORKER_ROOT=<Xeon のホームの場所>
#   xeon_fs.sh push                     道具・エンジン・評価関数・照らしの元を写し, sha256 を照らす (対局中は断る)
#   xeon_fs.sh selftest | gate | smoke  Xeon の上で前面で流す (数秒 / 約 5 分 / 約 10 分)
#   xeon_fs.sh start "YYYY-MM-DD HH:MM" 切り離して始める。時刻 (日本時間) は Xeon を空ける約束の時刻。再起動のあとの続きも同じ命令
#   xeon_fs.sh tail [n] | status        進み (勝敗は出ない)。tail は Xeon の起動の時刻も出す
#   xeon_fs.sh wait                     終わりの印 (rc=0 なら 0, ほかは 8), Xeon の再起動 (6), 道具が消えた (9) まで待つ (10 分おき)
#   xeon_fs.sh pull                     記録を $DATA_ROOT/work/fv_scale_point_20261226/xeon/ に写し, sha256 を照らす
#   xeon_fs.sh games-sha | verdict <sha256>   終わったあと。verdict は点検をコミットしてから 1 回だけ
set -euo pipefail
X=${BINBO_WORKER_HOST:?}; R=${BINBO_WORKER_ROOT:?}/binbo-work/data; B=$R/work/fv_scale_point; T=experiments/fv_scale_point/fs_match.py
repo="$(cd "$(dirname "$0")/../.." && pwd)"; D="${DATA_ROOT:-$HOME/binbo-shogi-data}"; W=$D/work/fv_scale_point_20261226
hide() { sed -E 's/100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+/<TS>/g'; }
rsh() { timeout "${T_S:-120}" ssh "$X" "$@" 2>&1 | hide; return "${PIPESTATUS[0]}"; }
tool() { rsh "cd $B/code && taskset -c 1-27,29-41 python3 -B $T $*"; }
CODE=(experiments/fv_scale_point/fs_match.py tools/yaneuraou_win/usi_probe.py)
DATA=("bin/latest-lf-avx2=$D/work/latest_yane_20261223/bin/latest-lf-avx2" "bin/binbo-shogi=$D/work/xeon/target/release/binbo-shogi"
      "eval/nn.bin=$D/eval_dirs/task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst-ftperm/nn.bin" "positions_24.txt=$D/work/task312/positions_24.txt"
      "ref/f16.jsonl=$W/home/ref/f16.jsonl" "ref/f20.jsonl=$W/home/ref/f20.jsonl"
      "ref/pairs/p00000.tsv=$W/home/ref/pairs/p00000.tsv" "ref/pairs/p00001.tsv=$W/home/ref/pairs/p00001.tsv"
      "ref/pairs/p00002.tsv=$W/home/ref/pairs/p00002.tsv" "ref/pairs/p00003.tsv=$W/home/ref/pairs/p00003.tsv")
case ${1:-} in
push)
  rsh "mkdir -p $B/code $B/work $B/bin $B/eval $B/ref/pairs && flock -n $B/work/lock true" || { echo "FS_PUSH_REFUSED 対局中か, Xeon が答えない"; exit 3; }
  (cd "$repo" && nice -n 19 rsync -acR "${CODE[@]}" "$X:$B/code/")
  names=(); srcs=(); for d in "${DATA[@]}"; do names+=("$B/${d%%=*}"); srcs+=("${d#*=}"); nice -n 19 rsync -ac "${d#*=}" "$X:$B/${d%%=*}"; done
  mine=$( (cd "$repo" && sha256sum "${CODE[@]}" "${srcs[@]}") | awk '{print $1}'); theirs=$(rsh "cd $B/code && sha256sum ${CODE[*]} ${names[*]}" | awk '{print $1}')
  [ "$mine" = "$theirs" ] && echo "FS_PUSH_OK $(date '+%F %T')" || { echo FS_PUSH_MISMATCH; exit 4; } ;;
selftest) tool selftest ;;
gate|smoke) T_S=3600 tool "$1" "$B" ;;
start)
  free=$(TZ=Asia/Tokyo date -d "${2:?日本時間の YYYY-MM-DD HH:MM}" +%s)
  rsh "mkdir -p $R/logs; L=$R/logs/fv_scale_point_\$(date +%Y%m%d-%H%M%S).log; cd $B/code; setsid -f bash -c \"taskset -c 1-27,29-41 python3 -B $T run $B $free >> \$L 2>&1; echo DETACHED_DONE rc=\\\$? \\\$(date '+%F %T%z') >> \$L\" < /dev/null > /dev/null 2>&1; \
    for i in \$(seq 60); do grep -q 'FS_START\|DETACHED_DONE' \$L 2>/dev/null && break; sleep 1; done; echo log=\$(basename \$L); cat \$L; grep -q FS_START \$L" \
    || { echo "FS_START_NOT_SEEN もう一度始めずに tail で見る"; exit 5; } ;;
tail) rsh "date '+%F %T %Z'; uptime -s; uptime; L=\$(grep -l FS_START $R/logs/fv_scale_point_*.log | tail -1); [ \${#L} -gt 0 ] || { echo FS_NO_START; exit 0; }; basename \$L; tail -n ${2:-5} \$L" ;;
status) tool status "$B" ;;
wait)
  b0=$(rsh "L=\$(grep -l FS_START $R/logs/fv_scale_point_*.log | tail -1); [ \${#L} -gt 0 ] || exit 9; grep FS_START \$L" | grep -o 'boot_id=[0-9a-f-]*' | tail -1 | cut -d= -f2) || true; [ -n "$b0" ] || { echo FS_WAIT_NO_START; exit 5; }
  for i in $(seq 60); do      # 終わりの印 → 再起動 → 道具が消えた (錠が空いているのに終わりの印が無い), の順に見る
    out=$(rsh "free=no; flock -n $B/work/lock true && free=yes && sleep 5; L=\$(grep -l FS_START $R/logs/fv_scale_point_*.log | tail -1); echo free=\$free boot=\$(cat /proc/sys/kernel/random/boot_id); grep 'FS_LOOK\|FS_TOO_\|FS_ALL_DONE\|FS_ABORT\|DETACHED_DONE' \$L || true") \
      || { echo "FS_WAIT unreachable $(date '+%F %T')"; sleep 600; continue; }
    if grep -q DETACHED_DONE <<< "$out"; then echo "$out"; echo "FS_WAIT_ENDED $(date '+%F %T')"; grep -q 'DETACHED_DONE rc=0' <<< "$out" && exit 0 || exit 8; fi
    grep -q "boot=$b0" <<< "$out" || { echo "FS_WAIT_REBOOTED $(date '+%F %T') start を同じ引数でもう一度"; exit 6; }
    grep -q 'free=yes' <<< "$out" && { echo "$out"; echo "FS_WAIT_GONE $(date '+%F %T') 道具が終わりの印なしに消えた。start を同じ引数でもう一度"; exit 9; }
    sleep 600
  done; echo FS_WAIT_TIMEOUT; exit 7 ;;
pull)
  mkdir -p "$W/xeon"; nice -n 19 rsync -a --delete --exclude lock "$X:$B/work/" "$W/xeon/work/"; nice -n 19 rsync -a "$X:$R/logs/fv_scale_point_*.log" "$W/xeon/"
  F="find . -type f ! -name lock -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"
  theirs=$(rsh "cd $B/work && $F" | sha256sum); mine=$(cd "$W/xeon/work" && bash -c "$F" | sha256sum)
  [ "$mine" = "$theirs" ] && echo "FS_PULL_OK $(date '+%F %T')" || { echo FS_PULL_DIFFERS; exit 4; } ;;
games-sha) tool games-sha "$B" ;;
verdict) tool verdict "$B" "${2:?sha256}" ;;
*) sed -n 2,10p "$0" >&2; exit 2 ;;
esac
