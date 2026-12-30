#!/usr/bin/env bash
# Task 354: 母艦での対局を操る (experiments/fv_scale_point/xeon_fs.sh を母艦の中だけで動く形に直したもの)。
#   home_f4.sh selftest | gate | smoke       前面で流す (数秒 / 約 5 分 / 約 8 分)。gate と smoke は最後に CPU の一覧を足せる (既定 4-11,16-23)
#   home_f4.sh start "YYYY-MM-DD HH:MM" [CPU の一覧]   切り離して始める。時刻は母艦の CPU を空ける時刻 (その 25 分前に配るのをやめ, F4_PAUSED で抜ける)。続きは新しい時刻で同じ命令
#   home_f4.sh tail [n] | status             進み (勝敗は出ない)
#   home_f4.sh pause                         止める: 新しい組を配らず, 配った組を指し終えて (約 5〜10 分) F4_PAUSED・rc=4 で抜ける。続きは start
#   home_f4.sh pause-now                     組の途中で数秒で止める (F4_ABORT … killed by signal・rc=5)。途中の組は続きで初めから指し直す
#   home_f4.sh wait                          終わりの印 (rc=0 なら 0, ほかは 8) か, 道具が消えた (9) まで待つ (1 分おき)
#   home_f4.sh games-sha | verdict <sha256>  終わったあと。verdict は点検をコミットしてから 1 回だけ
set -euo pipefail
cd "$(dirname "$0")/../.."; source scripts/env.sh
D=${DATA_ROOT:-$HOME/binbo-shogi-data}; B=$D/work/fv_scale_24_20261227/home; T=experiments/fv_scale_24/f4_match.py; TAG=fv24_point
tool() { nice -n 19 taskset -c 4-11,16-27 python3 -B "$T" "$@"; }
last() { grep -l F4_START "$LOGS_DIR/$TAG"_*.log 2>/dev/null | tail -1 || true; }
case ${1:-} in
selftest) tool selftest ;;
gate|smoke) tool "$1" "$B" ${2:+"$2"} ;;
start)
  free=$(TZ=Asia/Tokyo date -d "${2:?日本時間の YYYY-MM-DD HH:MM}" +%s)
  grep -qx "$TAG" "$D/work/monitor/sealed_prefixes.txt" || { echo "F4_NOT_SEALED sealed_prefixes.txt に $TAG が無い"; exit 5; }
  out=$(scripts/detached.sh "$TAG" nice -n 19 taskset -c 4-11,16-27 python3 -B "$T" run "$B" "$free" ${3:+"$3"}); L=$(grep -o 'log=.*' <<< "$out" | head -1 | cut -d= -f2-)
  for _ in $(seq 60); do grep -q 'F4_START\|DETACHED_DONE' "$L" && break; sleep 1; done
  echo "log=$L"; cat "$L"; grep -q F4_START "$L" || { echo F4_START_NOT_SEEN; exit 5; } ;;
tail) L=$(last); [ -n "$L" ] || { echo F4_NO_START; exit 0; }; date '+%F %T'; uptime -s; echo "$L"; tail -n "${2:-5}" "$L" ;;
pause) touch "$B/work/STOP"; echo "F4_PAUSE_ASKED $(date '+%F %T')" ;;
pause-now) touch "$B/work/STOP" "$B/work/STOP_NOW"; echo "F4_PAUSE_ASKED now $(date '+%F %T')" ;;
status) tool status "$B" ;;
wait)
  L=$(last); [ -n "$L" ] || { echo F4_WAIT_NO_START; exit 5; }
  for _ in $(seq 900); do      # 最長 15 時間
    free=no; flock -n "$B/work/lock" true && free=yes && sleep 5      # 錠が空いてから終わりの印が書かれるまでの間
    if grep -q DETACHED_DONE "$L"; then
      grep 'F4_LOOK\|F4_TOO_\|F4_ALL_DONE\|F4_PAUSED\|F4_ABORT\|DETACHED_DONE' "$L"; echo "F4_WAIT_ENDED $(date '+%F %T')"
      grep -q 'DETACHED_DONE rc=0' "$L" && exit 0 || exit 8; fi
    [ $free = no ] || { echo "F4_WAIT_GONE $(date '+%F %T') 道具が終わりの印なしに消えた。start を同じ引数でもう一度"; exit 9; }
    sleep 60
  done; echo F4_WAIT_TIMEOUT; exit 7 ;;
games-sha) tool games-sha "$B" ;;
verdict) tool verdict "$B" "${2:?sha256}" ;;
*) sed -n 2,9p "$0" >&2; exit 2 ;;
esac
