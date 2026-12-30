#!/usr/bin/env bash
# Task 335: Xeon での多スレッドの対局を母艦から操る (Task 333 の experiments/latest_yane/match/xeon_match_t333.sh の写し)。
# 使う前に: export BINBO_WORKER_HOST=<ssh の接続先の別名> BINBO_WORKER_ROOT=<Xeon のホームの場所>
#   xeon_match_t335.sh push                      道具・エンジン 2 本・評価関数・局面・母艦での読みを写し, sha256 を照らす (対局中は断る)
#   xeon_match_t335.sh run <selftest|gate|dry|loadtest|health|games-sha|nps> [引数]   Xeon の上で前面で流す
#   xeon_match_t335.sh start [--ack-unclean]     切り離して始め, T335_START が出るまで待つ
#   xeon_match_t335.sh stop | clearstop          今の局が終わったら止める / 印を消す
#   xeon_match_t335.sh tail [n]                  いちばん新しい起動のログの終わり (勝敗は出ない)
#   xeon_match_t335.sh watch "<YYYY-MM-DD HH:MM>"   10 分おきに進みと印と起動の印だけを出し, 終わり・止まり・再起動・つながらないで抜ける。
#                                                その時刻を過ぎたら stop を 1 回打つ (背景で流す)
#   xeon_match_t335.sh pull                      記録とログを $DATA_ROOT/work/task335/match/ に写し, sha256 を照らす
#   xeon_match_t335.sh verdict <sha256>          終わったあとの点検をコミットしてから 1 回だけ
set -euo pipefail
X=${BINBO_WORKER_HOST:?set BINBO_WORKER_HOST to the ssh alias of the worker}
R=${BINBO_WORKER_ROOT:?set BINBO_WORKER_ROOT to the home directory on the worker}/binbo-work/data
B=$R/work/latest1536_mt
repo="$(cd "$(dirname "$0")/../../.." && pwd)"; DR="${DATA_ROOT:-$HOME/binbo-shogi-data}"; W=$DR/work/latest_yane_20261223; LOCAL=$DR/work/task335/match
RUN="bash $B/code/experiments/latest_yane/match_mt/run_t335.sh"
hide() { sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<IP>/g'; }
rsh() { timeout "${T:-120}" ssh "$X" "$@" 2>&1 | hide; return "${PIPESTATUS[0]}"; }
FILES=(experiments/latest_yane/match_mt/t335_match.py experiments/latest_yane/match_mt/t335_summary.py experiments/latest_yane/match_mt/t335_seq.py
       experiments/latest_yane/match_mt/run_t335.sh experiments/nps_perm/engine_run.py
       tools/yaneuraou_win/usi_probe.py
       experiments/clock/clock_match.py experiments/clock/clock_rule.py experiments/book/fg_scripts.py
       experiments/clock/usi_opening_slowmover_proxy.py experiments/book/book_probe.py)
G=tools/denryusen; [ ! -f "$repo/$G/gen_config.py" ] || FILES+=("$G/gen_config.py")   # 本番の設定の作り手 (公開していない)。自己テストの照らしだけが読む
# 置き場での名前 = 手元の場所
DATA=("bin/cur-tt-avx2=$W/bin/cur-tt-avx2" "bin/latest-lf-avx2=$W/bin/latest-lf-avx2"
      "eval/nn.bin=$DR/eval_dirs/task313_base_dk15b-full-sfnn1536-e8-ftperm/nn.bin" "openings_fg3600_ply4.json=$DR/work/task288/openings_fg3600_ply4.json"
      "static5000.sfen=$DR/work/nps_perm/static5000.sfen" "positions_24.txt=$DR/work/task312/positions_24.txt"
      "ref/cur-tt.jsonl=$W/ref/cur-tt.jsonl" "ref/latest-lf.jsonl=$W/ref/latest-lf.jsonl"
      "ref/static-cur-tt.json=$W/ref/static-cur-tt.json" "ref/static-latest-lf.json=$W/ref/static-latest-lf.json")
case ${1:?push|run|start|stop|clearstop|tail|watch|pull|verdict} in
push)
  T=600 rsh "mkdir -p $B/code $B/work $B/bin $B/eval $B/ref && flock -n $B/.deploy -c 'for l in $B/work/all.lock $B/work/*/lock; do test ! -e \$l || flock -n \$l true || exit 1; done; mkdir $B/.deploy.pushing'" \
    || { echo "XMATCH_PUSH_REFUSED 対局中か, 別の写し・起動の最中 (か Xeon が答えない)"; exit 3; }
  (cd "$repo" && nice -n 19 rsync -acR "${FILES[@]}" "$X:$B/code/")
  names=(); srcs=(); for d in "${DATA[@]}"; do names+=("$B/${d%%=*}"); srcs+=("${d#*=}"); nice -n 19 rsync -ac "${d#*=}" "$X:$B/${d%%=*}"; done
  mine=$( (cd "$repo" && sha256sum "${FILES[@]}" "${srcs[@]}") | awk '{print $1}' | tr '\n' ' ')
  theirs=$(rsh "cd $B/code && sha256sum ${FILES[*]} ${names[*]}" | awk '{print $1}' | tr '\n' ' ')
  [ "$mine" = "$theirs" ] || { echo "XMATCH_PUSH_MISMATCH 印 .deploy.pushing を残す (写しが動いていないのを見て rmdir してから, もう一度 push)"; exit 4; }
  rsh "rmdir $B/.deploy.pushing" > /dev/null; echo "XMATCH_PUSH ok $(date '+%F %T')" ;;
run)
  case ${2:-} in selftest|gate|dry|loadtest|health|games-sha|nps) ;; *) echo "bad mode"; exit 2 ;; esac
  T=2400 rsh "test ! -e $B/.deploy.pushing && $RUN $2 ${3:-}" ;;
start)
  case ${2:-} in ""|--ack-unclean) ;; *) echo "start takes only --ack-unclean"; exit 2 ;; esac
  T=300 rsh "$RUN startdet ${2:-}" || { echo "XMATCH_START_NOT_SEEN もう一度始めずに tail で T335_START を見る"; exit 5; }
  echo "XMATCH_START $(date '+%F %T')" ;;
stop|clearstop) rsh "$RUN $1" ;;
tail)
  rsh "date -u '+%F %T UTC'; uptime -s; cat /proc/sys/kernel/random/boot_id; uptime; A=\$(ls $R/logs/latest1536_mt_2*.log 2>/dev/null | tail -1); L=\$(grep -l 'T335_START ' $R/logs/latest1536_mt_2*.log 2>/dev/null | tail -1); echo match_log=\$(basename \"\$L\") newest_attempt=\$(basename \"\$A\"); [ -n \"\$L\" ] && echo log_boot=\$(grep -m1 XMATCH_BOOT \$L | grep -oE 'boot_id=[^ ]+' | cut -d= -f2) && tail -n ${2:-6} \$L | cut -c1-300; [ \"\$L\" = \"\$A\" ] || { echo '--- newest attempt'; tail -n 3 \$A | cut -c1-300; }" ;;
watch)
  end=$(date -d "${2:?止める時刻 YYYY-MM-DD HH:MM}" +%s); every=${WATCH_EVERY:-600}; fail=0; asked=0
  while :; do
    if [ $asked = 0 ] && [ "$(date +%s)" -ge "$end" ]; then "$0" stop && asked=1; fi
    if o=$("$0" tail 8) && b=$(grep -m1 -xE '[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}' <<< "$o"); then
      fail=0; b0=$(sed -n "s/^log_boot=//p" <<< "$o" | head -1)      # 起動のログにある, 対局を始めたときの起動の印
      echo "$(date '+%F %T') WATCH $(grep -oE 'T335_GAME [0-9: -]+ [0-9]+/[0-9]+' <<< "$o" | tail -1) $(grep -oE 'T335_LOOK k=[0-9] [A-Z]+' <<< "$o" | tail -1) $(grep -oE 'load average.*' <<< "$o")"
      [ -z "$b0" ] || [ "$b" = "$b0" ] || { echo "WATCH_REBOOTED 起動の印が $b0 から $b に変わった"; exit 7; }
      if grep -qE 'T335_(ABORT|FATAL|ALL_STOPPED|ALL_DONE)|DETACHED_DONE' <<< "$o"; then
        grep -oE 'T335_(ABORT|FATAL|ALL_STOPPED|ALL_DONE)[^:]{0,60}|DETACHED_DONE rc=[0-9]+' <<< "$o"; echo "WATCH_END $(date '+%F %T')"; exit 0; fi
    else fail=$((fail + 1)); echo "$(date '+%F %T') WATCH つながらない ($fail 回目)"; [ $fail -lt 4 ] || { echo WATCH_UNREACHABLE; exit 8; }; fi
    sleep "$every"
  done ;;
verdict) T=600 rsh "$RUN verdict ${2:?sha256}" ;;
pull)
  mkdir -p "$LOCAL"; nice -n 19 rsync -a --exclude lock --exclude all.lock "$X:$B/work/" "$LOCAL/work/"; nice -n 19 rsync -a "$X:$R/logs/latest1536_mt_*.log" "$LOCAL/"
  F="find . -type f ! -name lock ! -name all.lock -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"
  theirs=$(rsh "cd $B/work && $F" | sha256sum); mine=$(cd "$LOCAL/work" && bash -c "$F" | sha256sum)
  [ "$mine" = "$theirs" ] || { echo "XMATCH_PULL_DIFFERS (まだ流れている? 終わってからもう一度)"; exit 4; }
  echo "XMATCH_PULL ok" ;;
*) echo "unknown: $1"; exit 2 ;;
esac
