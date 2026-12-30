#!/usr/bin/env bash
# Task 301: experiments/book_mine/match/run_t300.sh の写し (腕のエンジン・評価関数・出だし・種・置き場・名前を替えた)
# Task 300: 掘った定跡 (後手番だけ) あり 対 定跡なしを, 持ち時間つき・ポンダーありの対局で比べる。Xeon の上で流す起動役。
# (Task 288 の起動役 experiments/task288/run_t288.sh の写し。替えたのは: 置き場の道 (Xeon の写し), 枠 (13 枠: CPU 1〜26 を
#  順に 2 本ずつ。1 本のエンジンが 1 つの物理コア), 腕の定跡, 出だしの一覧 (filter_openings.py), 種, 名前の頭 (T301)。
#  温度の記録と物差しの相手の測定は外した。cshogi の置き場を PYTHONPATH で子 (偽のエンジン) にも渡す。)
# 事前登録 reports/task300_book_match.md。母艦からは experiments/book_mine/match/xeon_match.sh で操る (この起動役を ssh で呼ぶ)。
#
#   run_t300.sh selftest          2 つの selftest
#   run_t300.sh dry               段 A の引数の照らしと出だしの割り当てだけ (エンジンは起こさない)
#   run_t300.sh smoke             本物のエンジンで 2 組 4 局 (15 秒 + 0.5 秒, 枠 23-24 と 25-26, 約 5 分)
#   run_t300.sh loadtest          段 A の前に 1 回: 段 A と同じ時計 (60 秒 + 2 秒) で 13 枠全部を同時に 1 局ずつ (約 10 分)。勝敗は見ない
#   run_t300.sh A                 段 A: 60 秒 + 2 秒, 1,000 組 2,000 局, 13 枠 (約 18〜23 時間の見込み)
#   run_t300.sh startdet          段 A を切り離して始める (xeon_match.sh startA から。起動ごとの新しいログ)
#   run_t300.sh health A          勝敗を出さない点検 (途中で見てよい)
#   run_t300.sh verdict A         全部の局が終わってから 1 回だけ
#   止める: touch <置き場>/stageA/STOP (指している局が終わったら止まる)。
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"      # リポジトリと同じ並びの写し (xeon_match.sh push が置く)
BASE="$(dirname "$CODE")"                             # 置き場 (Xeon のデータの根の work/yane_match)
ROOT="$(cd "$BASE/../.." && pwd)"                    # Xeon のデータの根
cd "$CODE"
ENGINE="$BASE/yane-abcde-avx2"                    # 基準: 書き換えたやねうら王 A〜E (AVX2, Xeon で作った)
ENGINE_SHA="9925dced4edf614b3cacde63dd04ffa91776f4c66370b71603ca7417fceae3ad"
EVAL_DIR="$BASE/eval"                              # task299_fin_dl15b-k175-x8-e8-fx-ftperm の写し
EVAL_SHA="e29017fee5e79a196ec990183bc06abe3e7027bbc0b45b09d46b57cd5f47a995"
BOOK="$BASE/yane-latest-lazy-avx2"                 # 腕: 上流の最新 + 速くする印 (sha256 は実行役の BOOK_SHA と照らす)
WORK="$BASE/work"
OPENINGS="$BASE/openings_fg3600_ply4.json"         # Task 288 と同じ出だしの一覧
# 13 枠: CPU 1〜26 を順に 2 本ずつ (1 本のエンジンが 1 つの物理コア。CPU k+28 (同じコアのもう 1 本) と 0・27・28・55 は空ける)
SLOTS=()
for i in $(seq 0 12); do SLOTS+=("$((2 * i + 1)),$((2 * i + 2))"); done
ALLOWED="1-27"
SEED_A=2030110000
PYLIB="$(cd "$ROOT/.." && pwd)/pylib"; export PYTHONPATH="$PYLIB${PYTHONPATH:+:$PYTHONPATH}"
PY=(taskset -c "$ALLOWED" python3 -B)
M="experiments/yane_speedup/match/t301_match.py"
S="experiments/yane_speedup/match/t301_summary.py"
common=(--engine "$ENGINE" --eval-dir "$EVAL_DIR" --expect-engine-sha "$ENGINE_SHA" --expect-eval-sha "$EVAL_SHA"
        --arm-opening 100 --arm-plies 40 --opening-plies 4 --arm-engine "$BOOK" --openings "$OPENINGS")
stage_dir() { case "$1" in A) echo "$WORK/stageA" ;; *) echo "A だけ" >&2; exit 2 ;; esac; }
preflight() {
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  [ "$avail_mb" -gt 32000 ] || { echo "空きメモリ ${avail_mb}MB が 32GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -gt 10 ] || { echo "ディスクの空き ${free_gb}GB が 10GB より少ない" >&2; exit 1; }
  echo "T301_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
}
check_extra() {
  local x
  for x in "$@"; do
    case "$x" in
      --ack-pause|--ack-unclean) ;;
      excluded=*|timeouts=*) [[ "$x" =~ ^(excluded=[0-9]+|timeouts=[01](\.[0-9]+)?)$ ]] || { echo "おかしな値: $x" >&2; exit 2; } ;;
      *) echo "段 A のあとに付けられるのは --ack-pause excluded=<局数> timeouts=<割合> と --ack-unclean だけ: $x" >&2; exit 2 ;;
    esac
  done
}
mkdir -p "$WORK"
case "${1:-}" in
selftest)
  python3 experiments/clock/usi_opening_slowmover_proxy.py --selftest
  "${PY[@]}" "$M" selftest
  "${PY[@]}" "$S" selftest
  ;;
smoke)
  out="$WORK/smoke_$(date +%Y%m%d-%H%M%S)"
  "${PY[@]}" "$M" run --out "$out" --pairs 2 --seed 2030110900 --scale 0.05 --hash-mb 256 --slots 23,24 25,26 "${common[@]}"
  "${PY[@]}" "$S" health "$out"
  ;;
A)
  preflight
  check_extra "${@:2}"
  lt="$(ls -d "$WORK"/loadtest_2* 2>/dev/null | grep -v '\.json$' | tail -1 || true)"
  "${PY[@]}" "$M" run --out "$(stage_dir A)" --stage A ${lt:+--loadtest-dir "$lt"} --pairs 1000 --seed "$SEED_A" --scale 0.2 \
    --hash-mb 256 --slots "${SLOTS[@]}" "${common[@]}" "${@:2}"
  ;;
loadtest)
  preflight
  out="$WORK/loadtest_$(date +%Y%m%d-%H%M%S)"
  rc=0
  "${PY[@]}" "$M" run --out "$out" --pairs 13 --seed 2030110950 --scale 0.2 --hash-mb 256 --slots "${SLOTS[@]}" "${common[@]}" \
    --one-game-per-slot || rc=$?
  [ "$rc" = 3 ] || { echo "T301_LOADTEST_NG 実行役が rc=$rc で終わった" >&2; exit 1; }
  "${PY[@]}" "$S" margin "$out" | tee "$out.margin.json"
  grep -q '^ "ok": true' "$out.margin.json" && echo "T301_LOADTEST_OK $out" || { echo "T301_LOADTEST_NG $out" >&2; exit 1; }
  ;;
dry)
  out="$WORK/dryA_$(date +%Y%m%d-%H%M%S)"
  "${PY[@]}" "$M" run --out "$out" --stage A --pairs 1000 --seed "$SEED_A" --scale 0.2 --hash-mb 256 \
    --slots "${SLOTS[@]}" "${common[@]}" --plan-only \
    && [ -s "$out/plan.json" ] && echo "T301_DRY_OK $out" || { echo "T301_DRY_NG" >&2; exit 1; }
  ;;
startdet)
  # 続きから流すとき (RUNNING が残っているとき) だけ, --ack-unclean を A に渡してよい (ほかの引数は断る)
  extra=""
  case "${2:-}" in "") ;; --ack-unclean) extra="--ack-unclean" ;; *) echo "startdet に渡せるのは --ack-unclean だけ" >&2; exit 2 ;; esac
  # 段 A を切り離して始める (xeon_match.sh startA から)。配備の錠の中で, 写している最中の印と STOP が無いことを見て, 起動ごとの
  # 新しいログ (Xeon の起動の時刻と boot id から始まる) に書かせ, そのログに T301_START が出るまで待つ (60 秒まで)
  mkdir -p "$ROOT/logs"
  L=$(mktemp "$ROOT/logs/yane_match_A_$(date +%Y%m%d-%H%M%S)_XXXX.log")     # 起動ごとに新しいファイル (同じ秒でも別)
  echo "XMATCH_LOG $L"
  exec 9>"$BASE/.deploy"
  flock -n 9 || { echo "写している最中か, 別の起動が始めている: $L" >&2; exit 3; }
  [ ! -e "$BASE/.deploy.pushing" ] && [ ! -e "$WORK/stageA/STOP" ] || { echo "写している最中の印か STOP がある: $L" >&2; exit 3; }
  echo "XMATCH_BOOT up_since=$(uptime -s | tr ' ' T) boot_id=$(cat /proc/sys/kernel/random/boot_id) $(date '+%F %T')" >> "$L"
  setsid -f bash -c "exec 9>&-; bash '$CODE/experiments/yane_speedup/match/run_t301.sh' A $extra >> '$L' 2>&1; echo DETACHED_DONE rc=\$? \$(date '+%F %T') >> '$L'" \
    < /dev/null > /dev/null 2>&1
  for i in $(seq 60); do
    grep -q T301_START "$L" && { ln -sfn "$L" "$ROOT/logs/yane_match_A.log"; echo "XMATCH_STARTED log=$L"; exit 0; }
    grep -q DETACHED_DONE "$L" && { echo "T301_START の前に終わった: $L" >&2; exit 6; }
    sleep 1
  done
  echo "60 秒のうちに T301_START が出なかった: $L" >&2; exit 5
  ;;
health)
  "${PY[@]}" "$S" health "$(stage_dir "${2:-}")"
  ;;
verdict)
  "${PY[@]}" "$S" verdict "$(stage_dir "${2:-}")"
  ;;
*)
  sed -n 2,15p "$0" >&2; exit 2 ;;
esac
