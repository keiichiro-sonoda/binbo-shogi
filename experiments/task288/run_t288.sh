#!/usr/bin/env bash
# Task 288: 定跡あり (公開の定跡 新ペタショックをそのまま) 対 定跡なしを, 持ち時間つき・ポンダーありの対局で比べる。
# (Task 284 の起動役 experiments/task284/run_t284.sh の写し。替えたのは腕, 出だしの作り方 (平手から, 最初の 4 手だけ決めた手),
#  段 B と「試しの局面を除く」決まりをなくしたこと。)
# 事前登録 reports/task288_book_vs_nobook.md。母艦 (14700KF) の CPU 4〜11 と 16〜27 だけを使う (0〜3 は空け, 12〜15 は学習器)。
#
#   experiments/task288/run_t288.sh selftest          3 つの selftest (数秒)
#   experiments/task288/run_t288.sh openings          1 回だけ: floodgate の公開の棋譜を読んで出だしの一覧 (両者 3600 以上の対局の最初の 4 手, 195 手順 5,933 局) を作る (数秒)
#   experiments/task288/run_t288.sh dry               段 A の引数の照らしと出だしの割り当てだけ (エンジンは起こさない, 数秒)
#   experiments/task288/run_t288.sh smoke             本物のエンジンで 2 組 4 局 (15 秒 + 0.5 秒, E コアの 2 枠 24-25 と 26-27, 約 5 分)
#   experiments/task288/run_t288.sh loadtest          段 A の前に 1 回: 段 A と同じ時計 (60 秒 + 2 秒) で 10 枠全部を同時に 1 局ずつ (約 10 分)。
#                                                     勝敗は見ず, 時計の余裕 (指した直後の残りの最小) と時間切れだけを見る (T288_LOADTEST_OK / NG)
#   experiments/task288/run_t288.sh yardstick tanuki|aoba   設計のための測定 (判定ではない): 物差しの相手と今の採用を段 A と同じ時計で 20 組 40 局
#                                                     (約 30 分)。出すのは採用から見た勝率と時間切れの数だけ
#   scripts/detached.sh t288_A experiments/task288/run_t288.sh A      段 A: 60 秒 + 2 秒, 1,000 組 2,000 局, 10 枠 (約 19〜23 時間の見込み)
#   experiments/task288/run_t288.sh health A          勝敗を出さない点検 (途中で見てよい)
#   experiments/task288/run_t288.sh verdict A         全部の局が終わってから 1 回だけ
#   (段 B は Task 288 では作らない)
#   止める: touch ~/binbo-shogi-data/work/task288/stageA/STOP (指している局が終わったら止まる)。すぐ止めるなら, ログの T288_START の
#   行にある pid へ kill (指している局は捨てる)。どちらも, STOP を消して同じコマンドで続きから流せる。
#   実行役は 1 局ごとに, 勝敗を見ない止める条件を自分で数える (事前登録 §6)。T288_ABORT … PAUSE で止まったら調べ, 続けると決めたら
#   「run_t288.sh A --ack-pause excluded=<局数>」(か timeouts=<割合>。確かめた旗の上限だけを上げる) で続きから。T288_ABORT … INVALID_RUN で止まったら, その出力先は全部無効 (続きは流せない)。
#
# 流したら最初の 1 分を見る: ログに T288_START が出て, 数分のうちに T288_GAME の行が出ること。終わりの印は T288_DONE と DETACHED_DONE。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
ENGINE="$DATA_ROOT/engines/yaneuraou_wide/wide-avxvnni-pgo"       # 本番と同じビルド
ENGINE_SHA="eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c"
EVAL_DIR="$DATA_ROOT/eval_dirs/task279_fin_c64x4-fx"              # 今の採用
EVAL_SHA="b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7"
BOOK="$DATA_ROOT/books/new_petabook233/user_book1.db"             # 腕が使う定跡 (sha256 は実行役の BOOK_SHA と照らす)
WORK="$DATA_ROOT/work/task288"
CSA="$DATA_ROOT/public/floodgate_csa"                             # floodgate の公開の棋譜 (<日付>/*.csa)。読むだけ
OPENINGS="$WORK/openings_fg3600_ply4.json"                        # 出だしの一覧 (run_t288.sh openings で作る。sha256 は実行役の OPENINGS_SHA)
# 枠 = CPU 2 個。P コアは同じコアの 2 本 (4-5, 6-7, 8-9, 10-11), E コアは隣どうし。1 局の 2 本のエンジンは同じ速さの CPU を 1 個ずつ使う
SLOTS=(4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27)
ALLOWED="4-11,16-27"
# 出だしを引く種。試しとは種を変えるだけ (同じ出だしが出てもよい: 実戦の頻度どおりに重複ありで引く)
SEED_A=2028810000
PY=(taskset -c "$ALLOWED" "$VENV_PY" -B)
M="experiments/task288/t288_match.py"
S="experiments/task288/t288_summary.py"
common=(--engine "$ENGINE" --eval-dir "$EVAL_DIR" --expect-engine-sha "$ENGINE_SHA" --expect-eval-sha "$EVAL_SHA"
        --arm-opening 100 --arm-plies 40 --opening-plies 4 --book "$BOOK" --openings "$OPENINGS")
stage_dir() { case "$1" in A) echo "$WORK/stageA" ;; *) echo "A だけ" >&2; exit 2 ;; esac; }
preflight() {
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  [ "$avail_mb" -gt 16000 ] || { echo "空きメモリ ${avail_mb}MB が 16GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$DATA_ROOT" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -gt 20 ] || { echo "ディスクの空き ${free_gb}GB が 20GB より少ない" >&2; exit 1; }
  echo "T288_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
}
check_extra() {   # 段 A・B に付けられる追加の引数は, --ack-pause と その値 (excluded=<整数> / timeouts=<割合>), --ack-unclean だけ
  local x
  for x in "$@"; do
    case "$x" in
      --ack-pause|--ack-unclean) ;;
      excluded=*|timeouts=*) [[ "$x" =~ ^(excluded=[0-9]+|timeouts=[01](\.[0-9]+)?)$ ]] || { echo "おかしな値: $x" >&2; exit 2; } ;;
      *) echo "段 A・B のあとに付けられるのは --ack-pause excluded=<局数> timeouts=<割合> と --ack-unclean だけ: $x" >&2; exit 2 ;;
    esac
  done
}
run_stage() {   # 温度と周波数の記録 (記述用) を横で流し, 対局が終わったら自分の PID で止める
  local out="$1"; shift
  python3 -u experiments/clock/thermal_log.py --interval 30 >> "$out.thermal.tsv" 2>&1 &
  local tpid=$!
  trap "kill $tpid 2>/dev/null || true" EXIT
  local rc=0
  "${PY[@]}" "$M" run --out "$out" "$@" || rc=$?
  return $rc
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
  "${PY[@]}" "$M" run --out "$out" --pairs 2 --seed 2026288900 --scale 0.05 --hash-mb 256 --slots 24,25 26,27 "${common[@]}"
  "${PY[@]}" "$S" health "$out"
  ;;
A)
  preflight
  check_extra "${@:2}"
  # 段 A を初めて始めるときは, いちばん新しい 10 枠の試し (loadtest) が今と同じ条件で合格していることを, 実行役が照らす
  lt="$(ls -d "$WORK"/loadtest_2* 2>/dev/null | grep -v '\.json$' | tail -1 || true)"
  run_stage "$(stage_dir A)" --stage A ${lt:+--loadtest-dir "$lt"} --pairs 1000 --seed "$SEED_A" --scale 0.2 --hash-mb 256 \
    --slots "${SLOTS[@]}" "${common[@]}" "${@:2}"
  ;;
openings)
  taskset -c "$ALLOWED" "$VENV_PY" -I -B "$M" openings --csa "$CSA" --out "$OPENINGS" --plies 4       # -I: 棋譜は信頼しないテキスト
  ;;
loadtest)
  # 段 A と同じ時計・同じ 10 枠で, 各枠ちょうど 1 局 (--one-game-per-slot: 10 組を 10 枠に 1 つずつ配り, 各組の 1 局目だけ指す)。
  # 種は段 A と別 (2026288950)。勝敗は見ない。
  # 合格の条件は集計の margin (10 枠が 1 局ずつ, 同時に 120 秒以上, 異常・時間切れ・反則・置き場所の変化 0, 残りの最小 >= 112 ms)
  preflight
  out="$WORK/loadtest_$(date +%Y%m%d-%H%M%S)"
  rc=0
  "${PY[@]}" "$M" run --out "$out" --pairs 10 --seed 2026288950 --scale 0.2 --hash-mb 256 --slots "${SLOTS[@]}" "${common[@]}" \
    --one-game-per-slot || rc=$?
  [ "$rc" = 3 ] || { echo "T288_LOADTEST_NG 実行役が rc=$rc で終わった" >&2; exit 1; }
  "${PY[@]}" "$S" margin "$out" | tee "$out.margin.json"
  grep -q '^ "ok": true' "$out.margin.json" && echo "T288_LOADTEST_OK $out" || { echo "T288_LOADTEST_NG $out" >&2; exit 1; }
  ;;
yardstick)
  # 設計のための測定 (判定ではない): 物差しの相手 (tanuki か aoba) と今の採用 (今の設定 = SlowMover 100) を, 段 A と同じ時計・同じ 10 枠・
  # 1 スレッドで 20 組 40 局。出すのは採用から見た勝率と時間切れの数だけ。エンジンと評価関数は, いつもの判定の道具と同じ置き場所。
  # 相手のエンジンのファイル名には YaneuraOu が入っていて, CPU の置き場所を管理する手元の道具 (公開していない) が E コア・nice 19 へ
  # 動かす名前に当たる。持ち時間つきの対局で動かされないよう, 名前に YaneuraOu を含まない symlink から起こす
  case "${2:-}" in
    tanuki) oe="$DATA_ROOT/engines/yaneuraou/source/YaneuraOu-by-gcc"; od="$DATA_ROOT/engines/yaneuraou/eval" ;;
    aoba)   oe="$DATA_ROOT/engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc"; od="$DATA_ROOT/engines/aobannue/AobaNNUE/eval" ;;
    *) echo "yardstick tanuki か yardstick aoba" >&2; exit 2 ;;
  esac
  [ -x "$oe" ] && [ -s "$od/nn.bin" ] || { echo "相手のエンジンか評価関数がない: $oe / $od/nn.bin" >&2; exit 1; }
  preflight
  mkdir -p "$WORK/engines"
  ln -sfn "$oe" "$WORK/engines/opp_$2"
  out="$WORK/yardstick_$2_$(date +%Y%m%d-%H%M%S)"
  rc=0
  "${PY[@]}" "$M" run --out "$out" --pairs 20 --seed 2026288960 --scale 0.2 --hash-mb 256 --slots "${SLOTS[@]}" "${common[@]}" \
    --opponent "$2" --opponent-engine "$WORK/engines/opp_$2" --opponent-eval-dir "$od" || rc=$?
  "${PY[@]}" "$S" yardstick "$out" | tee "$out.yardstick.json"       # 勝率が出るのは, 予定の 40 局がそろって, 反則がないときだけ
  [ "$rc" = 0 ] && grep -q '^ "complete": true' "$out.yardstick.json" || { echo "T288_YARDSTICK_NG 実行役 rc=$rc" >&2; exit 1; }
  echo "T288_YARDSTICK_DONE $out"
  ;;
dry)
  # 段 A の引数のまま, 別の出力先で --plan-only: 事前登録の値との照らし・出だしの割り当て (1,000 組) までを通し,
  # エンジンは起こさない
  out="$WORK/dryA_$(date +%Y%m%d-%H%M%S)"
  "${PY[@]}" "$M" run --out "$out" --stage A --pairs 1000 --seed "$SEED_A" --scale 0.2 --hash-mb 256 \
    --slots "${SLOTS[@]}" "${common[@]}" --plan-only \
    && [ -s "$out/plan.json" ] && echo "T288_DRY_OK $out" || { echo "T288_DRY_NG" >&2; exit 1; }
  ;;
health)
  "${PY[@]}" "$S" health "$(stage_dir "${2:-}")"
  ;;
verdict)
  # 出力先ごとに 1 回だけ (集計の側で錠と「なければ作る」で守る)。結果は <出力先>/verdict.json
  "${PY[@]}" "$S" verdict "$(stage_dir "${2:-}")"
  ;;
*)
  sed -n 2,24p "$0" >&2; exit 2 ;;
esac
