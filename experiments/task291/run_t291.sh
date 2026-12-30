#!/usr/bin/env bash
# Task 291: 外の相手 (評価関数の違うエンジン 2 つ: tanuki-, AobaNNUE) に対して, 公開の定跡をそのまま使う binbo と定跡なしの binbo を比べる。
# 事前登録 reports/task291_book_vs_outside.md。実行役 t291_match.py (Task 288 の実行役の写し + 段 X), 集計 t291_summary.py。
# 母艦 (14700KF) の CPU 4〜11 と 16〜27 だけを使う (0〜3 は空け, 12〜15 は学習器)。
#
#   experiments/task291/run_t291.sh selftest          2 つの selftest (約 30 秒)
#   experiments/task291/run_t291.sh dry               4 本の引数を登録の値と照らし, 出だしの割り当てまで (エンジンは起こさない, 数秒)
#   experiments/task291/run_t291.sh smoke tanuki|aoba 本物のエンジンで, 定跡ありの binbo 対 相手を 2 組 4 局 (15 秒 + 0.5 秒, E コアの 2 枠, 約 5 分)。
#                                                     見るのは binbo が定跡の手を返したことだけ (勝敗は出さない)
#   scripts/detached.sh t291_main experiments/task291/run_t291.sh main
#                                                     本番: 相手ごとに, 定跡ありの本と定跡なしの本 (同じ種, 各 125 組 250 局, 5 枠ずつ) を同時に流す。
#                                                     tanuki → aoba の順 (各 約 7.5 時間)。片方でも正常に終わらなければ, そこで止まる
#   scripts/detached.sh t291_main experiments/task291/run_t291.sh main tanuki aoba   (または main aoba)
#                                                     流し直し用 (事前登録 §6): 名前を書いた相手だけを, 書いた順に流す。
#                                                     止まった相手と, まだ流していない相手を書く
#   experiments/task291/run_t291.sh health            勝敗を出さない点検 (途中で見てよい)
#   experiments/task291/run_t291.sh verdict           4 本が全部終わり, 終わったあとの点検 (事前登録 §6) を済ませてから 1 回だけ
#   止める: touch ~/binbo-shogi-data/work/task291/X_<相手>_<book|nobook>/STOP (指している局が終わったら止まる)。
#   止まった回は続きから流さない (事前登録 §6: 出力先を中を開かずによけて, 始めから流し直す)。
#
# 流したら最初の 1 分を見る: 主のログに T291_MAIN_START と T291_PREFLIGHT, 本ごとのログ ($LOGS_DIR/t291_X_<相手>_<本>_<時刻>.log) に
# T291_START が出て, 数分のうちに T291_GAME の行が出ること。終わりの印は T291_MAIN_DONE と DETACHED_DONE。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
ENGINE="$DATA_ROOT/engines/yaneuraou_wide/wide-avxvnni-pgo"       # 本番と同じビルド
ENGINE_SHA="eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c"
EVAL_DIR="$DATA_ROOT/eval_dirs/task279_fin_c64x4-fx"              # 今の採用
EVAL_SHA="b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7"
BOOK="$DATA_ROOT/books/new_petabook233/user_book1.db"             # binbo が使う定跡 (sha256 は実行役の BOOK_SHA と照らす)
WORK="$DATA_ROOT/work/task291"
OPENINGS="$DATA_ROOT/work/task288/openings_fg3600_ply4.json"      # 出だしの一覧 (Task 288 で作ったもの。sha256 は実行役の OPENINGS_SHA)
ALLOWED="4-11,16-27"
PY=(taskset -c "$ALLOWED" "$VENV_PY" -B)
PYS=(taskset -c 12-15 nice -n 19 "$VENV_PY" -B)   # 点検と集計は対局用の CPU を使わない (対局が流れている最中にも呼ぶ)
M="experiments/task291/t291_match.py"
S="experiments/task291/t291_summary.py"
common=(--engine "$ENGINE" --eval-dir "$EVAL_DIR" --expect-engine-sha "$ENGINE_SHA" --expect-eval-sha "$EVAL_SHA"
        --arm-opening 100 --arm-plies 40 --opening-plies 4 --book "$BOOK" --openings "$OPENINGS")
# 段 X の登録の値 (実行役の REGISTERED_X・SLOTS_X と同じ。違えば実行役が始めない)
SET0=(4,5 8,9 16,17 20,21 24,25)
SET1=(6,7 10,11 18,19 22,23 26,27)
seed_of() { case "$1" in tanuki) echo 2029110001 ;; aoba) echo 2029110002 ;; *) echo "相手は tanuki か aoba" >&2; exit 2 ;; esac; }
slots_of() {   # $1 = 相手, $2 = book | nobook。定跡ありの本が使う組: tanuki は SET1, aoba は SET0。定跡なしの本はもう片方
  case "$1/$2" in tanuki/book|aoba/nobook) echo "${SET1[@]}" ;; tanuki/nobook|aoba/book) echo "${SET0[@]}" ;; *) echo "おかしな組" >&2; exit 2 ;; esac
}
opp_paths() {  # 相手のエンジンと評価関数 (いつもの判定の道具と同じ置き場所)。名前に YaneuraOu を含まない symlink から起こす
  case "$1" in
    tanuki) oe="$DATA_ROOT/engines/yaneuraou/source/YaneuraOu-by-gcc"; od="$DATA_ROOT/engines/yaneuraou/eval" ;;
    aoba)   oe="$DATA_ROOT/engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc"; od="$DATA_ROOT/engines/aobannue/AobaNNUE/eval" ;;
    *) echo "相手は tanuki か aoba" >&2; exit 2 ;;
  esac
  [ -x "$oe" ] && [ -s "$od/nn.bin" ] || { echo "相手のエンジンか評価関数がない: $oe / $od/nn.bin" >&2; exit 1; }
  mkdir -p "$WORK/engines"
  ln -sfn "$oe" "$WORK/engines/opp_$1"
  olink="$WORK/engines/opp_$1"
}
x_args() {     # $1 = 相手, $2 = book | nobook, $3 = 出力先 → 実行役の引数 (配列 xa)
  opp_paths "$1"
  read -r -a sl <<<"$(slots_of "$1" "$2")"
  xa=(run --out "$3" --stage X --pairs 125 --seed "$(seed_of "$1")" --scale 0.2 --hash-mb 256 --slots "${sl[@]}" "${common[@]}"
      --opponent "$1" --opponent-engine "$olink" --opponent-eval-dir "$od")
  if [ "$2" = book ]; then xa+=(--binbo-book); fi
}
preflight() {
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  [ "$avail_mb" -gt 16000 ] || { echo "空きメモリ ${avail_mb}MB が 16GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$DATA_ROOT" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -gt 20 ] || { echo "ディスクの空き ${free_gb}GB が 20GB より少ない" >&2; exit 1; }
  echo "T291_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

case "${1:-}" in
selftest)
  "${PY[@]}" "$M" selftest
  "${PYS[@]}" "$S" selftest
  ;;
dry)
  stamp=$(date +%Y%m%d-%H%M%S)
  for opp in tanuki aoba; do
    for cond in book nobook; do
      x_args "$opp" "$cond" "$WORK/dry_${stamp}/X_${opp}_${cond}"
      "${PY[@]}" "$M" "${xa[@]}" --plan-only
    done
  done
  echo "T291_DRY_OK $WORK/dry_${stamp}"
  ;;
smoke)
  opp_paths "${2:-}"
  preflight
  out="$WORK/smoke_$2_$(date +%Y%m%d-%H%M%S)"
  rc=0
  "${PY[@]}" "$M" run --out "$out" --pairs 2 --seed 2026291970 --scale 0.05 --hash-mb 64 --slots 24,25 26,27 "${common[@]}" \
    --opponent "$2" --opponent-engine "$olink" --opponent-eval-dir "$od" --binbo-book || rc=$?
  [ "$rc" = 0 ] || { echo "T291_SMOKE_NG 実行役 rc=$rc" >&2; exit 1; }
  # 勝敗は出さない: binbo が定跡の手を返した局の数と, 相手が返した数 (0 のはず) だけ
  "${PY[@]}" - "$out" <<'EOF'
import json, sys
from pathlib import Path
rows = [json.loads(p.read_text()) for p in sorted((Path(sys.argv[1]) / "games").glob("p*.json"))]
side = lambda r: 1 if r["arm_black"] else 0
binbo = [sum(bool(x) for x in r["book_move"][side(r)]) for r in rows]
opp = [sum(bool(x) for x in r["book_move"][1 - side(r)]) for r in rows]
ok = len(rows) == 4 and all(b > 0 for b in binbo) and not any(opp) and all(r["result"] != "INVALID" for r in rows)
print(f"T291_SMOKE games={len(rows)} binbo_book_moves={binbo} opponent_book_moves={opp} ok={ok}")
sys.exit(0 if ok else 1)
EOF
  echo "T291_SMOKE_OK $out"
  ;;
main)
  trap 'echo "T291_MAIN_EXIT rc=$? $(date "+%F %T")"' EXIT
  echo "T291_MAIN_START $(date '+%F %T') pid=$$ head=$(git rev-parse HEAD)"
  "${PYS[@]}" "$M" selftest --quick
  "${PYS[@]}" "$S" selftest
  opps=("${@:2}")
  [ "${#opps[@]}" -gt 0 ] || opps=(tanuki aoba)
  for opp in "${opps[@]}"; do
    seed_of "$opp" >/dev/null
    for cond in book nobook; do
      [ ! -e "$WORK/X_${opp}_${cond}" ] || { echo "T291_MAIN_ABORT 出力先がもうある: $WORK/X_${opp}_${cond} (続きからは流さない)" >&2; exit 1; }
    done
  done
  echo "T291_MAIN_OPPONENTS ${opps[*]}"
  for opp in "${opps[@]}"; do
    preflight
    stamp=$(date +%Y%m%d-%H%M%S)
    # 2 本の引数を先に両方作ってから起こす (2 本目の準備の失敗で, 1 本目だけが残ることがないように)
    x_args "$opp" book "$WORK/X_${opp}_book"
    xb=("${xa[@]}")
    x_args "$opp" nobook "$WORK/X_${opp}_nobook"
    xn=("${xa[@]}")
    # 本ごとに, 終わったら終了コードをファイルに書く。片方が正常でなく終わったら, もう片方に STOP を置いて (指している局が終わったら
    # 止まる), 計算を無駄にしない。どちらにしても, その相手の 2 本は使わない (事前登録 §6)
    rcd="$WORK/rc_${opp}_${stamp}"
    mkdir -p "$rcd"
    log="$LOGS_DIR/t291_X_${opp}_book_${stamp}.log"
    ( rc=0; "${PY[@]}" "$M" "${xb[@]}" >"$log" 2>&1 || rc=$?; echo "$rc" >"$rcd/book" ) &
    echo "T291_MAIN_RUN $(date '+%F %T') opponent=$opp cond=book pid=$! log=$log"
    log="$LOGS_DIR/t291_X_${opp}_nobook_${stamp}.log"
    ( rc=0; "${PY[@]}" "$M" "${xn[@]}" >"$log" 2>&1 || rc=$?; echo "$rc" >"$rcd/nobook" ) &
    echo "T291_MAIN_RUN $(date '+%F %T') opponent=$opp cond=nobook pid=$! log=$log"
    stopped=0
    until [ -s "$rcd/book" ] && [ -s "$rcd/nobook" ]; do
      sleep 10
      for cond in book nobook; do
        other=nobook; [ "$cond" = nobook ] && other=book
        if [ "$stopped" = 0 ] && [ -s "$rcd/$cond" ] && [ "$(cat "$rcd/$cond")" != 0 ] && [ ! -s "$rcd/$other" ]; then
          touch "$WORK/X_${opp}_${other}/STOP" || true
          stopped=1
          echo "T291_MAIN_STOP_OTHER $(date '+%F %T') opponent=$opp: $cond が rc=$(cat "$rcd/$cond") で終わったので, $other に STOP を置いた"
        fi
      done
    done
    wait
    bad=0
    for cond in book nobook; do
      rc=$(cat "$rcd/$cond")
      echo "T291_MAIN_RC $(date '+%F %T') opponent=$opp cond=$cond rc=$rc"
      [ "$rc" = 0 ] || bad=1
    done
    [ "$bad" = 0 ] || { echo "T291_MAIN_ABORT $(date '+%F %T') opponent=$opp: 正常に終わらなかった本がある。次の相手には進まない" >&2; exit 1; }
    echo "T291_MAIN_OPPONENT_DONE $(date '+%F %T') opponent=$opp"
  done
  echo "T291_MAIN_DONE $(date '+%F %T')"
  ;;
health)
  "${PYS[@]}" "$S" health "$WORK"
  ;;
verdict)
  "${PYS[@]}" "$S" verdict "$WORK"
  ;;
*)
  sed -n '2,17p' "$0" >&2
  exit 2
  ;;
esac
