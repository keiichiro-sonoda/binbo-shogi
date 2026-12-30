#!/usr/bin/env bash
# Task 313 §3.2 (reports/task313_sfnn_full.md): 母艦 (14700KF) の時計の対局。基準 = 今の採用 (task299_fin_dl15b-k175-x8-e8-fx: 並べ替える前の写し, 12/4 の §3.2 の変更)
# + HalfKP 512 の一番速い版, 腕 C = Task 313 の 1 本 (task313_fin_dk15b-full-sfnn1536-e8) + SFNN 1536 の一番速い版。L (60 秒 + 2 秒),
# 400 組 800 局, 1 スレッド, ポンダーあり, 10 枠, 種 2031500000 (試しは + 950), 出だしは Task 288 の一覧。
# Task 312 の起動役 experiments/net_shape/match/run_t312.sh の写し (枠・CPU・試し・段 A・持ち主の印・STOP は同じ)。替えたのは:
# 腕は C の 1 本, エンジンと網 (Task 312 の置き場の一番速い版と無改変の版を写す), 門 gate (この 2 本の網で一番速い版と無改変の版が
# 同じ読み), 段 A の 400 組, 判定 clock (σ = 0 の語, t313c_combine.py), 持ち主の名前 (t313c), 名前 (T312 -> T313C)。
#
#   run_t313c.sh selftest          4 つの selftest と guardtest
#   run_t313c.sh prepare           エンジン 2 本 (と無改変の版 2 本) と網 2 本を置き場に写し, sha256 を登録の値と照らす (1 回だけ)
#   run_t313c.sh gate              一番速い版と無改変の版が, この 2 本の網で同じ読み (24 局面 × 30 万ノード, P コア 5 と E コア 17)
#   run_t313c.sh loadtest          段 A の前に 1 回: 同じ時計で 10 枠全部を同時に 1 局ずつ (勝敗は見ない)
#   run_t313c.sh A [--ack-…]       段 A (400 組 800 局)
#   scripts/detached.sh t313c_all experiments/net_shape/match313/run_t313c.sh all [--ack-unclean | --ack-pause excluded=N]
#                                 門 (済んでいなければ) → 試し (合格したものが無ければ) → 段 A。止まったら原因を調べ, 同じコマンドで続きから
#                                 (STOP で止めたときは stageA/STOP を消してから。残っていると all は始めない)
#   run_t313c.sh health            勝敗を出さない点検 (途中で見てよい)
#   run_t313c.sh verdict <sha256>  全部の局が終わり, 終わったあとの点検 (局の記録の sha256 を含む) をコミットしてから, 1 回だけ
#   run_t313c.sh clock <sha256>    verdict のあとに 1 回だけ: §3.2 の語 (CLOCK_GAIN / CLOCK_LOSS / CLOCK_UNCLEAR) と読み
#   止める: touch ~/binbo-shogi-data/work/task313/clock/C/stageA/STOP (指している局が終わったら止まる)。
#   流したら最初の 1 分を見る: T313C_START と, 数分のうちに T313C_GAME。終わりの印は T313C_ALL_DONE と DETACHED_DONE。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
WORK="${T313C_WORK:-$DATA_ROOT/work/task313/clock}"   # T313C_WORK: guardtest だけが一時の場所に向ける
T312W="$DATA_ROOT/work/task312"                       # Task 312 が写して照らした一番速い版と無改変の版
OPENINGS_SRC="$DATA_ROOT/work/task288/openings_fg3600_ply4.json"
OPENINGS="$WORK/openings_fg3600_ply4.json"
POS_SRC="$DATA_ROOT/work/net_shape/same_search/positions_24.txt"
# 置き場での名前, 元の場所 (sha256 は実行役の登録 _E / _N から読む)
ENGINES=("f_hp512 $T312W/engines/f_hp512" "f_sf1536 $T312W/engines/f_sf1536")
PLAIN=("hm_hp512 $T312W/plain/hm_hp512" "hm_sf1536 $T312W/plain/hm_sf1536")    # 門の手本 (Task 312 の gatef と同じ無改変の版)
NETS=("ADOPT $DATA_ROOT/eval_dirs/task299_fin_dl15b-k175-x8-e8-fx" "T313 $DATA_ROOT/eval_dirs/task313_fin_dk15b-full-sfnn1536-e8")
ARM=C
SLOTS=(4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27)
ALLOWED="4-11,16-27"
PY=(taskset -c "$ALLOWED" "$VENV_PY" -B)
D="experiments/net_shape/match313"
M="$D/t313c_match.py"
S="$D/t313c_summary.py"
C="$D/t313c_combine.py"

arm_parts() {
  SCALE=0.2
  SEED=$("${PY[@]}" -c "import sys; sys.path.insert(0,'$D'); import t313c_match as M; print(M.ARMS['C']['seed'])")
  LT_SEED=$((SEED + 950))
}
common_for() {
  arm_parts
  common=(--engine "$WORK/engines/f_hp512" --eval-dir "$WORK/eval/ADOPT" --arm-engine "$WORK/engines/f_sf1536" --arm-eval-dir "$WORK/eval/T313"
          --arm-id C --arm-opening 100 --arm-plies 40 --opening-plies 4 --openings "$OPENINGS" --hash-mb 256 --scale "$SCALE")
}
preflight() {
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  [ "$avail_mb" -gt 12000 ] || { echo "空きメモリ ${avail_mb}MB が 12GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$DATA_ROOT" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -gt 20 ] || { echo "ディスクの空き ${free_gb}GB が 20GB より少ない" >&2; exit 1; }
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  echo "T313C_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
}
check_extra() {
  local x
  for x in "$@"; do
    case "$x" in
      --ack-pause|--ack-unclean) ;;
      excluded=*) [[ "$x" =~ ^excluded=[0-9]+$ ]] || { echo "おかしな値: $x" >&2; exit 2; } ;;
      *) echo "段 A のあとに付けられるのは --ack-pause excluded=<局数> と --ack-unclean だけ (時間切れの上限は初めから 1.0): $x" >&2; exit 2 ;;
    esac
  done
}
run_stage() {   # 温度と周波数の記録 (記述用) を横で流し, 対局が終わったら自分の PID で止める
  local out="$1"; shift
  mkdir -p "$(dirname "$out")"
  python3 -u experiments/clock/thermal_log.py --interval 30 >> "$out.thermal.tsv" 2>&1 &
  local tpid=$!
  # Codex k3 中: 母艦の GPU の計算の有無を 60 秒ごとに記録する (終わったあとの点検で, 段 A の間に GPU の仕事が無かったかを見る。勝敗に触れない)
  ( while :; do echo -e "$(date '+%F %T')\t$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)\t$(cat "$OWNER" 2>/dev/null | tr -dc 'a-z0-9_')"; sleep 60; done ) >> "$out.gpu.tsv" 2>&1 &
  local gpid=$!
  trap "kill $tpid $gpid 2>/dev/null || true" RETURN
  local rc=0
  "${PY[@]}" "$M" run --out "$out" "$@" || rc=$?
  kill "$tpid" "$gpid" 2>/dev/null || true
  return $rc
}
last_ok_loadtest() {   # 合格したいちばん新しい試しの置き場 (無ければ空)
  local d
  for d in $(ls -d "$WORK/$ARM"/loadtest_2* 2>/dev/null | grep -v '\.json$' | sort -r); do
    grep -q '^ "ok": true' "$d.margin.json" 2>/dev/null && { echo "$d"; return; }
  done
}
do_loadtest() {
  local out rc=0
  common_for
  out="$WORK/$ARM/loadtest_$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$WORK/$ARM"
  "${PY[@]}" "$M" run --out "$out" --pairs 10 --seed "$LT_SEED" --slots "${SLOTS[@]}" "${common[@]}" --one-game-per-slot || rc=$?
  [ "$rc" = 3 ] || { echo "T313C_LOADTEST_NG 実行役が rc=$rc で終わった" >&2; return 1; }
  "${PY[@]}" "$S" margin "$out" > "$out.margin.json"
  grep -q '^ "ok": true' "$out.margin.json" && echo "T313C_LOADTEST_OK $out" || { echo "T313C_LOADTEST_NG $out" >&2; return 1; }
}
do_A() {
  common_for
  local lt; lt="$(last_ok_loadtest)"
  run_stage "$WORK/$ARM/stageA" --stage A ${lt:+--loadtest-dir "$lt"} --pairs 400 --seed "$SEED" --slots "${SLOTS[@]}" "${common[@]}" "$@"
}
probe() {  # tag engine evaldir cpu nodes outdir
  python3 tools/yaneuraou_win/usi_probe.py --engine "$2" --eval-dir "$3" --positions "$WORK/positions_24.txt" --nodes "$5" \
    --threads 1 --hash 256 --cpu "$4" --preset probe --opt PvInterval=0 --out "$6/$1.jsonl" --tag "$1" | tail -1
}
do_gate() {
  # 一番速い版 (対局に使う) と無改変の版が, この実験の網 2 本で同じ読み (24 局面 × 30 万ノードの指し手・評価値・ノード数・読み筋)。
  # 一番速い版はコアの種類で次の層の道 (密 / 疎) を選ぶので, P コア (5) と E コア (17) の両方で照らす (Task 312 の gatef と同じ)
  local O="$WORK/gate_$(date +%Y%m%d-%H%M%S)" ok=1 spec n plain net cpu t p1 p2 r1 r2
  mkdir -p "$O"
  for spec in "f_hp512 hm_hp512 ADOPT" "f_sf1536 hm_sf1536 T313"; do
    read -r n plain net <<<"$spec"
    for cpu in 5 17; do
      t="$n-$net-c$cpu"
      probe "$t-fast" "$WORK/engines/$n" "$WORK/eval/$net" "$cpu" 300000 "$O" & p1=$!
      probe "$t-plain" "$WORK/plain/$plain" "$WORK/eval/$net" "$((cpu - 1))" 300000 "$O" & p2=$!
      r1=0; r2=0; wait "$p1" || r1=$?; wait "$p2" || r2=$?
      [ "$r1" = 0 ] && [ "$r2" = 0 ] || { echo "PAIR_NG $t (probe rc=$r1/$r2)"; ok=0; continue; }
      if python3 tools/yaneuraou_win/compare_probe.py "$O/$t-plain.jsonl" "$O/$t-fast.jsonl" --table "$O/$t.tsv" | tail -1 | grep -q COMPARE_OK; then
        echo "PAIR_OK $t"
      else
        echo "PAIR_NG $t"; ok=0
      fi
    done
  done
  [ "$ok" = 1 ] || { echo "T313C_GATE_NG $O" >&2; return 1; }
  # Codex k2 中: 印に今の PREPARED の sha256 を書き, gate_done が照らす (prepare し直したら門も流し直す)
  echo "T313C_GATE_OK $(date '+%F %T') $O prepared=$(sha256sum "$WORK/PREPARED" | cut -d' ' -f1)" | tee "$WORK/GATE_OK"
}
gate_ok() { [ -s "$WORK/GATE_OK" ] && [ -s "$WORK/PREPARED" ] && grep -q "prepared=$(sha256sum "$WORK/PREPARED" | cut -d' ' -f1)\$" "$WORK/GATE_OK"; }
gate_done() { gate_ok || { echo "T313C_NO_GATE (今の PREPARED の門 gate がまだ。all は門から流す)" >&2; exit 1; }; }   # k1 中, k2 中
# 母艦の GPU の学習かほかの対局と重ねない (Task 312 と同じ印)。重なりの理由を出して 0 で返す。無ければ 1
OWNER="${T313C_OWNER_FILE:-$DATA_ROOT/work/home_cpu_match.owner}"
home_busy() {
  local o apps
  if [ -s "$OWNER" ]; then o=$(head -c 64 "$OWNER" | tr -dc 'a-z0-9_'); [ "$o" = t313c ] || { echo "owner=$o"; return 0; }; fi
  if [ -z "${T313C_NO_GPU_CHECK:-}" ]; then
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) || { echo "nvidia-smi_failed"; return 0; }
    [ -z "$apps" ] || { echo "gpu_busy"; return 0; }
  fi
  return 1
}
# 持ち主の印を取る (noclobber で作るので, ほかの仕事と同時に取れない)。印が既に t313c なら (前の起動が落ちて残った印) そのまま使う。
# 取れなければ理由を出して 4 で抜ける。抜けるときに消す
claim_home() {
  local b o
  ! b=$(home_busy) || { echo "T313C_HOME_BUSY $b (母艦の GPU の学習かほかの対局が動いている。済むまで始めない)" >&2; exit 4; }
  if ! ( set -C; echo t313c > "$OWNER" ) 2> /dev/null; then
    o=$(head -c 64 "$OWNER" 2> /dev/null | tr -dc 'a-z0-9_')
    [ "$o" = t313c ] || { echo "T313C_HOME_BUSY owner=$o (印を取れなかった)" >&2; exit 4; }
  fi
  trap 'rm -f "$OWNER"' EXIT
  echo "T313C_HOME_CLAIMED $1 $(date '+%F %T')"
}
mkdir -p "$WORK"
case "${1:-}" in
selftest)
  python3 experiments/clock/usi_opening_slowmover_proxy.py --selftest
  "${PY[@]}" "$M" selftest
  "${PY[@]}" "$S" selftest
  "${PY[@]}" "$C" selftest
  bash "$0" guardtest
  ;;
prepare)
  [ ! -e "$WORK/PREPARED" ] || { echo "もう写した ($WORK/PREPARED)" >&2; exit 2; }
  mkdir -p "$WORK/engines" "$WORK/eval" "$WORK/plain"
  for e in "${ENGINES[@]}"; do
    read -r n src <<<"$e"
    install -m 755 "$src" "$WORK/engines/$n"
    want=$("${PY[@]}" -c "import sys; sys.path.insert(0,'$D'); import t313c_match as M; print(M._E['$n'])")
    [ "$(sha256sum "$WORK/engines/$n" | cut -d' ' -f1)" = "$want" ] || { echo "T313C_PREPARE_NG engine $n" >&2; exit 1; }
  done
  for e in "${PLAIN[@]}"; do
    read -r n src <<<"$e"
    install -m 755 "$src" "$WORK/plain/$n"
  done
  for e in "${NETS[@]}"; do
    read -r n src <<<"$e"
    mkdir -p "$WORK/eval/$n"
    install -m 644 "$src/nn.bin" "$WORK/eval/$n/nn.bin"
    want=$("${PY[@]}" -c "import sys; sys.path.insert(0,'$D'); import t313c_match as M; print(M._N['$n'])")
    [ "$(sha256sum "$WORK/eval/$n/nn.bin" | cut -d' ' -f1)" = "$want" ] || { echo "T313C_PREPARE_NG net $n" >&2; exit 1; }
  done
  install -m 644 "$OPENINGS_SRC" "$OPENINGS"
  install -m 644 "$POS_SRC" "$WORK/positions_24.txt"
  { date '+%F %T'; sha256sum "$WORK"/engines/* "$WORK"/plain/* "$WORK"/eval/*/nn.bin "$OPENINGS"; } > "$WORK/PREPARED"
  echo "T313C_PREPARED $(date '+%F %T')"
  ;;
gate)
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  claim_home gate
  do_gate
  ;;
loadtest)
  claim_home loadtest; preflight; gate_done; do_loadtest
  ;;
A)
  claim_home A; preflight; gate_done; check_extra "${@:2}"; do_A "${@:2}"
  ;;
guardtest)
  # 回帰テスト (ネットワークも GPU も使わない): 持ち主の印
  T=$(mktemp -d); OWNER="$T/owner"; export T313C_NO_GPU_CHECK=1
  ! home_busy > /dev/null || { echo "T313C_GUARDTEST_NG owner empty" >&2; exit 1; }
  echo t313c > "$OWNER"; ! home_busy > /dev/null || { echo "T313C_GUARDTEST_NG owner self" >&2; exit 1; }
  echo t312 > "$OWNER"; [ "$(home_busy)" = owner=t312 ] || { echo "T313C_GUARDTEST_NG owner other" >&2; exit 1; }
  rm -f "$OWNER"; ( claim_home test > /dev/null ); [ ! -e "$OWNER" ] || { echo "T313C_GUARDTEST_NG claim not released" >&2; exit 1; }
  echo t312 > "$OWNER"; ! ( claim_home test > /dev/null 2>&1 ) || { echo "T313C_GUARDTEST_NG claim over other" >&2; exit 1; }
  [ "$(cat "$OWNER")" = t312 ] || { echo "T313C_GUARDTEST_NG other owner kept" >&2; exit 1; }
  ! ( check_extra --ack-pause timeouts=0.5 > /dev/null 2>&1 ) || { echo "T313C_GUARDTEST_NG timeouts ack" >&2; exit 1; }
  WORK="$T"; echo p1 > "$T/PREPARED"; ! ( gate_done 2> /dev/null ) || { echo "T313C_GUARDTEST_NG gate" >&2; exit 1; }   # k1 中: 門の前は止まる
  echo "T313C_GATE_OK x prepared=$(sha256sum "$T/PREPARED" | cut -d' ' -f1)" > "$T/GATE_OK"; ( gate_done ) || { echo "T313C_GUARDTEST_NG gate ok" >&2; exit 1; }
  echo p2 > "$T/PREPARED"; ! ( gate_done 2> /dev/null ) || { echo "T313C_GUARDTEST_NG stale gate" >&2; exit 1; }      # k2 中: 古い門の印
  ( check_extra --ack-pause excluded=30 ) || { echo "T313C_GUARDTEST_NG excluded ack" >&2; exit 1; }
  rm -r "${T:?}"; echo "T313C_GUARDTEST_OK"
  ;;
all)
  # 門 (済んでいなければ) → 試し (合格したものが無ければ) → 段 A。止まったら (T313C_ABORT, NG), 原因を調べてから同じコマンドで続きから。
  # 判定 (verdict, clock) はここでは出さない
  claim_home all
  preflight
  check_extra "${@:2}"
  echo "T313C_ALL_START $(date '+%F %T') boot_id=$(cat /proc/sys/kernel/random/boot_id) up_since=$(uptime -s | tr ' ' T) extra=${*:2}"
  if [ -e "$WORK/$ARM/ARM_DONE" ]; then echo "T313C_ARM_SKIP $ARM (済み)"; echo "T313C_ALL_DONE $(date '+%F %T')"; exit 0; fi
  [ ! -e "$WORK/$ARM/stageA/STOP" ] || { echo "T313C_STOP_PRESENT $ARM (stageA/STOP を消してから続きを流す)" >&2; exit 4; }
  gate_ok || do_gate
  if [ -s "$WORK/$ARM/stageA/run.json" ] && [ -z "$(last_ok_loadtest)" ]; then
    echo "T313C_NO_LOADTEST (段 A を始めているのに合格した試しが無い)" >&2; exit 1
  fi
  [ -n "$(last_ok_loadtest)" ] || do_loadtest
  rc=0; do_A "${@:2}" || rc=$?
  [ "$rc" = 0 ] || { echo "T313C_ARM_STOPPED $ARM rc=$rc $(date '+%F %T')" >&2; exit "$rc"; }
  echo "T313C_ARM_DONE $ARM $(date '+%F %T')" | tee "$WORK/$ARM/ARM_DONE"
  echo "T313C_ALL_DONE $(date '+%F %T')"
  ;;
health)
  "${PY[@]}" "$S" health "$WORK/$ARM/stageA"
  ;;
verdict)
  # 終わったあとの点検でコミットした局の記録の sha256 を 2 つ目に渡す。数え直して違えば判定を出さない
  want="${2:?点検でコミットした局の記録の sha256}"
  got=$("${PY[@]}" "$C" games-sha --dir "$WORK/$ARM/stageA")
  [ "$got" = "$want" ] || { echo "T313C_VERDICT_REFUSED 局の記録の sha256 が点検の値と違う" >&2; exit 1; }
  # k1 高: verdict は点検と記録の段 (verdict.json を書き, clock が読む)。数は表示しない。§3.2 の語・大きさ・幅は clock の出力だけ
  # (境界では clock が大きさと幅を出さない。verdict.json の数は読まない: §11)
  "${PY[@]}" "$S" verdict "$WORK/$ARM/stageA" > /dev/null
  echo "T313C_VERDICT_WRITTEN $(date '+%F %T') (数は clock で読む)"
  ;;
clock)
  "${PY[@]}" "$C" clock "$WORK" --games-sha "${2:?点検でコミットした局の記録の sha256}"
  ;;
*)
  sed -n 2,20p "$0" >&2; exit 2 ;;
esac
