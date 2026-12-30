#!/usr/bin/env bash
# Task 333 (reports/task333_latest_yane_1536.md): 上流の最新のやねうら王 (腕) 対 いまの本番の系統の版 (基準)。Xeon の上で流す起動役。
# Task 303 の起動役 experiments/yane_speedup/match/run_t301.sh の写し。替えたのは: 段 A を 3 つの回 (A1・A2・A3) に分け, 回のあとに
# t333_seq.py look が続けるか止めるかを決めること (all), 基準のエンジンを --base で選ぶこと, 門 (gate), 判定の道具, 置き場, 名前。
# 母艦からは experiments/latest_yane/match/xeon_match_t333.sh で操る。
#
#   run_t333.sh selftest               4 つの selftest
#   run_t333.sh gate                   エンジン 3 本・評価関数・出だしの指紋, 静的評価 5,000 局面の一致, 母艦と同じ読み (24 局面 × 30 万ノード)
#   run_t333.sh dry <base>             3 つの回の引数の照らしと出だしの割り当てだけ
#   run_t333.sh smoke <base>           本物のエンジンで 2 組 4 局 (15 秒 + 0.5 秒, 約 5 分)
#   run_t333.sh loadtest <base>        本番と同じ時計で 13 枠全部を同時に 1 局ずつ (約 10 分)。勝敗は見ない
#   run_t333.sh all <base> [--ack-…]   A1 → look 1 → (続けるなら) A2 → look 2 → A3 → look 3。門と試しが済んでいること
#   run_t333.sh startdet <base> [--ack-unclean]   all を切り離して始める (起動ごとの新しいログ)
#   run_t333.sh stop | clearstop       今の局が終わったら止める / その印を消す
#   run_t333.sh health <A1|A2|A3>      勝敗を出さない点検 (途中で見てよい)
#   run_t333.sh games-sha              済んだ回の局の記録の指紋 (勝敗を出さない)
#   run_t333.sh verdict <sha256>       終わったあとの点検をコミットしてから 1 回だけ
#   <base> は cur か cur-tt (事前登録 §2 の決まりで, 流す前に 1 回だけ決まる)。
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"      # リポジトリと同じ並びの写し
cd "$CODE"
BASE="${T333_BASE:-$(dirname "$CODE")}"                             # 置き場 (code の 1 つ上)
ROOT="$(cd "$BASE/../.." && pwd)"                                   # Xeon のデータの根
WORK="$BASE/work"
export DATA_ROOT="$ROOT"
EVAL_DIR="$BASE/eval"; ARM="$BASE/bin/latest-lf-avx2"; OPENINGS="$BASE/openings_fg3600_ply4.json"
SLOTS=(); for i in $(seq 0 12); do SLOTS+=("$((2 * i + 1)),$((2 * i + 2))"); done      # 13 枠: 1 本のエンジンが 1 つの物理コア
ALLOWED="${T333_ALLOWED:-1-27}"; GATE_CPU="${T333_GATE_CPU:-1}"      # 上書きは手元の通し試しだけで使う
PYLIB="$(cd "$ROOT/.." && pwd)/pylib"; export PYTHONPATH="$PYLIB${PYTHONPATH:+:$PYTHONPATH}"
PY=(taskset -c "$ALLOWED" python3 -B)
D=experiments/latest_yane/match; M=$D/t333_match.py; S=$D/t333_summary.py; Q=$D/t333_seq.py
reg() { "${PY[@]}" -c "import sys; sys.path.insert(0,'$D'); import t333_match as M; print($1)"; }
set_base() {
  case "${1:-}" in cur|cur-tt) KIND=$1 ;; *) echo "base は cur か cur-tt: ${1:-なし}" >&2; exit 2 ;; esac
  # いちど対局 (試しを除く) を始めたら, 基準は替えられない
  [ ! -s "$WORK/BASE_KIND" ] || [ "$(cat "$WORK/BASE_KIND")" = "$KIND" ] || { echo "T333_BASE_DIFFERS 前の起動の基準は $(cat "$WORK/BASE_KIND")" >&2; exit 2; }
  common=(--engine "$BASE/bin/$KIND-avx2" --base-kind "$KIND" --eval-dir "$EVAL_DIR" --expect-eval-sha "$(reg M.EVAL_SHA)" --expect-engine-sha "$(reg "M.BASES['$KIND']")"
          --arm-opening 100 --arm-plies 40 --opening-plies 4 --arm-engine "$ARM" --openings "$OPENINGS" --hash-mb 256)
}
stage_args() { args=(--stage "$1" --pairs "$(reg "M.REGISTERED['$1']['pairs']")" --seed "$(reg "M.REGISTERED['$1']['seed']")" --scale 0.2 --slots "${SLOTS[@]}" "${common[@]}"); }
preflight() {
  local avail_mb free_gb
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}'); [ "$avail_mb" -gt 32000 ] || { echo "空きメモリ ${avail_mb}MB が 32GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9); [ "$free_gb" -gt 10 ] || { echo "ディスクの空き ${free_gb}GB が 10GB より少ない" >&2; exit 1; }
  echo "T333_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
}
code_sha() { sha256sum "$BASE"/bin/* "$EVAL_DIR/nn.bin" "$OPENINGS" "$M" "$S" "$Q" "$D/run_t333.sh" | awk '{print $1}' | sha256sum | cut -d' ' -f1; }
last_ok_loadtest() { local d; for d in $(ls -d "$WORK/loadtest_$KIND"_2* 2>/dev/null | grep -v '\.json$' | sort -r); do
    grep -q '^ "ok": true' "$d.margin.json" 2>/dev/null && { echo "$d"; return; }; done; }
mkdir -p "$WORK"
case "${1:-}" in
selftest)
  python3 experiments/clock/usi_opening_slowmover_proxy.py --selftest
  "${PY[@]}" "$M" selftest; "${PY[@]}" "$S" selftest; "${PY[@]}" "$Q" selftest
  echo "T333_SELFTEST_OK" ;;
gate)
  O="$WORK/gate_$(date +%Y%m%d-%H%M%S)"; mkdir -p "$O"; rm -f "$WORK/GATE_OK"
  [ "$(sha256sum "$BASE/bin/cur-avx2" | cut -d' ' -f1)" = "$(reg "M.BASES['cur']")" ] && [ "$(sha256sum "$BASE/bin/cur-tt-avx2" | cut -d' ' -f1)" = "$(reg "M.BASES['cur-tt']")" ] \
    && [ "$(sha256sum "$ARM" | cut -d' ' -f1)" = "$(reg M.BOOK_SHA)" ] && [ "$(sha256sum "$EVAL_DIR/nn.bin" | cut -d' ' -f1)" = "$(reg M.EVAL_SHA)" ] \
    && [ "$(sha256sum "$OPENINGS" | cut -d' ' -f1)" = "$(reg M.OPENINGS_SHA)" ] || { echo "T333_GATE_NG 指紋が登録と違う" >&2; exit 1; }
  for n in cur cur-tt latest-lf; do
    taskset -c "$GATE_CPU" python3 experiments/nps_perm/engine_run.py static --engine "$BASE/bin/$n-avx2" --eval-dir "$EVAL_DIR" --sfens "$BASE/static5000.sfen" \
      --log "$O/static-$n.log" > "$O/static-$n.json"
    python3 tools/yaneuraou_win/usi_probe.py --engine "$BASE/bin/$n-avx2" --eval-dir "$EVAL_DIR" --positions "$BASE/positions_24.txt" --nodes 300000 \
      --threads 1 --hash 256 --cpu "$GATE_CPU" --preset probe --opt PvInterval=0 --out "$O/$n.jsonl" --tag "$n" | tail -1
  done
  "${PY[@]}" "$Q" check-ref "$BASE/ref" "$O" || { echo "T333_GATE_NG 母艦と違う" >&2; exit 1; }
  echo "T333_GATE_OK $(date '+%F %T') sha=$(code_sha)" | tee "$WORK/GATE_OK" ;;
dry)
  set_base "${2:-}"
  for s in A1 A2 A3; do stage_args "$s"; out="$WORK/dry_$(date +%Y%m%d-%H%M%S)_$s"
    "${PY[@]}" "$M" run --out "$out" "${args[@]}" --plan-only && [ -s "$out/plan.json" ] || { echo "T333_DRY_NG $s" >&2; exit 1; }; done
  echo "T333_DRY_OK" ;;
smoke)
  set_base "${2:-}"; out="$WORK/smoke_$(date +%Y%m%d-%H%M%S)"
  "${PY[@]}" "$M" run --out "$out" --pairs 2 --seed 2033309900 --scale 0.05 --slots 23,24 25,26 "${common[@]}"
  "${PY[@]}" "$S" health "$out" ;;
loadtest)
  set_base "${2:-}"; preflight; out="$WORK/loadtest_${KIND}_$(date +%Y%m%d-%H%M%S)"; rc=0
  "${PY[@]}" "$M" run --out "$out" --pairs 13 --seed 2033309950 --scale 0.2 --slots "${SLOTS[@]}" "${common[@]}" --one-game-per-slot || rc=$?
  [ "$rc" = 3 ] || { echo "T333_LOADTEST_NG 実行役が rc=$rc で終わった" >&2; exit 1; }
  "${PY[@]}" "$S" margin "$out" | tee "$out.margin.json"
  grep -q '^ "ok": true' "$out.margin.json" && echo "T333_LOADTEST_OK $out" || { echo "T333_LOADTEST_NG $out" >&2; exit 1; } ;;
all)
  set_base "${2:-}"; extra=("${@:3}")
  for x in "${extra[@]}"; do case "$x" in --ack-pause|--ack-unclean) ;; excluded=*|timeouts=*) [[ "$x" =~ ^(excluded=[0-9]+|timeouts=[01](\.[0-9]+)?)$ ]] || { echo "おかしな値: $x" >&2; exit 2; } ;;
    *) echo "付けられるのは --ack-pause excluded=<局数> timeouts=<割合> と --ack-unclean だけ: $x" >&2; exit 2 ;; esac; done
  exec 8>"$WORK/all.lock"; flock -n 8 || { echo "T333_ALREADY_RUNNING" >&2; exit 3; }
  preflight
  [ ! -e "$WORK/STOP" ] || { echo "T333_STOP_PRESENT (clearstop で消してから)" >&2; exit 4; }
  grep -q "sha=$(code_sha)\$" "$WORK/GATE_OK" 2>/dev/null || { echo "T333_NO_GATE (今のエンジンと道具の門 gate がまだ)" >&2; exit 1; }
  lt="$(last_ok_loadtest)"; [ -n "$lt" ] || { echo "T333_NO_LOADTEST ($KIND の合格した試しがない)" >&2; exit 1; }
  echo "$KIND" > "$WORK/BASE_KIND"
  echo "T333_ALL_START $(date '+%F %T') base=$KIND boot_id=$(cat /proc/sys/kernel/random/boot_id) extra=${extra[*]:-}"
  for k in 1 2 3; do
    s=A$k
    if [ ! -e "$WORK/look$k.json" ]; then
      [ ! -e "$WORK/STOP" ] || { echo "T333_ALL_STOPPED before=$s $(date '+%F %T')"; exit 4; }
      stage_args "$s"; rc=0
      "${PY[@]}" "$M" run --out "$WORK/stage$s" "${args[@]}" --loadtest-dir "$lt" "${extra[@]}" 8>&- || rc=$?
      [ "$rc" = 0 ] || { echo "T333_ALL_STOPPED stage=$s rc=$rc $(date '+%F %T')"; exit "$rc"; }
      extra=()
    fi
    "${PY[@]}" "$Q" look "$k" "$WORK" || { echo "T333_ALL_STOPPED look=$k $(date '+%F %T')"; exit 6; }
    if grep -q '"decision": "STOP"' "$WORK/look$k.json"; then echo "T333_ALL_DONE looks=$k $(date '+%F %T')"; exit 0; fi
  done ;;
startdet)
  set_base "${2:-}"; extra=""
  case "${3:-}" in "") ;; --ack-unclean) extra="--ack-unclean" ;; *) echo "startdet に渡せるのは --ack-unclean だけ" >&2; exit 2 ;; esac
  mkdir -p "$ROOT/logs"; L=$(mktemp "$ROOT/logs/latest1536_match_$(date +%Y%m%d-%H%M%S)_XXXX.log"); echo "XMATCH_LOG $(basename "$L")"
  exec 9>"$BASE/.deploy"; flock -n 9 || { echo "写している最中か, 別の起動が始めている" >&2; exit 3; }
  [ ! -e "$BASE/.deploy.pushing" ] || { echo "写している最中の印がある" >&2; exit 3; }
  echo "XMATCH_BOOT up_since=$(uptime -s | tr ' ' T) boot_id=$(cat /proc/sys/kernel/random/boot_id) $(date '+%F %T')" >> "$L"
  setsid -f bash -c "exec 9>&-; bash '$CODE/$D/run_t333.sh' all $KIND $extra >> '$L' 2>&1; echo DETACHED_DONE rc=\$? \$(date '+%F %T') >> '$L'" < /dev/null > /dev/null 2>&1
  for i in $(seq 180); do
    grep -q "T333_START \|T333_ALL_DONE" "$L" && { echo "XMATCH_STARTED log=$(basename "$L")"; exit 0; }
    grep -q DETACHED_DONE "$L" && { echo "T333_START の前に終わった:" >&2; tail -5 "$L" >&2; exit 6; }
    sleep 1
  done
  echo "180 秒のうちに T333_START が出なかった (もう一度始めずに tail で見る)" >&2; exit 5 ;;
stop) touch "$WORK/STOP"; echo "T333_STOP_ASKED $(date '+%F %T')" ;;
clearstop) rm -f "$WORK/STOP"; echo "T333_STOP_CLEARED $(date '+%F %T')" ;;
health) case "${2:-}" in A1|A2|A3) "${PY[@]}" "$S" health "$WORK/stage$2" ;; *) echo "health A1|A2|A3" >&2; exit 2 ;; esac ;;
games-sha) "${PY[@]}" "$Q" games-sha "$WORK" ;;
verdict) "${PY[@]}" "$Q" verdict "$WORK" "${2:?点検でコミットした局の記録の sha256}" ;;
*) sed -n 2,24p "$0" >&2; exit 2 ;;
esac
