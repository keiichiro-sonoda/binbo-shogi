#!/usr/bin/env bash
# Task 312: 母艦 (14700KF) で, 持ち時間をそろえて評価関数の形 (腕: 幅 1024 W, HalfKA_hm2 512 H) と今の形 (基準: DK) を指し比べる起動役。
# Task 288 の起動役 experiments/task288/run_t288.sh の写しから作った (枠・CPU・温度の記録は同じ)。実行役と集計は Task 301 の写し
# (experiments/net_shape/match/t312_match.py, t312_summary.py), 種 2 本のまとめは t312_combine.py。事前登録 reports/task312_equal_time_home.md。
# 母艦の CPU 4〜11 と 16〜27 だけを使う (0〜3 は空け, 12〜15 は学習器)。
#
#   run_t312.sh selftest          4 つの selftest
#   run_t312.sh prepare           エンジン 4 本と評価関数 6 本を置き場に写し, sha256 を登録の値と照らす (1 回だけ。数秒)
#   run_t312.sh gate              書き換えた版と無改変の版が, 学習した網で同じ読みをすること (24 局面 × 30 万ノード, 4 組。数分)
#   run_t312.sh preparex          §2.4: 幅 1536 のエンジン (書き換えた版と無改変) と Task 309 の網 2 本を写して照らす (1 回だけ)
#   run_t312.sh gatex             §2.4: 幅 1536 の書き換えた版と無改変の版が Task 309 の網 (種 1) で同じ読み (母艦の CPU, 再開のあと)
#   run_t312.sh speedd            §2.4 記述: D を SFNN の fc_0 に移した得 (移した版 ÷ 移す前の版, P と E, 4 回)
#   run_t312.sh speedx            §2.4 記述: 幅 1536 の速さ (P と E, 書き換えた版どうしと無改変どうし, 4 回。母艦の CPU, 再開のあと)
#   run_t312.sh preparef          §2.5: X と H の一番速い版 3 本 (幅 512, 幅 1536, HalfKA_hm2 512) を写して sha256 を照らす (1 回だけ)
#   run_t312.sh gatef             §2.5: 一番速い版と無改変の版が, 対局に使う網 (種 1 と 2) で同じ読み (P コア 5 と E コア 17, 6 組 × 2)
#   run_t312.sh speedf            §2.5 記述: 一番速い版どうしの速さの比 (X / DK と H / DK, P と E, 4 回)。対局の直前に all と 1 つの命令で
#   run_t312.sh speed             記述: 母艦での読む速さ (P コア CPU 4 と E コア CPU 16, 1 スレッド, 24 局面 × 100 万ノード, 4 回。約 15 分)
#   run_t312.sh dry <腕>          段 A の引数の照らしと出だしの割り当てだけ
#   run_t312.sh smoke             本物のエンジンで 2 組 4 局 (W1, 30 秒 + 1 秒, E コアの 2 枠, 約 5 分)
#   run_t312.sh loadtest <腕>     その腕の段 A の前に 1 回: 同じ時計で 10 枠全部を同時に 1 局ずつ (勝敗は見ない)
#   run_t312.sh A <腕> [--ack-…]  その腕の段 A (200 組 400 局)
#   scripts/detached.sh t312_all experiments/net_shape/match/run_t312.sh all [--ack-unclean | --ack-pause excluded=N timeouts=X]
#                                 腕を決めた順に, 試しと段 A を続けて。済んだ腕 (<腕>/ARM_DONE) は飛ばす。止まったら原因を調べ, 同じコマンドで続きから
#                                 (STOP で止めたときは, その腕の stageA/STOP を消してから。残っていると all は始めない)
#                                 (承認の引数は, まだ済んでいない最初の腕にだけ渡す)
#   run_t312.sh health <腕>       勝敗を出さない点検 (途中で見てよい)
#   run_t312.sh verdict <腕> <sha256>  その腕の全部の局が終わり, 終わったあとの点検 (局の記録の sha256 を含む) をコミットしてから, 1 回だけ
#   run_t312.sh combine <形> <時計> <種1の局の sha256> <種2の局の sha256> / depth <形> <S の sha256> <L の sha256>      種 2 本のまとめ (両方の判定のあとで 1 回だけ)。流すのは combine W S, combine W L,
#                                 combine H L, combine X S, combine X L と depth W・depth X だけ (H は L だけを指す)
#   止める: touch ~/binbo-shogi-data/work/task312/<腕>/stageA/STOP (指している局が終わったら止まる)。
#   流したら最初の 1 分を見る: T312_START と, 数分のうちに T312_GAME。終わりの印は T312_ALL_DONE と DETACHED_DONE。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
WORK="${T312_WORK:-$DATA_ROOT/work/task312}"   # T312_WORK: guardtest だけが一時の場所に向ける
B="$DATA_ROOT/work/net_shape/build"
OPENINGS_SRC="$DATA_ROOT/work/task288/openings_fg3600_ply4.json"
OPENINGS="$WORK/openings_fg3600_ply4.json"
POS_SRC="$DATA_ROOT/work/net_shape/same_search/positions_24.txt"
# エンジン: 置き場での名前, 元のビルド, sha256 (名前に YaneuraOu を含めない: 見張りのスクリプトが E コアへ動かす名前に当たらないように)
ENGINES=(
  "abcde512 abcde-halfkp_512x2_8_96-linux-avx2 4ef8d1f7e001b0dc20449f808ad53686902d7d16bf722df1251cb9a735429e94"
  "abcde1024 abcde-halfkp_1024x2_8_96-linux-avx2 e4e1e5691e868163da8142548b3ab784424a2d1509e5dbcd725612afeda884c2"
  "hm_hp512 abcdehm-halfkp_512x2_8_96-linux-avx2 b9c56b90576dcbf6e22f7568f877747496f3b55267a990c8cf848d97d7f26e31"
  "hm_hm512 abcdehm-halfkahm2_512x2_8_96-linux-avx2 b1fcc9ea3517ef2a368d240391f075788b01fd55f4e16de741dded7a1ab0c8cd"
)
# 無改変の版 (gate の手本)
PLAIN=(
  "abcde512 halfkp_512x2_8_96-linux-avx2" "abcde1024 halfkp_1024x2_8_96-linux-avx2"
  "hm_hp512 halfkp_512x2_8_96-linux-avx2" "hm_hm512 halfkahm2_512x2_8_96-linux-avx2"
)
NETS=(
  "DK1 $DATA_ROOT/eval_dirs/task295_fin_dl15b-k175-e3-s1 190164645cf2c5282b96ca959e20c5f7f4b8a7cdb8d5fa9edb3a708073f9a17c"
  "DK2 $DATA_ROOT/eval_dirs/task295_fin_dl15b-k175-e3-s2 42d3b7eb15b5446e6a7f65b46ade9b6395ef580c3499cc935e5eb9601ffd022a"
  "W1 $DATA_ROOT/work/task305/export_task305_fin_dl15b-k175-w1024-e3-s1 a579fc8b330103589fd7d1af2828f90731d0743652b11706b7641172d0b45a03"
  "W2 $DATA_ROOT/work/task305/export_task305_fin_dl15b-k175-w1024-e3-s2 3c416681c7e1b04bbc9d58c0d6b00b517f412682cfcbacd961f10a0a8b59cec0"
  "H1 $DATA_ROOT/work/task305/export_task305_fin_dl15b-k175-hm512-e3-s1 2fdbfceff8075e60ffd2b5da6b9f35be0cfa8709ccb7e47ba74101b7a02b35fd"
  "H2 $DATA_ROOT/work/task305/export_task305_fin_dl15b-k175-hm512-e3-s2 ebe3007390d8b7fb3f1bae3d2b211551d2a514ddc1d395677bf80bdd9fb64caa"
)
ORDER=(W1S W1L W2S W2L X1S X1L X2S X2L H1L H2L)      # 事前登録 §2.2・§2.5 の順 (W は済み。X は W と同じく S と L を交互に, H より先。H は L だけ。H?S は登録にあるが流さない)
SLOTS=(4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27)
ALLOWED="4-11,16-27"
PY=(taskset -c "$ALLOWED" "$VENV_PY" -B)
M="experiments/net_shape/match/t312_match.py"
S="experiments/net_shape/match/t312_summary.py"
C="experiments/net_shape/match/t312_combine.py"

arm_check() { case " ${ORDER[*]} " in *" $1 "*) ;; *) echo "腕は ${ORDER[*]} のどれか: '$1'" >&2; exit 2 ;; esac; }
# 腕の名前 → 基準のエンジン, 腕のエンジン, 基準の網, 腕の網, 時計の倍率
arm_parts() {
  local a="$1" shape="${1:0:1}" sd="${1:1:1}" tc="${1:2:1}"
  case "$shape" in W) BE=abcde512; AE=abcde1024 ;; H) BE=f_hp512; AE=f_hm512 ;; X) BE=f_hp512; AE=f_sf1536 ;; esac   # §2.5: H と X は一番速い版どうし
  BN="DK$sd"; AN="$shape$sd"
  case "$tc" in S) SCALE=0.1 ;; L) SCALE=0.2 ;; esac
  SEED=$("${PY[@]}" -c "import sys; sys.path.insert(0,'experiments/net_shape/match'); import t312_match as M; print(M.ARMS['$a']['seed'])")
  LT_SEED=$((SEED + 950))
}
common_for() {   # 腕の名前 → 実行役の共通の引数
  arm_parts "$1"
  common=(--engine "$WORK/engines/$BE" --eval-dir "$WORK/eval/$BN" --arm-engine "$WORK/engines/$AE" --arm-eval-dir "$WORK/eval/$AN"
          --arm-id "$1" --arm-opening 100 --arm-plies 40 --opening-plies 4 --openings "$OPENINGS" --hash-mb 256 --scale "$SCALE")
}
preflight() {
  avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  [ "$avail_mb" -gt 12000 ] || { echo "空きメモリ ${avail_mb}MB が 12GB より少ない" >&2; exit 1; }
  free_gb=$(df -BG --output=avail "$DATA_ROOT" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -gt 20 ] || { echo "ディスクの空き ${free_gb}GB が 20GB より少ない" >&2; exit 1; }
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  echo "T312_PREFLIGHT $(date '+%F %T') mem_avail=${avail_mb}MB disk_free=${free_gb}GB load=$(cut -d' ' -f1-3 /proc/loadavg)"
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
run_stage() {   # 温度と周波数の記録 (記述用) を横で流し, 対局が終わったら自分の PID で止める
  local out="$1"; shift
  mkdir -p "$(dirname "$out")"
  python3 -u experiments/clock/thermal_log.py --interval 30 >> "$out.thermal.tsv" 2>&1 &
  local tpid=$!
  trap "kill $tpid 2>/dev/null || true" RETURN
  local rc=0
  "${PY[@]}" "$M" run --out "$out" "$@" || rc=$?
  kill "$tpid" 2>/dev/null || true
  return $rc
}
last_ok_loadtest() {   # その腕の, 合格したいちばん新しい試しの置き場 (無ければ空)
  local d
  for d in $(ls -d "$WORK/$1"/loadtest_2* 2>/dev/null | grep -v '\.json$' | sort -r); do
    grep -q '^ "ok": true' "$d.margin.json" 2>/dev/null && { echo "$d"; return; }
  done
}
do_loadtest() {
  local arm="$1" out rc=0
  common_for "$arm"
  out="$WORK/$arm/loadtest_$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$WORK/$arm"
  "${PY[@]}" "$M" run --out "$out" --pairs 10 --seed "$LT_SEED" --slots "${SLOTS[@]}" "${common[@]}" --one-game-per-slot || rc=$?
  [ "$rc" = 3 ] || { echo "T312_LOADTEST_NG $arm 実行役が rc=$rc で終わった" >&2; return 1; }
  "${PY[@]}" "$S" margin "$out" > "$out.margin.json"
  grep -q '^ "ok": true' "$out.margin.json" && echo "T312_LOADTEST_OK $arm $out" || { echo "T312_LOADTEST_NG $arm $out" >&2; return 1; }
}
do_A() {
  local arm="$1"; shift
  common_for "$arm"
  local lt; lt="$(last_ok_loadtest "$arm")"
  run_stage "$WORK/$arm/stageA" --stage A ${lt:+--loadtest-dir "$lt"} --pairs 200 --seed "$SEED" --slots "${SLOTS[@]}" "${common[@]}" "$@"
}
probe() {  # tag engine evaldir cpu nodes outdir
  python3 tools/yaneuraou_win/usi_probe.py --engine "$2" --eval-dir "$3" --positions "$WORK/positions_24.txt" --nodes "$5" \
    --threads 1 --hash 256 --cpu "$4" --preset probe --opt PvInterval=0 --out "$6/$1.jsonl" --tag "$1" | tail -1
}
# 速さの測り (speedd, speedx) が途中 (jsonl があってまとめの json が無い) なら, 対局と別の測りを始めない
# (流す前のレビュー X2 の中: CPU 4 と 16 は対局の枠と同じ)
speed_busy() {
  local d
  for d in speedd speedx speedf; do
    if compgen -G "$WORK/$d/*.jsonl" > /dev/null && [ ! -s "$WORK/$d/$d.json" ]; then echo "$d"; return 0; fi
  done
  return 1
}
# 母艦の GPU の学習 (段 5 など) かほかの対局と重ねない (決定 (a), 統計のレビュー X5 の中)。重なりの理由を出して 0 で返す。無ければ 1
OWNER="${T312_OWNER_FILE:-$DATA_ROOT/work/home_cpu_match.owner}"
home_busy() {
  local o apps
  if [ -s "$OWNER" ]; then o=$(head -c 64 "$OWNER" | tr -dc 'a-z0-9_'); [ "$o" = t312 ] || { echo "owner=$o"; return 0; }; fi
  if [ -z "${T312_NO_GPU_CHECK:-}" ]; then
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) || { echo "nvidia-smi_failed"; return 0; }
    [ -z "$apps" ] || { echo "gpu_busy"; return 0; }
  fi
  return 1
}
# 持ち主の印を取る (レビュー X6 のコードの中: 確かめと書き込みを分けない)。noclobber で作るので, ほかの仕事と同時に取れない。
# 印が既に t312 なら (前の起動が落ちて残った印) そのまま使う。取れなければ理由を出して 4 で抜ける。抜けるときに消す
claim_home() {
  local b o
  ! b=$(home_busy) || { echo "T312_HOME_BUSY $b (母艦の GPU の学習かほかの対局が動いている。済むまで始めない)" >&2; exit 4; }
  if ! ( set -C; echo t312 > "$OWNER" ) 2> /dev/null; then
    o=$(head -c 64 "$OWNER" 2> /dev/null | tr -dc 'a-z0-9_')
    [ "$o" = t312 ] || { echo "T312_HOME_BUSY owner=$o (印を取れなかった)" >&2; exit 4; }
  fi
  trap 'rm -f "$OWNER"' EXIT
  echo "T312_HOME_CLAIMED $1 $(date '+%F %T')"
}
# 測りが落ちたら, 置き場を <名前>_void_<時刻> に移す (流す前のレビュー X3 の中: 残った jsonl が speed_busy に当たって
# 同じ命令で測り直せなくなるのを防ぐ)。移したことはログの T312_SPEED_VOID の行で分かる
speed_void() {
  local v="$WORK/$1_void_$(date +%Y%m%d-%H%M%S)"
  mv "$WORK/$1" "$v" && echo "T312_SPEED_VOID $1 -> $v" >&2
}
mkdir -p "$WORK"
case "${1:-}" in
selftest)
  python3 experiments/clock/usi_opening_slowmover_proxy.py --selftest
  "${PY[@]}" "$M" selftest
  "${PY[@]}" "$S" selftest
  "${PY[@]}" "$C" selftest
  ;;
prepare)
  [ ! -e "$WORK/PREPARED" ] || { echo "もう写した ($WORK/PREPARED)" >&2; exit 2; }
  mkdir -p "$WORK/engines" "$WORK/eval" "$WORK/plain"
  for e in "${ENGINES[@]}"; do
    read -r n src sha <<<"$e"
    install -m 755 "$B/$src" "$WORK/engines/$n"
    [ "$(sha256sum "$WORK/engines/$n" | cut -d' ' -f1)" = "$sha" ] || { echo "T312_PREPARE_NG engine $n" >&2; exit 1; }
  done
  for e in "${PLAIN[@]}"; do
    read -r n src <<<"$e"
    install -m 755 "$B/$src" "$WORK/plain/$n"
  done
  for e in "${NETS[@]}"; do
    read -r n src sha <<<"$e"
    mkdir -p "$WORK/eval/$n"
    install -m 644 "$src/nn.bin" "$WORK/eval/$n/nn.bin"
    [ "$(sha256sum "$WORK/eval/$n/nn.bin" | cut -d' ' -f1)" = "$sha" ] || { echo "T312_PREPARE_NG net $n" >&2; exit 1; }
  done
  install -m 644 "$OPENINGS_SRC" "$OPENINGS"
  install -m 644 "$POS_SRC" "$WORK/positions_24.txt"
  { date '+%F %T'; sha256sum "$WORK"/engines/* "$WORK"/plain/* "$WORK"/eval/*/nn.bin "$OPENINGS" "$WORK/positions_24.txt"; } > "$WORK/PREPARED"
  echo "T312_PREPARED $(date '+%F %T')"
  ;;
gate)
  # 書き換えた版 (対局に使う) と無改変の版が, 対局に使う学習した網 (種 1) で同じ読みをすること
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  O="$WORK/gate"; mkdir -p "$O"; ok=1
  for spec in "abcde512 DK1" "abcde1024 W1" "hm_hp512 DK1" "hm_hm512 H1"; do
    read -r n net <<<"$spec"
    probe "$n-patched" "$WORK/engines/$n" "$WORK/eval/$net" 17 300000 "$O"
    probe "$n-plain" "$WORK/plain/$n" "$WORK/eval/$net" 17 300000 "$O"
    if python3 tools/yaneuraou_win/compare_probe.py "$O/$n-plain.jsonl" "$O/$n-patched.jsonl" --table "$O/$n.tsv" | tail -1 | grep -q COMPARE_OK; then
      echo "PAIR_OK $n"
    else
      echo "PAIR_NG $n"; ok=0
    fi
  done
  [ "$ok" = 1 ] && echo "T312_GATE_OK $(date '+%F %T')" || { echo "T312_GATE_NG" >&2; exit 1; }
  ;;
speed)
  # 記述 (判定に使わない): 母艦での読む速さ。P コア (CPU 4) と E コア (CPU 16) を並べて, 同じ順で 4 回 (回ごとに順と逆順)
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  O="$WORK/speed"; mkdir -p "$O"
  CONF=("abcde512:DK1" "abcde1024:W1" "hm_hp512:DK1" "hm_hm512:H1" "abcde512:DK2" "abcde1024:W2" "hm_hp512:DK2" "hm_hm512:H2")
  for r in 1 2 3 4; do
    if [ $((r % 2)) = 1 ]; then seq_=("${CONF[@]}"); else seq_=(); for ((i=${#CONF[@]}-1; i>=0; i--)); do seq_+=("${CONF[$i]}"); done; fi
    for c in "${seq_[@]}"; do
      n="${c%%:*}"; net="${c##*:}"
      probe "r$r-P-$n-$net" "$WORK/engines/$n" "$WORK/eval/$net" 4 1000000 "$O" & p1=$!
      probe "r$r-E-$n-$net" "$WORK/engines/$n" "$WORK/eval/$net" 16 1000000 "$O" & p2=$!
      wait "$p1" || { echo "T312_SPEED_NG r$r-P-$n-$net" >&2; exit 1; }
      wait "$p2" || { echo "T312_SPEED_NG r$r-E-$n-$net" >&2; exit 1; }
    done
  done
  "$VENV_PY" -B - "$O" <<'EOF'
import json, statistics as st, sys, pathlib
o = pathlib.Path(sys.argv[1]); nps = {}
for p in sorted(o.glob("r*-*.jsonl")):
    r, core, n, net = p.stem.split("-", 3)
    recs = [json.loads(l) for l in p.read_text().splitlines()]
    foot = [x for x in recs if x["kind"] == "footer"]
    if len(foot) != 1 or foot[0].get("engine_rc") != 0 or sum(x["kind"] == "pos" for x in recs) != 24 or not foot[0].get("nps_engine"):
        sys.exit(f"T312_SPEED_NG incomplete {p.name}")
    nps.setdefault((core, n, net), {})[r] = foot[0]["nps_engine"]
if len(nps) != 16 or any(len(v) != 4 for v in nps.values()):
    sys.exit("T312_SPEED_NG not 16 configs x 4 rounds")
res = {}
for core in ("P", "E"):
    for arm, base, a_nets, b_nets in (("W", "abcde512", ("W1", "W2"), ("DK1", "DK2")), ("H", "hm_hp512", ("H1", "H2"), ("DK1", "DK2"))):
        an = "abcde1024" if arm == "W" else "hm_hm512"
        per_seed = []
        for a_net, b_net in zip(a_nets, b_nets):
            rr = [nps[(core, an, a_net)][r] / nps[(core, base, b_net)][r] for r in sorted(nps[(core, an, a_net)])]
            per_seed.append(st.median(rr))
        res[f"{arm}_{core}"] = {"ratio": round(sum(per_seed) / 2, 4), "seeds": [round(x, 4) for x in per_seed]}
res["nps"] = {"-".join(k): v for k, v in nps.items()}
(o / "speed.json").write_text(json.dumps(res, indent=1) + "\n")
print("T312_SPEED_DONE", json.dumps({k: v for k, v in res.items() if k != "nps"}))
EOF
  ;;
preparex)
  [ -s "$WORK/PREPARED" ] || { echo "prepare がまだ" >&2; exit 1; }
  [ ! -e "$WORK/PREPARED_X" ] || { echo "もう写した ($WORK/PREPARED_X)" >&2; exit 2; }
  # 12/2 夜: 腕のエンジンは, D を SFNN の fc_0 にも移した版 (abcdehmx) と移す前の版 (abcdehm) の速い方 (事前登録 §2.4 の決まり)。
  # speedd (D を移した版 ÷ 移す前の版) が P 0.991, E 0.986 で両方 1 未満だったので, 移す前の版 (abcdehm) を対局に使う。
  # D を移した版は d_port/ に置き, gatex の比べにだけ使う
  install -m 755 "$B/abcdehm-SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" "$WORK/engines/hm_sf1536"
  [ "$(sha256sum "$WORK/engines/hm_sf1536" | cut -d' ' -f1)" = 1b0670fe967ae2a34b41d4c60f40e06e696b95f0a72e40b04eaa5908eda9c3d4 ] || { echo "T312_PREPAREX_NG engine" >&2; exit 1; }
  mkdir -p "$WORK/d_port"; install -m 755 "$B/abcdehmx-SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" "$WORK/d_port/hm_sf1536"
  [ "$(sha256sum "$WORK/d_port/hm_sf1536" | cut -d' ' -f1)" = a5dc389eb2782e44149190d36e82b86b06a624c3346a6f14632b06835264d729 ] || { echo "T312_PREPAREX_NG d_port" >&2; exit 1; }
  install -m 755 "$B/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" "$WORK/plain/hm_sf1536"
  [ "$(sha256sum "$WORK/plain/hm_sf1536" | cut -d' ' -f1)" = 1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5 ] || { echo "T312_PREPAREX_NG plain" >&2; exit 1; }
  for e in "X1 $DATA_ROOT/eval_dirs/task309_fin_dl15b-k175-sfnn1536-e3-s1 c474a581cddb8168d08797311eeb82c7979a9d038dfb57b4480aee217d892496" \
           "X2 $DATA_ROOT/eval_dirs/task309_fin_dl15b-k175-sfnn1536-e3-s2 27671e50ec988990aae80452ac02cc993080dbec833728fc3597c265f7043987"; do
    read -r n src sha <<<"$e"
    mkdir -p "$WORK/eval/$n"; install -m 644 "$src/nn.bin" "$WORK/eval/$n/nn.bin"
    [ "$(sha256sum "$WORK/eval/$n/nn.bin" | cut -d' ' -f1)" = "$sha" ] || { echo "T312_PREPAREX_NG net $n" >&2; exit 1; }
  done
  { date '+%F %T'; sha256sum "$WORK/engines/hm_sf1536" "$WORK/d_port/hm_sf1536" "$WORK/plain/hm_sf1536" "$WORK"/eval/X?/nn.bin; } > "$WORK/PREPARED_X"
  echo "T312_PREPAREDX $(date '+%F %T')"
  ;;
gatex)
  [ -s "$WORK/PREPARED_X" ] || { echo "preparex がまだ" >&2; exit 1; }
  O="$WORK/gatex"; mkdir -p "$O"
  probe "hm_sf1536-patched" "$WORK/engines/hm_sf1536" "$WORK/eval/X1" 17 300000 "$O"
  probe "hm_sf1536-plain" "$WORK/plain/hm_sf1536" "$WORK/eval/X1" 17 300000 "$O"
  probe "hm_sf1536-d_port" "$WORK/d_port/hm_sf1536" "$WORK/eval/X1" 17 300000 "$O"
  python3 tools/yaneuraou_win/compare_probe.py "$O/hm_sf1536-plain.jsonl" "$O/hm_sf1536-patched.jsonl" --table "$O/hm_sf1536.tsv" | tail -1 | grep -q COMPARE_OK \
    && python3 tools/yaneuraou_win/compare_probe.py "$O/hm_sf1536-d_port.jsonl" "$O/hm_sf1536-patched.jsonl" --table "$O/hm_sf1536_d_port.tsv" | tail -1 | grep -q COMPARE_OK \
    && echo "T312_GATEX_OK $(date '+%F %T')" || { echo "T312_GATEX_NG" >&2; exit 1; }
  ;;
speedx)
  # 記述: 幅 1536 と基準の速さ。書き換えた版どうし (hm_hp512 と hm_sf1536) と無改変どうし (plain の hm_hp512 と hm_sf1536)
  [ -s "$WORK/PREPARED_X" ] || { echo "preparex がまだ" >&2; exit 1; }
  ! b=$(speed_busy) || { echo "T312_SPEED_BUSY $b (速さの測りが途中。済むまで始めない)" >&2; exit 4; }
  [ ! -s "$WORK/speedx/speedx.json" ] || { echo "speedx は済んでいる ($WORK/speedx/speedx.json)" >&2; exit 2; }
  O="$WORK/speedx"; mkdir -p "$O"
  CONF=("engines/hm_hp512:DK1" "engines/hm_sf1536:X1" "plain/hm_hp512:DK1" "plain/hm_sf1536:X1" "engines/hm_hp512:DK2" "engines/hm_sf1536:X2" "plain/hm_hp512:DK2" "plain/hm_sf1536:X2")
  for r in 1 2 3 4; do
    if [ $((r % 2)) = 1 ]; then seq_=("${CONF[@]}"); else seq_=(); for ((i=${#CONF[@]}-1; i>=0; i--)); do seq_+=("${CONF[$i]}"); done; fi
    for c in "${seq_[@]}"; do
      e="${c%%:*}"; net="${c##*:}"; tag="${e%%/*}.${e##*/}"
      probe "r$r-P-$tag-$net" "$WORK/$e" "$WORK/eval/$net" 4 1000000 "$O" & p1=$!
      probe "r$r-E-$tag-$net" "$WORK/$e" "$WORK/eval/$net" 16 1000000 "$O" & p2=$!
      wait "$p1" || { echo "T312_SPEEDX_NG r$r-P-$tag-$net" >&2; wait; speed_void speedx; exit 1; }
      wait "$p2" || { echo "T312_SPEEDX_NG r$r-E-$tag-$net" >&2; speed_void speedx; exit 1; }
    done
  done
  "$VENV_PY" -B - "$O" <<'EOF2' || { speed_void speedx; exit 1; }
import json, statistics as st, sys, pathlib
o = pathlib.Path(sys.argv[1]); nps = {}
for p in sorted(o.glob("r*-*.jsonl")):
    r, core, tag, net = p.stem.split("-", 3)
    recs = [json.loads(l) for l in p.read_text().splitlines()]
    foot = [x for x in recs if x["kind"] == "footer"]
    if len(foot) != 1 or foot[0].get("engine_rc") != 0 or sum(x["kind"] == "pos" for x in recs) != 24 or not foot[0].get("nps_engine"):
        sys.exit(f"T312_SPEEDX_NG incomplete {p.name}")
    nps.setdefault((core, tag, net), {})[r] = foot[0]["nps_engine"]
if len(nps) != 16 or any(len(v) != 4 for v in nps.values()):
    sys.exit("T312_SPEEDX_NG not 16 configs x 4 rounds")
res = {}
for core in ("P", "E"):
    for kind in ("engines", "plain"):
        per = []
        for a_net, b_net in (("X1", "DK1"), ("X2", "DK2")):
            A, Bn = nps[(core, f"{kind}.hm_sf1536", a_net)], nps[(core, f"{kind}.hm_hp512", b_net)]
            per.append(st.median(A[r] / Bn[r] for r in sorted(A)))
        res[f"X_{core}_{kind}"] = {"ratio": round(sum(per) / 2, 4), "seeds": [round(x, 4) for x in per]}
res["nps"] = {"-".join(k): v for k, v in nps.items()}
(o / "speedx.json").write_text(json.dumps(res, indent=1) + "\n")
print("T312_SPEEDX_DONE", json.dumps({k: v for k, v in res.items() if k != "nps"}))
EOF2
  [ -s "$O/speedx.json" ] || { speed_void speedx; exit 1; }
  ;;
preparef)
  # §2.5 (12/3): X と H の両側を一番速い版に差し替える。幅 512 と幅 1536 は速さの実験の版 (reports/engine_speed_1536.md §5),
  # HalfKA_hm2 512 は同じ作り方 (experiments/engine_speed/build_fast.sh, PGO の網 H1) で作った版
  [ -s "$WORK/PREPARED_X" ] || { echo "preparex がまだ" >&2; exit 1; }
  [ ! -e "$WORK/PREPARED_F" ] || { echo "もう写した ($WORK/PREPARED_F)" >&2; exit 2; }
  FE=$DATA_ROOT/engines/yaneuraou_binbo
  for e in "f_hp512 $FE/speed-halfkp512-vnni-pgo" "f_sf1536 $FE/speed-sfnn1536-vnni-pgo" "f_hm512 $WORK/fastbuild/bin/speed-halfkahm2-512-vnni-pgo"; do
    read -r n src <<<"$e"
    install -m 755 "$src" "$WORK/engines/$n"
    want=$("${PY[@]}" -c "import sys; sys.path.insert(0,'experiments/net_shape/match'); import t312_match as M; print(M._E['$n'])")
    [ "$(sha256sum "$WORK/engines/$n" | cut -d' ' -f1)" = "$want" ] || { echo "T312_PREPAREF_NG engine $n" >&2; exit 1; }
  done
  { date '+%F %T'; sha256sum "$WORK"/engines/f_*; } > "$WORK/PREPARED_F"
  echo "T312_PREPAREDF $(date '+%F %T')"
  ;;
gatef)
  # §2.5: 一番速い版 (対局に使う) と無改変の版が, 対局に使う網 (種 1 と 2) で同じ読み (24 局面 × 30 万ノードの指し手・評価値・
  # ノード数・読み筋)。一番速い版はコアの種類で次の層の道 (密 / 疎) を選ぶので, P コア (5) と E コア (17) の両方で照らす
  [ -s "$WORK/PREPARED_F" ] || { echo "preparef がまだ" >&2; exit 1; }
  O="$WORK/gatef"; mkdir -p "$O"; ok=1
  for spec in "f_hp512 hm_hp512 DK1" "f_hp512 hm_hp512 DK2" "f_hm512 hm_hm512 H1" "f_hm512 hm_hm512 H2" "f_sf1536 hm_sf1536 X1" "f_sf1536 hm_sf1536 X2"; do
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
  [ "$ok" = 1 ] && echo "T312_GATEF_OK $(date '+%F %T')" || { echo "T312_GATEF_NG" >&2; exit 1; }
  ;;
speedf)
  # §2.5 記述: 一番速い版どうしの速さの比 (腕 ÷ 基準, X と H, 網 2 本, P コア 4 と E コア 16, 4 回, 回ごとに順と逆順)。
  # 始めと終わりの印 (T312_SPEEDF_START / T312_SPEEDF_DONE) をログに出す (レビュー X4 の中: 対局と重なっていないことを点検で時刻で見る)
  [ -s "$WORK/PREPARED_F" ] || { echo "preparef がまだ" >&2; exit 1; }
  # 済んでいれば測り直さずに 0 で抜ける (止まったあとの続きも `speedf && all` の同じ命令で流せるように, レビュー X5 のコードの中)。
  # speedf.json は一時ファイルから名前を替えて書くので, あれば書き終わっている (レビュー X6 のコードの中)
  if [ -s "$WORK/speedf/speedf.json" ]; then echo "T312_SPEEDF_SKIP 済んでいる ($WORK/speedf/speedf.json)"; exit 0; fi
  for d in speedd speedx; do
    if compgen -G "$WORK/$d/*.jsonl" > /dev/null && [ ! -s "$WORK/$d/$d.json" ]; then echo "T312_SPEED_BUSY $d (速さの測りが途中。済むまで始めない)" >&2; exit 4; fi
  done
  claim_home speedf
  # 持ち主の印を取ったあとに残っている speedf の jsonl は, 前の起動が途中で落ちた残り (同時の t312 の起動は人の誤操作): 移して測り直す
  if compgen -G "$WORK/speedf/*.jsonl" > /dev/null; then echo "T312_SPEEDF_LEFTOVER"; speed_void speedf; fi
  O="$WORK/speedf"; mkdir -p "$O"
  echo "T312_SPEEDF_START $(date '+%F %T')"
  CONF=("f_hp512:DK1" "f_sf1536:X1" "f_hm512:H1" "f_hp512:DK2" "f_sf1536:X2" "f_hm512:H2")
  for r in 1 2 3 4; do
    if [ $((r % 2)) = 1 ]; then seq_=("${CONF[@]}"); else seq_=(); for ((i=${#CONF[@]}-1; i>=0; i--)); do seq_+=("${CONF[$i]}"); done; fi
    for c in "${seq_[@]}"; do
      n="${c%%:*}"; net="${c##*:}"
      probe "r$r-P-$n-$net" "$WORK/engines/$n" "$WORK/eval/$net" 4 1000000 "$O" & p1=$!
      probe "r$r-E-$n-$net" "$WORK/engines/$n" "$WORK/eval/$net" 16 1000000 "$O" & p2=$!
      wait "$p1" || { echo "T312_SPEEDF_NG r$r-P-$n-$net" >&2; wait; speed_void speedf; exit 1; }
      wait "$p2" || { echo "T312_SPEEDF_NG r$r-E-$n-$net" >&2; speed_void speedf; exit 1; }
    done
  done
  rc=0
  "$VENV_PY" -B - "$O" <<'EOF4' || rc=$?
import json, statistics as st, sys, pathlib
o = pathlib.Path(sys.argv[1]); nps = {}
for p in sorted(o.glob("r*-*.jsonl")):
    r, core, n, net = p.stem.split("-", 3)
    recs = [json.loads(l) for l in p.read_text().splitlines()]
    foot = [x for x in recs if x["kind"] == "footer"]
    if len(foot) != 1 or foot[0].get("engine_rc") != 0 or sum(x["kind"] == "pos" for x in recs) != 24 or not foot[0].get("nps_engine"):
        sys.exit(f"T312_SPEEDF_NG incomplete {p.name}")
    nps.setdefault((core, n, net), {})[r] = foot[0]["nps_engine"]
if len(nps) != 12 or any(len(v) != 4 for v in nps.values()):
    sys.exit("T312_SPEEDF_NG not 12 configs x 4 rounds")
res = {}
for core in ("P", "E"):
    for arm, an in (("X", "f_sf1536"), ("H", "f_hm512")):
        per = []
        for sd in ("1", "2"):
            A, Bn = nps[(core, an, arm + sd)], nps[(core, "f_hp512", "DK" + sd)]
            per.append(st.median(A[r] / Bn[r] for r in sorted(A)))
        res[f"{arm}_{core}"] = {"ratio": round(sum(per) / 2, 4), "seeds": [round(x, 4) for x in per]}
res["nps"] = {"-".join(k): v for k, v in nps.items()}
(o / "speedf.json.tmp").write_text(json.dumps(res, indent=1) + "\n")
(o / "speedf.json.tmp").replace(o / "speedf.json")
print("T312_SPEEDF_RESULT", json.dumps({k: v for k, v in res.items() if k != "nps"}))
EOF4
  [ "$rc" = 0 ] && [ -s "$O/speedf.json" ] || { echo "T312_SPEEDF_NG summary rc=$rc" >&2; speed_void speedf; exit 1; }
  echo "T312_SPEEDF_DONE $(date '+%F %T')"
  ;;
speedd)
  # 記述: D を SFNN の fc_0 に移した得 (D を移した版 ÷ 移す前の版, 網 X1・X2, P コア 4 と E コア 16, 4 回, 回ごとに順と逆順)。
  # 12/2 20:29〜20:5x に済んだ (speedd.json)。そのときの置き場は engines/ = 移した版, pre_d/ = 移す前の版 (§8)。今は d_port/ = 移した版, engines/ = 移す前の版
  [ -s "$WORK/PREPARED_X" ] || { echo "preparex がまだ" >&2; exit 1; }
  ! b=$(speed_busy) || { echo "T312_SPEED_BUSY $b (速さの測りが途中。済むまで始めない)" >&2; exit 4; }
  [ ! -s "$WORK/speedd/speedd.json" ] || { echo "speedd は済んでいる ($WORK/speedd/speedd.json)" >&2; exit 2; }
  O="$WORK/speedd"; mkdir -p "$O"
  CONF=("d_port/hm_sf1536:X1" "engines/hm_sf1536:X1" "d_port/hm_sf1536:X2" "engines/hm_sf1536:X2")
  for r in 1 2 3 4; do
    if [ $((r % 2)) = 1 ]; then seq_=("${CONF[@]}"); else seq_=(); for ((i=${#CONF[@]}-1; i>=0; i--)); do seq_+=("${CONF[$i]}"); done; fi
    for c in "${seq_[@]}"; do
      e="${c%%:*}"; net="${c##*:}"; tag="${e%%/*}.${e##*/}"
      probe "r$r-P-$tag-$net" "$WORK/$e" "$WORK/eval/$net" 4 1000000 "$O" & p1=$!
      probe "r$r-E-$tag-$net" "$WORK/$e" "$WORK/eval/$net" 16 1000000 "$O" & p2=$!
      wait "$p1" || { echo "T312_SPEEDD_NG r$r-P-$tag-$net" >&2; exit 1; }
      wait "$p2" || { echo "T312_SPEEDD_NG r$r-E-$tag-$net" >&2; exit 1; }
    done
  done
  "$VENV_PY" -B - "$O" <<'EOF3'
import json, statistics as st, sys, pathlib
o = pathlib.Path(sys.argv[1]); nps = {}
for p in sorted(o.glob("r*-*.jsonl")):
    r, core, tag, net = p.stem.split("-", 3)
    recs = [json.loads(l) for l in p.read_text().splitlines()]
    foot = [x for x in recs if x["kind"] == "footer"]
    if len(foot) != 1 or foot[0].get("engine_rc") != 0 or sum(x["kind"] == "pos" for x in recs) != 24 or not foot[0].get("nps_engine"):
        sys.exit(f"T312_SPEEDD_NG incomplete {p.name}")
    nps.setdefault((core, tag, net), {})[r] = foot[0]["nps_engine"]
if len(nps) != 8 or any(len(v) != 4 for v in nps.values()):
    sys.exit("T312_SPEEDD_NG not 8 configs x 4 rounds")
res = {}
for core in ("P", "E"):
    per = []
    for net in ("X1", "X2"):
        A, Bn = nps[(core, "d_port.hm_sf1536", net)], nps[(core, "engines.hm_sf1536", net)]
        per.append(st.median(A[r] / Bn[r] for r in sorted(A)))
    res[f"D_{core}"] = {"ratio": round(sum(per) / 2, 4), "seeds": [round(x, 4) for x in per]}
res["nps"] = {"-".join(k): v for k, v in nps.items()}
(o / "speedd.json").write_text(json.dumps(res, indent=1) + "\n")
print("T312_SPEEDD_DONE", json.dumps({k: v for k, v in res.items() if k != "nps"}))
EOF3
  ;;
dry)
  arm_check "${2:-}"; common_for "$2"
  out="$WORK/$2/dryA_$(date +%Y%m%d-%H%M%S)"; mkdir -p "$WORK/$2"
  "${PY[@]}" "$M" run --out "$out" --stage A --pairs 200 --seed "$SEED" --slots "${SLOTS[@]}" "${common[@]}" --plan-only \
    && [ -s "$out/plan.json" ] && echo "T312_DRY_OK $2 $out" || { echo "T312_DRY_NG $2" >&2; exit 1; }
  ;;
smoke)
  common_for W1S
  out="$WORK/smoke_$(date +%Y%m%d-%H%M%S)"
  "${PY[@]}" "$M" run --out "$out" --pairs 2 --seed 2031299900 --slots 24,25 26,27 "${common[@]}"
  "${PY[@]}" "$S" health "$out"
  ;;
loadtest)
  arm_check "${2:-}"; preflight; do_loadtest "$2"
  ;;
A)
  arm_check "${2:-}"; preflight; check_extra "${@:3}"; do_A "$2" "${@:3}"
  ;;
guardtest)
  # 回帰テスト (ネットワークも GPU も使わない): 測りが途中なら speed_busy が当たり, まとめがあれば当たらない
  T=$(mktemp -d); WORK="$T"; mkdir -p "$T/speedd" "$T/speedx"
  ! speed_busy > /dev/null || { echo "T312_GUARDTEST_NG empty" >&2; exit 1; }
  touch "$T/speedd/r1-P-x.jsonl"; [ "$(speed_busy)" = speedd ] || { echo "T312_GUARDTEST_NG speedd" >&2; exit 1; }
  echo '{}' > "$T/speedd/speedd.json"; ! speed_busy > /dev/null || { echo "T312_GUARDTEST_NG speedd done" >&2; exit 1; }
  touch "$T/speedx/r1-P-x.jsonl"; [ "$(speed_busy)" = speedx ] || { echo "T312_GUARDTEST_NG speedx" >&2; exit 1; }
  speed_void speedx 2> /dev/null; ! speed_busy > /dev/null || { echo "T312_GUARDTEST_NG void" >&2; exit 1; }
  compgen -G "$T/speedx_void_*/r1-P-x.jsonl" > /dev/null || { echo "T312_GUARDTEST_NG void kept" >&2; exit 1; }
  touch "$T/speedf/r1-P-x.jsonl" 2>/dev/null || { mkdir -p "$T/speedf"; touch "$T/speedf/r1-P-x.jsonl"; }
  [ "$(speed_busy)" = speedf ] || { echo "T312_GUARDTEST_NG speedf" >&2; exit 1; }
  speed_void speedf 2> /dev/null; ! speed_busy > /dev/null || { echo "T312_GUARDTEST_NG speedf void" >&2; exit 1; }
  OWNER="$T/owner"; export T312_NO_GPU_CHECK=1
  ! home_busy > /dev/null || { echo "T312_GUARDTEST_NG owner empty" >&2; exit 1; }
  echo t312 > "$OWNER"; ! home_busy > /dev/null || { echo "T312_GUARDTEST_NG owner self" >&2; exit 1; }
  echo t313 > "$OWNER"; [ "$(home_busy)" = owner=t313 ] || { echo "T312_GUARDTEST_NG owner other" >&2; exit 1; }
  rm -f "$OWNER"; ( claim_home test > /dev/null ); [ ! -e "$OWNER" ] || { echo "T312_GUARDTEST_NG claim not released" >&2; exit 1; }
  echo t313 > "$OWNER"; ! ( claim_home test > /dev/null 2>&1 ) || { echo "T312_GUARDTEST_NG claim over other" >&2; exit 1; }
  [ "$(cat "$OWNER")" = t313 ] || { echo "T312_GUARDTEST_NG other owner kept" >&2; exit 1; }
  rm -r "${T:?}"; echo "T312_GUARDTEST_OK"
  ;;
all)
  # 決めた順に, 腕ごとに (合格した試しが無ければ) 試し → 段 A。終わっている腕は段 A が「done」ですぐ抜ける。
  # 止まったら (T312_ABORT, NG), 原因を調べてから同じコマンドで続きから。判定 (verdict) はここでは出さない
  ! b=$(speed_busy) || { echo "T312_SPEED_BUSY $b (速さの測りが途中。済むまで始めない)" >&2; exit 4; }
  claim_home all
  preflight
  check_extra "${@:2}"
  extra=("${@:2}")
  echo "T312_ALL_START $(date '+%F %T') order=${ORDER[*]} boot_id=$(cat /proc/sys/kernel/random/boot_id) up_since=$(uptime -s | tr ' ' T) extra=${extra[*]:-none}"
  for arm in "${ORDER[@]}"; do
    if [ -e "$WORK/$arm/ARM_DONE" ]; then echo "T312_ARM_SKIP $arm (済み)"; continue; fi
    [ ! -e "$WORK/$arm/stageA/STOP" ] || { echo "T312_STOP_PRESENT $arm (stageA/STOP を消してから続きを流す)" >&2; exit 4; }
    if [ -s "$WORK/$arm/stageA/run.json" ] && [ -z "$(last_ok_loadtest "$arm")" ]; then
      echo "T312_NO_LOADTEST $arm (段 A を始めているのに合格した試しが無い)" >&2; exit 1
    fi
    [ -n "$(last_ok_loadtest "$arm")" ] || do_loadtest "$arm"
    rc=0; do_A "$arm" "${extra[@]}" || rc=$?
    extra=()                          # 承認の引数は, まだ済んでいない最初の腕にだけ
    [ "$rc" = 0 ] || { echo "T312_ARM_STOPPED $arm rc=$rc $(date '+%F %T')" >&2; exit "$rc"; }
    echo "T312_ARM_DONE $arm $(date '+%F %T')" | tee "$WORK/$arm/ARM_DONE"
  done
  echo "T312_ALL_DONE $(date '+%F %T')"
  ;;
health)
  arm_check "${2:-}"; "${PY[@]}" "$S" health "$WORK/$2/stageA"
  ;;
verdict)
  # 終わったあとの点検でコミットした局の記録の sha256 を 3 つ目に渡す。数え直して違えば判定を出さない (統計の観点のレビュー 3 回目の中)
  arm_check "${2:-}"; want="${3:?点検でコミットした局の記録の sha256}"
  got=$("${PY[@]}" "$C" games-sha --dir "$WORK/$2/stageA")
  [ "$got" = "$want" ] || { echo "T312_VERDICT_REFUSED $2 局の記録の sha256 が点検の値と違う" >&2; exit 1; }
  "${PY[@]}" "$S" verdict "$WORK/$2/stageA"
  ;;
combine)
  # 4 つ目と 5 つ目に, 種 1・種 2 の腕の, 点検でコミットした局の記録の sha256 (違えばまとめを出さない)
  "${PY[@]}" "$C" combine "$WORK" "${2:?形}" "${3:?時計}" --games-sha "${4:?種 1 の sha256}" "${5:?種 2 の sha256}"
  ;;
depth)
  # 3 つ目と 4 つ目に, まとめたあとにコミットした combined_<形>S.json と combined_<形>L.json の sha256
  "${PY[@]}" "$C" depth "$WORK" "${2:?形}" --sha-s "${3:?S のまとめの sha256}" --sha-l "${4:?L のまとめの sha256}"
  ;;
*)
  sed -n 2,20p "$0" >&2; exit 2 ;;
esac
