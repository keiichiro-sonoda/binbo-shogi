#!/usr/bin/env bash
# 判定と同じ形の対局 (候補 10 万ノード 対 物差し, 置換表 128MB, 1 局ごとに isready) を, 母艦の進行役で指す。
# エンジンは 2 通り: 母艦のエンジン (local) か, SSH 越しにつないだ Dell のエンジン (ssh)。
# 判定の出ている組の指し直しで, Dell のエンジンが 1 手ごとに同じ手を返すことを確かめるのに使う
# (2026-11-24, reports/dell_engine.md)。判定そのものには使わない。
#
#   replay.sh local <出力フォルダ> <局数> <同時の本数> <物差し:種> [...]
#   replay.sh ssh   <出力フォルダ> <局数> <同時の本数> <物差し:種> [...]
#       物差し = tanuki (5.6 万ノード) | aoba (2 万) | micro (2.2 万)。種 = 進行役の --seed (例 20806000)
#       例: replay.sh ssh out 16 3 tanuki:20806000 aoba:20806000 micro:20806000
#
# 環境変数: MOVES=1 で, 進行役が送った局面とエンジンが返した指し手を moves_<物差し>_seed<種>.{a,b} に写す (usi_tee.py)。
#   CAND (候補の評価関数の名前, 既定 task279_fin_c64x4-fx), CPUS (母艦で使う CPU, 既定 16-27),
#   ssh のときに要る: DELL (ssh の名前), DELL_DIR (Dell の置き場のフォルダ, 例 D:\binbo-engine)。
# 出力: <物差し>_seed<種>_n<局数>.tsv (進行役の出力そのまま)。最後に REPLAY_DONE の行。同じ名前の出力があれば止まる。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../scripts/env.sh
source "$HERE/../../scripts/env.sh"

MODE="${1:?local|ssh}"; OUT="${2:?output dir}"; GAMES="${3:?games}"; PAR="${4:?parallel}"; shift 4
[ "$#" -gt 0 ] || { echo "replay.sh: need <ruler>:<seed> ..." >&2; exit 2; }
CAND="${CAND:-task279_fin_c64x4-fx}"
CPUS="${CPUS:-16-27}"
if [ "$MODE" = ssh ]; then : "${DELL:?set DELL (the ssh name)}" "${DELL_DIR:?set DELL_DIR (the folder on the Dell)}"; fi
MOVES="${MOVES:-0}"
RUNNER="${RUNNER:-$BINBO}"
[ -x "$RUNNER" ] || { echo "replay.sh: no match runner: $RUNNER" >&2; exit 2; }
mkdir -p "$OUT/wrap"
OUT="$(cd "$OUT" && pwd)"

# エンジンと評価関数 (名前, 母艦の実行ファイル, 母艦の評価関数, Dell の実行ファイル, Dell の評価関数のフォルダ名, ノード数)
spec() {
  case "$1" in
    cand)   echo "$DATA_ROOT/engines/yaneuraou_wide/wide-avx2|$DATA_ROOT/eval_dirs/$CAND|wide-win-avx2.exe|$CAND|100000" ;;
    tanuki) echo "$DATA_ROOT/engines/yaneuraou/source/YaneuraOu-by-gcc|$DATA_ROOT/engines/yaneuraou/eval|std-win-avx2.exe|tanuki|56000" ;;
    aoba)   echo "$DATA_ROOT/engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc|$DATA_ROOT/engines/aobannue/AobaNNUE/eval|aoba-win-avx2.exe|aoba|20000" ;;
    micro)  echo "$DATA_ROOT/engines/yaneuraou980/source/YaneuraOu-SFNN_ka2_2048_8_64_progress8|$DATA_ROOT/public/tsuyouraou11/TuyouraOu11micro-SFNN_ka2_2048_8_64_progress8-epoch0010-20261001|micro-win-avx2.exe|micro|22000" ;;
    *) echo "replay.sh: unknown engine $1" >&2; exit 2 ;;
  esac
}

# 進行役が起こす包み (1 つのエンジンにつき 1 つ)。MOVES=1 なら usi_tee.py を挟む (ログの名前は環境変数 MOVELOG)。
wrapper() {  # <side a|b> <engine name> -> path of the wrapper, eval dir to pass
  local side="$1" name="$2" lbin leval dexe deval nodes w cmd
  IFS='|' read -r lbin leval dexe deval nodes <<< "$(spec "$name")"
  w="$OUT/wrap/${MODE}_${side}_${name}.sh"
  if [ "$MODE" = ssh ]; then
    # エンジンは Dell の置き場のフォルダで起こす (進行役がエンジンを実行ファイルのフォルダで起こすのに合わせる)
    cmd="ssh $DELL 'cd /d $DELL_DIR && $dexe'"
    WR_EVAL="$DELL_DIR\\eval\\$deval"
    tee_cwd=""
  else
    cmd="'$lbin'"
    WR_EVAL="$leval"
    tee_cwd="--cwd '$(dirname "$lbin")'"
  fi
  {
    echo '#!/bin/bash'
    if [ "$MOVES" = 1 ]; then
      echo "exec python3 '$HERE/usi_tee.py' --log \"\${MOVELOG:?}.$side\" $tee_cwd -- $cmd"
    else
      [ "$MODE" = ssh ] || echo "cd '$(dirname "$lbin")' || exit 1"
      echo "exec $cmd"
    fi
  } > "$w"
  chmod +x "$w"
  WR_PATH="$w"; WR_NODES="$nodes"
}

: > "$OUT/chunks.txt"
i=0
for cs in "$@"; do
  ruler="${cs%%:*}"; seed="${cs##*:}"
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "replay.sh: bad seed in $cs" >&2; exit 2; }
  tsv="$OUT/${ruler}_seed${seed}_n${GAMES}.tsv"
  [ ! -e "$tsv" ] && [ ! -e "$tsv.part" ] || { echo "replay.sh: $tsv exists" >&2; exit 5; }
  wrapper a cand;     abin="$WR_PATH"; aeval="$WR_EVAL"; anodes="$WR_NODES"
  wrapper b "$ruler"; bbin="$WR_PATH"; beval="$WR_EVAL"; bnodes="$WR_NODES"
  i=$((i + 1))
  c="$OUT/chunk_$(printf %02d "$i").sh"
  {
    echo '#!/bin/bash'
    # 最初の PAR 本は 2 秒ずつずらして起こす (SSH の接続を一度に張りすぎない)
    [ "$i" -le "$PAR" ] && echo "sleep $(( (i - 1) * 2 ))"
    printf "MOVELOG='%s' '%s' yane-vs-yane-ex --a-bin '%s' --a-eval '%s' --a-nodes %s --b-bin '%s' --b-eval '%s' --b-nodes %s --seed %s --games %s --opening-plies 6 --max-plies 320 --isready-each-game 1 --a-opt USI_Hash=128 --b-opt USI_Hash=128 > '%s.part' 2>&1 && mv '%s.part' '%s'\n" \
      "$OUT/moves_${ruler}_seed${seed}" "$RUNNER" "$abin" "$aeval" "$anodes" "$bbin" "$beval" "$bnodes" "$seed" "$GAMES" "$tsv" "$tsv" "$tsv"
  } > "$c"
  echo "$c" >> "$OUT/chunks.txt"
done

n=$(wc -l < "$OUT/chunks.txt")
echo "REPLAY_START mode=$MODE games=$GAMES par=$PAR chunks=$n cand=$CAND moves=$MOVES runner_sha256=$(sha256sum "$RUNNER" | cut -c1-16) $(date '+%F %T')"
t0=$(date +%s)
rc=0
taskset -c "$CPUS" nice -n 10 xargs -a "$OUT/chunks.txt" -d '\n' -P "$PAR" -n 1 bash || rc=$?
t1=$(date +%s)
done_n=$(ls "$OUT"/*_n"${GAMES}".tsv 2>/dev/null | wc -l)
echo "REPLAY_DONE mode=$MODE xargs_rc=$rc finished=$done_n/$n wall_s=$((t1 - t0)) $(date '+%F %T')"
[ "$rc" = 0 ] && [ "$done_n" = "$n" ]
