#!/usr/bin/env bash
# 1 つの局面をマルチスレッドで読むときの速さの比 (幅 1536 ÷ 幅 512) を, 一番速い版どうしで測る (12/5, 測りだけ。判定ではない)。
# 前の測り (reports/engine_speed_1536.md §4 の t20/) と同じ道具と条件: tools/yaneuraou_win/usi_probe.py,
#   24 局面 × 2,000 万ノード, USI_Hash 1024, preset probe (定跡なし, FV_SCALE 16)。
# エンジンと網は Task 313 の時計の対局と同じもの (一番速い版, 網は今の採用と Task 313 の 1 本)。
# スレッド数: 20 (CPU 4-11,16-27), 24 (CPU 4-27), 28 (CPU 0-27)。回ごとに 2 つの網を交互に (奇数回は 512 が先)。
# 静かになるのを待つ関門は作らない。負荷 (loadavg) は各回の前後に記録するだけ。
#   使い方: experiments/engine_speed/mt_ratio.sh [ROUNDS=3]
#   終わりの印: MT_RATIO_DONE (集計は mt_ratio.sh の最後で summary.tsv に書く)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
ROUNDS="${1:-3}"
OUT="$DATA_ROOT/work/speed1536/mt_ratio"
mkdir -p "$OUT"
POS="$DATA_ROOT/work/net_shape/same_search/positions_24.txt"
E512="$DATA_ROOT/engines/yaneuraou_binbo/speed-halfkp512-vnni-pgo"
E1536="$DATA_ROOT/engines/yaneuraou_binbo/speed-sfnn1536-vnni-pgo"
N512="$DATA_ROOT/eval_dirs/task299_fin_dl15b-k175-x8-e8-fx"
N1536="$DATA_ROOT/eval_dirs/task313_fin_dk15b-full-sfnn1536-e8"
check() { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] || { echo "MT_RATIO_NG sha $1" >&2; exit 1; }; }
check "$POS" afddc64e5adec68b6004bca717714e015943b1384f1e2fa79ca8b5dc5d9bd041
check "$E512" c4a93c90439ad70dbcbba29d8b2b62e1b8204d13bfce6a2c4b91817074f49355
check "$E1536" ed4129bfc9106bbb4733fcba77388decddbaf2ffc117a9eddc7ff4bde4da9919
LOADS="$OUT/loads.tsv"
printf 'when\tround\tthreads\tnet\tload1\tload5\tload15\n' > "$LOADS"
echo "MT_RATIO_START $(date '+%F %T') rounds=$ROUNDS"
for r in $(seq 1 "$ROUNDS"); do
  for t in 20 24 28; do
    case $t in 20) cpu="4-11,16-27";; 24) cpu="4-27";; 28) cpu="0-27";; esac
    if [ $((r % 2)) -eq 1 ]; then order="hp512 sf1536"; else order="sf1536 hp512"; fi
    for n in $order; do
      if [ "$n" = hp512 ]; then e=$E512; ev=$N512; else e=$E1536; ev=$N1536; fi
      printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$r" "$t" "$n" "$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' '\t')" >> "$LOADS"
      python3 tools/yaneuraou_win/usi_probe.py --engine "$e" --eval-dir "$ev" --positions "$POS" --nodes 20000000 \
        --threads "$t" --hash 1024 --cpu "$cpu" --tag "mt$t" --out "$OUT/r$r-t$t-$n.jsonl" > /dev/null
      echo "MT_RATIO_RUN r=$r t=$t net=$n nps=$(tail -1 "$OUT/r$r-t$t-$n.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["nps_engine"])')"
    done
  done
done
printf 'end\t-\t-\t-\t%s\n' "$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' '\t')" >> "$LOADS"
python3 - "$OUT" "$ROUNDS" <<'EOF'
import json, statistics, sys
out, R = sys.argv[1], int(sys.argv[2])
rows = ["threads\tnet\tnps_per_round\tmedian\tratio_per_round\tratio_of_medians\tmedian_of_ratios"]
for t in (20, 24, 28):
    v = {n: [json.loads(open(f"{out}/r{r}-t{t}-{n}.jsonl").readlines()[-1])["nps_engine"] for r in range(1, R + 1)] for n in ("hp512", "sf1536")}
    ratios = [a / b for a, b in zip(v["sf1536"], v["hp512"])]
    rom = statistics.median(v["sf1536"]) / statistics.median(v["hp512"])
    for n in ("hp512", "sf1536"):
        rows.append(f"{t}\t{n}\t{','.join(map(str, v[n]))}\t{statistics.median(v[n]):.0f}\t{','.join(f'{x:.4f}' for x in ratios)}\t{rom:.4f}\t{statistics.median(ratios):.4f}")
open(f"{out}/summary.tsv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
EOF
echo "MT_RATIO_DONE $(date '+%F %T')"
