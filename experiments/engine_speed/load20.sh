#!/usr/bin/env bash
# load20.sh OUT ROUNDS setA:<512 engine>:<1536 engine> setB:<512 engine>:<1536 engine>
# Match-like load: 10 slots (CPU pairs 4-5 ... 10-11, 16-17 ... 26-27), on each pair the 512 engine (net DK1/DK2 by slot)
# on the first CPU and the 1536 engine (X1/X2) on the second, all 20 at once, 24 positions x 1M nodes each.
# Sets alternate per round (A B, B A, ...). Prints per set median nps of 512 and 1536 on P- and E-core slots.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
source scripts/env.sh
OUT=$1; R=$2; shift 2; SETS=("$@")
T=$DATA_ROOT/work/task312; POS=$T/positions_24.txt; mkdir -p "$OUT"
PAIRS=(4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27)
for r in $(seq 1 "$R"); do
  if [ $((r % 2)) = 1 ]; then order=("${SETS[@]}"); else order=(); for ((i=${#SETS[@]}-1; i>=0; i--)); do order+=("${SETS[$i]}"); done; fi
  for s in "${order[@]}"; do
    IFS=: read -r name e512 e1536 <<<"$s"
    k=0
    for p in "${PAIRS[@]}"; do
      a=${p%,*}; b=${p#*,}; sd=$((k % 2 + 1)); k=$((k + 1))
      python3 tools/yaneuraou_win/usi_probe.py --engine "$e512" --eval-dir "$T/eval/DK$sd" --positions "$POS" --nodes 1000000 --threads 1 --hash 256 \
        --cpu "$a" --preset probe --opt PvInterval=0 --out "$OUT/r$r-$name-512-$a.jsonl" --tag x > /dev/null &
      python3 tools/yaneuraou_win/usi_probe.py --engine "$e1536" --eval-dir "$T/eval/X$sd" --positions "$POS" --nodes 1000000 --threads 1 --hash 256 \
        --cpu "$b" --preset probe --opt PvInterval=0 --out "$OUT/r$r-$name-1536-$b.jsonl" --tag x > /dev/null &
    done
    wait
    echo "LOAD20 round $r set $name done $(date '+%T') load=$(cut -d' ' -f1 /proc/loadavg)"
  done
done
python3 - "$OUT" <<'PY'
import json, sys, pathlib, statistics as st
o = pathlib.Path(sys.argv[1]); d = {}
for p in o.glob("r*-*.jsonl"):
    r, name, shape, cpu = p.stem.split("-")
    f = [json.loads(l) for l in p.read_text().splitlines() if '"footer"' in l][0]
    assert f["engine_rc"] == 0
    core = "P" if int(cpu) < 16 else "E"
    d.setdefault((name, shape, core), []).append(f["nps_engine"])
for k in sorted(d): print(*k, "n", len(d[k]), "median_nps", round(st.median(d[k])), "sum_per_round", round(sum(d[k]) / len({p.stem.split('-')[0] for p in o.glob(f'r*-{k[0]}-{k[1]}-*.jsonl')})))
PY
