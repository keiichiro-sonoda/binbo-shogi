#!/usr/bin/env bash
# gate.sh OUT REF_ENGINE CAND_ENGINE EVAL_DIR
# Result-identity gate for a sped-up build against a reference build (same net), on a P-core (CPU 8) and an E-core
# (CPU 17) so that both kernels of the core-type dispatch are covered:
#   1. static eval of 5,000 positions (experiments/nps_perm/engine_run.py static)      -> all values equal
#   2. 24 positions x 300k nodes, 1 thread, Hash 256 (tools/yaneuraou_win/usi_probe.py) -> compare_probe.py COMPARE_OK
#   3. 20 positions at fixed depth 16, usinewgame each, PvInterval 0 (depth_probe.py) -> every pv info line and bestmove equal
# Prints GATE_OK only if everything matches.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
source scripts/env.sh
OUT=$1; REF=$2; CAND=$3; EV=$4
mkdir -p "$OUT"
P=$DATA_ROOT/work/nps_perm; POS24=$DATA_ROOT/work/task312/positions_24.txt
ok=1
for cpu in 8 17; do
  for tag in ref cand; do
    eng=$REF; [ $tag = cand ] && eng=$CAND
    taskset -c $cpu python3 experiments/nps_perm/engine_run.py static --engine "$eng" --eval-dir "$EV" --sfens $P/static5000.sfen --log "$OUT/static_${tag}_$cpu.log" > "$OUT/static_${tag}_$cpu.json" &
    python3 tools/yaneuraou_win/usi_probe.py --engine "$eng" --eval-dir "$EV" --positions "$POS24" --nodes 300000 --threads 1 --hash 256 \
      --cpu $((cpu + 2)) --preset probe --opt PvInterval=0 --out "$OUT/probe_${tag}_$cpu.jsonl" --tag "$tag" > /dev/null &
    wait
  done
  python3 -c 'import json,sys; a,b=(json.load(open(f))["results"] for f in sys.argv[1:]); sys.exit(0 if len(a)==len(b)==5000 and a==b and all(x is not None for x in a) else 1)' \
    "$OUT/static_ref_$cpu.json" "$OUT/static_cand_$cpu.json" && echo "static5000 cpu$cpu same" || { echo "static5000 cpu$cpu DIFF"; ok=0; }
  python3 tools/yaneuraou_win/compare_probe.py "$OUT/probe_ref_$cpu.jsonl" "$OUT/probe_cand_$cpu.jsonl" --table "$OUT/probe_$cpu.tsv" | tail -1 | grep -q COMPARE_OK \
    && echo "probe300k cpu$((cpu + 2)) same" || { echo "probe300k cpu$((cpu + 2)) DIFF"; ok=0; }
done
for tag in ref cand; do
  eng=$REF; [ $tag = cand ] && eng=$CAND
  python3 experiments/engine_speed/depth_probe.py --engine "$eng" --eval-dir "$EV" --sfens $P/search20.sfen --depth 16 --cpu 8 --out "$OUT/depth_$tag.json" > /dev/null
done
python3 - "$OUT" <<'PY' || ok=0
import json, sys
o = sys.argv[1]
a, b = (json.load(open(f"{o}/depth_{t}.json")) for t in ("ref", "cand"))
ra, rb = a["results"], b["results"]
same = a["rc"] == b["rc"] == 0 and len(ra) == len(rb) == 20 and all(x["seq"] for x in ra) and ra == rb
print("depth16 (all info lines, PvInterval 0)", "same" if same else "DIFF", sum(int(x["seq"][-1][3]) for x in ra))
sys.exit(0 if same else 1)
PY
if [ $ok = 1 ]; then echo GATE_OK; else echo GATE_NG; exit 1; fi
