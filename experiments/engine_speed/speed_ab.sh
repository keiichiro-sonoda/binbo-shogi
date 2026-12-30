#!/usr/bin/env bash
# speed_ab.sh OUT ROUNDS CPU NODES name=engine:evaldir ...
# Runs every config once per round on one CPU (1 thread, Hash 256, 24 positions x NODES, tools/yaneuraou_win/usi_probe.py),
# order forward on odd rounds and reversed on even rounds. Then prints per-config median nps and, per shape, checks that all
# configs that share an eval dir read exactly the same (compare_probe.py on round 1). Measurement only; load is recorded.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
source scripts/env.sh
OUT=$1; R=$2; CPU=$3; NODES=$4; shift 4
POS=$DATA_ROOT/work/task312/positions_24.txt
mkdir -p "$OUT"; CONF=("$@")
echo "SPEED_AB_START $(date '+%F %T') cpu=$CPU rounds=$R nodes=$NODES load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$OUT/log.txt"
for r in $(seq 1 "$R"); do
  if [ $((r % 2)) = 1 ]; then seq_=("${CONF[@]}"); else seq_=(); for ((i=${#CONF[@]}-1; i>=0; i--)); do seq_+=("${CONF[$i]}"); done; fi
  for c in "${seq_[@]}"; do
    n="${c%%=*}"; rest="${c#*=}"; e="${rest%%:*}"; ev="${rest#*:}"
    python3 tools/yaneuraou_win/usi_probe.py --engine "$e" --eval-dir "$ev" --positions "$POS" --nodes "$NODES" --threads 1 --hash 256 \
      --cpu "$CPU" --preset probe --opt PvInterval=0 --out "$OUT/r$r-$n.jsonl" --tag "r$r-$n" | tail -1 | sed "s/^/$(cut -d' ' -f1 /proc/loadavg) /" >> "$OUT/log.txt"
  done
done
python3 - "$OUT" "${CONF[@]}" <<'PY'
import json, sys, statistics as st, pathlib, subprocess
o = pathlib.Path(sys.argv[1]); conf = [c.split("=", 1) for c in sys.argv[2:]]
res = {}
for n, rest in conf:
    nps = []; 
    for p in sorted(o.glob(f"r*-{n}.jsonl")):
        recs = [json.loads(l) for l in p.read_text().splitlines()]
        f = [x for x in recs if x["kind"] == "footer"][0]
        assert f["engine_rc"] == 0, p
        nps.append(f["nps_engine"])
    res[n] = dict(nps=nps, median=st.median(nps), ev=rest.split(":", 1)[1])
ref = {}
for n, v in res.items():
    ref.setdefault(v["ev"], n)
for n, v in res.items():
    r0 = ref[v["ev"]]
    a = [json.loads(l) for l in (o / f"r1-{r0}.jsonl").read_text().splitlines() if '"pos"' in l]
    b = [json.loads(l) for l in (o / f"r1-{n}.jsonl").read_text().splitlines() if '"pos"' in l]
    key = lambda x: (x["bestmove"], x["nodes"], x["score"], x["depth"], x["info_sha"])
    v["same_as"] = r0; v["same"] = len(a) == len(b) == 24 and all(key(x) == key(y) for x, y in zip(a, b))
base = conf[0][0]
for n, v in res.items():
    rat = [x / y for x, y in zip(v["nps"], res[base]["nps"])]
    v["ratio_vs_first"] = round(st.median(rat), 4); v["ratio_range"] = [round(min(rat), 4), round(max(rat), 4)]
    print(f"{n:28s} median_nps={v['median']:>9.0f} ratio_vs_{base}={v['ratio_vs_first']:.4f} [{v['ratio_range'][0]:.4f},{v['ratio_range'][1]:.4f}] same_as_{v['same_as']}={v['same']}")
(o / "summary.json").write_text(json.dumps(res, indent=1))
PY
echo "SPEED_AB_DONE $(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$OUT/log.txt"
