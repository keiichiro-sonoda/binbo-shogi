#!/usr/bin/env python3
"""Summarize speed.sh output: per round and arm, nps = sum(nodes) / sum(time) over positions
(engine's own last info line per position); ratio of each arm to `orig` within the same round."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main() -> int:
    d = Path(sys.argv[1])
    ref = sys.argv[2] if len(sys.argv) > 2 else "orig"  # arm the others are compared with
    rows = {}
    for f in sorted(d.glob("r*_*.json")):
        r, arm = f.stem.split("_", 1)
        if f.stat().st_size == 0:  # run in progress
            continue
        j = json.loads(f.read_text())
        res = j["results"]
        rows.setdefault(int(r[1:]), {})[arm] = {
            "nodes": sum(x["nodes"] for x in res), "ms": sum(x["time"] for x in res),
            "moves": [x["bestmove"] for x in res], "node_list": [x["nodes"] for x in res], "rc": j["rc"]}
    arms = sorted({a for v in rows.values() for a in v})
    print("round\t" + "\t".join(f"{a}_nps" for a in arms) + "\t" + "\t".join(f"{a}/{ref}" for a in arms if a != ref))
    ratios = {a: [] for a in arms if a != ref}
    nps = {a: [] for a in arms}
    for r in sorted(rows):
        v = rows[r]
        if ref not in v or len(v) != len(arms):
            continue
        line = [str(r)]
        for a in arms:
            x = v[a]["nodes"] / v[a]["ms"] * 1000
            nps[a].append(x)
            line.append(f"{x:,.0f}")
        for a in ratios:
            q = (v[a]["nodes"] / v[a]["ms"]) / (v[ref]["nodes"] / v[ref]["ms"])
            ratios[a].append(q)
            line.append(f"{q:.4f}")
        print("\t".join(line))
    print()
    for a in arms:
        print(f"{a}: median nps {statistics.median(nps[a]):,.0f}  min {min(nps[a]):,.0f}  max {max(nps[a]):,.0f}")
    for a, q in ratios.items():
        print(f"{a}/{ref}: median {statistics.median(q):.4f}  mean {statistics.mean(q):.4f}  "
              f"min {min(q):.4f}  max {max(q):.4f}  n {len(q)}  above 1: {sum(x > 1 for x in q)}")
    # determinism check (meaningful for 1 thread only)
    same = all(rows[r][a]["node_list"] == rows[r][ref]["node_list"] and rows[r][a]["moves"] == rows[r][ref]["moves"]
               for r in rows for a in rows[r])
    print("all arms same nodes and bestmoves per position in every round:", same)
    print("rc all zero:", all(rows[r][a]["rc"] == 0 for r in rows for a in rows[r]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
