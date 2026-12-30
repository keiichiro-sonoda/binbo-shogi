#!/usr/bin/env python3
"""Task 224: F512 vs F204 at 4x the judge's depth, at equal nodes and at equal time (reports/task224_deep_equal_time.md).

The X4 frame multiplies every node count of the Task 203b judge by 4 (candidate 400k, tanuki- 224k, AobaNNUE 80k);
the same 3 seed sets, openings and default 1 GiB hash. F204 plays with the judge's YaneuraOu build, F512 with the
wide AVX2 build of Task 198. Each arm is its own Xeon job, in this order (the equal-time nodes need the first two):

    python t224_deep.py judge eqnode    F512 @ 400k               TSVs X4s28N_task219_F512_...
    python t224_deep.py judge base      F204 @ 400k               TSVs X4s28N_task205_F204_...
    python t224_deep.py judge eqtime    F512 @ 400k x r           TSVs X4E<k>s28N_task219_F512_...
    python t224_deep.py decide          verdict on eqtime - base, plus the descriptive comparisons

r = min(r_xeon_X4, 0.785): r_xeon_X4 is F512's median nps over F204's median nps in the X4 equal-node games (same
Xeon load, 20 games at once); 0.785 is Task 222's cap (Task 198, local). Nodes rounded to 1,000.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402

MUL = 4
NODES = MUL * std_frame.NODES
X4 = {a: MUL * n for a, n in std_frame.ANCHORS_TASK203.items()}
PREFIX = "X4"
WIDE, BASE = w.FINISHED, "task205_F204"
R_CAP = w.R_LOCAL_TASK198


def ratio(logs):
    import numpy as np

    path = logs / "task224_ratio.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    def nps(fr):
        return np.array([float(g["cand_avg_nodes"]) / float(g["cand_avg_ms"]) for s in fr for a in fr[s]
                         for g in fr[s][a]])

    wide = nps(w.frames(logs, WIDE, PREFIX, fields=True, which=X4))
    ref = nps(w.frames(logs, BASE, PREFIX, fields=True, which=X4))
    r_xeon = float(np.median(wide) / np.median(ref))
    r = min(r_xeon, R_CAP)
    res = dict(r_xeon_x4=r_xeon, r_cap=R_CAP, r=r, nodes=int(round(NODES * r / 1000.0)) * 1000, games=len(wide))
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def eqtime_prefix(nodes):
    return f"{PREFIX}E{nodes // 1000}k"


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    if cmd == "judge":
        import xeon_frame

        arm = sys.argv[2]
        if arm == "eqnode":
            name, chunks = WIDE, w.chunk_list(WIDE, 1, which=X4, cand_nodes=NODES, prefix_tag=PREFIX)
        elif arm == "base":
            name, chunks = BASE, w.chunk_list(BASE, 1, which=X4, cand_nodes=NODES, prefix_tag=PREFIX, engine=yane)
        elif arm == "eqtime":
            rr = ratio(logs)
            print(f"T224_RATIO r_xeon_x4={rr['r_xeon_x4']:.3f} r={rr['r']:.3f} nodes={rr['nodes']}", flush=True)
            name = WIDE
            chunks = w.chunk_list(WIDE, 1, which=X4, cand_nodes=rr["nodes"], prefix_tag=eqtime_prefix(rr["nodes"]))
        else:
            raise SystemExit(f"unknown arm {arm}")
        xeon_frame.GB_PER_GAME = 2.6
        xeon_frame.run_remote([name], chunks, xeon_frame.PARALLEL, f"task224_{arm}_{name}")
        print(f"T224_JUDGE_DONE {arm}", flush=True)
    elif cmd == "decide":
        rr = ratio(logs)
        base = w.frames(logs, BASE, PREFIX, which=X4)
        res = dict(ratio=rr)
        for label, fr in (("eqtime", w.frames(logs, WIDE, eqtime_prefix(rr["nodes"]), which=X4)),
                          ("eqnode", w.frames(logs, WIDE, PREFIX, which=X4))):
            total, per, _ps, bad = std_frame.delta_sets(fr, base, f"X4 {label}")
            res[label] = dict(pooled=total, per_anchor=per, bad=bad)
            lo, hi = total["ci95"]
            print(f"T224_DELTA {label} F512 - F204 = {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
                  + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
        main_d, node_d = res["eqtime"]["pooled"], res["eqnode"]["pooled"]
        lo, hi = main_d["ci95"]
        res["verdict"] = "HELPS_AT_X4" if lo > 0 else "HURTS_AT_X4" if hi < 0 else "NOT_SHOWN"
        # descriptive: the Elo of a node doubling implied by the speed cost, at X4 and at 1x (Tasks 219 / 222)
        doublings = math.log2(1 / rr["r"])
        res["elo_per_doubling_x4"] = (node_d["delta_elo"] - main_d["delta_elo"]) / doublings
        res["elo_per_doubling_1x"] = (46.9 - (-23.2)) / math.log2(1 / 0.785)
        (logs / "task224_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T224_VERDICT {res['verdict']} (eqtime) elo/doubling X4 {res['elo_per_doubling_x4']:.0f} "
              f"vs 1x {res['elo_per_doubling_1x']:.0f}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
