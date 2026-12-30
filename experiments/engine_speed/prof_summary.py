#!/usr/bin/env python3
"""Summarize prof_run.py outputs: share of search time per counter (empty-scope overhead subtracted), per node calls, cycles per call.
prof_summary.py PROF.json [PLAIN.json]  (PLAIN: same engine without counters; checks nodes and moves are identical)"""
import json, sys
p = json.load(open(sys.argv[1]))
if len(sys.argv) > 2:
    q = json.load(open(sys.argv[2]))
    same = all((a["nodes"], a["bestmove"], a["score"]) == (b["nodes"], b["bestmove"], b["score"]) for a, b in zip(p["pos"], q["pos"]))
    print(f"same_as_plain={same} nps_prof={p['nps']} nps_plain={q['nps']} overhead={q['nps']/p['nps']:.4f}")
pr, emp = p["prof"], p["head"]["empty"]
tot = pr["iterative_deepening"]["cycles"]; nodes = p["total_nodes"]
print(f"nodes={nodes} tsc_ghz={p['head']['tsc_ghz']:.3f} empty={emp:.1f}")
order = ["eval", "compute_score", "transform", "accumulator", "update", "update_reset", "ancestor", "cache", "refresh", "transform_out",
         "fc0", "sparse_layer", "net_rest", "q_gen", "q_score", "q_sort", "c_gen", "c_score", "c_sort", "eval_no_return", "movepick_next", "mate_1ply", "do_move", "undo_move", "tt_probe"]
for k in order:
    if k not in pr or not pr[k]["calls"]: continue
    c = pr[k]; net = c["cycles"] - c["calls"] * emp
    print(f"{k:16s} share={100*net/tot:6.2f}%  per_node={c['calls']/nodes:6.3f}  cyc/call={net/c['calls']:8.1f}")
h = pr.get("hist")
if h:
    n = sum(h.values()); m = sum((int(k) * 8 + 4) * v for k, v in h.items()) / n
    print(f"fc0 nnz chunks (of 384) mean~{m:.1f}")
