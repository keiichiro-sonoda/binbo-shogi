#!/usr/bin/env python3
"""Stage 0 summary: per round, time shares from yane-prof's BINBO_PROF counters, corrected for timer cost,
and the plain/prof time ratio (how much the timers slowed the run). Also checks nodes/bestmoves equal plain.

Correction: a scope's cycles include about half of its own timer pair (e/2) and the full pair of every scope
nested inside it. corrected(x) = cycles(x) - calls(x)*e/2 - sum(calls(child)*e for nested children).
Share = corrected / (sum of yane-plain engine time in the same round, converted to cycles).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

CHILD = {"iterative_deepening": ["eval", "eval_no_return", "compute_score", "transform", "accumulator", "refresh", "update",
                                 "sparse_layer", "movepick_next", "tt_probe", "do_move", "undo_move", "mate_1ply", "from_ancestor"],
         "eval": ["compute_score", "transform", "accumulator", "refresh", "update", "sparse_layer", "from_ancestor"],
         "compute_score": ["transform", "accumulator", "refresh", "update", "sparse_layer", "from_ancestor"],
         "transform": ["accumulator", "refresh", "update", "from_ancestor"], "accumulator": ["refresh", "update", "from_ancestor"],
         "eval_no_return": []}


def prof(path: Path):
    d, head = {}, {}
    for line in path.read_text().splitlines():
        t = line.split()
        if t[:1] != ["BINBO_PROF"]:
            continue
        if t[1] == "tsc_ghz":
            head = {"ghz": float(t[2]), "threads": int(t[4]), "e": float(t[6])}
        else:
            d[t[1]] = (int(t[3]), int(t[5]))
    return head, d


def main() -> int:
    out = Path(sys.argv[1])
    PROF = sys.argv[2] if len(sys.argv) > 2 else "yane-prof"
    PLAIN = sys.argv[3] if len(sys.argv) > 3 else "yane-plain"
    rounds = sorted({int(f.name.split("_")[0][1:]) for f in out.glob(f"r*_{PROF}.json")
                     if f.stat().st_size and (out / f.name.replace(PROF, PLAIN)).stat().st_size})  # skip runs in progress
    shares, ratios = {}, []
    for r in rounds:
        pj = json.loads((out / f"r{r}_{PROF}.json").read_text())
        qj = json.loads((out / f"r{r}_{PLAIN}.json").read_text())
        same = [(a["nodes"], a["bestmove"]) for a in pj["results"]] == [(a["nodes"], a["bestmove"]) for a in qj["results"]]
        t_prof = sum(x["time"] for x in pj["results"]) / 1000
        t_plain = sum(x["time"] for x in qj["results"]) / 1000
        ratios.append(t_prof / t_plain)
        head, d = prof(out / f"r{r}_{PROF}.err")
        e = head["e"]
        base = t_plain * head["ghz"] * 1e9
        print(f"round {r}: nodes+moves equal plain: {same}  plain {t_plain:.2f}s prof {t_prof:.2f}s ratio {t_prof / t_plain:.4f}"
              f"  nps plain {sum(x['nodes'] for x in qj['results']) / t_plain:,.0f}  empty timer {e:.1f} cyc")
        for k, (calls, cyc) in d.items():
            corr = cyc - calls * e / 2 - sum(d[c][0] * e for c in CHILD.get(k, []) if c in d)
            shares.setdefault(k, []).append((corr / base, calls / sum(x["nodes"] for x in qj["results"]), corr / max(calls, 1)))
    print(f"\nprof/plain time ratio: median {statistics.median(ratios):.4f}")
    print("\npart\tshare_of_plain_time (median of rounds)\tcalls_per_node\tcycles_per_call (corrected)")
    for k, v in shares.items():
        print(f"{k}\t{statistics.median(x[0] for x in v) * 100:.1f}%\t{statistics.median(x[1] for x in v):.3f}\t{statistics.median(x[2] for x in v):.0f}")
    for f in sorted(x for x in out.glob("t20_*_yane-prof.err") if x.stat().st_size):
        head, d = prof(f)
        j = json.loads(f.with_suffix(".json").read_text())
        idc = d["iterative_deepening"][1]
        nodes = sum(x["nodes"] for x in j["results"])
        print(f"\n{f.name}: threads {head['threads']} nodes {nodes:,}  share of iterative_deepening cycles (raw, uncorrected):")
        print("  " + "  ".join(f"{k} {c / idc * 100:.1f}%" for k, (n, c) in d.items() if k != "iterative_deepening"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
