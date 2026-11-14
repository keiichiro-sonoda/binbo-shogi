#!/usr/bin/env python3
"""Task 203b: midpoint rungs (x sqrt 2) between Task 203's first two rungs, for all three anchors (fixed before
running): tanuki- 56,000, AobaNNUE 20,000, micro 22,000; 208 games each on Task 203's chunk seeds, on the Xeon.
Why: Task 203's x2 steps jumped across the 0.65 target (tanuki 0.738 -> 0.534, AobaNNUE 0.779 -> 0.570, micro
0.815 -> 0.502), and the tanuki- frame at its picked 40k scored 0.75-0.80. Re-pick with the same rule over all rungs,
then play the new reference frame (3 sets) at the picked tanuki-/AobaNNUE budgets."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import xeon_frame  # noqa: E402
from t203_recalibrate import BAND, CAND, GAMES, LADDER, SEEDS, TAG, TARGET  # noqa: E402

MID = {"tanuki": 56_000, "aoba": 20_000, "micro": 22_000}


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cand = data / "eval_dirs" / CAND
    names_of = lambda name, nodes: [logs / f"{TAG}_ladder_{name}{nodes}_c{i:02d}_seed{s}_n{GAMES}.tsv"
                                    for i, s in enumerate(SEEDS)]
    chunks = []
    for name, nodes in MID.items():
        bin_b, eval_b = anchors[name]
        for s, tsv in zip(SEEDS, names_of(name, nodes)):
            chunks.append((["yane-vs-yane-ex", "--a-bin", yane, "--a-eval", cand, "--a-nodes", std_frame.NODES,
                            "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes, "--seed", s, "--games", GAMES,
                            "--opening-plies", "6", "--max-plies", "320"], tsv))
    xeon_frame.run_remote([CAND], chunks, xeon_frame.PARALLEL, f"{TAG}b_ladder")
    ladder, picks, flags, failures = {}, {}, [], []
    for name in LADDER:
        for nodes in sorted(set(LADDER[name]) | {MID[name]}):
            rows, bad = t106.combine(names_of(name, nodes), GAMES)
            ladder[f"{name}@{nodes}"] = {"score": sum(r["score"] for r in rows) / len(rows), "errors": len(bad)}
            print(f"T203B_LADDER {name}@{nodes} score={ladder[f'{name}@{nodes}']['score']:.3f} errors={len(bad)}",
                  flush=True)
        ok = [(n, ladder[f"{name}@{n}"]["score"]) for n in sorted(set(LADDER[name]) | {MID[name]})
              if ladder[f"{name}@{n}"]["errors"] == 0]
        inband = [x for x in ok if BAND[0] <= x[1] <= BAND[1]]
        pool = inband or ok
        if not inband:
            flags.append(f"OUT_OF_BAND_{name}")
        picks[name] = min(pool, key=lambda x: abs(x[1] - TARGET))[0]
        print(f"T203B_PICK {name} nodes={picks[name]}", flush=True)
    which = {k: picks[k] for k in ("tanuki", "aoba")}
    out, bad = xeon_frame.remote_measure_sets(CAND, which=which)
    failures += bad
    frame = {f"{s}/{a}@{which[a]}": sum(r["score"] for r in rows) / len(rows) for s, per in out.items()
             for a, rows in per.items()}
    print(f"T203B_FRAME {CAND} {json.dumps({k: round(v, 4) for k, v in frame.items()})}", flush=True)
    (logs / f"{TAG}b_results.json").write_text(json.dumps({"ladder": ladder, "picks": picks, "frame": frame,
                                                           "flags": flags, "failures": failures}, indent=1),
                                              encoding="utf-8")
    print(f"T203B_DONE picks={picks} flags={flags} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
