#!/usr/bin/env python3
"""Task 216: a cheap judgment checked against the full one (reports/task216_fast_judge.md).

The full judgment (std_frame: candidate @100k vs tanuki- @56k / AobaNNUE @20k, default hash, 3 sets = 4,800 games,
~1.5 h of the Xeon per model) is the bottleneck of every experiment. Here every model that already has the full Task
203b frames plays the same 3 sets (same openings, same colours, same anchors) with every node count divided by DIV
and USI_Hash 64 MB on both sides, so ~48 games fit in the Xeon's memory at once instead of 20. TSVs are prefixed
`L{DIV}{set}` and never mix with the full frames. The comparison with the full frames is `t216_analyze.py`.

    python t216_lowfi.py [--div 8] [--parallel 48] [MODEL ...]     (default: every model with full 203b frames)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import xeon_frame  # noqa: E402

HASH_MB = 64
FV = {"task206_BU": 11}   # Task 206: BulletOu's net is judged at FV_SCALE 11


def full_models(logs):
    """Models whose full 203b frames are complete (all 3 sets x 2 anchors x 8 chunks); name -> (eval, fv)."""
    out = {}
    for p in sorted(logs.glob("s280_*_tanuki56000_c00_*")):
        stem = p.name[len("s280_"):].split("_tanuki56000")[0]
        name, fv = (stem[:-5], int(stem[-2:])) if stem.endswith(("_fv11",)) else (stem, std_frame.FV_DEFAULT)
        tsvs = [t for s, seeds in std_frame.SEED_SETS.items() for a, n in std_frame.ANCHORS_TASK203.items()
                for t in std_frame.tsv_names(logs, name, a, fv, seeds, s, n)]
        if all(t106.complete(t) for t in tsvs):
            out[stem] = (name, fv)
    return out


def chunk_list(name, fv, div, sets=None):
    """(command, local tsv) pairs: std_frame's command with nodes / div and a small hash on both sides."""
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    sets = sets or std_frame.SEED_SETS
    fv_opt = [] if fv == std_frame.FV_DEFAULT else ["--a-opt", f"FV_SCALE={fv}"]
    out = []
    for set_name, seeds in sets.items():
        for anchor, nodes in std_frame.ANCHORS_TASK203.items():
            bin_b, eval_b = anchors[anchor]
            prefix = f"L{div}{set_name}"
            for s, tsv in zip(seeds, std_frame.tsv_names(logs, name, anchor, fv, seeds, prefix, nodes // div)):
                cmd = ["yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / name, *fv_opt,
                       "--a-opt", f"USI_Hash={HASH_MB}", "--a-nodes", std_frame.NODES // div,
                       "--b-bin", bin_b, "--b-eval", eval_b, "--b-opt", f"USI_Hash={HASH_MB}", "--b-nodes",
                       nodes // div, "--seed", s, "--games", std_frame.CHUNK, "--opening-plies", "6",
                       "--max-plies", "320"]
                out.append((cmd, tsv))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--div", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=48)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    _repo, _data, logs, *_ = std_frame.paths()
    known = full_models(logs)
    stems = args.models or list(known)
    todo = {s: known.get(s, (s, FV.get(s, std_frame.FV_DEFAULT))) for s in stems}
    xeon_frame.GB_PER_GAME = 0.6   # two engines with a 64 MB hash and a ~64 MB net each (checked on the Xeon)
    chunks = [c for name, fv in todo.values() for c in chunk_list(name, fv, args.div)]
    print(f"T216_LOWFI div={args.div} models={len(todo)} chunks={len(chunks)} parallel={args.parallel}", flush=True)
    xeon_frame.run_remote(sorted({n for n, _ in todo.values()}), chunks, args.parallel,
                          args.tag or f"t216_L{args.div}_{len(todo)}m")
    print("T216_LOWFI_DONE", flush=True)


if __name__ == "__main__":
    main()
