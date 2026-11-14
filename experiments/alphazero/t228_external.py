#!/usr/bin/env python3
"""Task 228: measure the zero-knowledge generations against an external engine (measurement only; reports/task228_zero.md).

The author allowed external engines as measuring opponents (10/30). Calibration at 01:30: task228_base_g012 at 10k nodes
scored 0.61 / 0.55 / 0.36 / 0.07 against tanuki- (the 203b yardstick's eval) at 1 / 30 / 300 / 3,000 nodes (40 games
each), so tanuki- at 300 nodes is the main rung and 3,000 the next one. Runs beside t228_zero.py on the trainer's CPUs
(12-15, nice 19): every EVERY-th generation plays GAMES games at each rung, writes logs/task228_external.jsonl, and stops
at the deadline.

    taskset -c 12-15 nice -n 19 python t228_external.py 2026-10-30T10:00
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
from t098_pipeline import load_yane_tsv  # noqa: E402

RUNGS = (3000, 10000)  # 300 until gen 20 (g020 scored 0.75 there); 1000 and 3000 for gens 22-72; from gen 74 (10/30 day
                       # run) 1000 is dropped (g073 scored 0.80 there) and 10000 added (g073 scored 0.045)
EVERY, CHUNKS, CHUNK_GAMES, NODES = 2, 4, 60, 10_000
FIRST = 74             # the generations of the current run only (the older ones were measured at the old rungs)


def play(k, rung, data, logs, repo, binbo, yane, anchors):
    bin_b, eval_b = anchors["tanuki"]
    nm = f"task228_base_g{k:03d}"
    tsvs = [logs / f"task228_ext_{nm}_tanuki{rung}_c{i}.tsv" for i in range(CHUNKS)]
    procs = []
    for i, tsv in enumerate(tsvs):
        handle = open(tsv, "w", encoding="utf-8")
        procs.append((subprocess.Popen(
            [str(c) for c in (binbo, "yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / nm,
                              "--a-opt", "USI_Hash=16", "--a-nodes", NODES, "--b-bin", bin_b, "--b-eval", eval_b,
                              "--b-opt", "USI_Hash=16", "--b-nodes", rung, "--seed", 22_850_000 + 100 * k + i,
                              "--games", CHUNK_GAMES, "--opening-plies", "6", "--max-plies", "320")],
            cwd=repo, stdout=handle, stderr=subprocess.STDOUT), handle))
    for p, handle in procs:
        p.wait()
        handle.close()
    rows = [r for t in tsvs for r in load_yane_tsv(t)]
    n = len(rows)
    s = sum(r["score"] for r in rows) / n
    sd = math.sqrt(sum((r["score"] - s) ** 2 for r in rows) / max(1, n - 1) / n)

    def elo(p):
        p = min(max(p, 0.5 / n), 1 - 0.5 / n)
        return -400 * math.log10(1 / p - 1)

    return dict(gen=k, rung_nodes=rung, games=n, score=s, elo=elo(s), ci95=[elo(s - 1.96 * sd), elo(s + 1.96 * sd)],
                when=datetime.now().isoformat(timespec="seconds"))


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    deadline = datetime.fromisoformat(sys.argv[1]).timestamp()
    out = logs / "task228_external.jsonl"
    done = {(r["gen"], r["rung_nodes"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} \
        if out.exists() else set()
    while time.time() < deadline:
        gens = sorted(int(p.name[-3:]) for p in (data / "eval_dirs").glob("task228_base_g*")
                      if (p / "nn.bin").exists() and (logs / f"{p.name}_0cp.log").exists())
        todo = [(k, r) for k in gens if k >= FIRST and k % EVERY == 0 for r in RUNGS if (k, r) not in done]
        if not todo:
            time.sleep(60)
            continue
        k, rung = todo[-1] if todo[-1][0] == gens[-1] else todo[0]   # the newest generation first
        res = play(k, rung, data, logs, repo, binbo, yane, anchors)
        done.add((k, rung))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        print(f"T228_EXT g{k:03d} vs tanuki@{rung}: score {res['score']:.3f} elo {res['elo']:+.0f} "
              f"[{res['ci95'][0]:+.0f}, {res['ci95'][1]:+.0f}]", flush=True)
    print("T228_EXT_DONE", flush=True)


if __name__ == "__main__":
    main()
