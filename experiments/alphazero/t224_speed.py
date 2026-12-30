#!/usr/bin/env python3
"""Task 224, separate record: F512 / F204 search speed under the tournament settings on the 14700KF.

Production fast builds (F204: engines/yaneuraou_fast/YaneuraOu-avxvnni-pgo, F512: engines/yaneuraou_wide/
wide-avxvnni-pgo), Threads 28, USI_Hash 8192, no book, YaneuraOu's `bench ... movetime` over midgame positions taken
from the 10/29 floodgate games of binbo_t205 (plies 20, 40, ..., 100; first 40). The two engines alternate A B B A
per pair of rounds so slow drift in the background load hits both; the load average is recorded before every run.

Run it only when nothing heavy runs locally: no training (the trainer sits on CPUs 12-15), and the
CPU-pinning helper pin_trainer.sh (not published) stopped (it would move the YaneuraOu-named build to the E-cores at nice 19 but not the wide one). The script refuses
to start otherwise.

    python t224_speed.py [rounds=4] [movetime_ms=2000]
"""

from __future__ import annotations

import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402

ENGINES = {"F204": ("engines/yaneuraou_fast/YaneuraOu-avxvnni-pgo", "eval_dirs/task205_F204"),
           "F512": ("engines/yaneuraou_wide/wide-avxvnni-pgo", "eval_dirs/task219_F512")}
RECORDS = "denryusen/floodgate/t205_20261029/me/records/*.csa"
PLIES = (20, 40, 60, 80, 100)
N_POS = 40


def positions(data, out):
    import cshogi

    sfens = []
    for path in sorted(glob.glob(str(data / RECORDS))):
        parser = cshogi.Parser.parse_file(path)[0]
        board = cshogi.Board(parser.sfen)
        for ply, move in enumerate(parser.moves, 1):
            board.push(move)
            if ply in PLIES and not board.is_game_over():
                sfens.append(board.sfen())
    sfens = sfens[:N_POS]
    out.write_text("\n".join(sfens) + "\n", encoding="utf-8")
    return len(sfens)


def busy():
    procs = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    return [p for p in procs if ("trainer.train_nnue" in p or "pin_trainer.sh" in p) and "ps -eo" not in p]


def bench(data, label, posfile, movetime, log):
    eng, ev = ENGINES[label]
    cmds = ["usi", f"setoption name EvalDir value {data / ev}", "setoption name BookFile value no_book",
            "setoption name NetworkDelay value 0", "setoption name NetworkDelay2 value 0", "isready",
            f"bench 8192 28 {movetime} {posfile} movetime", "quit"]
    load = os.getloadavg()[0]
    t0 = time.time()
    out = subprocess.run([str(data / eng)], input="\n".join(cmds) + "\n", stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, cwd=str((data / eng).parent)).stdout   # summary on stderr
    wall = time.time() - t0
    log.write_text(out, encoding="utf-8")
    nodes = int(re.search(r"Nodes searched\s*:\s*(\d+)", out)[1])
    nps = int(re.search(r"Nodes/second\s*:\s*(\d+)", out)[1])
    return dict(label=label, nps=nps, nodes=nodes, wall_s=round(wall, 1), load1=round(load, 2), log=str(log))


def main():
    repo, data, logs, *_ = std_frame.paths()
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    movetime = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    if busy():
        raise SystemExit(f"something heavy is running locally, stop it first: {busy()}")
    work = data / "work/task224/speed"
    work.mkdir(parents=True, exist_ok=True)
    posfile = work / "positions.sfen"
    n = positions(data, posfile)
    runs = []
    for r in range(rounds):
        order = ("F204", "F512") if r % 2 == 0 else ("F512", "F204")
        for label in order:
            res = bench(data, label, posfile, movetime, work / f"r{r}_{label}.log")
            res["round"] = r
            runs.append(res)
            print(f"T224_SPEED round {r} {label} nps={res['nps']} load1={res['load1']} wall={res['wall_s']}s",
                  flush=True)
    ratios = []
    for r in range(rounds):
        by = {x["label"]: x["nps"] for x in runs if x["round"] == r}
        ratios.append(by["F512"] / by["F204"])
    summary = dict(threads=28, hash_mb=8192, movetime_ms=movetime, positions=n, rounds=rounds,
                   ratio_median=statistics.median(ratios), ratio_min=min(ratios), ratio_max=max(ratios),
                   ratios=ratios, runs=runs, when=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (logs / "task224_speed.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"T224_SPEED_RATIO median={summary['ratio_median']:.3f} [{summary['ratio_min']:.3f}, "
          f"{summary['ratio_max']:.3f}] ({rounds} rounds, {n} positions, {movetime} ms)", flush=True)


if __name__ == "__main__":
    main()
