#!/usr/bin/env python3
"""Task 236 worker (stdlib only, runs on the Xeon or here): fixed-node searches of one engine setting on a slice of
positions, one JSON line per search. Threads 1; usinewgame + isready before every search (clears the TT).

    t236_search.py --bin B --eval DIR --opts K=V,K=V --nodes N --hash MB --tasks FILE --start I --end J --out OUT

FILE has one task per line: <task id> <TAB> <sfen> [<TAB> <usi move>]. With a move, the position after that move is
searched (the caller negates the score). Output: {"id", "bestmove", "cp", "mate", "nodes", "depth", "sec"}; cp is the
last reported 'score cp' (None when the last score is a mate, then "mate" holds the signed distance).
A watchdog kills the engine if one USI exchange takes longer than --timeout seconds; then, or if the engine exits
non-zero, the worker exits non-zero and leaves only OUT.part.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time


def main():
    ap = argparse.ArgumentParser()
    for a in ("--bin", "--eval", "--tasks", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--opts", default="")
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args()
    tasks = [l.rstrip("\n").split("\t") for l in open(a.tasks, encoding="utf-8") if l.strip()][a.start:a.end]
    p = subprocess.Popen([a.bin], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         bufsize=1)

    def send(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()

    def wait(tok):
        timer = threading.Timer(a.timeout, p.kill)
        timer.start()
        try:
            out = []
            for line in p.stdout:
                out.append(line.rstrip("\n"))
                if line.startswith(tok):
                    return out
        finally:
            timer.cancel()
        p.kill()
        p.wait()
        sys.exit(f"engine gave no {tok} (EOF or timeout {a.timeout}s)")

    send("usi")
    names = {l.split()[2] for l in wait("usiok") if l.startswith("option name ")}
    opts = {"Threads": "1", "USI_Hash": str(a.hash), "EvalDir": a.eval, "BookFile": "no_book", "USI_OwnBook": "false",
            "NetworkDelay": "0", "NetworkDelay2": "0", "MinimumThinkingTime": "0"}
    extra = dict(kv.split("=", 1) for kv in a.opts.split(",") if kv)
    for k in extra:
        if k not in names:
            p.kill()
            p.wait()
            sys.exit(f"no option {k}")
    for k, v in {**opts, **extra}.items():
        if k in names:
            send(f"setoption name {k} value {v}")
    tmp = a.out + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        for t in tasks:
            send("usinewgame")
            send("isready")
            wait("readyok")
            send(f"position sfen {t[1]}" + (f" moves {t[2]}" if len(t) > 2 and t[2] else ""))
            t0 = time.time()
            send(f"go nodes {a.nodes}")
            cp = mate = nodes = depth = None
            for line in wait("bestmove"):
                w = line.split()
                if w and w[0] == "info" and "score" in w:
                    i = w.index("score")
                    cp, mate = (int(w[i + 2]), None) if w[i + 1] == "cp" else (None, w[i + 2])
                    if "nodes" in w:
                        nodes = int(w[w.index("nodes") + 1])
                    if "depth" in w:
                        depth = int(w[w.index("depth") + 1])
                if w and w[0] == "bestmove":
                    fh.write(json.dumps(dict(id=t[0], bestmove=w[1], cp=cp, mate=mate, nodes=nodes, depth=depth,
                                             sec=round(time.time() - t0, 3))) + "\n")
    send("quit")
    try:
        rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        sys.exit("engine did not quit")
    if rc != 0:
        sys.exit(f"engine exited with {rc}")
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
