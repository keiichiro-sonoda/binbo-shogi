#!/usr/bin/env python3
"""Drive the YaneuraOu build over a list of SFENs, one fresh process per call.

  static : `e` on each position -> list of static evals (integers)
  search : `go <limit>` on each position, waiting for bestmove before the next;
           records bestmove, the last info line's depth/score/nodes/time/nps
Output: JSON on stdout. Debug/stderr of the engine is kept in --log.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path


def start(engine: str, eval_dir: str, threads: int, hash_mb: int, stderr_file: str | None = None):
    err = open(stderr_file, "w") if stderr_file else subprocess.STDOUT
    p = subprocess.Popen([str(Path(engine).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, bufsize=1,
                         cwd=str(Path(engine).resolve().parent))
    send(p, "usi")
    wait_for(p, "usiok")
    for cmd in (f"setoption name Threads value {threads}", f"setoption name USI_Hash value {hash_mb}",
                "setoption name BookFile value no_book", "setoption name USI_OwnBook value false",
                f"setoption name EvalDir value {Path(eval_dir).resolve()}",
                "setoption name FV_SCALE value 16", "setoption name NetworkDelay value 0",
                "setoption name NetworkDelay2 value 0", "setoption name MinimumThinkingTime value 0",
                "isready"):
        send(p, cmd)
    lines = wait_for(p, "readyok")
    bad = [x for x in lines if re.search(r"error|mismatch|failed|No such option", x, re.I)
           and "NetworkDelay" not in x and "MinimumThinkingTime" not in x]
    if bad:
        raise RuntimeError(f"engine load problem: {bad}")
    send(p, "usinewgame")
    return p


def send(p, cmd):
    p.stdin.write(cmd + "\n")
    p.stdin.flush()


def wait_for(p, token):
    lines = []
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited while waiting for {token}; last lines {lines[-5:]}")
        line = line.rstrip("\n")
        lines.append(line)
        if line.split()[:1] == [token] or line.startswith(token):
            return lines


def parse_info(line: str) -> dict:
    t = line.split()
    d = {}
    for key in ("depth", "seldepth", "nodes", "time", "nps"):
        if key in t:
            d[key] = int(t[t.index(key) + 1])
    if "score" in t:
        i = t.index("score")
        d["score"] = f"{t[i + 1]} {t[i + 2]}"
    if " pv " in line:
        d["pv"] = line.split(" pv ", 1)[1]
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["static", "search"])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--sfens", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--go", default="depth 12", help="limit after `go`, e.g. 'depth 14' or 'nodes 2000000'")
    ap.add_argument("--newgame-each", action="store_true", help="usinewgame (clear hash) before each position")
    ap.add_argument("--log", required=True)
    ap.add_argument("--stderr-file", help="keep the engine's stderr here (e.g. BINBO_PROF counters printed at exit)")
    a = ap.parse_args()
    sfens = [s.strip() for s in Path(a.sfens).read_text().splitlines() if s.strip()]
    p = start(a.engine, a.eval_dir, a.threads, a.hash, a.stderr_file)
    log = []
    out = []
    t0 = time.time()
    for s in sfens:
        pos = "position startpos" if s == "startpos" else f"position sfen {s}"
        if a.mode == "static":
            send(p, pos)
            send(p, "e")
            lines = wait_for(p, "eval =")
            log += lines
            out.append(int(re.match(r"eval = (-?\d+)", lines[-1]).group(1)))
        else:
            if a.newgame_each:
                send(p, "usinewgame")
            send(p, pos)
            send(p, f"go {a.go}")
            lines = wait_for(p, "bestmove")
            log += lines
            infos = [parse_info(x) for x in lines if x.startswith("info") and " nodes " in x]
            last = infos[-1] if infos else {}
            out.append({"sfen": s, "bestmove": lines[-1].split()[1], **last})
    send(p, "quit")
    p.wait(timeout=30)
    Path(a.log).write_text("\n".join(log) + "\n")
    json.dump({"mode": a.mode, "eval_dir": a.eval_dir, "threads": a.threads, "go": a.go,
               "wall_s": round(time.time() - t0, 3), "rc": p.returncode, "results": out}, sys.stdout)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
