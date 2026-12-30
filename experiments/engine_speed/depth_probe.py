#!/usr/bin/env python3
"""Fixed-depth probe that keeps every PV info line (non-timing fields), for result-identity checks.

depth_probe.py --engine E --eval-dir D --sfens FILE --depth N --cpu C --out OUT.json
One engine process, 1 thread, Hash 256, PvInterval 0, usinewgame before each position. For each position records
bestmove and the sequence of (depth, seldepth, score, nodes, pv) of the info lines that carry a pv.
"""
import argparse, json, os, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True); ap.add_argument("--eval-dir", required=True)
ap.add_argument("--sfens", required=True); ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--cpu", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
pos = [s.strip() for s in open(a.sfens, encoding="utf-8") if s.strip() and not s.startswith("#")]
run_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "run"); os.makedirs(run_dir, exist_ok=True)
p = subprocess.Popen(["taskset", "-c", a.cpu, os.path.abspath(a.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=run_dir)
def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
def until(pred):
    out = []
    for l in p.stdout:
        l = l.rstrip("\n"); out.append(l)
        if pred(l): return out
    raise SystemExit("engine closed")
send("usi"); until(lambda l: l == "usiok")
for k, v in {"Threads": 1, "USI_Hash": 256, "EvalDir": os.path.abspath(a.eval_dir), "USI_OwnBook": "false",
             "BookFile": "no_book", "FV_SCALE": 16, "PvInterval": 0}.items():
    send(f"setoption name {k} value {v}")
send("isready"); until(lambda l: l == "readyok")
res = []
for s in pos:
    send("isready"); until(lambda l: l == "readyok")
    send("usinewgame")
    send("position " + (s if s.startswith(("startpos", "sfen")) else "sfen " + s))
    send(f"go depth {a.depth}")
    lines = until(lambda l: l.startswith("bestmove"))
    seq = []
    for l in lines:
        f = l.split()
        if f[:1] != ["info"] or "pv" not in f: continue
        g = lambda k: f[f.index(k) + 1] if k in f else None
        sc = f.index("score") if "score" in f else None
        score = None
        if sc:   # "cp 27" or "mate 5", plus "lowerbound"/"upperbound" when present
            score = " ".join(f[sc + 1:sc + 3] + [t for t in f[sc + 3:sc + 4] if t in ("lowerbound", "upperbound")])
        seq.append([g("depth"), g("seldepth"), score, g("nodes"), " ".join(f[f.index("pv") + 1:])])
    res.append(dict(position=s, bestmove=lines[-1].split()[1], seq=seq))
send("quit"); p.stdin.close(); rc = p.wait(60)
json.dump(dict(rc=rc, depth=a.depth, results=res), open(a.out, "w"))
print("DEPTH_PROBE_DONE", a.out, "positions", len(res), "rc", rc)
