#!/usr/bin/env python3
"""Run a YaneuraOu build over a position list at fixed nodes (1 thread) and keep its stderr (BINBO_PROF lines).

prof_run.py --engine E --eval-dir D --positions P --nodes N --cpu C --out OUT.json
Writes per-position (bestmove, nodes, score, time) and the parsed BINBO_PROF counters. Measurement only.
"""
import argparse, json, os, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True); ap.add_argument("--eval-dir", required=True)
ap.add_argument("--positions", required=True); ap.add_argument("--nodes", type=int, required=True)
ap.add_argument("--cpu", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--hash", type=int, default=256)
a = ap.parse_args()
pos = [s.strip() for s in open(a.positions, encoding="utf-8") if s.strip() and not s.startswith("#")]
run_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "run"); os.makedirs(run_dir, exist_ok=True)
errp = a.out + ".stderr"
with open(errp, "w") as ef:
    p = subprocess.Popen(["taskset", "-c", a.cpu, os.path.abspath(a.engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=ef, text=True, bufsize=1, cwd=run_dir)
    def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
    def until(pred):
        out = []
        for l in p.stdout:
            l = l.rstrip("\n"); out.append(l)
            if pred(l): return out
        raise SystemExit("engine closed")
    send("usi"); until(lambda l: l == "usiok")
    for k, v in {"Threads": 1, "USI_Hash": a.hash, "EvalDir": os.path.abspath(a.eval_dir), "USI_OwnBook": "false",
                 "BookFile": "no_book", "FV_SCALE": 16, "PvInterval": 0}.items():
        send(f"setoption name {k} value {v}")
    send("isready"); until(lambda l: l == "readyok")
    recs = []; t0 = time.perf_counter()
    for i, s in enumerate(pos):
        send("isready"); until(lambda l: l == "readyok")
        send("usinewgame"); send(f"position {s}"); send(f"go nodes {a.nodes}")
        lines = until(lambda l: l.startswith("bestmove"))
        last = [l for l in lines if l.startswith("info ") and " pv " in l][-1].split()
        g = lambda k: last[last.index(k) + 1] if k in last else None
        recs.append(dict(idx=i, bestmove=lines[-1].split()[1], nodes=int(g("nodes")), time_ms=int(g("time")),
                         score=" ".join(last[last.index("score") + 1:last.index("score") + 3])))
    wall = time.perf_counter() - t0
    send("quit"); p.stdin.close(); rc = p.wait(60)
prof = {}; head = {}
for l in open(errp):
    f = l.split()
    if f[:1] == ["BINBO_PROF"] and len(f) == 6 and f[2] == "calls":
        prof[f[1]] = dict(calls=int(f[3]), cycles=int(f[5]))
    elif f[:2] == ["BINBO_PROF", "tsc_ghz"]:
        head = dict(tsc_ghz=float(f[2]), empty=float(f[6]))
    elif f[:1] == ["BINBO_HIST"]:
        prof.setdefault("hist", {})[f[1]] = int(f[2])
tn = sum(r["nodes"] for r in recs); tm = sum(r["time_ms"] for r in recs)
res = dict(engine=a.engine, eval_dir=a.eval_dir, cpu=a.cpu, nodes=a.nodes, rc=rc, total_nodes=tn, total_ms=tm,
           nps=round(tn * 1000 / tm), wall=round(wall, 2), load=open("/proc/loadavg").read().split()[:3], head=head, prof=prof, pos=recs)
json.dump(res, open(a.out, "w"), indent=1)
print("PROF_RUN_DONE", a.out, "nps", res["nps"], "rc", rc)
