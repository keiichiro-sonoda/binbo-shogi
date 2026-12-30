#!/usr/bin/env python3
"""Reference point for the strength map (a chart not in the public repository): the adopted eval F204 at the zero run's own budget (10k nodes) against
tanuki- on the day final's openings (the seed bases of the Task 228 day final). -> logs/task228_ref_f204.jsonl

    python t228_ref_f204.py 10000:22990000      tanuki- nodes : first seed (24 chunks x 50 games = 1,200 games)

Run on 10/30 19:20 (CPU 0-11, 16-27, nice 19): F204 @10k - tanuki- @10k = -46 [-66, -27].
"""
import json, math, os, subprocess, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import std_frame  # noqa: E402
from t098_pipeline import load_yane_tsv  # noqa: E402

repo, data, logs, binbo, yane, anchors = std_frame.paths()
env = dict(os.environ, PYTHONPATH=str(repo))
out = logs / "task228_ref_f204.jsonl"
tb, te = anchors["tanuki"]
A = "task205_F204"


def play(b_nodes, seed0, chunks=24, per=50):
    label = f"tanuki@{b_nodes}"
    tsvs = [logs / f"task228_ref_{A}_vs_{label}_c{i:02d}.tsv" for i in range(chunks)]
    procs = []
    for i, tsv in enumerate(tsvs):
        h = open(tsv, "w", encoding="utf-8")
        procs.append((subprocess.Popen([str(c) for c in (
            binbo, "yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / A, "--a-opt", "USI_Hash=16",
            "--a-nodes", 10000, "--b-bin", tb, "--b-eval", te, "--b-opt", "USI_Hash=16", "--b-nodes", b_nodes,
            "--seed", seed0 + i, "--games", per, "--opening-plies", "6", "--max-plies", "320")],
            cwd=repo, env=env, stdout=h, stderr=subprocess.STDOUT), h))
    for p, h in procs:
        if p.wait() != 0:
            raise RuntimeError(f"match failed: {h.name}")
        h.close()
    rows = [r for t in tsvs for r in load_yane_tsv(t)]
    n = len(rows)
    s = sum(r["score"] for r in rows) / n
    sd = math.sqrt(sum((r["score"] - s) ** 2 for r in rows) / max(1, n - 1) / n)
    elo = lambda p: -400 * math.log10(1 / min(max(p, 0.5 / n), 1 - 0.5 / n) - 1)
    res = dict(a=A, a_nodes=10000, b=label, games=n, score=s, elo=elo(s), ci95=[elo(s - 1.96 * sd), elo(s + 1.96 * sd)],
               when=datetime.now().isoformat(timespec="seconds"))
    print(f"T228_REF {A}@10000 vs {label}: n={n} score {s:.3f} elo {res['elo']:+.0f} [{res['ci95'][0]:+.0f}, {res['ci95'][1]:+.0f}]", flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")


for b_nodes, seed0 in [(int(x.split(":")[0]), int(x.split(":")[1])) for x in sys.argv[1:]]:
    play(b_nodes, seed0)
