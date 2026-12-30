"""summarize_sealed.py (reports/npu_bignet.md 5.8): a match split into two files gives the same MATCH_RESULT as the same
games in one file through match.py --summarize, and every broken input prints SEALED_MERGE_FAIL with no score.
Made-up rows only, a few seconds. usage: python test_summarize_sealed.py -> prints TEST_SUMMARIZE_SEALED ok"""

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = [sys.executable, "-I"]
T = tempfile.mkdtemp()
rng = random.Random(5)


def row(tag, g, a="A_b1000", b="B_b1000"):
    sc = rng.choice([0.0, 0.5, 1.0, 1.0])
    return {"tag": tag, "game": g, "opening": g // 2, "a": a, "b": b, "a_black": g % 2 == 0, "score_a": sc,
            "reason": "max_ply" if sc == 0.5 else "resign", "plies": 100,
            "stat_a": {"nodes": 1900.0 * 50, "sec": 50.0, "max_sec": 0.94},
            "stat_b": {"nodes": 1850.0 * 50, "sec": 50.0, "max_sec": 0.95}}


def write(name, rows, tail="\n"):
    p = os.path.join(T, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + tail)
    return p


def run(*args):
    r = subprocess.run(PY + list(args), capture_output=True, text=True, cwd=T)
    return r.returncode, r.stdout


games = [row("m", g) for g in range(40)]
full = write("full.jsonl", games)
rc, out = run(os.path.join(HERE, "match.py"), "--openings", "unused", "--summarize", full, "--tag", "m", "--games", "40")
assert rc == 0, out
want = out.strip().split(": ", 1)[1]
p1 = write("p1.jsonl", games[:13])                       # stopped after game 12 (the middle of pair 6)
p2 = write("p2.jsonl", random.Random(7).sample([dict(r, tag="m_r1") for r in games[13:]], 27))  # out of order: the tool sorts by game
def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


sha1 = h(p1)
S = os.path.join(HERE, "summarize_sealed.py")


def parts(*ps):   # --part PATH=TAG --sha PATH=<its sha256> for each
    out = []
    for p, t in ps:
        out += ["--part", f"{p}={t}", "--sha", f"{p}={h(p)}"]
    return [S] + out + ["--games", "40", "--tag", "m"]


base = [S, "--part", f"{p1}=m", "--part", f"{p2}=m_r1", "--games", "40", "--tag", "m"]
rc, out = run(*parts((p1, "m"), (p2, "m_r1")))
res = [x for x in out.splitlines() if x.startswith("MATCH_RESULT")]
assert rc == 0 and len(res) == 1 and res[0].split(": ", 1)[1] == want, (out, want)
assert "SEALED_REASONS m time=0 " in out, out
assert "SEALED_PART" in out and out.count("MATCH_RESULT") == 1


def bad(args, mark):
    rc, out = run(*args)
    assert rc == 2 and "SEALED_MERGE_FAIL" in out and mark in out and "MATCH_RESULT" not in out, (out, mark)


bad(base + ["--sha", f"{p1}={'0' * 64}", "--sha", f"{p2}={h(p2)}"], "changed")       # the first part was touched
bad(base + ["--sha", f"{p1}={sha1}"], "every --part needs")                          # the second part not fixed
bad(parts((p1, "m")), "exactly once")           # the second part missing
bad(parts((p1, "m"), (write("p3.jsonl", [dict(games[12], tag="m_r1")]), "m_r1")), "exactly once")                      # a game twice, the rest missing
dup = write("dup.jsonl", [dict(r, tag="m_r1") for r in games[12:]])                    # game 12 in both parts
bad(parts((p1, "m"), (dup, "m_r1")), "exactly once")
bad(parts((p1, "m_r1"), (p2, "m_r1")), "not tag")
cut = write("cut.jsonl", [dict(r, tag="m_r1") for r in games[13:]], tail="")           # ends inside a line
bad(parts((p1, "m"), (cut, "m_r1")), "ends inside")
other = write("other.jsonl", [dict(r, tag="m_r1", b="C_b1000") for r in games[13:]])
bad(parts((p1, "m"), (other, "m_r1")), "more than one pair")
swap = write("swap.jsonl", [dict(r, tag="m_r1", a_black=not r["a_black"]) for r in games[13:]])
bad(parts((p1, "m"), (swap, "m_r1")), "colour")
bad(parts((p1, "m"), (p1, "m")), "twice")
for k, v in (("score_a", 0.7), ("reason", None), ("reason", ""), ("game", "13"), ("a_black", 1),   # code review r1, mid 2
             ("reason", "t1me"), ("score_a", True),                                                 # code review r2, mid
             ("reason", "repetition" if games[13]["score_a"] != 0.5 else "resign")):                # code review r3, mid
    r2 = [dict(r, tag="m_r1") for r in games[13:]]
    if v is None:
        del r2[0][k]
    else:
        r2[0][k] = v
    q = write(f"f_{k}_{v}.jsonl", r2)
    bad(parts((p1, "m"), (q, "m_r1")), "missing or unknown field")
tl = write("tl.jsonl", [dict(r, tag="m_r1", reason="time" if r["game"] == 20 else r["reason"],
                              score_a=1.0 if r["game"] == 20 and r["score_a"] == 0.5 else r["score_a"]) for r in games[13:]])
rc, out = run(*parts((p1, "m"), (tl, "m_r1")))   # a loss on time: the reasons, and no score (4.3)
assert rc == 3 and "SEALED_REASONS m time=1 " in out and "SEALED_TIME_LOSS" in out and "MATCH_RESULT" not in out, out
# run_match_sealed.ps1 refuses a continued part without -NoSummary before it takes the NPU lock (stats review r1, mid 3)
ps1 = open(os.path.join(HERE, "run_match_sealed.ps1"), encoding="ascii").read()
g = ps1.index('if (($First -ne 0) -and (-not $NoSummary)) { "SEALED_REFUSE')
assert g < ps1.index("Enter-NpuLock -WaitMin") and "[switch]$NoSummary" in ps1
# how a stopped part ended (stats review r2, mid): only a stop from outside may continue
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("summarize_sealed", S)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)
u16 = lambda t: t.encode("utf-16-le")  # noqa: E731  (Tee-Object writes UTF-16 into the same log)
assert ss.stop_kind(b"SEALED_LOCK x 1\nGAME 0 done\nGAME 1 done\n") == "external"
assert ss.stop_kind(b"SEALED_LOCK x\n" + u16("GAME 0 done\n")) == "external"
assert ss.stop_kind(b"GAME 0 done\nRuntimeError: k2n16py_b1000: engine exited while waiting for bestmove\n") == "engine"
assert ss.stop_kind(b"GAME 0 done\n" + u16("RuntimeError: x: timeout waiting for readyok\n")) == "engine"
assert ss.stop_kind(b"Traceback (most recent call last):\n") == "engine"
assert ss.stop_kind(b"GAME 0 done\nSEALED_PLAYED x rc=0 2026-12-05 10:00:00\nSEALED_HELD x\n") == "finished"
# code review r3: a runner that ended without a traceback is still a failure, from either log
assert ss.stop_kind(b"GAME 0 done\nSEALED_PLAYED x rc=1 2026-12-05 10:00:00\n") == "engine"
assert ss.stop_kind(b"GAME 0 done\n", b"DETACHED_START pid=1\nSEALED_FAIL x rc=1\nDETACHED_DONE rc=1 t\n") == "engine"
assert ss.stop_kind(b"GAME 0 done\nSEALED_PLAYED x rc=0 t\nSEALED_HELD x\n", b"DETACHED_DONE rc=0 t\n") == "finished"
assert ss.stop_kind(b"GAME 0 done\n", b"DETACHED_START pid=1 t\n") == "external"
rc, out = run(S, "--stop-kind", write("st.log", ["x"]))
assert rc == 0 and out.startswith("SEALED_STOP_KIND ") and out.strip().endswith(" external"), out
# the per-part reading speed (stats review r3, mid 1): the ratio, and no score in the output
rc, out = run(S, "--speed", p1, p2)
assert rc == 0 and out.count("SEALED_SPEED") == 2 and "ratio=1.027" in out and "score" not in out, out
print("TEST_SUMMARIZE_SEALED ok")
