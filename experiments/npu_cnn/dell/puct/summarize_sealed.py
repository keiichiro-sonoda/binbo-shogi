"""One result for a sealed match that was paused and continued under a second tag (reports/npu_bignet.md 5.8). ASCII only.

A sealed match (run_match_sealed.ps1) writes runs\\<tag>.jsonl. When it is stopped at a game boundary and the rest is
played under a new tag with --first <next game> (run_match_sealed.ps1 -NoSummary), the games are split over two or more
files. This prints the one MATCH_RESULT line for all of them, in the same form as match.py --summarize, and only when:
  - every line of every file is a complete JSON object (a file must end with a newline) with the fields match.py
    writes: game and opening integers, a_black true/false, score_a 0 / 0.5 / 1, a non-empty reason, engine names,
  - each file holds only rows of its own tag,
  - every file still has the sha256 given with --sha (the values written in the committed post-run check),
  - the games over all files are first..first+games-1, each exactly once,
  - every row names the same engines a and b.
It prints SEALED_REASONS (how the games ended; time= is the number of losses on time) first; with one loss on time or
more it prints SEALED_TIME_LOSS instead of MATCH_RESULT and exits 3 (4.3: the match is not used).
Otherwise it prints SEALED_MERGE_FAIL <reason> (no score) and exits 2. Game g always uses opening g // 2 with a black
when g is even (match.py), so a continued part plays the same games as an unbroken run would.

With --stop-kind LOG... it prints how a part ended (see stop_kind). With --speed JSONL... it prints, per part, each
engine's searches per second and slowest move (no score), for the check that the laptop was not in other use (5.8).

usage: python summarize_sealed.py --stop-kind runs\\bn_main.log ..\\bn_main_run.log
       python summarize_sealed.py --speed runs\\bn_main.jsonl runs\\bn_main_r1.jsonl
       python summarize_sealed.py --part runs\\bn_main.jsonl=bn_main --part runs\\bn_main_r1.jsonl=bn_main_r1
           --sha runs\\bn_main.jsonl=<sha256> --sha runs\\bn_main_r1.jsonl=<sha256> --games 400 --first 0 --tag bn_main
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import summary  # noqa: E402  (the same score and interval as match.py --summarize)


# the endings match.py's play() writes (code review of the continuation, round 2: an unknown one is a broken row)
REASONS = {"no_legal_moves", "repetition", "perpetual_check", "max_ply", "time", "resign", "declaration",
           "bad_declaration"}
# the score each ending can give (code review of the continuation, round 3: a row whose score does not fit its
# ending is a broken row). illegal:<move> is a decided game too.
DRAWN = {"repetition", "max_ply"}
# a part that stopped with one of these in its logs stopped by an engine or the runner, not from outside (5.8)
ENGINE_FAIL = ("engine exited", "timeout waiting for", "Traceback", "RuntimeError", "SEALED_FAIL")


def stop_kind(*logs):
    """5.8: how a part of a sealed match stopped, from its logs (the part's runs/<tag>.log and the detach log
    <tag>_run.log: GAME lines and machine marks only, no score). finished: SEALED_PLAYED rc=0 and SEALED_HELD;
    engine: an engine or the runner failed (a failure mark, a non-zero SEALED_PLAYED or DETACHED_DONE);
    external: none of these (stopped from outside: continue only when the stop is in the record)."""
    t = "\n".join(b.replace(b"\0", b"").decode("utf-8", "replace") for b in logs)
    lines = t.splitlines()
    bad_rc = any((x.startswith("SEALED_PLAYED ") and " rc=0 " not in x + " ") or
                 (x.startswith("DETACHED_DONE ") and not x.startswith("DETACHED_DONE rc=0 ")) for x in lines)
    if any(m in t for m in ENGINE_FAIL) or bad_rc:
        return "engine"
    if any(x.startswith("SEALED_PLAYED ") for x in lines) and "SEALED_HELD" in t:
        return "finished"
    return "external"


def speed(rows):
    """5.8: per part, how much each engine read (sum of nodes / sum of seconds) and its slowest move. No score."""
    rate = {}
    for side in ("a", "b"):
        st = [r[f"stat_{side}"] for r in rows]
        sec = sum(x["sec"] for x in st)
        rate[side] = (sum(x["nodes"] for x in st) / sec if sec > 0 else 0.0, max(x["max_sec"] for x in st))
    return rate


def fail(msg):
    print(f"SEALED_MERGE_FAIL {msg} (no result printed)", flush=True)
    sys.exit(2)


def split_eq(s, what):
    if "=" not in s:
        fail(f"{what} needs PATH=VALUE: {s}")
    p, v = s.rsplit("=", 1)
    return p, v


def main():
    if sys.argv[1:2] == ["--stop-kind"]:   # python summarize_sealed.py --stop-kind runs/<tag>.log <tag>_run.log
        print(f"SEALED_STOP_KIND {' '.join(sys.argv[2:])} {stop_kind(*(open(f, 'rb').read() for f in sys.argv[2:]))}",
              flush=True)
        return
    if sys.argv[1:2] == ["--speed"]:   # python summarize_sealed.py --speed runs/<tag>.jsonl ... (no score)
        for f in sys.argv[2:]:
            rows = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
            sp = speed(rows)
            ratio = sp["a"][0] / sp["b"][0] if sp["b"][0] > 0 else float("nan")
            print(f"SEALED_SPEED {f} games={len(rows)} nps_a={sp['a'][0]:.0f} nps_b={sp['b'][0]:.0f} ratio={ratio:.3f} "
                  f"maxsec_a={sp['a'][1]:.3f} maxsec_b={sp['b'][1]:.3f}", flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", action="append", required=True, help="PATH=TAG, one per file, in playing order")
    ap.add_argument("--sha", action="append", default=[], help="PATH=SHA256 for a file that must be unchanged")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--tag", required=True, help="the name printed on the MATCH_RESULT line")
    a = ap.parse_args()
    parts = [split_eq(s, "--part") for s in a.part]
    if len({os.path.abspath(p) for p, _ in parts}) != len(parts):
        fail("a file is given twice")
    want_sha = {os.path.abspath(p): v.lower() for p, v in (split_eq(s, "--sha") for s in a.sha)}
    if set(want_sha) != {os.path.abspath(p) for p, _ in parts}:   # every part fixed by the committed check (code review r1)
        fail("every --part needs exactly one --sha (and no other)")
    rows = []
    for path, tag in parts:
        if not os.path.isfile(path):
            fail(f"missing {path}")
        data = open(path, "rb").read()
        sha = hashlib.sha256(data).hexdigest()
        if os.path.abspath(path) in want_sha and sha != want_sha[os.path.abspath(path)]:
            fail(f"{path} changed (sha256 {sha[:16]})")
        if data and not data.endswith(b"\n"):
            fail(f"{path} ends inside a line")
        n = 0
        for line in data.decode("utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                fail(f"{path} has a line that is not JSON")
            if not isinstance(r, dict) or r.get("tag") != tag:
                fail(f"{path} has a row that is not tag {tag}")
            if not (type(r.get("game")) is int and type(r.get("opening")) is int
                    and type(r.get("a_black")) is bool and type(r.get("score_a")) in (int, float)
                    and r["score_a"] in (0.0, 0.5, 1.0) and isinstance(r.get("reason"), str)
                    and (r["reason"] in REASONS or r["reason"].startswith("illegal:"))
                    and ((r["score_a"] == 0.5) == (r["reason"] in DRAWN))
                    and isinstance(r.get("a"), str) and isinstance(r.get("b"), str)):
                fail(f"{path} has a row with a missing or unknown field")
            rows.append(r)
            n += 1
        print(f"SEALED_PART {path} tag={tag} rows={n} sha256={sha}", flush=True)
    got = sorted(r["game"] for r in rows)
    if got != list(range(a.first, a.first + a.games)):
        fail(f"games are not {a.first}..{a.first + a.games - 1} exactly once (have {len(got)}, distinct {len(set(got))})")
    if len({(r["a"], r["b"]) for r in rows}) != 1:
        fail("the rows name more than one pair of engines")
    if any(r["opening"] != r["game"] // 2 or r["a_black"] != (r["game"] % 2 == 0) for r in rows):
        fail("a row's opening or colour is not the one its game number gives")
    rows.sort(key=lambda r: r["game"])  # the order of an unbroken run: summary()'s bootstrap draws pairs in this order
    reasons = {}
    for r in rows:   # how the games ended, before the score (4.3: a loss on time voids the match)
        k = "illegal" if r["reason"].startswith("illegal:") else r["reason"]
        reasons[k] = reasons.get(k, 0) + 1
    print(f"SEALED_REASONS {a.tag} time={reasons.get('time', 0)} {json.dumps(dict(sorted(reasons.items())))}", flush=True)
    if reasons.get("time", 0):
        print(f"SEALED_TIME_LOSS {a.tag} {reasons['time']} (no result printed; 4.3)", flush=True)
        sys.exit(3)
    print(f"MATCH_RESULT {a.tag} {rows[0]['a']} vs {rows[0]['b']}: {summary(rows, rows[0]['a'])}", flush=True)


if __name__ == "__main__":
    main()
