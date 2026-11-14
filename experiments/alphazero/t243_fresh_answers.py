#!/usr/bin/env python3
"""Task 243: remake type-1 dev answers in the routine frame without carryover (reports/task243_fresh_answers.md).

The author decided on 11/2 that type 1 (eval A - eval B) moves to `--isready-each-game 1` (the hash and history are
cleared before every game, as in real games). Task 240 already replayed WSD and C this way. This plays three more
arms (F204; FD, the smallest |R203 - F204| in Task 216; F208, the one nearest 15 in size) with the same commands plus
the flag, and gives the 10 pairwise answers of the 5 arms in both conditions, all drawn with the same openings.

    python t243_fresh_answers.py preflight
    python t243_fresh_answers.py xeon       play the fresh condition of the three new arms on the Xeon, then import
    python t243_fresh_answers.py decide     first-game gate, then the fresh answers, the carry answers and the shifts
    python t243_fresh_answers.py selftest   the carry arms alone reproduce the ledger; identical data give shift 0
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t240_frame_carryover as t240  # noqa: E402

NEW = ["task205_F204", "task213_FD", "task208_F208"]   # F204; Task 216: smallest |R203 - F204|, and nearest 15
REUSED = [t240.A, t240.B]                            # WSD and C, played fresh in Task 240 (t240fresh_)
ARMS = NEW + REUSED
PAIRS = [("task213_FD", "task205_F204"), ("task208_F208", "task205_F204"), ("task209_WSD", "task205_F204"),
         ("task207_C", "task205_F204"), ("task209_WSD", "task207_C"), ("task213_FD", "task208_F208"),
         ("task213_FD", "task209_WSD"), ("task208_F208", "task209_WSD"), ("task213_FD", "task207_C"),
         ("task208_F208", "task207_C")]
LEDGER = {("task213_FD", "task205_F204"): -0.4, ("task208_F208", "task205_F204"): -13.9,   # docs/known_answers.md
          ("task209_WSD", "task205_F204"): -22.8, ("task207_C", "task205_F204"): -54.4,
          ("task209_WSD", "task207_C"): 31.6}
PREFIX = "t243fresh_"
BOOT, BOOT_SEED = 10000, 20431102


def fresh_chunks(name):
    pre = PREFIX if name in NEW else t240.PREFIX
    return [([*c, "--isready-each-game", "1"], t.with_name(pre + t.name)) for c, t in t240.carry_chunks(name)]


def preflight():
    import xeon_frame
    for n in ARMS:
        carry = [t for _, t in t240.carry_chunks(n)]
        if len(carry) != 48 or not all(t106.complete(t) for t in carry):
            raise SystemExit(f"{n}: the carry condition is not the complete routine frame (48 chunks)")
    for n in REUSED:
        if not all(t106.complete(t) for _, t in fresh_chunks(n)):
            raise SystemExit(f"{n}: Task 240's fresh arm is incomplete")
    names = [t.name for n in NEW for _, t in fresh_chunks(n)]
    if len(set(names)) != 144 or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("fresh chunk names are not 144 unique t243fresh_ names")
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != t240.XEON_BINBO_SHA:
        raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not {t240.XEON_BINBO_SHA[:12]}")
    print(f"T243_PREFLIGHT ok new_chunks=144 games=14400 xeon_binbo={got[:12]}", flush=True)


def pre_import(xeon_frame, cl, tag):   # Task 240's (reviewed there), for t243fresh_ names
    """Before playing: stop if an earlier job of this tag has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T243_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task243_fresh_answers.md 止まったとき)")
    if rc != 0:   # 255 = ssh failed: do not take an unreachable Xeon for one without a leftover job
        raise SystemExit(f"T243_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T243_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    if there:   # only names that exist on the Xeon, so any rsync failure is a real one
        subprocess.run(["rsync", "-a", "--files-from=-", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(there) + "\n", text=True, check=True)
    n = 0
    with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
        for name in there:
            t, got = todo[name], stage / name
            if got.exists() and "status=ok" in got.read_text(encoding="utf-8") and t106.complete(got):
                t.write_bytes(got.read_bytes())
                manifest.write(f"{t.name}\t{xeon_frame.HOST}\tpre_import\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                n += 1
    print(f"T243_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def first_games():
    """The first game of every chunk has nothing to carry over, so it must equal the carry condition's first game."""
    bad = 0
    for n in NEW:
        for (_, tc), (_, tf) in zip(t240.carry_chunks(n), fresh_chunks(n)):
            g = []
            for t in (tc, tf):
                rows = [l.rstrip("\n").split("\t") for l in open(t, encoding="utf-8")]
                rows = [r for r in rows if len(r) == 21 and r[0].isdigit()]
                g.append(tuple(rows[0][i] for i in t240.KEEP))
            bad += g[0] != g[1]
    return bad


def scores(fresh_as_carry=False):
    """Per-opening scores of every arm in both conditions, frame order. fresh_as_carry: the selftest's identical data."""
    m = {}
    for n in ARMS:
        m[("c", n)] = t240.pair_scores(t240.carry_chunks(n))
        m[("f", n)] = m[("c", n)].copy() if fresh_as_carry else t240.pair_scores(fresh_chunks(n))
    if any(len(v) != 2400 for v in m.values()):
        raise SystemExit(f"T243: {sorted({len(v) for v in m.values()})} openings, expected 2400 each")
    return m


def estimate(m):
    """Every arm and both conditions drawn with the same openings. Returns the per-arm Elo against the yardsticks and
    the pairwise answers (point, bootstrap) in both conditions."""
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    point = {k: float(t240.elo(v.mean())) for k, v in m.items()}
    boot = {k: t240.elo(v[idx].mean(axis=1)) for k, v in m.items()}
    res = {"arms": {}, "pairs": {}}
    for n in ARMS:
        d, db = point[("f", n)] - point[("c", n)], boot[("f", n)] - boot[("c", n)]
        res["arms"][n] = dict(carry=point[("c", n)], fresh=point[("f", n)], shift=d, shift_ci=t240.ci(db),
                              fresh_ci=t240.ci(boot[("f", n)]), fresh_sd=float(np.std(boot[("f", n)])))
    for a, b in PAIRS:
        r = {}
        for c in ("c", "f"):
            r[c] = point[(c, a)] - point[(c, b)]
            r[c + "_b"] = boot[(c, a)] - boot[(c, b)]
        res["pairs"][f"{a} - {b}"] = dict(
            carry=r["c"], carry_ci=t240.ci(r["c_b"]), fresh=r["f"], fresh_ci=t240.ci(r["f_b"]),
            fresh_sd=float(np.std(r["f_b"])), carry_sd=float(np.std(r["c_b"])),
            shift=r["f"] - r["c"], shift_ci=t240.ci(r["f_b"] - r["c_b"]), size=size_class(r["c"]))
    return res


def size_class(carry):   # fixed before any fresh game, from the carry answer (reports/task243_fresh_answers.md)
    return "large" if abs(carry) >= 20 else ("close" if abs(carry) < 10 else "middle")


def label(lo, hi):
    return "A_ABOVE" if lo > 0 else ("B_ABOVE" if hi < 0 else "NOT_SHOWN")


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    missing = [t.name for n in ARMS for _, t in fresh_chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T243_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    bad = first_games()
    print(f"T243_FIRST_GAMES mismatches={bad} of 144", flush=True)
    if bad:
        raise SystemExit("T243_FIRST_GAME_FAIL: the fresh condition differs from the carry condition before any carryover")
    res = estimate(scores())
    for n, r in res["arms"].items():
        print(f"T243_ARM {n} carry={r['carry']:+.1f} fresh={r['fresh']:+.1f} shift={r['shift']:+.1f} "
              f"{[round(x, 1) for x in r['shift_ci']]}", flush=True)
    for k, r in res["pairs"].items():
        r["fresh_label"] = label(*r["fresh_ci"])
        r["carry_label"] = label(*r["carry_ci"])
        print(f"T243_PAIR {k} [{r['size']}] fresh={r['fresh']:+.1f} {[round(x, 1) for x in r['fresh_ci']]} "
              f"{r['fresh_label']} carry={r['carry']:+.1f} {r['carry_label']} shift={r['shift']:+.1f} "
              f"{[round(x, 1) for x in r['shift_ci']]}", flush=True)
    (logs / "task243_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def selftest():
    """The carry arms alone reproduce the ledger's answers; identical fresh data give shifts of exactly 0."""
    res = estimate(scores(fresh_as_carry=True))
    for k, r in res["pairs"].items():
        assert r["shift"] == 0 and r["shift_ci"] == [0.0, 0.0], k
        a, b = k.split(" - ")
        want = LEDGER.get((a, b))
        if want is not None:
            assert abs(r["carry"] - want) < 0.15, (k, r["carry"], want)
        print(f"T243_SELFTEST {k} [{r['size']}] carry={r['carry']:+.1f} {[round(x, 1) for x in r['carry_ci']]}"
              + (f" (ledger {want:+.1f})" if want is not None else ""), flush=True)
    print("T243_SELFTEST ok: ledger answers reproduced, identical data -> shift 0", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        import xeon_frame
        cl = [c for n in NEW for c in fresh_chunks(n)]
        pre_import(xeon_frame, cl, "task243")
        xeon_frame.run_remote(NEW, cl, xeon_frame.PARALLEL, "task243")
        print("T243_XEON_DONE", flush=True)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
