#!/usr/bin/env python3
"""Task 240: does a type-1 answer (eval A - eval B in the routine frame) change when the hash and history are cleared
before every game? (reports/task240_frame_carryover.md)

The routine frame (std_frame: 100k nodes against tanuki- 56,000 and AobaNNUE 20,000, sets s280-s282, 100-game
chunks) sends `isready` once per chunk, so the engines carry the transposition table and history over 50 openings.
This replays Task 209's WSD - C (+31.6 [+18.2, +45.1]) with `yane-vs-yane-ex --isready-each-game 1`, the same
commands otherwise, and compares the two conditions opening by opening.

    python t240_frame_carryover.py preflight
    python t240_frame_carryover.py xeon       play the fresh condition of both evals on the Xeon, then import
    python t240_frame_carryover.py decide     first-game gate, then the shift and the answer's sign
    python t240_frame_carryover.py selftest   the paired estimator on synthetic data, and on the carry data alone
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

A, B = "task209_WSD", "task207_C"   # Task 209: WSD - C = +31.6 [+18.2, +45.1] (docs/known_answers.md, dev)
PREFIX = "t240fresh_"
XEON_BINBO_SHA = "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"   # has --isready-each-game
BOOT, BOOT_SEED = 10000, 20401102
KEEP = [0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 20]   # game columns without wall clock and the time-dependent depth averages


def carry_chunks(name):
    import xeon_frame
    return xeon_frame.chunk_list(name, std_frame.SEED_SETS, std_frame.ANCHORS_TASK203, std_frame.FV_DEFAULT)


def fresh_chunks(name):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name)) for c, t in carry_chunks(name)]


def preflight():
    import xeon_frame
    for n in (A, B):
        carry = [t for _, t in carry_chunks(n)]
        if len(carry) != 48 or not all(t106.complete(t) for t in carry):
            raise SystemExit(f"{n}: the carry condition is not the complete routine frame (48 chunks)")
    names = [t.name for n in (A, B) for _, t in fresh_chunks(n)]
    if len(set(names)) != 96 or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("fresh chunk names are not 96 unique t240fresh_ names")
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != XEON_BINBO_SHA:
        raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not {XEON_BINBO_SHA[:12]}")
    print(f"T240_PREFLIGHT ok chunks=96 games=9600 xeon_binbo={got[:12]}", flush=True)


def pre_import(xeon_frame, cl, tag):   # as Task 239's (reviewed there), for t240fresh_ names
    """Before a stage: stop if an earlier job of this stage has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T240_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task240_frame_carryover.md 止まったとき)")
    if rc != 0:   # 255 = ssh failed: do not take an unreachable Xeon for one without a leftover job
        raise SystemExit(f"T240_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name 't240fresh_*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T240_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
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
    print(f"T240_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def pair_scores(chunk_list):
    """Per-opening mean score (both colours) of side a, in frame order (set, anchor, chunk, opening)."""
    out = []
    for _, t in chunk_list:
        rows, bad = t106.combine([t], std_frame.CHUNK)
        if bad:
            raise SystemExit(f"invalid games in {t.name}: {bad[:2]}")
        out.extend(np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1))
    return np.array(out)


def elo(s):
    s = np.clip(s, 1e-9, 1 - 1e-9)
    return 400.0 * np.log10(s / (1 - s))


def estimate(m, idx):
    """m = {arm: per-opening scores}; arms ca, cb (carry), fa, fb (fresh). Point and bootstrap of both answers and
    the shift (fresh - carry), all four arms drawn with the same openings."""
    def f(sel):
        e = {k: elo(v[sel].mean(axis=-1)) for k, v in m.items()}
        return e["ca"] - e["cb"], e["fa"] - e["fb"]
    pc, pf = f(slice(None))
    bc, bf = f(idx)
    return dict(carry=float(pc), fresh=float(pf), shift=float(pf - pc), carry_b=bc, fresh_b=bf, shift_b=bf - bc)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def first_games():
    """The first game of every chunk has nothing to carry over, so it must equal the carry condition's first game."""
    bad = 0
    for n in (A, B):
        for (_, tc), (_, tf) in zip(carry_chunks(n), fresh_chunks(n)):
            g = []
            for t in (tc, tf):
                rows = [l.rstrip("\n").split("\t") for l in open(t, encoding="utf-8")]
                rows = [r for r in rows if len(r) == 21 and r[0].isdigit()]
                g.append(tuple(rows[0][i] for i in KEEP))
            bad += g[0] != g[1]
    return bad


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    missing = [t.name for n in (A, B) for _, t in fresh_chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T240_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    bad = first_games()
    print(f"T240_FIRST_GAMES mismatches={bad} of 96", flush=True)
    if bad:
        raise SystemExit("T240_FIRST_GAME_FAIL: the fresh condition differs from the carry condition before any carryover")
    m = {"ca": pair_scores(carry_chunks(A)), "cb": pair_scores(carry_chunks(B)),
         "fa": pair_scores(fresh_chunks(A)), "fb": pair_scores(fresh_chunks(B))}
    n = len(m["ca"])
    if any(len(v) != n for v in m.values()) or n != 2400:
        raise SystemExit(f"T240: {[len(v) for v in m.values()]} openings, expected 2400 each")
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT, n))
    r = estimate(m, idx)
    res = dict(carry=r["carry"], carry_ci=ci(r["carry_b"]), fresh=r["fresh"], fresh_ci=ci(r["fresh_b"]),
               shift=r["shift"], shift_ci=ci(r["shift_b"]), shift_sd=float(np.std(r["shift_b"])))
    res["shift_label"] = "SHIFT" if not res["shift_ci"][0] <= 0 <= res["shift_ci"][1] else "NO_SHIFT_SEEN"
    lo, hi = res["fresh_ci"]
    res["answer"] = "ANSWER_HOLDS" if lo > 0 else ("ANSWER_FLIPS" if hi < 0 else "ANSWER_LOST")
    corr = {k: float(np.corrcoef(m["c" + k], m["f" + k])[0, 1]) for k in ("a", "b")}
    res["per_opening_corr_carry_fresh"] = corr
    # descriptive (reviewer-stats, before any result): each arm's own shift against the yardsticks, fresh - carry
    for k, name in (("a", A), ("b", B)):
        d, db = elo(m["f" + k].mean()) - elo(m["c" + k].mean()), elo(m["f" + k][idx].mean(axis=1)) - elo(m["c" + k][idx].mean(axis=1))
        res[f"arm_shift_{name}"] = dict(shift=float(d), ci95=ci(db))
        print(f"T240_ARM_SHIFT {name} fresh - carry = {d:+.1f} {ci(db)} (descriptive)", flush=True)
    print(f"T240_RESULT carry={res['carry']:+.1f} {res['carry_ci']} fresh={res['fresh']:+.1f} {res['fresh_ci']} "
          f"shift={res['shift']:+.1f} {res['shift_ci']} {res['shift_label']} {res['answer']} corr={corr}", flush=True)
    (logs / "task240_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def selftest():
    """The carry arms alone reproduce Task 209's +31.6; identical fresh data give a shift of exactly 0; a shifted
    fresh arm is recovered."""
    m = {"ca": pair_scores(carry_chunks(A)), "cb": pair_scores(carry_chunks(B))}
    n = len(m["ca"])
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT, n))
    r = estimate({**m, "fa": m["ca"].copy(), "fb": m["cb"].copy()}, idx)
    assert r["shift"] == 0 and np.all(r["shift_b"] == 0)
    print(f"T240_SELFTEST carry WSD - C = {r['carry']:+.1f} {ci(r['carry_b'])} (Task 209: +31.6 [+18.2, +45.1]); "
          f"identical fresh -> shift 0 ok", flush=True)
    rng = np.random.default_rng(3)
    fa = np.clip(m["ca"] + 0.5 * (rng.random(n) < 0.06), 0, 1)   # about +20 Elo on side a
    r2 = estimate({**m, "fa": fa, "fb": m["cb"].copy()}, idx)
    print(f"T240_SELFTEST shifted fresh WSD: shift={r2['shift']:+.1f} {ci(r2['shift_b'])} sd={np.std(r2['shift_b']):.1f}",
          flush=True)
    assert ci(r2["shift_b"])[0] > 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        import xeon_frame
        cl = fresh_chunks(A) + fresh_chunks(B)
        pre_import(xeon_frame, cl, "task240")
        xeon_frame.run_remote([A, B], cl, xeon_frame.PARALLEL, "task240")
        print("T240_XEON_DONE", flush=True)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
