#!/usr/bin/env python3
"""Task 241: how shallow can the triangle go and still give the 400k slope's direction? (reports/task241_frontier.md)

Task 235's FV, LMRLOG and LMPB (the three whose 400k slope CI excludes 0) get two more stages, 25k and 50k nodes, on
the 500 openings of the 100k stage (same build, eval, seeds, 20-game chunks, carryover inside a chunk as Task 235).
With Task 235's 12.5k, 100k and 400k games, each shallow stage's slope direction is compared with 400k's (Task 239's
direction rule, descriptive) and scored as what a tuner that moves only on a significant shallow slope would do
(RIGHT / WRONG / SILENT); a stage passes only with no WRONG and every point estimate on the 400k side, and the
shallowest stage from which every stage passes is the cost boundary of "tune shallow".
Machines are split by stage, never sharing a chunk: the Xeon plays 25k, this machine plays 50k.

    python t241_frontier.py preflight
    python t241_frontier.py xeon       25k on the Xeon (48 at once), with Task 239's resume guard
    python t241_frontier.py local      50k here (nice 19, CPUs 4-27, T241_LOCAL_PARALLEL, default 24)
    python t241_frontier.py decide     A/A gate (Task 235's), directions per stage, stage labels, the boundary
    python t241_frontier.py selftest
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t235_transfer as t235  # noqa: E402
import t239_more_params as t239  # noqa: E402

PARAMS = ["FV", "LMRLOG", "LMPB"]   # Task 235's 400k answers whose CI excludes 0 (the author has yet to confirm this choice)
NEW = {25000: (500, 20), 50000: (500, 20)}   # nodes: (openings, games per chunk), nested in the 100k openings
XEON_STAGE, LOCAL_STAGE = 25000, 50000
SHALLOW = [12500, 25000, 50000, 100000]
DEEP = 400000
BOOT_SEED = 20411102


def chunks(nodes, which=None):
    """New stages: Task 235's chunk commands at these node counts, named t241_; old stages: Task 235's own files."""
    which = which or PARAMS
    if nodes not in NEW:
        return t235.chunks(nodes, which, aa=False)
    saved = dict(t235.STAGES)
    t235.STAGES[nodes] = NEW[nodes]
    try:
        cl = t235.chunks(nodes, which, aa=False)
    finally:
        t235.STAGES.clear()
        t235.STAGES.update(saved)
    return [(c, t.with_name("t241_" + t.name[len("t235_"):]), k) for c, t, k in cl]


def stages():
    return {**t235.STAGES, **NEW}


def preflight():
    import hashlib
    _repo, data, logs, *_ = std_frame.paths()
    if hashlib.sha256((data / t235.TUNE_BIN).read_bytes()).hexdigest() != t235.TUNE_SHA:
        raise SystemExit("tune binary sha256 differs")
    old = [t for n in t235.STAGES for _, t, _ in chunks(n)]
    if not all(t106.complete(t) for t in old):
        raise SystemExit("Task 235's stages of these parameters are incomplete")
    new = [t.name for n in NEW for _, t, _ in chunks(n)]
    if len(new) != len(set(new)) or not all(x.startswith("t241_") for x in new):
        raise SystemExit("new chunk names are not unique t241_ names")
    lo, hi = t235.S0, t235.S0 + max(o for o, _ in stages().values())
    other = []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and not p.name.startswith(("t235_", "t238_", "t239_", "t241_")) and int(m[1]) < hi and lo < int(m[1]) + max(1, int(m[2]) // 2):
            other.append(p.name)
    if other:
        raise SystemExit(f"openings were played by another task: {other[:3]}")
    games = {n: sum(int(c[c.index("--games") + 1]) for c, _, _ in chunks(n)) for n in NEW}
    print(f"T241_PREFLIGHT ok new chunks={ {n: len(chunks(n)) for n in NEW} } games={games}", flush=True)


def play_xeon():
    import xeon_frame

    xeon_frame.GB_PER_GAME = 0.6   # 64 MB hash on both sides, as Task 235
    cl = [(c, t) for c, t, _ in chunks(XEON_STAGE)]
    pre_import(xeon_frame, cl, f"task241_n{XEON_STAGE}")
    xeon_frame.run_remote([t235.EVAL], cl, 48, f"task241_n{XEON_STAGE}")
    print(f"T241_XEON_DONE n={XEON_STAGE}", flush=True)


def pre_import(xeon_frame, cl, tag):
    """Task 239's guard (reviewed there) for t241_ names; only the name pattern and the message prefix differ."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T241_XEON_JOB_LEFT {job} has no DONE (reports/task239_more_params.md 止まったとき)")
    if rc != 0:
        raise SystemExit(f"T241_XEON_UNREACHABLE rc={rc} while checking {job}")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name 't241_*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T241_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    if there:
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
    print(f"T241_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def play_local(parallel):
    repo, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    failed = []

    def one(item):
        cmd, tsv, _ = item
        if t106.complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["nice", "-n", "19", "taskset", "-c", "4-27", str(binbo), *map(str, cmd)],
                                cwd=repo, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            part.rename(tsv)
            print(f"T241_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T241_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, chunks(LOCAL_STAGE)))
    if failed:
        raise SystemExit(f"{len(failed)} local chunks failed: {failed[:3]}")
    print(f"T241_LOCAL_DONE n={LOCAL_STAGE}", flush=True)


def load_param(p):
    """{n: {pair: per-opening array}} over all five stages, openings ordered by seed and nested."""
    st = stages()
    out, ref = {}, None
    for n in sorted(st, key=lambda n: (-st[n][0], n)):
        cl = [(t, k) for _, t, k in chunks(n, [p])]
        sc = {q: t235.pair_scores([t for t, k in cl if k[1] == q], st[n][1]) for q in t235.PAIRS}
        keys = sorted(sc["pm"])
        if any(sorted(sc[q]) != keys for q in t235.PAIRS) or len(keys) != st[n][0]:
            raise SystemExit(f"{p} n={n}: pairings do not share the same {st[n][0]} openings")
        if ref is not None and ref[:len(keys)] != keys:
            raise SystemExit(f"{p} n={n}: openings are not the first {len(keys)} of the larger stage")
        ref = ref or keys
        out[n] = {q: np.array([sc[q][k] for k in keys]) for q in t235.PAIRS}
    return out


def action(lo, hi):
    """What a tuner that moves only on a significant shallow slope would do, judged by the 400k answer:
    RIGHT = the shallow 95% CI excludes 0 with the sign of the 400k slope; WRONG = it excludes 0 with the other sign
    (whether or not the 400k CI excludes 0, as long as the 400k point estimate has the other sign); SILENT = the
    shallow CI contains 0 (the tuner would not move). Only parameters whose 400k CI excludes 0 are scored."""
    s_lo = 1 if lo["slope_ci"][0] > 0 else (-1 if lo["slope_ci"][1] < 0 else 0)
    if s_lo == 0:
        return "SILENT"
    return "RIGHT" if s_lo == np.sign(hi["slope"]) else "WRONG"


def stage_label(acts, same_sign):
    """Per shallow stage over the three parameters (reviewer-stats, before any result): FAILS if any WRONG or any
    point estimate with the sign opposite to 400k (a SILENT stage pointing the wrong way does not pass); else
    REPRODUCES if all RIGHT; else PARTIAL if any RIGHT; else SILENT."""
    v = list(acts.values())
    if "WRONG" in v or not all(same_sign.values()):
        return "FAILS"
    if all(x == "RIGHT" for x in v):
        return "REPRODUCES"
    return "PARTIAL" if "RIGHT" in v else "SILENT"


def crossing(boot_slopes, nodes):
    """Descriptive: per bootstrap draw, a least-squares line of slope against log(nodes) over the stages, and the
    log of the nodes where it crosses 0 (NaN only when the line is exactly flat; no range is cut, no overflow)."""
    x = np.log(np.array(nodes, dtype=float))
    y = np.stack(boot_slopes, axis=1)                     # (boot, stages)
    xm, ym = x.mean(), y.mean(axis=1, keepdims=True)
    b = ((x - xm) * (y - ym)).sum(axis=1) / ((x - xm) ** 2).sum()
    a = ym[:, 0] - b * xm
    logc = np.full(len(b), np.nan)
    nz = b != 0
    logc[nz] = -a[nz] / b[nz]
    return logc


def boundary(labels):
    """The shallowest stage from which no stage (it and every deeper shallow stage) FAILS; None if 100k fails."""
    best = None
    for n in sorted(labels, reverse=True):
        if labels[n] == "FAILS":
            break
        best = n
    return best


def cost(p_list):
    """Core-seconds per game per stage from the time columns (descriptive; the Xeon and this machine differ)."""
    out = {}
    for n in stages():
        ms, games = 0.0, 0
        for p in p_list:
            for _, t, _ in chunks(n, [p]):
                for line in open(t, encoding="utf-8"):
                    f = line.rstrip("\n").split("\t")
                    if len(f) == 21 and f[0].isdigit():
                        ms += float(f[6]); games += 1
        out[n] = dict(sec_per_game=ms / 1000 / max(games, 1), games=games)
    return out


def decide():
    _repo, data, logs, *_ = std_frame.paths()
    missing = [t.name for n in NEW for _, t, _ in chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T241_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    rng = np.random.default_rng(BOOT_SEED)
    res = {"aa": t235.aa_gate(logs, rng), "params": {}, "stages": {}}   # Task 235's A/A arms (passed 11/2 07:07)
    st = stages()
    draws = t235.strata_draws(sorted({o for o, _ in st.values()}), rng, t235.BOOT)
    dirs = {n: {} for n in SHALLOW}
    signs = {n: {} for n in SHALLOW}
    for p in PARAMS:
        m = load_param(p)
        fits, out, boots = {}, {}, {}
        for n in sorted(st):
            pt, bs = t235.stage_fit(m[n], draws[st[n][0]])
            fits[n] = dict(slope=pt[2], slope_ci=t235.ci(bs[2]), D=pt[0], x=pt[1])
            boots[n] = bs[2]
            out[n] = fits[n]
        if not (fits[DEEP]["slope_ci"][0] > 0 or fits[DEEP]["slope_ci"][1] < 0):
            raise SystemExit(f"{p}: the 400k CI contains 0 with this draw; the parameter is not an answer")
        for n in SHALLOW:
            dirs[n][p] = action(fits[n], fits[DEEP])
            signs[n][p] = not bool(np.sign(fits[n]["slope"]) * np.sign(fits[DEEP]["slope"]) < 0)   # 0 is not opposite
            out[f"action_{n}"] = dirs[n][p]
            out[f"same_sign_{n}"] = signs[n][p]
            out[f"direction_{n}_{DEEP}"] = t239.direction(fits[n], fits[DEEP])   # Task 239's rule, descriptive
        ns = sorted(st)
        lc = crossing([boots[n] for n in ns], ns)
        ok = lc[~np.isnan(lc)]
        q = np.percentile(ok, [2.5, 50, 97.5]) if len(ok) else None
        out["crossing"] = dict(median=float(np.exp(q[1])) if len(ok) else None,
                               ci95=[float(np.exp(min(v, 700.0))) for v in (q[0], q[2])] if len(ok) else None,
                               log10_ci95=[float(v / np.log(10)) for v in (q[0], q[2])] if len(ok) else None,
                               share_defined=float(len(ok) / len(lc)),
                               share_in_1k_10M=float(((ok >= np.log(1e3)) & (ok <= np.log(1e7))).sum() / len(lc)))
        res["params"][p] = out
        print(f"T241_PARAM {p} " + " ".join(f"{n // 1000}k={fits[n]['slope']:+.1f}{[round(v, 1) for v in fits[n]['slope_ci']]}"
                                            for n in sorted(st)) + " | " + " ".join(f"{n // 1000}k:{dirs[n][p]}" for n in SHALLOW),
              flush=True)
    labels = {n: stage_label(dirs[n], signs[n]) for n in SHALLOW}
    res["stages"] = {str(n): dict(actions=dirs[n], same_sign=signs[n], label=labels[n],
                                  silent=sum(v == "SILENT" for v in dirs[n].values())) for n in SHALLOW}
    res["boundary"] = boundary(labels)
    res["cost"] = cost(PARAMS)
    print(f"T241_STAGES {labels} BOUNDARY={res['boundary']}", flush=True)
    for p in PARAMS:
        print(f"T241_CROSSING {p} {res['params'][p]['crossing']} (descriptive)", flush=True)
    print(f"T241_COST { {n: round(v['sec_per_game'], 1) for n, v in res['cost'].items()} } (sec per game, machines differ)",
          flush=True)
    (logs / "task241_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def selftest():
    """Commands of the new stages equal Task 235's but for the node count and the name; labels and boundary rules."""
    for n in NEW:
        mine = chunks(n)
        ref = [x for x in t235.chunks(100000, PARAMS, aa=False)]
        swap = lambda c: [str(x) if str(x) != str(n) else "NODES" for x in c]
        swap_ref = lambda c: [str(x) if str(x) != "100000" else "NODES" for x in c]
        assert len(mine) == len(ref) and all(swap(a[0]) == swap_ref(b[0]) for a, b in zip(mine, ref))
        assert all(t.name.startswith("t241_") and f"_n{n}_" in t.name for _, t, _ in mine)
    assert t235.STAGES == {12500: (1000, 20), 100000: (500, 20), 400000: (250, 20)}   # not left modified
    same = {"a": True, "b": True, "c": True}
    assert stage_label({"a": "RIGHT", "b": "RIGHT", "c": "RIGHT"}, same) == "REPRODUCES"
    assert stage_label({"a": "RIGHT", "b": "SILENT", "c": "RIGHT"}, same) == "PARTIAL"
    assert stage_label({"a": "RIGHT", "b": "WRONG", "c": "RIGHT"}, same) == "FAILS"
    assert stage_label({"a": "SILENT", "b": "SILENT", "c": "SILENT"}, same) == "SILENT"
    assert stage_label({"a": "RIGHT", "b": "SILENT", "c": "RIGHT"}, {**same, "b": False}) == "FAILS"
    cr = crossing([np.full(4, v) for v in (-20.0, 0.0, 20.0)], [10000, 100000, 1000000])
    assert np.allclose(np.exp(cr), 100000)
    far = crossing([np.array([v]) for v in (1.0, 1.0001, 1.0002)], [10000, 100000, 1000000])   # a huge crossing
    flat = crossing([np.array([5.0]) for _ in range(3)], [10000, 100000, 1000000])            # exactly flat
    assert np.isfinite(far[0]) and np.isnan(flat[0])
    hi = {"slope": 30.0, "slope_ci": [10.0, 50.0]}
    zero = {"slope": 0.0, "slope_ci": [-16.0, 16.0]}
    assert action(zero, hi) == "SILENT" and not (np.sign(zero["slope"]) * np.sign(hi["slope"]) < 0)
    hi = {"slope": 30.0, "slope_ci": [10.0, 50.0]}
    assert action({"slope": -2.0, "slope_ci": [-14.0, 10.0]}, hi) == "SILENT"
    assert action({"slope": -25.0, "slope_ci": [-37.0, -14.0]}, hi) == "WRONG"
    assert action({"slope": 27.0, "slope_ci": [11.0, 44.0]}, hi) == "RIGHT"
    assert boundary({12500: "FAILS", 25000: "PARTIAL", 50000: "REPRODUCES", 100000: "PARTIAL"}) == 25000
    assert boundary({12500: "PARTIAL", 25000: "FAILS", 50000: "PARTIAL", 100000: "PARTIAL"}) == 50000
    assert boundary({12500: "FAILS", 25000: "FAILS", 50000: "FAILS", 100000: "FAILS"}) is None
    print(f"T241_SELFTEST ok new chunks={ {n: len(chunks(n)) for n in NEW} }", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        play_xeon()
    elif cmd == "local":
        preflight()
        play_local(int(os.environ.get("T241_LOCAL_PARALLEL", "24")))
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
