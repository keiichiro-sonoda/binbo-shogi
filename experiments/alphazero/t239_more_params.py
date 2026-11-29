#!/usr/bin/env python3
"""Task 239: Task 235's triangle on three more search constants; does the 100k slope's direction hold at 400k?
(reports/task239_more_params.md)

Same build, eval, openings (seeds 20350000..), stages, chunks (20 games, carryover inside a chunk as Task 235), estimator
and verdict rule as Task 235; only the parameters differ. The A/A arms are Task 235's (identical settings and openings,
so a replay would give the same games). Machines are split by parameter, never sharing a chunk:
    Xeon   12.5k and 100k of all three, then 400k of LMRBASE
    local  400k of QFLMR and QSFUT (nice 19, CPUs 4-27)

    python t239_more_params.py preflight
    python t239_more_params.py xeon            12.5k, 100k (all), then 400k LMRBASE on the Xeon (48 at once)
    python t239_more_params.py local           400k QFLMR, QSFUT here (T239_LOCAL_PARALLEL, default 24)
    python t239_more_params.py decide          A/A gate (Task 235's), estimates, verdicts 100k -> 400k (primary),
                                               12.5k -> 100k and 12.5k -> 400k
    python t239_more_params.py decide --dry    the same code on Task 235's parameters (checks the code only)
    python t239_more_params.py selftest
"""

from __future__ import annotations

import hashlib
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

# Constants used by neither Task 235 (FV, LMR log, LMP, ttPv) nor the reserved holdout (RFP, razoring, null move) nor
# ProbCut (whose place in the holdout the author has yet to confirm); steps x2 / /2 around the default. LMRBASE shares
# LMR's reduction() with LMRLOG, so it does not count alone toward H10 (reviewer-stats, 11/2).
PARAMS = {"QFLMR": ("tQfLmr", (60, 120, 240)),        # quiet-move futility margin per LMR depth
          "QSFUT": ("tQsFut", (164, 328, 656)),       # qsearch futility margin
          "LMRBASE": ("tLmrBase", (567, 1133, 2266))}  # LMR reduction offset (1024 = one ply)
STAGES = t235.STAGES
# 11/2 15:32: LMRBASE's 400k moved here from the Xeon (the Xeon rebooted ~14:01 and its queue fell behind; fixed nodes
# and one thread replay identically across machines, Tasks 238/239); the Xeon now plays only 12.5k and 100k
XEON_400K = []
LOCAL_400K = ["QFLMR", "QSFUT", "LMRBASE"]
BOOT_SEED = 20391102
PRIMARY = (100000, 400000)
INDEPENDENT = ["QFLMR", "QSFUT"]   # LMRBASE is in the same reduction() as Task 235's LMRLOG
SECONDARY = [(12500, 100000), (12500, 400000)]


def chunks(nodes, which=None):
    """Task 235's chunks for these parameters, named t239_; [(cmd, tsv, key)]."""
    saved = t235.PARAMS
    t235.PARAMS = PARAMS
    try:
        cl = t235.chunks(nodes, which, aa=False)
    finally:
        t235.PARAMS = saved
    return [(c, t.with_name("t239_" + t.name[len("t235_"):]), k) for c, t, k in cl]


def preflight():
    _repo, data, logs, *_ = std_frame.paths()
    b = data / t235.TUNE_BIN
    if hashlib.sha256(b.read_bytes()).hexdigest() != t235.TUNE_SHA:
        raise SystemExit("tune binary sha256 differs")
    r = subprocess.run([str(b)], input="usi\nquit\n", text=True, capture_output=True, timeout=60)
    opts = {}
    for line in r.stdout.splitlines():
        m = re.match(r"option name (\S+) type spin default (-?\d+) min (-?\d+) max (-?\d+)", line)
        if m:
            opts[m[1]] = tuple(int(v) for v in m.groups()[1:])
    for opt, vals in PARAMS.values():
        if opt not in opts:
            raise SystemExit(f"tune binary lacks {opt}")
        d, lo, hi = opts[opt]
        if vals[1] != d or not all(lo <= v <= hi for v in vals):
            raise SystemExit(f"{opt}: default {d}, range [{lo}, {hi}], values {vals}")
    allc = [c for n in STAGES for c in chunks(n)]
    names = [t.name for _, t, _ in allc]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate TSV names")
    if set(XEON_400K) | set(LOCAL_400K) != set(PARAMS) or set(XEON_400K) & set(LOCAL_400K):
        raise SystemExit("the 400k split must cover each parameter once")
    lo, hi = t235.S0, t235.S0 + max(STAGES[n][0] for n in STAGES)
    other = []   # the dev openings of Tasks 235, 238 and 241 (241 reuses them on purpose); nothing else may use them
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and not p.name.startswith(("t235_", "t238_", "t239_", "t241_")) and int(m[1]) < hi and lo < int(m[1]) + max(1, int(m[2]) // 2):
            other.append(p.name)
    if other:
        raise SystemExit(f"openings were played by another task: {other[:3]}")
    games = {n: sum(int(c[c.index("--games") + 1]) for c, _, _ in chunks(n)) for n in STAGES}
    print(f"T239_PREFLIGHT ok chunks={ {n: len(chunks(n)) for n in STAGES} } games={games} "
          f"opts={ {o: opts[o] for o, _ in PARAMS.values()} }", flush=True)


def pre_import(xeon_frame, cl, tag):
    """Before a stage: stop if an earlier job of this stage has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T239_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task239_more_params.md 止まったとき)")
    if rc != 0:   # 255 = ssh failed: do not take an unreachable Xeon for one without a leftover job
        raise SystemExit(f"T239_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name 't239_*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T239_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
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
    print(f"T239_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def play_xeon():
    import xeon_frame

    xeon_frame.GB_PER_GAME = 0.6   # 64 MB hash on both sides, as Task 235
    for n, which in [(12500, None), (100000, None), (400000, XEON_400K)]:
        if which is not None and not which:   # chunks(n, []) would mean every parameter
            continue
        cl = [(c, t) for c, t, _ in chunks(n, which)]
        pre_import(xeon_frame, cl, f"task239_n{n}")
        xeon_frame.run_remote([t235.EVAL], cl, 48, f"task239_n{n}")
        print(f"T239_XEON_DONE n={n}", flush=True)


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
            print(f"T239_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T239_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, chunks(400000, LOCAL_400K)))
    if failed:
        raise SystemExit(f"{len(failed)} local chunks failed: {failed[:3]}")
    print("T239_LOCAL_DONE n=400000", flush=True)


def load_param(p):
    """{n: {pair: per-opening array}}, openings ordered by seed and nested across stages (as Task 235)."""
    out, ref = {}, None
    for n in sorted(STAGES, key=lambda n: -STAGES[n][0]):
        cl = [(t, k) for _, t, k in chunks(n, [p])]
        sc = {q: t235.pair_scores([t for t, k in cl if k[1] == q], STAGES[n][1]) for q in t235.PAIRS}
        keys = sorted(sc["pm"])
        if any(sorted(sc[q]) != keys for q in t235.PAIRS) or len(keys) != STAGES[n][0]:
            raise SystemExit(f"{p} n={n}: pairings do not share the same {STAGES[n][0]} openings")
        if ref is not None and ref[:len(keys)] != keys:
            raise SystemExit(f"{p} n={n}: openings are not the first {len(keys)} of the larger stage")
        ref = ref or keys
        out[n] = {q: np.array([sc[q][k] for k in keys]) for q in t235.PAIRS}
    return out


def direction(lo, hi):
    """The direction of the slope only (reviewer-stats, 11/2, before any result): SAME / REVERSES when both 95% CIs
    exclude 0; CONFLICT when one stage's CI excludes 0 and the other's point estimate has the opposite sign; else
    UNCLEAR."""
    sig = lambda st: 1 if st["slope_ci"][0] > 0 else (-1 if st["slope_ci"][1] < 0 else 0)
    a, b = sig(lo), sig(hi)
    if a and b:
        return "SAME" if a == b else "REVERSES"
    if (a and np.sign(hi["slope"]) == -a) or (b and np.sign(lo["slope"]) == -b):
        return "CONFLICT"
    return "UNCLEAR"


def h10(dirs):
    """NOT_SUPPORTED if any REVERSES; else MIXED if any CONFLICT; else SUPPORTED_DEV if QFLMR or QSFUT is SAME
    (LMRBASE shares reduction() with Task 235's LMRLOG, from which H10 was formed); else UNDECIDED."""
    v = list(dirs.values())
    if "REVERSES" in v:
        return "NOT_SUPPORTED"
    if "CONFLICT" in v:
        return "MIXED"
    if any(dirs.get(p) == "SAME" for p in INDEPENDENT):
        return "SUPPORTED_DEV"
    return "UNDECIDED (SAME only in LMR)" if "SAME" in v else "UNDECIDED"


def recall(res, params):
    """Of the parameters whose 400k slope CI excludes 0: how many the 100k slope got right / left open / got wrong."""
    out = {"same": [], "open": [], "opposite": []}
    for p in params:
        lo, hi = res["params"][p][100000], res["params"][p][400000]
        if hi["slope_ci"][0] > 0 or hi["slope_ci"][1] < 0:
            s_hi = 1 if hi["slope_ci"][0] > 0 else -1
            s_lo = 1 if lo["slope_ci"][0] > 0 else (-1 if lo["slope_ci"][1] < 0 else 0)
            out["same" if s_lo == s_hi else "open" if s_lo == 0 else "opposite"].append(p)
    return out


def decide(dry=False):
    _repo, data, logs, *_ = std_frame.paths()
    missing = [t.name for n in STAGES for _, t, _ in chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T239_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    rng = np.random.default_rng(BOOT_SEED)
    res = {"aa": t235.aa_gate(logs, rng), "params": {}}   # Task 235's A/A arms (passed 11/2 07:07)
    draws = t235.strata_draws([STAGES[n][0] for n in STAGES], rng, t235.BOOT)
    n400 = STAGES[400000][0]
    for p in PARAMS:
        m = load_param(p)
        st, out = {}, {}
        for n in sorted(STAGES):
            pt, bs = t235.stage_fit(m[n], draws[STAGES[n][0]])
            st[n] = (pt, bs)
            out[n] = dict(D=pt[0], D_ci=t235.ci(bs[0]), x=pt[1], x_ci=t235.ci(bs[1]), slope=pt[2],
                          slope_ci=t235.ci(bs[2]), pairs={q: float(t235.elo(m[n][q].mean())) for q in t235.PAIRS})
            print(f"T239_STAGE {p} n={n} D={pt[0]:+.1f} {t235.ci(bs[0])} x*={pt[1]:+.2f} {t235.ci(bs[1])} "
                  f"slope={pt[2]:+.1f} {t235.ci(bs[2])} pairs={ {q: round(v, 1) for q, v in out[n]['pairs'].items()} }",
                  flush=True)
        for lo_n, hi_n in [PRIMARY, *SECONDARY]:
            v, det = t235.verdict_of(st, lo_n, hi_n)
            out[f"verdict_{lo_n}_{hi_n}"], out[f"detail_{lo_n}_{hi_n}"] = v, det
            tag = "Task 235 rule"
            print(f"T239_VERDICT {p} {lo_n}->{hi_n} {v} ({tag}) {json.dumps(det, default=float)}", flush=True)
        out["direction_100000_400000"] = direction(out[100000], out[400000])
        print(f"T239_DIRECTION {p} 100000->400000 {out['direction_100000_400000']} (PRIMARY)", flush=True)
        # descriptive: the 100k stage cut to the 250 openings of the 400k stage (a 5x cheaper shallow side)
        cut = {q: a[:n400] for q, a in m[100000].items()}
        pt, bs = t235.stage_fit(cut, draws[n400])
        st_cut = {100000: (pt, bs), 400000: st[400000]}
        v, det = t235.verdict_of(st_cut, 100000, 400000)
        out["cut250_100000"] = dict(slope=pt[2], slope_ci=t235.ci(bs[2]), verdict=v, detail=det)
        out["cut250_100000"]["direction"] = direction(out["cut250_100000"], out[400000])
        print(f"T239_CUT250 {p} 100000(250 openings)->400000 {v} {out['cut250_100000']['direction']} "
              f"slope100k={pt[2]:+.1f} {t235.ci(bs[2])}", flush=True)
        res["params"][p] = out
    dirs = {p: res["params"][p]["direction_100000_400000"] for p in PARAMS}
    res["summary"] = {"direction": dirs, "H10": h10(dirs), "recall_400k": recall(res, PARAMS),
                      "verdict_of_100000_400000": {p: res["params"][p]["verdict_100000_400000"] for p in PARAMS}}
    print(f"T239_SUMMARY {res['summary']}", flush=True)
    name = "task239_results_dry.json" if dry else "task239_results.json"
    (logs / name).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def selftest():
    """The commands differ from Task 235's only in the option and the name; the 400k split is static."""
    for n in STAGES:
        mine = chunks(n)
        saved = t235.PARAMS
        try:
            t235.PARAMS = PARAMS
            ref = t235.chunks(n, aa=False)
        finally:
            t235.PARAMS = saved
        assert [c for c, _, _ in mine] == [c for c, _, _ in ref] and all(t.name.startswith("t239_") for _, t, _ in mine)
        fv = t235.chunks(n, ["FV"], aa=False)   # same seeds, nodes, games, hash as a Task 235 parameter
        strip = lambda c: [x for x in c if not re.match(r"(FV_SCALE|tQfLmr|tQsFut|tLmrBase)=", str(x))]
        per_param = len(mine) // len(PARAMS)
        assert per_param == len(fv) and all(strip(a[0]) == strip(b[0]) for a, b in zip(mine[:per_param], fv))
    x4 = {t.name for _, t, _ in chunks(400000, XEON_400K)} if XEON_400K else set()
    l4 = {t.name for _, t, _ in chunks(400000, LOCAL_400K)}
    assert not x4 & l4 and len(x4 | l4) == len(chunks(400000))
    print(f"T239_SELFTEST ok chunks={ {n: len(chunks(n)) for n in STAGES} } xeon400k={len(x4)} local400k={len(l4)}",
          flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        play_xeon()
    elif cmd == "local":
        preflight()
        play_local(int(os.environ.get("T239_LOCAL_PARALLEL", "24")))
    elif cmd == "decide" and "--dry" in sys.argv:   # the same code on Task 235's parameters (data already opened)
        global PARAMS, chunks, INDEPENDENT
        PARAMS = t235.PARAMS
        INDEPENDENT = list(t235.PARAMS)
        chunks = lambda n, which=None: t235.chunks(n, which, aa=False)   # noqa: E731
        decide(dry=True)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
