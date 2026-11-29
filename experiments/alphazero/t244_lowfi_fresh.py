#!/usr/bin/env python3
"""Task 244: does a cheap judgment with fewer nodes give type 1's fresh dev answers? (reports/task244_lowfi_fresh.md)

Task 243 made 10 dev answers (5 arms, every pair) in the routine frame without carryover. Here the same 5 arms play
the same openings, colours and yardsticks with every node count divided by DIV (Task 216's L8 frame: USI_Hash 64 MB
on both sides), also without carryover, at two tiers: L8 (1/8) and L4 (1/4). Each tier is judged on the arms
(reviewer-stats, 11/3): the slope k of its arms' centred Elo on the answer's, the residual chi-square (3 dof) after
the slope, and the cost of the answer's precision, time ratio x (SD_cheap / (k SD_answer))^2. Two chunks of the
answer's own frame are played here at the same time, so the time ratio is measured on one machine under one load.

    python t244_lowfi_fresh.py local [DIV ...]   play here (nice 19, CPUs 4-27, T244_LOCAL_PARALLEL, default 24)
    python t244_lowfi_fresh.py decide            L8 first-game gate, then every tier against the dev answers
    python t244_lowfi_fresh.py selftest          the answers against themselves; a swapped pair of arms; power
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_lowfi as t216  # noqa: E402
import t240_frame_carryover as t240  # noqa: E402
import t243_fresh_answers as t243  # noqa: E402

TIERS = (8, 4)
ARMS, PAIRS = t243.ARMS, t243.PAIRS
PREFIX, TIME_PREFIX = "t244fresh_", "t244time_"
BOOT, BOOT_SEED = t243.BOOT, t243.BOOT_SEED   # the answers' own draws, so their CIs are the recorded ones
CHI2_3_95 = 7.815   # chi-square, 3 dof, 95%: 5 arms less the mean and the slope
K_MIN = 0.5   # a tier is USABLE only if the lower end of its slope's 95% CI is at least this
LOCAL_PARALLEL = int(os.environ.get("T244_LOCAL_PARALLEL", "24"))
TIMING = "task244_timing.tsv"


def cheap_chunks(name, div):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name)) for c, t in t216.chunk_list(name, 16, div)]


def timing_chunks():
    """F204's first chunk against each yardstick (s280 c00) in the answer's own frame, replayed here for the time."""
    out = []
    for c, t in t243.fresh_chunks("task205_F204"):
        if "_s280_" in t.name and "_c00_" in t.name:
            out.append((c, t.with_name(TIME_PREFIX + t.name), t))
    assert len(out) == 2, out
    return out


def old_l8_chunks(name):   # Task 216's L8 games of the same arm (carryover), for the gate and a description
    return t216.chunk_list(name, 16, 8)


def play_local(divs, parallel):
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    failed = []

    def one(item):
        cmd, tsv, kind = item
        if t106.complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        t0 = time.time()
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["nice", "-n", "19", "taskset", "-c", "4-27", str(binbo), *map(str, cmd)],
                                cwd=repo, stdout=fh, stderr=subprocess.STDOUT).returncode
        t1 = time.time()
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            with open(logs / TIMING, "a", encoding="utf-8") as fh:   # the time first: a stop before the rename
                fh.write(f"{tsv.name}\t{kind}\t{t0:.1f}\t{t1:.1f}\n")   # replays the chunk, the last line counts
                fh.flush()
                os.fsync(fh.fileno())
            part.rename(tsv)
            print(f"T244_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T244_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    items = [(c, t, "full") for c, t, _ in timing_chunks()]   # the long ones first, so they run under the full load
    items += [(c, t, f"L{d}") for d in divs for n in ARMS for c, t in cheap_chunks(n, d)]
    names = [t.name for _, t, _ in items]
    if len(set(names)) != len(names) or len(names) != 2 + 240 * len(divs):
        raise SystemExit("chunk names are not unique, or not 240 per tier")
    print(f"T244_LOCAL_START divs={divs} chunks={len(items)} parallel={parallel}", flush=True)
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, items))
    if failed:
        raise SystemExit(f"{len(failed)} local chunks failed: {failed[:3]}")
    print(f"T244_LOCAL_DONE divs={divs}", flush=True)


def first_games():
    """The first game of every L8 chunk has nothing to carry over, so it must equal Task 216's first game."""
    bad = 0
    for n in ARMS:
        for (_, tc), (_, tf) in zip(old_l8_chunks(n), cheap_chunks(n, 8)):
            g = []
            for t in (tc, tf):
                rows = [l.rstrip("\n").split("\t") for l in open(t, encoding="utf-8")]
                rows = [r for r in rows if len(r) == 21 and r[0].isdigit()]
                g.append(tuple(rows[0][i] for i in t240.KEEP))
            bad += g[0] != g[1]
    return bad


def same_games(a, b):
    """Games of two TSVs that agree on every column but the clock (descriptive: the answer replayed here)."""
    rows = []
    for t in (a, b):
        r = [l.rstrip("\n").split("\t") for l in open(t, encoding="utf-8")]
        rows.append([tuple(x[i] for i in t240.KEEP) for x in r if len(x) == 21 and x[0].isdigit()])
    return sum(x == y for x, y in zip(*rows)), len(rows[1])


def arm_boot(m, idx):
    point = {k: float(t240.elo(v.mean())) for k, v in m.items()}
    boot = {k: t240.elo(v[idx].mean(axis=1)) for k, v in m.items()}
    return point, boot


def slope(x, y):
    """Slope of centred y on centred x along axis 0 (arms)."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    return (xc * yc).sum(0) / (xc ** 2).sum(0)


def arm_judge(x, y, sa, sc, k_ci):
    """x, y: the answer's and the tier's arm Elo; sa, sc: their SDs; k_ci: the slope's 95% CI.
    BIASED if the residual chi-square after the slope exceeds the 95% point of 3 dof; else USABLE if the slope's
    CI starts at K_MIN or above; else FLAT (no residual seen, but the tier may shrink the differences away)."""
    k = float(slope(x, y))
    r = (y - y.mean()) - k * (x - x.mean())
    v = sc ** 2 + k ** 2 * sa ** 2
    chi2 = float((r ** 2 / v).sum())
    verdict = "BIASED" if chi2 > CHI2_3_95 else ("USABLE" if k_ci[0] >= K_MIN else "FLAT")
    return dict(k=k, k_ci=k_ci, chi2=chi2, residual=dict(zip(ARMS, r.tolist())), residual_z=dict(zip(ARMS, (r / v ** 0.5).tolist())),
                verdict=verdict)


def pair_table(pa, ba, pc, bc, k):
    """Descriptive: the 10 differences of the tier against the answers. Sign answers: RIGHT / NONE / WRONG by the
    tier's own CI; interval answers: IN if the tier's difference divided by k lies inside the answer's CI."""
    out = {}
    for a, b in PAIRS:
        da, dab = pa[a] - pa[b], ba[a] - ba[b]
        dc, dcb = pc[a] - pc[b], bc[a] - bc[b]
        lo, hi = t240.ci(dab)
        clo, chi = t240.ci(dcb)
        if lo > 0 or hi < 0:
            s = 1 if lo > 0 else -1
            cl = 1 if clo > 0 else (-1 if chi < 0 else 0)
            act = "RIGHT" if cl == s else ("WRONG" if cl == -s else "NONE")
        else:
            act = "IN" if k > 0 and lo <= dc / k <= hi else "OUT"
        out[f"{a} - {b}"] = dict(answer=da, answer_ci=[lo, hi], cheap=dc, cheap_ci=[clo, chi],
                                 cheap_label=t243.label(clo, chi), action=act, bias=dc - da, bias_ci=t240.ci(dcb - dab))
    return out


def compare(ans_m, cheap_m, idx):
    pa, ba = arm_boot(ans_m, idx)
    pc, bc = arm_boot(cheap_m, idx)
    x, y = np.array([pa[n] for n in ARMS]), np.array([pc[n] for n in ARMS])
    xb, yb = np.array([ba[n] for n in ARMS]), np.array([bc[n] for n in ARMS])
    sa, sc = xb.std(axis=1), yb.std(axis=1)
    kb = slope(xb, yb)
    j = arm_judge(x, y, sa, sc, t240.ci(kb))
    j["k_boot"] = kb
    j["sd_answer"], j["sd_cheap"] = dict(zip(ARMS, sa.tolist())), dict(zip(ARMS, sc.tolist()))
    j["arms"] = {n: dict(answer=pa[n], cheap=pc[n], per_opening_corr=float(np.corrcoef(ans_m[n], cheap_m[n])[0, 1]))
                 for n in ARMS}
    j["pairs"] = pair_table(pa, ba, pc, bc, j["k"])
    return j, (pa, ba)


def answer_scores():
    m = t243.scores()
    return {n: m[("f", n)] for n in ARMS}


def recorded():
    _repo, _data, logs, *_ = std_frame.paths()
    return json.loads((logs / "task243_results.json").read_text(encoding="utf-8"))["pairs"]


def check_recorded(pa, ba):
    """This script's draws must give Task 243's recorded answers and CIs (within 0.05)."""
    rec = recorded()
    for a, b in PAIRS:
        k = f"{a} - {b}"
        p, (lo, hi) = pa[a] - pa[b], t240.ci(ba[a] - ba[b])
        r = rec[k]
        if max(abs(p - r["fresh"]), abs(lo - r["fresh_ci"][0]), abs(hi - r["fresh_ci"][1])) > 0.05:
            raise SystemExit(f"T244: {k} is {p:+.1f} [{lo:+.1f}, {hi:+.1f}], Task 243 recorded {r['fresh']:+.1f} "
                             f"{r['fresh_ci']}")
    return {k: r["size"] for k, r in rec.items()}


def cheap_scores(div):
    out = {n: t240.pair_scores(cheap_chunks(n, div)) for n in ARMS}
    if any(len(v) != 2400 for v in out.values()):
        raise SystemExit(f"T244 L{div}: {sorted({len(v) for v in out.values()})} openings, expected 2400 each")
    return out


def expected_names():
    """Every chunk this task plays, name -> kind."""
    out = {t.name: "full" for _, t, _ in timing_chunks()}
    out.update({t.name: f"L{d}" for d in TIERS for n in ARMS for _, t in cheap_chunks(n, d)})
    return out


def seconds_per_game(path=None):
    """Per-game seconds by kind ('full', 'L8', 'L4') and yardstick, from this run's local timing log. The last line
    of a name counts (a replayed chunk); every chunk of the task must have one, else stop with the remedy."""
    _repo, _data, logs, *_ = std_frame.paths()
    want = expected_names()
    last = {}
    for line in open(path or logs / TIMING, encoding="utf-8"):
        name, kind, t0, t1 = line.rstrip("\n").split("\t")
        if want.get(name) != kind:
            raise SystemExit(f"T244_TIMING_BAD: {name} ({kind}) is not a chunk of this task")
        last[name] = (kind, float(t1) - float(t0))
    gone = sorted(set(want) - set(last))
    if gone:
        raise SystemExit(f"T244_TIMING_MISSING: {len(gone)} chunks have no time, e.g. {gone[:2]}; delete their TSVs "
                         f"and rerun `local` (reports/task244_lowfi_fresh.md 止まったとき)")
    acc = {}
    for name, (kind, sec) in last.items():
        anchor = "tanuki" if "_tanuki" in name else "aoba"
        acc.setdefault((kind, anchor), []).append(sec / std_frame.CHUNK)
    return {k: float(np.mean(v)) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


def cost_ci(base, k_ci):
    """The cost ratio base / k^2 falls as k grows (k <= 0: no precision at any cost, infinite), so its 95% CI is the
    image of k's: [base / k_hi^2, base / k_lo^2] (gpt-6.1-sol, 3rd round: percentiles of an array with inf give NaN)."""
    f = lambda k: base / k ** 2 if k > 0 else float("inf")
    return [f(k_ci[1]), f(k_ci[0])]


def frontier(tiers):
    """The cheapest USABLE tier by node count, and by cost: the USABLE tier whose cost ratio's CI ends lowest (the
    pre-registration reads "a fraction of the cost" at the CI's upper end)."""
    usable = [t for t in sorted(tiers, key=lambda t: int(t[1:]), reverse=True) if tiers[t]["verdict"] == "USABLE"]
    by_cost = min(usable, key=lambda t: tiers[t]["cost_ratio_ci"][1]) if usable else None
    return dict(cheapest_usable_by_nodes=usable[0] if usable else None, cheapest_usable_by_cost=by_cost)


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    missing = [t.name for d in TIERS for n in ARMS for _, t in cheap_chunks(n, d) if not t106.complete(t)]
    missing += [t.name for _, t, _ in timing_chunks() if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T244_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    bad = first_games()
    print(f"T244_FIRST_GAMES L8 mismatches={bad} of 240", flush=True)
    if bad:
        raise SystemExit("T244_FIRST_GAME_FAIL: the L8 fresh games differ from Task 216's before any carryover")
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = answer_scores()
    spg, nchunks = seconds_per_game()
    full = np.mean([spg[("full", a)] for a in ("tanuki", "aoba")])
    res = {"tiers": {}, "seconds_per_game": {f"{k}/{a}": v for (k, a), v in spg.items()},
           "timed_chunks": {f"{k}/{a}": v for (k, a), v in nchunks.items()}}
    for _, t, ans_t in timing_chunks():
        same, n = same_games(ans_t, t)
        res.setdefault("answer_replayed_here", {})[t.name] = f"{same}/{n}"
        print(f"T244_REPLAY {ans_t.name}: {same} of {n} games identical here (descriptive)", flush=True)
    for d in TIERS:
        j, (pa, ba) = compare(am, cheap_scores(d), idx)
        sizes = check_recorded(pa, ba)
        for k in j["pairs"]:
            j["pairs"][k]["size"] = sizes[k]
        tr = np.mean([spg[(f"L{d}", a)] for a in ("tanuki", "aoba")]) / full
        rms = lambda s: float(np.sqrt(np.mean(np.square(list(s.values())))))
        j["time_ratio"] = float(tr)
        base = tr * (rms(j["sd_cheap"]) / rms(j["sd_answer"])) ** 2
        j["cost_ratio"] = float(base / j["k"] ** 2) if j["k"] > 0 else None
        j.pop("k_boot")   # reviewer-stats (2nd round): the ratio goes as 1/k^2, so it carries k's uncertainty
        j["cost_ratio_ci"] = cost_ci(base, j["k_ci"])
        res["tiers"][f"L{d}"] = j
        for k, r in j["pairs"].items():
            print(f"T244_PAIR L{d} {k} [{r['size']}] answer={r['answer']:+.1f} cheap={r['cheap']:+.1f} "
                  f"{[round(x, 1) for x in r['cheap_ci']]} {r['cheap_label']} {r['action']} "
                  f"bias={r['bias']:+.1f} {[round(x, 1) for x in r['bias_ci']]} (descriptive)", flush=True)
        print(f"T244_ARMS L{d} " + " ".join(f"{n}={j['arms'][n]['cheap']:+.1f}(resid {j['residual'][n]:+.1f}, "
                                            f"z {j['residual_z'][n]:+.2f}, corr {j['arms'][n]['per_opening_corr']:+.3f})"
                                            for n in ARMS), flush=True)
        print(f"T244_VERDICT L{d} {j['verdict']} k={j['k']:.2f} {[round(x, 2) for x in j['k_ci']]} "
              f"chi2={j['chi2']:.2f} time_ratio={tr:.3f} cost_ratio={j['cost_ratio']} "
              f"{[round(x, 3) for x in j['cost_ratio_ci']]}", flush=True)
    # descriptive: Task 216's L8 games of the same arms (carryover) against the fresh L8
    om = {n: t240.pair_scores(old_l8_chunks(n)) for n in ARMS}
    jo, _ = compare(cheap_scores(8), om, idx)
    jo.pop("k_boot")
    res["l8_carry_vs_fresh"] = {k: dict(fresh=r["answer"], carry=r["cheap"], carry_minus_fresh=r["bias"])
                                for k, r in jo["pairs"].items()}
    res["frontier"] = frontier(res["tiers"])
    print(f"T244_FRONTIER {res['frontier']}", flush=True)
    (logs / "task244_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def power(sims=20000, seed=7):
    """Verdict rates for a tier whose arm SDs are 1.2 x the answer's (Task 216's old L8: 1.17-1.24 x), with the
    slope's CI from the normal approximation. The truth is the answer's points; the answer is remeasured each time."""
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = answer_scores()
    pa, ba = arm_boot(am, idx)
    x0 = np.array([pa[n] for n in ARMS])
    sa = np.array([np.std(ba[n]) for n in ARMS])
    sc = 1.2 * sa
    om = {n: t240.pair_scores(old_l8_chunks(n)) for n in ARMS}   # Task 216's L8 (carryover): its slope and residuals
    po, _ = arm_boot(om, idx)
    yo = np.array([po[n] for n in ARMS])
    ko = float(slope(x0, yo))
    ro = (yo - yo.mean()) - ko * (x0 - x0.mean())
    f204 = np.array([n == "task205_F204" for n in ARMS], dtype=float)
    cases = {"k=1, no bias": (1.0, 0 * f204), "k=0.75, no bias": (0.75, 0 * f204),
             "k=0.75, F204 -16": (0.75, -16 * f204), "k=0.75, F204 -25": (0.75, -25 * f204),
             f"old L8 shape (k={ko:.2f}, its residuals)": (ko, ro)}
    rng = np.random.default_rng(seed)
    out = {}
    for name, (k, bias) in cases.items():
        cnt = {"USABLE": 0, "FLAT": 0, "BIASED": 0}
        for _ in range(sims):
            x = x0 + rng.normal(0, sa)
            y = k * x0 + bias + rng.normal(0, sc)
            kk = float(slope(x, y))
            xc = x - x.mean()
            se = float(np.sqrt((xc ** 2 * (sc ** 2 + kk ** 2 * sa ** 2)).sum()) / (xc ** 2).sum())
            cnt[arm_judge(x, y, sa, sc, [kk - 1.96 * se, kk + 1.96 * se])["verdict"]] += 1
        out[name] = {k2: v / sims for k2, v in cnt.items()}
        print(f"T244_POWER {name}: " + " ".join(f"{k2}={v:.3f}" for k2, v in out[name].items()), flush=True)
    return out


def selftest():
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = answer_scores()
    j, (pa, ba) = compare(am, {n: v.copy() for n, v in am.items()}, idx)
    assert np.all(j.pop("k_boot") == 1.0)
    check_recorded(pa, ba)
    assert j["verdict"] == "USABLE" and abs(j["k"] - 1) < 1e-9 and j["chi2"] < 1e-9, j["verdict"]
    assert all(r["bias"] == 0 and r["action"] in ("RIGHT", "IN") for r in j["pairs"].values())
    print(f"T244_SELFTEST the answers against themselves: {j['verdict']}, k 1, chi2 0, 7 RIGHT + 3 IN", flush=True)
    sw = dict(am)
    sw["task209_WSD"], sw["task205_F204"] = am["task205_F204"], am["task209_WSD"]
    j2, _ = compare(am, sw, idx)
    assert j2["verdict"] == "BIASED", j2["verdict"]
    print(f"T244_SELFTEST WSD and F204 swapped: {j2['verdict']} (k {j2['k']:.2f}, chi2 {j2['chi2']:.1f})", flush=True)
    names = [t.name for d in TIERS for n in ARMS for _, t in cheap_chunks(n, d)] + [t.name for _, t, _ in timing_chunks()]
    assert len(set(names)) == 482 and all(x.startswith((PREFIX, TIME_PREFIX)) for x in names)
    assert all(t106.complete(t) for n in ARMS for _, t in old_l8_chunks(n)), "Task 216's L8 games are incomplete"
    print("T244_SELFTEST names: 480 t244fresh_ + 2 t244time_ chunks, unique; Task 216's L8 games complete", flush=True)
    import tempfile
    want = expected_names()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "timing.tsv")
        lines = [f"{n}\t{k}\t0.0\t{100.0 if k == 'full' else 10.0}\n" for n, k in want.items()]
        first = next(n for n, k in want.items() if k == "L8")
        open(p, "w").writelines(lines + [f"{first}\tL8\t0.0\t20.0\n"])   # a replayed chunk: its last line counts
        spg, cnt = seconds_per_game(p)
        assert spg[("full", "tanuki")] == 1.0 and cnt[("L8", "tanuki")] + cnt[("L8", "aoba")] == 240, (spg, cnt)
        open(p, "w").writelines(lines[1:])
        try:
            seconds_per_game(p)
            raise AssertionError("a missing time passed")
        except SystemExit as e:
            assert "T244_TIMING_MISSING" in str(e)
    print("T244_SELFTEST timing: a replayed chunk counts once, a missing one stops (T244_TIMING_MISSING)", flush=True)
    assert cost_ci(0.1, [-0.05, 1.0]) == [0.1, float("inf")] and cost_ci(0.1, [0.5, 1.0]) == [0.1, 0.4]
    tiers = {"L8": dict(verdict="USABLE", cost_ratio_ci=[0.225, 0.625]), "L4": dict(verdict="USABLE", cost_ratio_ci=[0.104, 0.234])}
    assert frontier(tiers) == dict(cheapest_usable_by_nodes="L8", cheapest_usable_by_cost="L4")
    tiers["L4"]["verdict"] = "FLAT"
    assert frontier(tiers) == dict(cheapest_usable_by_nodes="L8", cheapest_usable_by_cost="L8")
    print("T244_SELFTEST cost CI: k <= 0 gives an infinite upper end; the frontier by cost picks the lower CI end", flush=True)
    power()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "local":
        divs = tuple(int(x) for x in sys.argv[2:]) or TIERS
        if any(d not in TIERS for d in divs):
            raise SystemExit(f"tiers are {TIERS}")
        play_local(divs, LOCAL_PARALLEL)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
