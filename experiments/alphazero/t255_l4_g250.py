#!/usr/bin/env python3
"""Task 255: L4 (1/4 of every budget) on Task 250's nine arms, now dev answers, to see whether the cheap judge's
over-statement of the thinned bases is gone at 1/4 of the nodes (reports/task255_l4_g250.md).

Task 250: L8 showed the two thinned bases 2.15x / 1.69x as far below F204 as the 100k answer (BIASED, k 1.64).
Task 254: at L16 they did not shrink either, while the other arms shrank to ~0.8x of L8. So the over-statement sits
between 1/8 of the nodes and the answer. Task 246 found L4 USABLE on the dev arms (k 0.96 [0.82, 1.08]). Here the nine
arms play L4 (64 MB hash, no carryover) on cf360-362, the openings of their answers, L8 and L16, locally.

    python t255_l4_g250.py preflight   names, counts, the answer, L8 and L16 files, no L4 file yet; plays nothing
    python t255_l4_g250.py local       L4 of the nine arms on CPUs 4-27 (24 at a time)
    python t255_l4_g250.py decide      the primary f4 (the thinned bases' L4 over-statement against Task 246's L4
                                       slope), Task 250's rule as a rehearsal, the depth profile
    python t255_l4_g250.py power       f4's rates on simulated arms with answer noise and per-arm quirks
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
import t244_lowfi_fresh as t244  # noqa: E402
import t246_more_arms as t246  # noqa: E402
import t250_confirm256 as t250  # noqa: E402
import t254_two_depth as t254  # noqa: E402

TAG = "task255"
DIV = 4
PREFIX = "t255_"
ARMS, SETS, FAR, REF = list(t250.ARMS), t250.SETS, list(t250.FAR), t250.ARMS[0]
BOOT, BOOT_SEED = 10000, 20551106
NEAR = list(t254.NEAR["g250"])   # the origin of the differences: G250's finished near arms' mean (as in Task 254)
BASES = list(t254.BASES)        # G250's two bases not thinned (the contrast)
OTHERS = [n for n in ARMS if n not in FAR]
GATE_UPPER = 1.3                # gate (a): f4's CI must end at or below this before any freezing of L4
PARALLEL = int(os.environ.get("T255_LOCAL_PARALLEL", "24"))
TIMING = f"{TAG}_timing.tsv"
N_OPEN = 2400
VERDICT = {"NOT_CONFIRMED_BIASED": "BIASED", "NOT_CONFIRMED_FLAT": "FLAT", "CONFIRMED": "FITS",
           "SLOPE_SHIFT": "SLOPE_SHIFT"}   # Task 250's words, renamed: these answers are dev now


def l4_chunks(name):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in t216.chunk_list(name, std_frame.FV_DEFAULT, DIV, sets=SETS)]


def preflight():
    _repo, _data, logs, *_ = std_frame.paths()
    names = []
    for n in ARMS:
        a, c8, c16, c4 = t250.answer_chunks(n), t250.cheap_chunks(n), t254.l16_chunks("g250", n), l4_chunks(n)
        if not (len(a) == len(c8) == len(c16) == len(c4) == 48):
            raise SystemExit(f"T255: {n} has {len(a)} / {len(c8)} / {len(c16)} / {len(c4)} chunks, expected 48 each")
        missing = [t.name for _, t in a + c8 + c16 if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T255: {n} lacks recorded games, e.g. {missing[:2]}")
        for (ca, _), (c1, t1) in zip(a, c4):
            if any(str(ca[ca.index(k) + 1]) != str(c1[c1.index(k) + 1]) for k in ("--seed", "--b-bin", "--b-eval")):
                raise SystemExit(f"T255: {t1.name} is not on its answer chunk's seed and yardstick")
            nodes = (int(c1[c1.index("--a-nodes") + 1]), int(c1[c1.index("--b-nodes") + 1]))
            want = (std_frame.NODES // DIV, int(ca[ca.index("--b-nodes") + 1]) // DIV)
            if nodes != want or c1[-2:] != ["--isready-each-game", "1"]:
                raise SystemExit(f"T255: {t1.name} plays {nodes}, expected {want} with --isready-each-game 1")
        names += [t.name for _, t in c4]
    if len(set(names)) != 432 or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("T255: L4 chunk names are not 432 unique t255_ names")
    there = [x for x in names if (logs / x).exists() or (logs / x).with_suffix(".tsv.part").exists()]
    print(f"T255_PREFLIGHT ok arms=9 l4_chunks=432 games=43200 nodes={std_frame.NODES // DIV} "
          f"anchors={ {a: v // DIV for a, v in std_frame.ANCHORS_TASK203.items()} } already_there={len(there)} "
          f"parallel={PARALLEL}", flush=True)


def play_local():
    """Task 244's / 254's local player: CPUs 4-27, nice 19, .part renamed on success, the time fsynced first."""
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    failed = []

    def one(item):
        cmd, tsv = item
        if t106.complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        t0 = time.time()
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["nice", "-n", "19", "taskset", "-c", "4-27", str(binbo), *map(str, cmd)],
                                cwd=repo, stdout=fh, stderr=subprocess.STDOUT).returncode
        t1 = time.time()
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            with open(logs / TIMING, "a", encoding="utf-8") as fh:
                fh.write(f"{tsv.name}\tL{DIV}\t{t0:.1f}\t{t1:.1f}\n")
                fh.flush()
                os.fsync(fh.fileno())
            part.rename(tsv)
            print(f"T255_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T255_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    items = [(c, t) for n in ARMS for c, t in l4_chunks(n)]
    print(f"T255_LOCAL_START chunks={len(items)} parallel={PARALLEL} binbo={t254.t244_sha(binbo)}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, items))
    if failed:
        raise SystemExit(f"T255_LOCAL_FAILED {len(failed)} chunks, e.g. {failed[:3]}")
    print("T255_LOCAL_DONE", flush=True)


def seconds_per_game():
    _repo, _data, logs, *_ = std_frame.paths()
    want, last = {t.name for n in ARMS for _, t in l4_chunks(n)}, {}
    for line in open(logs / TIMING, encoding="utf-8"):
        name, kind, t0, t1 = line.rstrip("\n").split("\t")
        if name not in want or kind != f"L{DIV}":
            raise SystemExit(f"T255_TIMING_BAD {name} ({kind})")
        last[name] = float(t1) - float(t0)
    if set(want) - set(last):
        raise SystemExit(f"T255_TIMING_MISSING {len(set(want) - set(last))} chunks")
    acc = {}
    for name, sec in last.items():
        acc.setdefault("tanuki" if "_tanuki" in name else "aoba", []).append(sec / std_frame.CHUNK)
    return {a: float(np.mean(v)) for a, v in acc.items()}


def levels(logs):
    """Each arm's per-opening scores at the answer, L4, L8 and L16, on the openings all have."""
    am = {n: t240.pair_scores(t250.answer_chunks(n)) for n in ARMS}
    lv = {"answer": am,
          "L4": {n: t246.padded_scores(l4_chunks(n)) for n in ARMS},
          "L8": {n: t246.padded_scores(t250.cheap_chunks(n)) for n in ARMS},
          "L16": {n: t246.padded_scores(t254.l16_chunks("g250", n)) for n in ARMS}}
    for name, d in lv.items():
        if any(len(v) != N_OPEN for v in d.values()):
            raise SystemExit(f"T255: {name} has {sorted({len(v) for v in d.values()})} openings")
    keep = np.all([np.isfinite(v) for d in lv.values() for v in d.values()], axis=0)
    return {name: {n: v[keep] for n, v in d.items()} for name, d in lv.items()}, N_OPEN - int(keep.sum())


def near_diffs(p, b):
    """Differences (point, draws) of every arm from the mean of NEAR."""
    op, ob = np.mean([p[n] for n in NEAR]), np.mean([b[n] for n in NEAR], axis=0)
    return {n: p[n] - op for n in ARMS}, {n: b[n] - ob for n in ARMS}


def f_ratio(xp, xb, yp, yb, arms, k, kb):
    """(mean over `arms` of y / x) / k, point and draws (x, y: differences from the near arms' mean)."""
    f = float(np.mean([yp[n] / xp[n] for n in arms]) / k)
    fb = np.mean([yb[n] / xb[n] for n in arms], axis=0) / kb
    return f, fb


def read_f(f, fb):
    lo, hi = t240.ci(fb)
    verdict = "REMAINS" if lo > 1 else "BELOW" if hi < 1 else "NOT_SEEN_ABOVE"
    return dict(f=f, ci=[lo, hi], sd=float(np.std(fb)), verdict=verdict, gate_a=bool(hi <= GATE_UPPER))


def k_dev_draws(k, ci, n, seed):
    """Task 246's L4 slope with its uncertainty (normal, SD from its 95% CI), one draw per bootstrap draw."""
    return np.random.default_rng(seed).normal(k, (ci[1] - ci[0]) / 3.92, n)


def tau_estimate(x, xb, y, yb):
    """Per-arm quirk SD of a cheap level around its line on the answer (method of moments: the residual sum of
    squares less what the bootstrap noise of both levels explains, n - 2 degrees of freedom). Descriptive."""
    k = float(t244.slope(x, y))
    r = (y - y.mean()) - k * (x - x.mean())
    v = np.var(yb, axis=1) + k ** 2 * np.var(xb, axis=1)
    n = len(x)
    return float(np.sqrt(max(0.0, ((r ** 2).sum() - v.sum() * (n - 2) / n) / (n - 2)))), k


def decide():
    """Run once, after all 432 chunks are there (no L4 TSV of this task is read before)."""
    _repo, _data, logs, *_ = std_frame.paths()
    missing = [t.name for n in ARMS for _, t in l4_chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T255_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    lv, dropped = levels(logs)
    m = len(next(iter(lv["answer"].values())))
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    t246r = json.loads((logs / "task246_results.json").read_text(encoding="utf-8"))["tiers"]["L4"]
    t254r = json.loads((logs / "task254_results.json").read_text(encoding="utf-8"))
    kd = dict(k=t246r["k"], ci=t246r["k_ci"])
    kdb = k_dev_draws(kd["k"], kd["ci"], BOOT, BOOT_SEED + 1)
    elo = {name: t244.arm_boot(lv[name], idx) for name in ("answer", "L4", "L8", "L16")}
    nd = {name: near_diffs(*elo[name]) for name in elo}
    (xp, xb), (yp, yb) = nd["answer"], nd["L4"]
    # primary: the thinned bases' L4 over-statement against the dev L4 slope
    prim = read_f(*f_ratio(xp, xb, yp, yb, FAR, kd["k"], kdb))
    prim["per_arm"] = {n: float(yp[n] / xp[n]) for n in FAR}
    # descriptions: against G250's own seven-arm line; the two bases not thinned; the same f at L8 and L16
    x7, y7 = np.array([xp[n] for n in OTHERS]), np.array([yp[n] for n in OTHERS])
    x7b, y7b = np.array([xb[n] for n in OTHERS]), np.array([yb[n] for n in OTHERS])
    k7, k7b = float((x7 * y7).sum() / (x7 * x7).sum()), (x7b * y7b).sum(0) / (x7b * x7b).sum(0)
    desc = dict(f_vs_own7=read_f(*f_ratio(xp, xb, yp, yb, FAR, k7, k7b)), k_own7=k7, k_own7_ci=t240.ci(k7b),
                bases=read_f(*f_ratio(xp, xb, yp, yb, BASES, kd["k"], kdb)))
    # the same f at L8 and L16, each against its own dev slope (Task 246's L8, Task 254's G246 L16)
    t246r8 = json.loads((logs / "task246_results.json").read_text(encoding="utf-8"))["tiers"]["L8"]
    k16 = t254r["describe"]["g246"]["k"]["L16"]
    for name, kk in (("L8", dict(k=t246r8["k"], ci=t246r8["k_ci"])), ("L16", dict(k=k16["k"], ci=k16["k_ci"]))):
        desc[f"f_{name}"] = read_f(*f_ratio(xp, xb, nd[name][0], nd[name][1], FAR, kk["k"],
                                            k_dev_draws(kk["k"], kk["ci"], BOOT, BOOT_SEED + 2)))
        desc[f"k_dev_{name}"] = kk
    desc["ratio_to_answer_near"] = {n: {name: dict(ratio=float(nd[name][0][n] / xp[n]),
                                                   ci=t240.ci(nd[name][1][n] / xb[n]))
                                        for name in ("L4", "L8", "L16")}
                                    for n in ARMS if abs(xp[n]) > 20}
    desc["profile_from_F204"] = {n: {name: float(elo[name][0][n] - elo[name][0][REF]) for name in elo} for n in ARMS}
    # per-arm quirks at L4 (for the gate of a later confirmation): G250's seven other arms here
    xa, xab = np.array([elo["answer"][0][n] for n in OTHERS]), np.array([elo["answer"][1][n] for n in OTHERS])
    ya, yab = np.array([elo["L4"][0][n] for n in OTHERS]), np.array([elo["L4"][1][n] for n in OTHERS])
    desc["tau_L4_g250_others"], desc["k_L4_g250_others_elo"] = tau_estimate(xa, xab, ya, yab)
    # Task 250's rule on L4, as a rehearsal of a confirmation's rule (not the verdict here)
    sec = seconds_per_game()
    full = t254r["seconds_per_game"]
    time_ratio = (sec["tanuki"] + sec["aoba"]) / (full["full_tanuki"] + full["full_aoba"])
    j = t250.tier(lv["answer"], lv["L4"], idx, time_ratio, kd)
    j["verdict_dev"] = VERDICT[j["verdict"]]
    res = dict(primary=prim, describe=desc, tier_rehearsal=j, dropped_openings=dropped, seconds_per_game_l4=sec,
               time_ratio_l4=time_ratio, k_dev_l4=kd, near=NEAR, far=FAR, bases=BASES, gate_upper=GATE_UPPER)
    (logs / f"{TAG}_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T255_DROPPED {dropped}", flush=True)
    for n in ARMS:
        pr = desc["profile_from_F204"][n]
        print(f"T255_ARM {n} from F204: " + " ".join(f"{k}={v:+.1f}" for k, v in pr.items())
              + (" | ratio (near) " + " ".join(f"{k}={v['ratio']:.2f}" for k, v in
                                                desc["ratio_to_answer_near"][n].items())
                 if n in desc["ratio_to_answer_near"] else ""), flush=True)
    fmt = lambda d: f"{d['f']:.3f} {[round(v, 3) for v in d['ci']]} {d['verdict']}"
    print(f"T255_DESCRIBE f vs own 7-arm line {fmt(desc['f_vs_own7'])} (k7 {k7:.3f}); bases {fmt(desc['bases'])}; "
          f"f at L8 {fmt(desc['f_L8'])}; at L16 {fmt(desc['f_L16'])}; L4 quirk SD (7 arms) "
          f"{desc['tau_L4_g250_others']:.1f}", flush=True)
    print(f"T255_REHEARSAL Task 250's rule on L4: {j['verdict_dev']} k={j['k']:.2f} {[round(v, 2) for v in j['k_ci']]} "
          f"chi2={j['chi2']:.2f} slope_z={j['slope_z']:+.2f}; time ratio {time_ratio:.3f}", flush=True)
    print(f"T255_VERDICT {prim['verdict']} f4={fmt(prim)} gate_a(CI upper <= {GATE_UPPER})={prim['gate_a']}",
          flush=True)


def power(sims=2000, draws=1000, seed=19):
    """f4's rates on simulated arms. Truth: the recorded answers (arm Elo) x0; the L4 difference from the near arms'
    mean is k_dev times the answer's, times r for FAR, plus a per-arm quirk N(0, tau) fixed within a simulation.
    Noise: the recorded answer and L8 bootstrap covariances over arms (arm Elo), on the answer's point and draws as
    well as L4's (reviewer-stats, 1st round: the answer is not fixed). k_dev is drawn as in decide."""
    _repo, _data, logs, *_ = std_frame.paths()
    am = {n: t240.pair_scores(t250.answer_chunks(n)) for n in ARMS}
    c8 = {n: t246.padded_scores(t250.cheap_chunks(n)) for n in ARMS}
    idx = np.random.default_rng(BOOT_SEED).integers(0, N_OPEN, size=(2000, N_OPEN))
    pa, ba = t244.arm_boot(am, idx)
    _p8, b8 = t244.arm_boot(c8, idx)

    def root(b):
        w, vec = np.linalg.eigh(np.cov(np.array([b[n] for n in ARMS])))
        return vec * np.sqrt(np.clip(w, 0, None))

    ra, r8 = root(ba), root(b8)
    x0 = np.array([pa[n] for n in ARMS])
    near = np.array([n in NEAR for n in ARMS])
    far = np.array([n in FAR for n in ARMS])
    t246r = json.loads((logs / "task246_results.json").read_text(encoding="utf-8"))["tiers"]["L4"]
    kd, kci = t246r["k"], t246r["k_ci"]
    rng = np.random.default_rng(seed)
    out = {}
    for tau in (0.0, 5.7, 8.0):
        for r in (1.0, 1.15, 1.3, 1.69):
            tally, his, fs = {}, [], []
            for _ in range(sims):
                dx0 = x0 - x0[near].mean()
                ytrue = kd * dx0 * np.where(far, r, 1.0) + tau * rng.standard_normal(len(ARMS))
                x = x0 + ra @ rng.standard_normal(len(ARMS))
                xb_ = x[:, None] + ra @ rng.standard_normal((len(ARMS), draws))
                y = ytrue + r8 @ rng.standard_normal(len(ARMS))
                yb_ = y[:, None] + r8 @ rng.standard_normal((len(ARMS), draws))
                dx, dy = x - x[near].mean(), y - y[near].mean()
                dxb, dyb = xb_ - xb_[near].mean(0), yb_ - yb_[near].mean(0)
                kdb = rng.normal(kd, (kci[1] - kci[0]) / 3.92, draws)
                f = float(np.mean(dy[far] / dx[far]) / kd)
                fb = np.mean(dyb[far] / dxb[far], axis=0) / kdb
                d = read_f(f, fb)
                tally[d["verdict"]] = tally.get(d["verdict"], 0) + 1
                his.append(d["ci"][1])
                fs.append(f)
            key = f"tau={tau} r={r}"
            out[key] = {k: round(c / sims, 3) for k, c in sorted(tally.items())}
            out[key].update(ci_upper_median=round(float(np.median(his)), 3),
                            gate_a=round(float(np.mean(np.array(his) <= GATE_UPPER)), 3),
                            f_mean_sd=[round(float(np.mean(fs)), 3), round(float(np.std(fs)), 3)])
            print(f"T255_POWER {key} {out[key]}", flush=True)
    if os.environ.get("T255_POWER_NO_WRITE") != "1":
        (logs / f"{TAG}_power.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "local":
        preflight()
        play_local()
    elif cmd == "decide":
        decide()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
