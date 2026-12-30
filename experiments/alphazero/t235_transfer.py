#!/usr/bin/env python3
"""Task 235: does a search parameter's shallow optimum hold at deeper searches? (reports/task235_depth_transfer.md)

Self-play of the tune build (its tool is not in the public repository; YaneuraOu 9.41 with search constants as USI options) with F512 on both sides,
fixed nodes, Threads 1, USI_Hash 64 on both sides. For each parameter, three values (minus, zero = default, plus) are
played as a triangle: plus vs minus (pm), zero vs plus (zp), zero vs minus (zm), at 12.5k, 100k and 400k nodes on the
same fresh openings (seeds 20350000.., nested: the first 250 openings at every stage). An A/A arm (default vs default,
USI_Hash 64 vs 65) is an anomaly check at 12.5k and 100k; no parameter result is read unless it passes.

    python t235_transfer.py preflight                 checks only
    python t235_transfer.py xeon 12500,100000 [P,..]  play those stages on the Xeon (default: all parameters + A/A)
    python t235_transfer.py local 400000 [P,..]       play a stage here (nice 19, CPUs 4-27); a static split: the Xeon
                                                      never gets the same stage and parameters while this runs
    python t235_transfer.py decide                    the A/A gate, then estimates and the verdicts 12.5k -> 100k
                                                      and 12.5k -> 400k
    python t235_transfer.py selftest                  the estimator and the verdict rule on simulated games

Model per stage (x in units of the step, values at x = -1, 0, +1): E(x) = E* - D (x - x*)^2, so
pm = E(+) - E(-) = 4 D x*, zp = E(0) - E(+) = D (1 - 2 x*), zm = E(0) - E(-) = D (1 + 2 x*); least squares give
D = (zp + zm) / 2 and D x* = (2 pm + zm - zp) / 12, slope E(+) - E(-) = 4 D x*. Elo from the mean pair score (both
colours of an opening). The bootstrap resamples openings jointly across the three pairings and across the stages that
share them (strata: openings 0-249 in every stage, 250-499 in 12.5k and 100k, 500-999 in 12.5k only).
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

EVAL = "task219_F512"
TUNE_BIN = "engines/yaneuraou_tune/tune-avx2"
TUNE_SHA = "a07bc93c9de321bfecac4d33b876bde77b38b4f337d7596acfc2741789edb063"
S0 = 20350000
HASH = 64
PARAMS = {"FV": ("FV_SCALE", (13, 16, 20)), "LMRLOG": ("tLmrLog", (2323, 2763, 3286)),
          "LMPB": ("tLmpB", (8, 16, 32)), "TTPV": ("tTtPvR", (0, 1013, 2026))}
PAIRS = {"pm": (2, 0), "zp": (1, 2), "zm": (1, 0)}   # side a value index, side b value index (0 minus, 1 zero, 2 plus)
STAGES = {12500: (1000, 20), 100000: (500, 20), 400000: (250, 20)}   # nodes: (openings, games per chunk)
LEGACY = {12500: (1000, 100)}   # the first 12.5k stage (100-game chunks), kept as a carryover check (amendment 11/2)
AA = {12500: 1000, 100000: 500}   # A/A openings per stage (chunk size as the stage)
PARALLEL = {12500: 48, 100000: 26, 400000: 26}
BOOT, BOOT_SEED = 2000, 20351101
LOSS_TRANSFER = 5.0   # self-play Elo at the deeper stage
X_RANGE = 1.5         # an optimum estimated beyond +-1.5 steps is an extrapolation


def chunks(nodes, which=None, aa=True, legacy=False):
    """[(cmd, tsv, key)] for one stage; key = (param, pair). legacy=True: the first 12.5k stage (100-game chunks)."""
    _repo, data, logs, *_ = std_frame.paths()
    openings, per = (LEGACY if legacy else STAGES)[nodes]
    binp, evald = data / TUNE_BIN, data / "eval_dirs" / EVAL
    arms = []
    for p in which or PARAMS:
        opt, vals = PARAMS[p]
        for pair, (ia, ib) in PAIRS.items():
            arms.append((p, pair, [f"{opt}={vals[ia]}"], [f"{opt}={vals[ib]}"], openings))
    if aa and nodes in AA:
        arms.append(("AA", "aa", [], [], AA[nodes]))
    out = []
    for p, pair, oa, ob, n_open in arms:
        hb = HASH + 1 if p == "AA" else HASH
        for k in range(n_open * 2 // per):
            seed = S0 + k * per // 2
            cmd = ["yane-vs-yane-ex", "--a-bin", binp, "--a-eval", evald, "--a-opt", f"USI_Hash={HASH}",
                   *[x for o in oa for x in ("--a-opt", o)], "--a-nodes", nodes,
                   "--b-bin", binp, "--b-eval", evald, "--b-opt", f"USI_Hash={hb}",
                   *[x for o in ob for x in ("--b-opt", o)], "--b-nodes", nodes,
                   "--seed", seed, "--games", per, "--opening-plies", "6", "--max-plies", "320"]
            out.append((cmd, logs / f"t235_{p}_{pair}_n{nodes}_c{k:03d}_seed{seed}_n{per}.tsv", (p, pair)))
    return out


def preflight():
    _repo, data, logs, *_ = std_frame.paths()
    b = data / TUNE_BIN
    if hashlib.sha256(b.read_bytes()).hexdigest() != TUNE_SHA:
        raise SystemExit("tune binary sha256 differs")
    r = subprocess.run([str(b)], input="usi\nquit\n", text=True, capture_output=True, timeout=60)
    names = {l.split()[2] for l in r.stdout.splitlines() if l.startswith("option name ")}
    if any(opt not in names for opt, _ in PARAMS.values()):
        raise SystemExit(f"tune binary lacks options: {[o for o, _ in PARAMS.values() if o not in names]}")
    if any(not (l.startswith(("id ", "option ", "usiok")) or not l.strip()) for l in r.stdout.splitlines()):
        raise SystemExit("tune binary writes non-USI lines to stdout")
    allc = [c for n in STAGES for c in chunks(n)]
    names_ = [t.name for _, t, _ in allc]
    legacy_names = {t.name for n in LEGACY for _, t, _ in chunks(n, legacy=True)}
    if len(names_) != len(set(names_)):
        raise SystemExit("duplicate TSV names")
    lo, hi = S0, S0 + max(STAGES[n][0] for n in STAGES)
    overlaps = lambda a, b: a < hi and lo < b
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("openings overlap a routine seed set")
    own, other = set(names_) | legacy_names, []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and p.name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(p.name)
    if other:
        raise SystemExit(f"openings were played before: {other[:3]}")
    per_stage = {n: len(chunks(n)) for n in STAGES}
    games = {n: sum(int(c[c.index('--games') + 1]) for c, _, _ in chunks(n)) for n in STAGES}
    print(f"T235_PREFLIGHT ok sha={TUNE_SHA[:12]} openings={lo}..{hi - 1} chunks={per_stage} games={games}", flush=True)
    return allc


def play_xeon(stages, which):
    import xeon_frame

    xeon_frame.GB_PER_GAME = 0.6   # 64 MB hash on both sides (Task 216b)
    for n in stages:
        cl = chunks(n, which, aa=which is None)
        xeon_frame.run_remote([EVAL], [(c, t) for c, t, _ in cl], PARALLEL[n], f"task235_n{n}")
        print(f"T235_XEON_DONE n={n}", flush=True)


def play_local(n, which, parallel):
    """Nice 19 on CPUs 4-27. Finished chunks are skipped; a chunk is written as .part and renamed when complete."""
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
            print(f"T235_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T235_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, chunks(n, which, aa=which is None)))
    if failed:
        raise SystemExit(f"{len(failed)} local chunks failed: {failed[:3]}")
    print(f"T235_LOCAL_DONE n={n}", flush=True)


def elo(s):
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return -400.0 * np.log10(1.0 / s - 1.0)


def pair_scores(tsvs, games_per):
    """{opening seed (int): mean score of side a over the opening's two games}."""
    rows, bad = t106.combine(tsvs, games_per)
    if bad:
        raise SystemExit(f"invalid games: {bad[:3]}")
    by = {}
    for r in rows:
        by.setdefault(int(r["opening_seed"]), []).append(r["score"])
    if any(len(v) != 2 for v in by.values()):
        raise SystemExit("an opening without exactly two games")
    return {k: float(np.mean(v)) for k, v in by.items()}


def fit(pm, zp, zm):
    """D, x* (NaN where D <= 0) and the slope E(+) - E(-) from the three pairing Elos."""
    d = (zp + zm) / 2.0
    dx = (2.0 * pm + zm - zp) / 12.0
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(d > 0, dx / d, np.nan)
    return d, x, 4.0 * dx


def strata_draws(sizes, rng, boot):
    """Joint bootstrap indices: openings 0..sizes[0]-1 are in every stage, the next block in the two larger, ...
    Returns {size: (boot, size) index array} with a shared prefix."""
    sizes = sorted(sizes)
    blocks, lo = [], 0
    for s in sizes:
        blocks.append(lo + rng.integers(0, s - lo, size=(boot, s - lo)))
        lo = s
    return {s: np.concatenate(blocks[:i + 1], axis=1) for i, s in enumerate(sizes)}


def stage_fit(m, idx):
    """Point and bootstrap (D, x*, slope); m = {pair: per-opening mean score array}."""
    pt = fit(*(elo(m[q].mean()) for q in ("pm", "zp", "zm")))
    bs = fit(*(elo(m[q][idx].mean(axis=1)) for q in ("pm", "zp", "zm")))
    return [float(v) for v in pt], bs


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))] if len(a) else [float("nan")] * 2


def verdict_of(st, lo_n, hi_n, g_path=True):
    """st[n] = (point (D, x, g), boot (D, x, g)). Returns (verdict, details).
    Amendment (11/2, before any result was opened): a second DRIFTS path G = slope_hi - 4 D_hi x*_lo, the slope of the
    deep curve at the shallow optimum (= 4 D_hi (x*_hi - x*_lo)), which needs only the shallow optimum to be identified.
    Order: TRANSFERS (both identified) -> DRIFTS by Delta (both identified) or by G (shallow identified) -> direction rule
    (not both identified) -> UNRESOLVED. g_path=False gives the originally registered rule."""
    (dl, xl, gl), (dlb, xlb, glb) = st[lo_n]
    (dh, xh, gh), (dhb, xhb, ghb) = st[hi_n]
    ident = lambda d, x, db: ci(db)[0] > 0 and abs(x) <= X_RANGE
    id_lo, id_hi = ident(dl, xl, dlb), ident(dh, xh, dhb)
    det = {}
    if id_lo and id_hi:
        ok = (dlb > 0) & (dhb > 0)
        dxb = np.where(ok, xhb - xlb, np.nan)
        lossb = np.where(ok, dhb * (xhb - xlb) ** 2, np.inf)   # an unidentified draw counts against TRANSFERS
        dx, loss = xh - xl, dh * (xh - xl) ** 2
        p90 = float(np.percentile(lossb, 90))
        det.update(rule="quadratic", dx=dx, dx_ci=ci(dxb), loss=loss, loss_p90=p90)
        if p90 <= LOSS_TRANSFER:
            return "TRANSFERS", det
        lo, hi = det["dx_ci"]
        if (lo > 0 or hi < 0) and loss >= LOSS_TRANSFER:
            return "DRIFTS", det
    if g_path and id_lo and dh > 0:   # the loss G^2 / 16 D needs a positive deep curvature; else the direction rule
        G = gh - 4.0 * dh * xl
        Gb = ghb - 4.0 * dhb * xlb   # NaN where the shallow draw has D <= 0 (conditioned like x*)
        lossG = G ** 2 / (16.0 * dh)
        det.update(G=float(G), G_ci=ci(Gb), loss_G=lossG)
        lo, hi = det["G_ci"]
        if (lo > 0 or hi < 0) and lossG >= LOSS_TRANSFER:
            det["rule"] = det.get("rule", "") + "+G"
            return "DRIFTS", det
    if id_lo and id_hi:
        return "UNRESOLVED", det
    sl, sh = ci(glb), ci(ghb)
    det.update(rule=det.get("rule", "") + "+direction", slope_lo=gl, slope_lo_ci=sl, slope_hi=gh, slope_hi_ci=sh)
    sig = lambda c: 1 if c[0] > 0 else (-1 if c[1] < 0 else 0)
    a, b = sig(sl), sig(sh)
    if a and b:
        return ("SAME_DIRECTION" if a == b else "DRIFTS"), det
    return "UNRESOLVED", det


def aa_gate(logs, rng):
    """Both A/A stages complete and their 95% CIs contain 0; otherwise stop before reading any parameter."""
    out = {}
    for n in AA:
        cl = [t for _, t, k in chunks(n) if k[0] == "AA"]
        if not all(t106.complete(t) for t in cl):
            raise SystemExit(f"T235_AA_INCOMPLETE n={n}: no parameter result is read before the A/A arms finish")
        m = np.array(list(pair_scores(cl, STAGES[n][1]).values()))
        if len(m) != AA[n]:
            raise SystemExit(f"T235_AA n={n}: {len(m)} openings")
        b = elo(m[rng.integers(0, len(m), size=(BOOT, len(m)))].mean(axis=1))
        out[n] = dict(elo=float(elo(m.mean())), ci95=ci(b))
        print(f"T235_AA n={n} {out[n]['elo']:+.1f} [{ci(b)[0]:+.1f}, {ci(b)[1]:+.1f}]", flush=True)
        if not ci(b)[0] <= 0 <= ci(b)[1]:
            out[n]["fail"] = True
            checked = std_frame.paths()[1] / "work/task235/AA_CHECKED"
            if not checked.exists():   # amendment 11/2: check the fixed items first, then read with the label AA_FAIL
                raise SystemExit(f"T235_AA_FAIL n={n}: check opening overlap, abnormal games and hash settings; if no "
                                 f"defect, create {checked} and rerun (results are labelled AA_FAIL, no games added)")
    return out


def load_param(logs, p):
    """{n: {pair: array}} for complete stages, openings ordered by seed and checked to be nested across stages."""
    out, ref = {}, None
    for n in sorted(STAGES, key=lambda n: -STAGES[n][0]):   # largest opening set first
        cl = [(t, k) for _, t, k in chunks(n, [p], aa=False)]
        if not all(t106.complete(t) for t, _ in cl):
            continue
        sc = {q: pair_scores([t for t, k in cl if k[1] == q], STAGES[n][1]) for q in PAIRS}
        keys = sorted(sc["pm"])
        if any(sorted(sc[q]) != keys for q in PAIRS) or len(keys) != STAGES[n][0]:
            raise SystemExit(f"{p} n={n}: pairings do not share the same {STAGES[n][0]} openings")
        if ref is not None and ref[:len(keys)] != keys:
            raise SystemExit(f"{p} n={n}: openings are not the first {len(keys)} of the larger stage")
        ref = ref or keys
        out[n] = {q: np.array([sc[q][k] for k in keys]) for q in PAIRS}
    return out


def legacy_stage(logs, p, rng):
    """Estimates from the first 12.5k stage (100-game chunks), or None if incomplete. Descriptive only."""
    cl = [(t, k) for _, t, k in chunks(12500, [p], aa=False, legacy=True)]
    if not all(t106.complete(t) for t, _ in cl):
        return None
    try:   # a defect in the descriptive stage must not stop the verdicts
        sc = {q: pair_scores([t for t, k in cl if k[1] == q], LEGACY[12500][1]) for q in PAIRS}
    except (SystemExit, ValueError) as e:
        return dict(error=str(e))
    keys = sorted(sc["pm"])
    m = {q: np.array([sc[q][k] for k in keys]) for q in PAIRS}
    pt, bs = stage_fit(m, rng.integers(0, len(keys), size=(BOOT, len(keys))))
    return dict(D=pt[0], x=pt[1], slope=pt[2], D_ci=ci(bs[0]), x_ci=ci(bs[1]), slope_ci=ci(bs[2]))


def decide():
    _repo, data, logs, *_ = std_frame.paths()
    gate = data / "work/task235/OPEN_OK"
    if not gate.exists():   # 11/2 01:41: no result is read before the amendment of the rules is committed
        raise SystemExit(f"T235_NOT_OPENED: {gate} is absent (the amended rules are not committed yet)")
    rng = np.random.default_rng(BOOT_SEED)
    res = {"aa": aa_gate(logs, rng), "params": {}}
    missing = [t.name for n in STAGES for _, t, _ in chunks(n) if not t106.complete(t)]
    if missing:   # amendment 11/2: read only when every stage of every parameter is complete
        raise SystemExit(f"T235_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    aa_fail = any(v.get("fail") for v in res["aa"].values())
    res["aa_fail"] = aa_fail
    draws = strata_draws([STAGES[n][0] for n in STAGES], rng, BOOT)
    for p in PARAMS:
        data = load_param(logs, p)
        st, out = {}, {}
        for n, m in sorted(data.items()):
            pt, bs = stage_fit(m, draws[STAGES[n][0]])
            st[n] = (pt, bs)
            out[n] = dict(D=pt[0], D_ci=ci(bs[0]), x=pt[1], x_ci=ci(bs[1]), slope=pt[2], slope_ci=ci(bs[2]),
                          pairs={q: float(elo(m[q].mean())) for q in PAIRS})
            print(f"T235_STAGE {p} n={n} D={pt[0]:+.1f} [{ci(bs[0])[0]:+.1f}, {ci(bs[0])[1]:+.1f}] "
                  f"x*={pt[1]:+.2f} [{ci(bs[1])[0]:+.2f}, {ci(bs[1])[1]:+.2f}] slope={pt[2]:+.1f} "
                  f"[{ci(bs[2])[0]:+.1f}, {ci(bs[2])[1]:+.1f}] pairs={ {q: round(v, 1) for q, v in out[n]['pairs'].items()} }",
                  flush=True)
        lo_n = min(STAGES)
        for hi_n in sorted(STAGES)[1:]:   # 12.5k -> 100k (8x) and 12.5k -> 400k (32x), both pre-registered
            if lo_n in st and hi_n in st:
                v, det = verdict_of(st, lo_n, hi_n)
                v0, _ = verdict_of(st, lo_n, hi_n, g_path=False)
                out[f"verdict_{hi_n}"], out[f"detail_{hi_n}"], out[f"verdict_orig_{hi_n}"] = v, det, v0
                print(f"T235_VERDICT {p} {lo_n}->{hi_n} {v} (original rule: {v0}){' AA_FAIL' if aa_fail else ''} "
                      f"{json.dumps(det, default=float)}",
                      flush=True)
        leg = legacy_stage(logs, p, rng)
        if leg is not None and "error" in leg:
            out["legacy_12500_chunk100"] = leg
            print(f"T235_LEGACY {p} invalid: {leg['error']}", flush=True)
        elif leg is not None:   # descriptive: the first 12.5k stage with 100-game chunks (state carried over 50 openings)
            out["legacy_12500_chunk100"] = leg
            print(f"T235_LEGACY {p} n=12500 chunk100 D={leg['D']:+.1f} x*={leg['x']:+.2f} {leg['x_ci']} "
                  f"slope={leg['slope']:+.1f} {leg['slope_ci']}", flush=True)
        res["params"][p] = out
    (logs / "task235_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def simulate(D_lo, x_lo, D_hi, x_hi, rng, boot):
    """Games from known quadratics at the lowest and highest stage; returns (stages, verdict, original-rule verdict)."""
    st = {}
    sizes = {min(STAGES): STAGES[min(STAGES)][0], max(STAGES): STAGES[max(STAGES)][0]}
    draws = strata_draws(list(sizes.values()), rng, boot)
    for n, (D, xs) in {min(STAGES): (D_lo, x_lo), max(STAGES): (D_hi, x_hi)}.items():
        E = lambda x: -D * (x - xs) ** 2
        m = {}
        for q, (ia, ib) in PAIRS.items():
            p = 1 / (1 + 10 ** (-(E(ia - 1) - E(ib - 1)) / 400))
            m[q] = rng.binomial(2, p, size=sizes[n]) / 2.0
        st[n] = stage_fit(m, draws[sizes[n]])
    lo, hi = min(STAGES), max(STAGES)
    return st, verdict_of(st, lo, hi)[0], verdict_of(st, lo, hi, g_path=False)[0]


def selftest():
    rng = np.random.default_rng(7)
    hit = 0
    for _ in range(40):   # single stage: x* inside its 95% CI
        D, xs = rng.uniform(10, 40), rng.uniform(-1.0, 1.0)
        st, _v, _v0 = simulate(D, xs, D, xs, rng, 500)
        lo, hi = ci(st[min(STAGES)][1][1])
        hit += lo <= xs <= hi
    print(f"T235_SELFTEST coverage: x* inside its 95% CI in {hit}/40", flush=True)
    cases = {"same x*=0.3, D=20": (20, 0.3, 20, 0.3), "same x*=0, D=30->10": (30, 0.0, 10, 0.0),
             "same x*=0.5, D=25->10": (25, 0.5, 10, 0.5), "flat D=0": (0, 0, 0, 0),
             "drift -0.6 -> +0.6, D=20": (20, -0.6, 20, 0.6), "drift 0 -> +1.0, D=20": (20, 0.0, 20, 1.0),
             "drift 0 -> +1.0, D=20->8": (20, 0.0, 8, 1.0), "drift 0 -> +1.0, D=10": (10, 0.0, 10, 1.0)}
    rates = {}
    for name, args in cases.items():
        rs = [simulate(*args, rng, 500) for _ in range(30)]
        vs, v0s = [r[1] for r in rs], [r[2] for r in rs]
        rates[name] = {v: vs.count(v) for v in sorted(set(vs))}
        print(f"T235_SELFTEST {name}: {rates[name]} (original rule: {dict((v, v0s.count(v)) for v in sorted(set(v0s)))})",
              flush=True)
    null = ["same x*=0.3, D=20", "same x*=0, D=30->10", "same x*=0.5, D=25->10"]
    bad = (hit < 34 or rates["drift -0.6 -> +0.6, D=20"].get("DRIFTS", 0) < 27
           or any(rates[k].get("DRIFTS", 0) > 3 for k in null) or rates["flat D=0"].get("TRANSFERS", 0) > 2
           or rates["drift 0 -> +1.0, D=20"].get("TRANSFERS", 0) > 2)
    if bad:
        raise SystemExit("selftest failed")
    print("T235_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    which = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    if which and any(p not in PARAMS for p in which):
        raise SystemExit(f"unknown parameter in {which}")
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        play_xeon([int(s) for s in sys.argv[2].split(",")], which)
    elif cmd == "local":
        preflight()
        play_local(int(sys.argv[2]), which, int(os.environ.get("T235_LOCAL_PARALLEL", "16")))
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
