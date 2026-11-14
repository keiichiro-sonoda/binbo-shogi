#!/usr/bin/env python3
"""Task 259 (reports/task259_fresh512.md): Task 257's L4 and L8 of the 16 width-512 arms, played again on three
opening sets nobody has played (cf590 / cf591 / cf592), against Task 257's three-set answers (development data since
11/8 06:30). Whether L4's low slope (k 0.657 against the dev k4 0.934) and the L8-over-L4 data contrast (+11.6) come
back with new L4 / L8 games, or were the L4 / L8 games' noise. No method is judged; nothing here changes a rule.

The levels are Task 257's to the letter (t257_guarded512.cheap_chunks with other sets): the wide AVX2 build, L4 =
25,000 / 14,000 / 5,000 nodes, L8 = 12,500 / 7,000 / 2,500, 64 MB hash on both sides, --isready-each-game 1. The answers
are Task 257's chunks (f247fresh, cf570, cf571), read with Task 257's own mask (its two SPRT-cut openings dropped), so
the answer's arm values equal task257_results.json. New and old openings are resampled independently.

    python t259_fresh512.py preflight   fingerprints, names, levels, fresh openings (here and on the Xeon)
    python t259_fresh512.py local       the 1,536 L4 / L8 chunks here (CPU 4-11 and 16-27, 20 at a time, nice 19)
    python t259_fresh512.py power       the readings' rates (writes logs/task259_power.json unless T259_NO_WRITE=1)
    python t259_fresh512.py mock        decide's pipeline on made-up L4 / L8 (writes nothing)
    python t259_fresh512.py decide      once, after every chunk is there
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
import t219_wide as w  # noqa: E402
import t256_guarded as g  # noqa: E402
import t257_guarded512 as b  # noqa: E402

TAG = "task259"
PREFIX = "t259_"
ARMS, REF, D_ARMS, ROUTINE, ENGINE = b.ARMS, b.REF, b.D_ARMS, b.ROUTINE, b.ENGINE
SETS = {f"cf{x // 1000 % 1000}": std_frame.spaced_set(x) for x in (20590000, 20591000, 20592000)}  # cf590..cf592
N_NEW = len(SETS) * 8 * (std_frame.CHUNK // 2) * len(ROUTINE)      # 2,400 opening pairs per arm and level
CPUS = "4-11,16-27"                                                # the trainer keeps 12-15 (pin_trainer.sh); 0-3 free
PARALLEL = int(os.environ.get("T259_LOCAL_PARALLEL", "20"))
TIMING = f"{TAG}_timing.tsv"
BOOT, BOOT_SEED = 10000, 20591108
K4_OLD = 0.6570778187419837                                        # Task 257's L4 slope (task257_results.json judge.k)
Z_LINE = 1.96                                                      # the primary's dev line, as Task 256's slope z
D_CONTRAST_OLD = 11.60040371730662                                 # Task 257's d contrast (d_disagreement.point)


def cheap_chunks(name, div):
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, div, sets=SETS, which=ROUTINE, engine=data / ENGINE)]


def all_names():
    return [t.name for n in ARMS for div in (4, 8) for _, t in cheap_chunks(n, div)]


def fresh_check(logs, remote_names=()):
    """The new sets do not overlap each other, the routine sets or Task 257's sets, and no TSV here or on the Xeon
    but this task's plays their openings (a chunk with seed s draws openings s .. s + n/2 - 1)."""
    import re
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T259: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    others = [u for ss in std_frame.SEED_SETS.values() for u in ss] + [u for ss in b.SETS.values() for u in ss]
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in others):
        raise SystemExit("T259: the sets overlap a routine set or Task 257's sets")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T259: the sets' openings were played before: {other[:3]}")


def preflight(xeon=True):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 16 * 2 * 48 or len(set(names)) != len(names):
        raise SystemExit("T259: chunk names are not 1,536 unique names (16 arms x 2 levels x 48)")
    for n in ARMS:
        for div in (4, 8):
            new, old = cheap_chunks(n, div), b.cheap_chunks(n, div)
            if len(new) != len(old):
                raise SystemExit(f"T259: {n} L{div} has {len(new)} chunks, Task 257 {len(old)}")
            for (c1, t1), (c0, _t0) in zip(new, old):
                drop = lambda c: [str(x) for i, x in enumerate(c) if not (i > 0 and c[i - 1] == "--seed")]
                if drop(c1) != drop(c0):
                    raise SystemExit(f"T259: {t1.name} differs from Task 257's chunk in more than the seed")
    if any(not t106.complete(t) for n in ARMS for _, t in b.answer_chunks(n) + b.cheap_chunks(n, 4) + b.cheap_chunks(n, 8)):
        raise SystemExit("T259: Task 257's chunks are not all there")
    b.check_frame()
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T259_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
    fresh_check(logs, remote)
    done = {f"L{d}": sum(t106.complete(t) for n in ARMS for _, t in cheap_chunks(n, d)) for d in (4, 8)}
    print(f"T259_PREFLIGHT ok chunks={len(names)} complete={done} (of 768 each) xeon_checked={xeon}", flush=True)


# ---------------------------------------------------------------- play
def live_chunk_pids():
    seeds = {str(x) for ss in SETS.values() for x in ss}
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            a = [x.decode(errors="replace") for x in open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")]
        except OSError:
            continue
        if "yane-vs-yane-ex" in a and "--seed" in a and a.index("--seed") + 1 < len(a) and a[a.index("--seed") + 1] in seeds:
            out.append(int(d))
    return out


def play_local():
    """Task 257's play_local with this task's names and CPUs: an flock on a lock file that is never removed (its
    descriptor passed to every chunk), a /proc check that nothing plays these seeds, `setpriv --pdeathsig KILL`,
    nice 19, .part renamed on success; finished chunks are skipped on a rerun."""
    import fcntl
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    lock_fh = open(logs / f"{TAG}_local.lock", "a+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("T259_LOCAL_RUNNING another `local` holds the lock") from None
    live = live_chunk_pids()
    if live:
        raise SystemExit(f"T259_LOCAL_LEFT processes still play these seeds: {live[:5]} (stop them by PID first)")
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"{os.getpid()}\n")
    lock_fh.flush()
    failed = []

    def one(item):
        div, cmd, tsv = item
        if t106.complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        t0 = time.time()
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["setpriv", "--pdeathsig", "KILL", "nice", "-n", "19", "taskset", "-c", CPUS,
                                 str(binbo), *map(str, cmd)], cwd=repo, stdout=fh, stderr=subprocess.STDOUT,
                                pass_fds=(lock_fh.fileno(),)).returncode
        t1 = time.time()
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            with open(logs / TIMING, "a", encoding="utf-8") as fh:
                fh.write(f"{tsv.name}\tL{div}\t{t0:.1f}\t{t1:.1f}\n")
                fh.flush()
                os.fsync(fh.fileno())
            part.rename(tsv)
            print(f"T259_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T259_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    # L4 and L8 of one set and arm next to each other, so a stop midway leaves both levels of the same openings
    items = [(div, c, t) for i in range(len(SETS) * 8 * len(ROUTINE)) for n in ARMS for div in (4, 8)
             for c, t in [cheap_chunks(n, div)[i]]]
    print(f"T259_LOCAL_START chunks={len(items)} parallel={PARALLEL} cpus={CPUS}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, items))
    lock_fh.close()
    if failed:
        raise SystemExit(f"T259_LOCAL_FAILED {len(failed)} chunks, e.g. {failed[:3]}")
    print("T259_LOCAL_DONE", flush=True)


# ---------------------------------------------------------------- reading
def levels(raw_old, raw_new):
    """Old: Task 257's answer, L4 and L8 on Task 257's mask, one resampling of the old openings (all three levels
    together). New: L4 and L8 on the new openings every arm and level has, an independent resampling."""
    import t246_more_arms as t246  # noqa: F401  (padded_scores lives there)
    keep_o = np.all([np.isfinite(v) for x in raw_old.values() for v in x.values()], axis=0)
    keep_n = np.all([np.isfinite(v) for x in raw_new.values() for v in x.values()], axis=0)
    mo, mn = int(keep_o.sum()), int(keep_n.sum())
    io = np.random.default_rng(BOOT_SEED).integers(0, mo, size=(BOOT, mo))
    inew = np.random.default_rng(BOOT_SEED + 1).integers(0, mn, size=(BOOT, mn))
    old = {k: g.t244.arm_boot({n: v[keep_o] for n, v in x.items()}, io) for k, x in raw_old.items()}
    new = {k: g.t244.arm_boot({n: v[keep_n] for n, v in x.items()}, inew) for k, x in raw_new.items()}
    return old, new, (b.N_OPEN - mo, N_NEW - mn)


def rel(level):
    """Arm Elo minus F512's (point, draws)."""
    p, bb = level
    return {n: p[n] - p[REF] for n in ARMS}, {n: bb[n] - bb[REF] for n in ARMS}


def contrast(p, bb):
    """D arms' mean minus the other arms' mean (point, draws)."""
    isd = np.array([n in D_ARMS for n in ARMS])
    pt = np.array([p[n] for n in ARMS])
    dr = np.array([bb[n] for n in ARMS])
    return float(pt[isd].mean() - pt[~isd].mean()), dr[isd].mean(0) - dr[~isd].mean(0)


def arr(lv):
    return np.array([lv[0][n] for n in ARMS]), np.array([lv[1][n] for n in ARMS])


def analyse(old, new, K, dev_levels):
    ans, a4, a8, n4, n8 = old["answer"], old["L4"], old["L8"], new["L4"], new["L8"]
    nb = len(ans[1][REF])
    pooled = {k: ({n: (old[k][0][n] + new[k][0][n]) / 2 for n in ARMS},
                  {n: (old[k][1][n] + new[k][1][n]) / 2 for n in ARMS}) for k in ("L4", "L8")}
    jk = lambda y: g.judge(ans, y, ARMS, K["k4"], g.k4_sd_total(K, g.T4), g.T4)
    j4, j8 = jk(n4), jk(n8)
    rng = np.random.default_rng(BOOT_SEED + 2)
    r4, r8 = rel(n4), rel(n8)
    x, xb = arr(rel(ans))
    att = attenuation(K, dev_levels, x, xb)
    prim = primary(x, xb, *arr(r4), K, att)
    sec = secondary(*arr(r4), *arr(r8), K)
    # descriptive
    ra, ro4, ro8 = rel(ans), rel(a4), rel(a8)
    rp4, rp8 = rel(pooled["L4"]), rel(pooled["L8"])
    con = {lab: contrast(*lv)[0] for lab, lv in (("answer", ra), ("L4_old", ro4), ("L8_old", ro8), ("L4_new", r4),
                                                 ("L8_new", r8), ("L4_pooled", rp4), ("L8_pooled", rp8))}
    k4b = np.random.default_rng(BOOT_SEED + 3).normal(K["k4"], g.k4_sd_total(K, g.T4), nb)
    mpt, mdr = contrast({n: r4[0][n] / K["k4"] for n in ARMS}, {n: r4[1][n] / k4b for n in ARMS})
    apt, adr = contrast(*ra)
    q = rng.normal(0, (g.T4 / K["k4"]) * np.sqrt(0.5), nb)
    d_method = dict(answer=apt, method=mpt, method_minus_answer=mpt - apt, method_minus_answer_ci=g.t240.ci(mdr - adr + q))
    jo4 = jk(a4)
    res_old = np.array([jo4["residual"][n] for n in ARMS])
    res_new = np.array([j4["residual"][n] for n in ARMS])
    jp4, jp8 = jk(pooled["L4"]), jk(pooled["L8"])
    x4 = np.array([rp4[0][n] for n in ARMS])
    x8 = np.array([rp8[0][n] for n in ARMS])
    c512 = float(g.t244.slope(x4, x8))
    tau_pooled = list(g.quirk_tau(np.array([jp4["residual"][n] for n in ARMS]),
                                  np.array([jp4["noise_var"][n] for n in ARMS]), len(ARMS) - 2))
    rule_new = g.apply_rule({"answer": ans, "L4": n4, "L8": n8}, ARMS, K, BOOT_SEED + 4)
    rule_pooled = g.apply_rule({"answer": ans, "L4": pooled["L4"], "L8": pooled["L8"]}, ARMS, K, BOOT_SEED + 5)
    arms = {n: dict(answer=ra[0][n], L4_old=ro4[0][n], L8_old=ro8[0][n], L4_new=r4[0][n], L8_new=r8[0][n],
                    L4_new_ci=g.t240.ci(r4[1][n]), L8_new_ci=g.t240.ci(r8[1][n])) for n in ARMS}
    pick = lambda j: dict(k=j["k"], k_ci=j["k_ci"], chi2=j["chi2"], chi2_line=j["chi2_line"], slope_z=j["slope_z"],
                          verdict=j["verdict"])
    return dict(
        primary=prim, secondary=sec, attenuation=att,
        describe=dict(L4_new=pick(j4), L8_new=pick(j8), L4_old=pick(jo4), L4_pooled=pick(jp4), L8_pooled=pick(jp8),
                      ratio_k8_k4_new=j8["k"] / j4["k"], c_dev=K["c"], c512_pooled_L8_on_L4=c512,
                      contrasts=con, d_effect_new_L4=d_method,
                      residual_corr_old_new_L4=float(np.corrcoef(res_old, res_new)[0, 1]),
                      tau4_pooled=tau_pooled,
                      rule_new=dict(verdict=rule_new["verdict"], flags=rule_new["flags"],
                                    k=(rule_new.get("judge") or {}).get("k")),
                      rule_pooled=dict(verdict=rule_pooled["verdict"], flags=rule_pooled["flags"],
                                       k=(rule_pooled.get("judge") or {}).get("k"))),
        arms=arms)


def report(out, tag="T259"):
    for n, a in out["arms"].items():
        print(f"{tag}_ARM {n}: answer={a['answer']:+.1f} L4 old={a['L4_old']:+.1f} new={a['L4_new']:+.1f} "
              f"L8 old={a['L8_old']:+.1f} new={a['L8_new']:+.1f}", flush=True)
    d = out["describe"]
    print(f"{tag}_DESCRIBE {json.dumps({k: v for k, v in d.items()}, default=float)}", flush=True)
    s = out["secondary"]
    print(f"{tag}_SECONDARY {s['reading']} d contrast {s['d_contrast']:+.1f} [{s['d_contrast_ci'][0]:+.1f}, "
          f"{s['d_contrast_ci'][1]:+.1f}] (Task 257 {s['d_contrast_old']:+.1f})", flush=True)
    p = out["primary"]
    print(f"{tag}_PRIMARY {p['reading']} k4_new={p['k4_new']:.3f} CI (answer fixed) [{p['k4_new_ci_answer_fixed'][0]:.3f}, "
          f"{p['k4_new_ci_answer_fixed'][1]:.3f}] vs Task 257 {p['k4_old']:.3f}; z against the expected dev slope "
          f"{p['k4_expect']:.3f} = {p['z_dev']:+.2f} (SD {p['sd_dev']:.3f}) dropped={out['dropped']}", flush=True)


def raw_old():
    import t246_more_arms as t246
    return {"answer": {n: t246.padded_scores(b.answer_chunks(n)) for n in ARMS},
            "L4": {n: t246.padded_scores(b.cheap_chunks(n, 4)) for n in ARMS},
            "L8": {n: t246.padded_scores(b.cheap_chunks(n, 8)) for n in ARMS}}


def check_old(old):
    """The old levels give Task 257's answers (the file's arm values), so the mask and the reading are the same."""
    _repo, _data, logs, *_ = std_frame.paths()
    prev = json.loads((logs / "task257_results.json").read_text(encoding="utf-8"))["arms"]
    ra = rel(old["answer"])[0]
    bad = [n for n in ARMS if abs(ra[n] - prev[n]["answer"]) > 1e-6]
    if bad:
        raise SystemExit(f"T259: the old answers differ from task257_results.json: {bad}")


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    dry = os.environ.get("T259_NO_WRITE") == "1"
    results, lock = logs / f"{TAG}_results.json", logs / f"{TAG}_decide.lock"
    if not dry:
        if results.exists():
            raise SystemExit(f"T259_ALREADY_DECIDED {results} exists")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise SystemExit(f"T259_DECIDE_LOCKED {lock} exists") from None
    missing = [t.name for n in ARMS for d in (4, 8) for _, t in cheap_chunks(n, d) if not t106.complete(t)]
    if missing:
        if not dry:
            lock.unlink()
        raise SystemExit(f"T259_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    import t246_more_arms as t246
    K, dev_levels = b.frozen_constants()
    ro = raw_old()
    rn = {f"L{d}": {n: t246.padded_scores(cheap_chunks(n, d)) for n in ARMS} for d in (4, 8)}
    old, new, dropped = levels(ro, rn)
    check_old(old)
    out = analyse(old, new, K, dev_levels)
    out["dropped"] = dropped
    if not dry:
        results.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    report(out)


def mock():
    """decide's pipeline with Task 257's own L4 / L8 standing in for the new ones (a code check; writes nothing).
    The primary must then give k4_new = 0.657 and the secondary d contrast = +11.6 (up to the draws)."""
    K, dev_levels = b.frozen_constants()
    ro = raw_old()
    old, new, dropped = levels(ro, {"L4": ro["L4"], "L8": ro["L8"]})
    check_old(old)
    out = analyse(old, new, K, dev_levels)
    out["dropped"] = dropped
    report(out, tag="T259_MOCK")


def classify(lo_fixed, z_dev):
    """lo_fixed: the new L4 slope's CI lower end with the answer fixed at its point (the same answer as Task 257's
    0.657, so the answer's noise cancels in that comparison); z_dev: the new slope against the dev k4 shrunk by the
    answers' noise like here (report 3; reviewer-stats 1st round, 1 and 2)."""
    low, noise = z_dev < -Z_LINE, lo_fixed > K4_OLD
    return "BOTH" if (low and noise) else "LOW_REPEATS" if low else "EARLIER_LOW_WAS_NOISE" if noise else "UNDECIDED"


def attenuation(K, dev_levels, x, xb):
    """1 - (the answers' noise, summed over the arms after centring) / (their spread): here (16 arms, F512's group)
    and in the dev groups (the 16 arms dev_constants uses, each group centred on its own mean). The dev k4 times
    att_here / att_dev is what the new slope would be if L4 behaved as in development."""
    def noise(b_):
        return float(np.var(b_ - b_.mean(0), axis=1).sum())
    norm = {gg: [n for n in g.DEV[gg]["arms"] if n not in g.DEV_FAR] for gg in g.DEV}
    nd = sum(noise(g._arr(dev_levels[gg]["answer"], norm[gg])[1]) for gg in g.DEV)
    att_dev = 1 - nd / K["sxx_dev"]
    sxx = float(((x - x.mean()) ** 2).sum())
    att = 1 - noise(xb) / sxx
    return dict(att_here=att, att_dev=att_dev, noise_here=noise(xb), sxx_here=sxx, noise_dev=nd,
                sxx_dev=K["sxx_dev"], k4_expect=K["k4"] * att / att_dev)


def primary(x, xb, y, yb, K, att):
    """The new L4's slope k on the answer; its CI with the answer fixed (new L4's draws only); its z against the
    expected dev slope with the new L4's draws, the answer's draws and the dev k4's SD (k4_sd_total, the dev arms'
    quirk included) as independent parts. The 16 arms' own quirk is not added: the reading is about these 16 arms."""
    k = float(g.t244.slope(x, y))
    kb_new = g.t244.slope(np.repeat(x[:, None], yb.shape[1], 1), yb)
    kb_ans = g.t244.slope(xb, np.repeat(y[:, None], xb.shape[1], 1))
    sd = float(np.sqrt(np.var(kb_new) + np.var(kb_ans) + g.k4_sd_total(K, g.T4) ** 2))
    lo, hi = g.t240.ci(kb_new)
    z = (k - att["k4_expect"]) / sd
    return dict(reading=classify(lo, z), k4_new=k, k4_new_ci_answer_fixed=[lo, hi], z_dev=z, sd_dev=sd,
                sd_new=float(np.std(kb_new)), sd_answer=float(np.std(kb_ans)), k4_expect=att["k4_expect"],
                k4_old=K4_OLD, k4_dev=K["k4"])


def secondary(y4, y4b, y8, y8b, K):
    """The d contrast (d = L8 - c L4, D arms' mean minus the others') on the new L4 / L8 with c fixed at the dev
    value and the new openings' draws only: the question is whether the same models show it again (reviewer-stats
    1st round, 5), so neither c's uncertainty nor TD is added."""
    isd = np.array([n in D_ARMS for n in ARMS])
    d, db = y8 - K["c"] * y4, y8b - K["c"] * y4b
    pt, dr = float(d[isd].mean() - d[~isd].mean()), db[isd].mean(0) - db[~isd].mean(0)
    lo, hi = g.t240.ci(dr)
    return dict(reading="ABOVE_ZERO" if lo > 0 else "BELOW_ZERO" if hi < 0 else "NOT_SEEN", d_contrast=pt,
                d_contrast_ci=[lo, hi], d_contrast_sd=float(np.std(dr)), d_contrast_old=D_CONTRAST_OLD)


def power(sims=2000):
    """The readings' rates through the readings' own functions (report 3; gpt-6.1-sol 1st round: the CI is a
    percentile one, not point +- 0.156). The old answer stays as it is (point and draws). Under a true slope s of L4
    on that answer (the models and the answer fixed, so no quirk is drawn), a new L4 = s x answer + one realisation
    of the L4 games' noise (one bootstrap replicate's deviation of Task 257's L4), its draws = that + all the
    replicates' deviations in a shuffled order (independent of the answer's draws, as new openings are). L8 = c x the
    L4 without noise + dD on the D arms + the same replicate's L8 deviation (its games share the openings)."""
    K, dev_levels = b.frozen_constants()
    ro = raw_old()
    old, _new, _dropped = levels(ro, {"L4": ro["L4"], "L8": ro["L8"]})
    check_old(old)
    x, xb = arr(rel(old["answer"]))
    p4, b4 = arr(rel(old["L4"]))
    p8, b8 = arr(rel(old["L8"]))
    att = attenuation(K, dev_levels, x, xb)
    print(f"T259_POWER_ATT {att}", flush=True)
    dev4, dev8 = b4 - p4[:, None], b8 - p8[:, None]
    nb = xb.shape[1]
    isd = np.array([n in D_ARMS for n in ARMS])
    rng = np.random.default_rng(BOOT_SEED + 10)
    out = {}
    cases = [(s_, 0.0) for s_ in (0.657, 0.75, 0.80, 0.85, round(att["k4_expect"], 3), 0.96)] + \
            [(0.657, 6.0), (0.657, D_CONTRAST_OLD)]
    for s_, dD in cases:
        cnt, sec = {}, {}
        for _ in range(sims):
            j = rng.integers(nb)
            perm = rng.permutation(nb)
            y4 = s_ * x + dev4[:, j]
            y8 = K["c"] * s_ * x + dD * isd + dev8[:, j]
            r = primary(x, xb, y4, y4[:, None] + dev4[:, perm], K, att)["reading"]
            cnt[r] = cnt.get(r, 0) + 1
            rs = secondary(y4, y4[:, None] + dev4[:, perm], y8, y8[:, None] + dev8[:, perm], K)["reading"]
            sec[rs] = sec.get(rs, 0) + 1
        key = f"s={s_} dD={dD:.1f}"
        out[key] = dict(primary={k: v / sims for k, v in sorted(cnt.items())},
                        secondary={k: v / sims for k, v in sorted(sec.items())})
        print(f"T259_POWER {key} primary {out[key]['primary']} secondary {out[key]['secondary']}", flush=True)
    if os.environ.get("T259_NO_WRITE") != "1":
        _repo, _data, logs, *_ = std_frame.paths()
        (logs / f"{TAG}_power.json").write_text(json.dumps(dict(sims=sims, attenuation=att, rates=out), indent=1),
                                               encoding="utf-8")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "power":
        power()
    elif cmd == "local":
        preflight(xeon=False)
        play_local()
    elif cmd == "mock":
        mock()
    elif cmd == "decide":
        decide()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
