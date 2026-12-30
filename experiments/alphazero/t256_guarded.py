#!/usr/bin/env python3
"""Task 256: a guarded cheap judge for type 1, frozen on the 18 dev arms, then checked once on Task 252's sealed
exam (reports/task256_guarded.md).

The method: play every arm at L4 (1/4 nodes) and L8 (1/8 nodes). An arm whose L8 disagrees with c x its L4 (the
dev slope of L8 on L4) by |z| >= 3 is flagged as "its weakness changes with depth" and goes to the answer frame;
every other arm's difference is its L4 difference divided by the dev slope k4 of L4 on the answer. Task 255 (dev,
after the result) found the two thinned bases at z -7.6 / -5.7 and the other 16 dev arms within |z| < 2.

    python t256_guarded.py dev          the frozen constants (c, k4, tau4, tau_d) and the rule on the dev groups
    python t256_guarded.py power        the simulated confirmation (gates G1 and G2 of the pre-registration)
    python t256_guarded.py preflight    exam fingerprints, frame, names, fresh openings (no game, no strength)
    python t256_guarded.py xeon <arm>   one exam arm's answer frame on the Xeon (queue job)
    python t256_guarded.py enqueue      one Xeon queue job per exam arm
    python t256_guarded.py local        the exam's L4 and L8 chunks on this machine (CPU 4-27, 24 at a time)
    python t256_guarded.py decide       once, after every chunk is there: the verdict
    python t256_guarded.py selftest     names, counts, the rule on the dev groups
"""

from __future__ import annotations

import hashlib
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
import t244_lowfi_fresh as t244  # noqa: E402
import t246_more_arms as t246  # noqa: E402
import t250_confirm256 as t250  # noqa: E402
import t254_two_depth as t254  # noqa: E402
import t255_l4_g250 as t255  # noqa: E402

TAG = "task256"
PREFIX = "t256_"
REF = "task205_F204"
EXAM = ["task252_base_drop3000cp", "task252_fin_drop3000cp", "task252_base_lrdecay", "task252_fin_lrdecay",
        "task252_base_power25", "task252_fin_power25", "task252_base_half", "task252_fin_half",
        "task252_base_quarter", "task252_fin_quarter"]
ARMS = [REF] + EXAM                                   # 11, all of Task 252's (2.1: none dropped or added by value)
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20520000, 20521000, 20522000)}   # Task 252 2.3
KNOWN_FAIL = ["task252_base_drop3000cp", "task252_fin_drop3000cp"]   # Task 252 2.4: reported apart (descriptive)
NEW_KIND = ["task252_base_power25", "task252_fin_power25"]            # Task 252 2.4: reported apart (descriptive)
# Task 252 1's expectations (F204-relative, answer frame), for the power simulation only, never for a verdict
PRED = {REF: 0.0, "task252_base_drop3000cp": -70.0, "task252_fin_drop3000cp": -5.0,
        "task252_base_lrdecay": -16.0, "task252_fin_lrdecay": -20.0, "task252_base_power25": -45.0,
        "task252_fin_power25": -5.0, "task252_base_half": -65.0, "task252_fin_half": -8.0,
        "task252_base_quarter": -110.0, "task252_fin_quarter": -20.0}
NN_BYTES = t250.NN_BYTES
N_OPEN = 2400
BOOT, BOOT_SEED = 10000, 20561106
DEV_SEEDS = {"g246": 20561107, "g250": 20561108}
Z_FLAG = 2.25         # |z| of L8 - c L4 (about the arms' median) at or above this flags an arm (2.5 before the 2nd round)
# the method's claim on per-model quirks (Elo SD), used in the rule's variances: L4 about k4's line (dev point 5.2,
# 95% CI upper end 12.0) and d = L8 - c L4 (dev point 0.9, upper end 9.2); the gates are simulated at these values
T4, TD = 8.0, 4.0
MAX_FLAGS = 3         # more flags than this: NOT_CHEAP (the cost passes about 0.37 + 4/11)
K_MIN = t244.K_MIN    # 0.5
Z_SLOPE = 1.96        # |k - k4_dev| / SD above this: SLOPE_SHIFT
CHI2_Q = 0.99         # the residual chi-square line (unflagged arms, n - 2 dof, tau4^2 added to each variance)
PARALLEL = int(os.environ.get("T256_LOCAL_PARALLEL", "24"))

def chi2_cdf(x, k):
    """Regularised lower incomplete gamma P(k/2, x/2) by its series (no scipy in the venv)."""
    import math
    if x <= 0:
        return 0.0
    a, z = k / 2.0, x / 2.0
    term = total = 1.0 / a
    n = 0
    while term > total * 1e-15 and n < 10000:
        n += 1
        term *= z / (a + n)
        total += term
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * total


def chi2_ppf(q, k):
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chi2_cdf(mid, k) < q else (lo, mid)
    return (lo + hi) / 2


# ---------------------------------------------------------------- the dev data (Task 246's and Task 250's arms)
DEV = {
    "g246": dict(arms=list(t246.ARMS), answer=t246.answer_chunks, L4=lambda n: t246.cheap_chunks(n, 4),
                 L8=lambda n: t246.cheap_chunks(n, 8)),
    "g250": dict(arms=list(t250.ARMS), answer=t250.answer_chunks, L4=t255.l4_chunks, L8=t250.cheap_chunks),
}
DEV_FAR = list(t250.FAR)   # named in Task 250 before any game; the only depth-dependent kind the dev data has


def dev_levels(g, boot=BOOT):
    """Arm Elo (point, draws) at the answer, L4 and L8 on the openings all three levels and all arms have."""
    G = DEV[g]
    am = {n: t240.pair_scores(G["answer"](n)) for n in G["arms"]}
    l4 = {n: t246.padded_scores(G["L4"](n)) for n in G["arms"]}
    l8 = {n: t246.padded_scores(G["L8"](n)) for n in G["arms"]}
    d = dict(answer=am, L4=l4, L8=l8)
    for name, x in d.items():
        if any(len(v) != N_OPEN for v in x.values()):
            raise SystemExit(f"T256: dev {g} {name} has {sorted({len(v) for v in x.values()})} openings")
    keep = np.all([np.isfinite(v) for x in d.values() for v in x.values()], axis=0)
    m = int(keep.sum())
    idx = np.random.default_rng(DEV_SEEDS[g]).integers(0, m, size=(boot, m))
    return {k: t244.arm_boot({n: v[keep] for n, v in x.items()}, idx) for k, x in d.items()}, N_OPEN - m


def _arr(level, arms):
    p, b = level
    return np.array([p[n] for n in arms]), np.array([b[n] for n in arms])


def pooled_slope(pairs):
    """Slope of y on x pooled over groups, each group centred on its own mean: pairs = [(x, y), ...] with arms on
    axis 0 (a trailing draws axis is allowed)."""
    num = sum(((x - x.mean(0)) * (y - y.mean(0))).sum(0) for x, y in pairs)
    den = sum(((x - x.mean(0)) ** 2).sum(0) for x, y in pairs)
    return num / den


def quirk_tau(r, v, dof):
    """Per-arm quirk SD by Paule-Mandel: tau with sum r^2 / (v + tau^2) = dof (0 if the noise explains it all), and
    the 95% CI's upper end: tau with the sum at the chi-square 2.5% point."""
    q = lambda t: float((r ** 2 / (v + t ** 2)).sum())
    def solve(target):
        if q(0.0) <= target:
            return 0.0
        lo, hi = 0.0, 200.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if q(mid) > target else (lo, mid)
        return (lo + hi) / 2
    return solve(dof), solve(chi2_ppf(0.025, dof))


def dev_constants(levels):
    """c (L8 on L4), k4 (L4 on the answer), tau4 (L4's quirk about k4's line), tau_d (d = L8 - c L4's quirk), each
    pooled over the 16 dev arms that are not the thinned bases, every group centred on its own mean."""
    norm = {g: [n for n in DEV[g]["arms"] if n not in DEV_FAR] for g in DEV}
    A = {g: {lv: _arr(levels[g][lv], norm[g]) for lv in ("answer", "L4", "L8")} for g in DEV}
    c = float(pooled_slope([(A[g]["L4"][0], A[g]["L8"][0]) for g in DEV]))
    cb = pooled_slope([(A[g]["L4"][1], A[g]["L8"][1]) for g in DEV])
    k4 = float(pooled_slope([(A[g]["answer"][0], A[g]["L4"][0]) for g in DEV]))
    k4b = pooled_slope([(A[g]["answer"][1], A[g]["L4"][1]) for g in DEV])
    sxx = float(sum(((A[g]["answer"][0] - A[g]["answer"][0].mean()) ** 2).sum() for g in DEV))
    sxx4 = float(sum(((A[g]["L4"][0] - A[g]["L4"][0].mean()) ** 2).sum() for g in DEV))
    dof = sum(len(norm[g]) for g in DEV) - len(DEV) - 1   # 16 arms less two group means and the slope
    r4, v4, rd, vd = [], [], [], []
    for g in DEV:
        xa, xab = A[g]["answer"]
        y4, y4b = A[g]["L4"]
        y8, y8b = A[g]["L8"]
        cen = lambda a: a - a.mean(0)
        r4.append(cen(y4) - k4 * cen(xa))
        v4.append(np.var(cen(y4b) - k4 * cen(xab), axis=1))
        rd.append(cen(y8) - c * cen(y4))
        vd.append(np.var(cen(y8b) - c * cen(y4b), axis=1))
    tau4, tau4_hi = quirk_tau(np.concatenate(r4), np.concatenate(v4), dof)
    taud, taud_hi = quirk_tau(np.concatenate(rd), np.concatenate(vd), dof)
    return dict(c=c, c_sd=float(np.std(cb)), k4=k4, k4_sd=float(np.std(k4b)), k4_ci=t240.ci(k4b), sxx_dev=sxx,
                sxx4_dev=sxx4, tau4=tau4, tau4_hi=tau4_hi, tau_d=taud, tau_d_hi=taud_hi, dof=dof,
                arms={g: norm[g] for g in DEV}, q4=dict(r=np.concatenate(r4).tolist(), v=np.concatenate(v4).tolist()),
                qd=dict(r=np.concatenate(rd).tolist(), v=np.concatenate(vd).tolist()))


def c_sd_total(K, tau_d):
    """c's SD with the dev arms' quirks of d (tau_d^2 / Sxx of the dev L4): the draws resample openings, not models
    (reviewer-stats, 1st round)."""
    return float(np.sqrt(K["c_sd"] ** 2 + tau_d ** 2 / K["sxx4_dev"]))


def k4_sd_total(K, tau4):
    return float(np.sqrt(K["k4_sd"] ** 2 + tau4 ** 2 / K["sxx_dev"]))


# ---------------------------------------------------------------- the rule (frozen with the constants)
def guard(l4, l8, arms, c, c_draws, tau_d):
    """Flags: e_i = (L8_i - c L4_i) - median over the arms; z_i = e_i / sqrt(var over draws + tau_d^2).
    c's draws carry the dev slope's uncertainty into e's variance."""
    y4, y4b = _arr(l4, arms)
    y8, y8b = _arr(l8, arms)
    d = y8 - c * y4
    db = y8b - c_draws[None, :] * y4b
    e = d - np.median(d)
    eb = db - np.median(db, axis=0)[None, :]
    sd = np.sqrt(np.var(eb, axis=1) + tau_d ** 2)
    z = e / sd
    return dict(zip(arms, e.tolist())), dict(zip(arms, z.tolist())), [n for n, zz in zip(arms, z) if abs(zz) >= Z_FLAG]


def judge(ans, l4, arms, k4, k4_sd_all, tau4):
    """On the unflagged arms: the slope k of L4 on the answer, the residual chi-square (each residual's variance
    over the draws plus tau4^2, CHI2_Q line at n - 2 dof), and the slope against the dev k4. The slopes' SDs carry
    the quirks too (tau4^2 / Sxx on each side: the draws resample openings, not models)."""
    x, xb = _arr(ans, arms)
    y, yb = _arr(l4, arms)
    k = float(t244.slope(x, y))
    kb = t244.slope(xb, yb)
    cen = lambda a: a - a.mean(0)
    r = cen(y) - k * cen(x)
    v0 = np.var(cen(yb) - k * cen(xb), axis=1)
    v = v0 + tau4 ** 2
    stat = float((r ** 2 / v).sum())
    line = float(chi2_ppf(CHI2_Q, len(arms) - 2))
    k_ci = t240.ci(kb)
    sxx = float(((x - x.mean()) ** 2).sum())
    sd = float(np.sqrt(np.var(kb) + tau4 ** 2 / sxx + k4_sd_all ** 2))
    z = (k - k4) / sd
    if stat > line:
        verdict = "NOT_CONFIRMED_BIASED"
    elif k_ci[0] < K_MIN:
        verdict = "NOT_CONFIRMED_FLAT"
    else:
        verdict = "CONFIRMED" if abs(z) <= Z_SLOPE else "SLOPE_SHIFT"
    return dict(k=k, k_ci=k_ci, k_sd=float(np.std(kb)), chi2=stat, chi2_line=line, slope_z=float(z),
                verdict=verdict, residual=dict(zip(arms, r.tolist())), residual_z=dict(zip(arms, (r / v ** 0.5).tolist())),
                noise_var=dict(zip(arms, v0.tolist())))


def apply_rule(lv, arms, K, seed):
    """The whole method on one group: flags, then the judge on the unflagged arms (if not too many flags)."""
    nb = len(next(iter(lv["L4"][1].values())))
    c_draws = np.random.default_rng(seed).normal(K["c"], c_sd_total(K, TD), nb)
    e, z, flags = guard(lv["L4"], lv["L8"], arms, K["c"], c_draws, TD)
    out = dict(e=e, z=z, flags=flags)
    if len(flags) > MAX_FLAGS:
        out.update(verdict="NOT_CHEAP")
        return out
    j = judge(lv["answer"], lv["L4"], [n for n in arms if n not in flags], K["k4"], k4_sd_total(K, T4), T4)
    out.update(judge=j, verdict=j["verdict"])
    return out


def dev(write=False):
    """The frozen constants and the rule on the dev groups. Only the `dev` command writes task256_dev.json (gpt-6.1-sol,
    1st round: decide recomputed through here and overwrote the frozen file)."""
    _repo, _data, logs, *_ = std_frame.paths()
    levels, dropped = {}, {}
    for g in DEV:
        levels[g], dropped[g] = dev_levels(g)
    K = dev_constants(levels)
    print(f"T256_DEV_CONSTANTS c={K['c']:.4f} (SD {K['c_sd']:.4f}) k4={K['k4']:.4f} (SD {K['k4_sd']:.4f}, "
          f"CI {K['k4_ci'][0]:.3f}..{K['k4_ci'][1]:.3f}) tau4={K['tau4']:.2f} (hi {K['tau4_hi']:.2f}) "
          f"tau_d={K['tau_d']:.2f} (hi {K['tau_d_hi']:.2f}) dof={K['dof']} dropped={dropped}", flush=True)
    res = {}
    for g in DEV:
        r = apply_rule(levels[g], DEV[g]["arms"], K, DEV_SEEDS[g] + 100)
        res[g] = r
        zs = " ".join(f"{n.split('_', 1)[1][:22]}:{r['z'][n]:+.2f}" for n in DEV[g]["arms"])
        print(f"T256_DEV_RULE {g} flags={r['flags']} verdict={r['verdict']}"
              + (f" k={r['judge']['k']:.3f} chi2={r['judge']['chi2']:.2f}/{r['judge']['chi2_line']:.2f} "
                 f"slope_z={r['judge']['slope_z']:+.2f}" if 'judge' in r else ""), flush=True)
        print(f"T256_DEV_Z {g} {zs}", flush=True)
    out = dict(constants={k: v for k, v in K.items()}, dropped=dropped, rule=res)
    if write and os.environ.get("T256_NO_WRITE") != "1":
        (logs / "task256_dev.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return K, levels


# ---------------------------------------------------------------- the exam's games
TIMING = f"{TAG}_timing.tsv"


def answer_chunks(name):
    import xeon_frame
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in xeon_frame.chunk_list(name, SETS, std_frame.ANCHORS_TASK203, std_frame.FV_DEFAULT)]


def cheap_chunks(name, div):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in t216.chunk_list(name, std_frame.FV_DEFAULT, div, sets=SETS)]


def all_names():
    return [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8)]


def fresh_check(logs, remote_names=()):
    """Task 250's check on Task 252's sets: no overlap with each other, the routine sets, or any TSV here or on the
    Xeon but this task's own (a chunk with seed s draws openings s .. s + n/2 - 1)."""
    import re
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("T256: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("T256: the sets overlap a routine seed set")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T256: the sets' openings were played before: {other[:3]}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_frame_local():
    """Task 252 2.2 / 2.3: the exam models' nn.bin fingerprints and this machine's frame (L4 / L8 play here)."""
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    rec = json.loads((logs / "task252_models.json").read_text(encoding="utf-8"))
    for n in EXAM:
        p = data / "eval_dirs" / n / "nn.bin"
        if not p.exists() or p.stat().st_size != NN_BYTES or sha256(p) != rec["models"][n]:
            raise SystemExit(f"T256: eval_dirs/{n}/nn.bin is missing or not the fingerprint Task 252 recorded")
    fr = rec["frame"]
    want = {repo / "target/release/binbo-shogi": fr["binbo-shogi (local)"], yane: fr["candidate engine"],
            data / "eval_dirs" / REF / "nn.bin": fr["F204 nn.bin"],
            anchors["tanuki"][0]: fr["tanuki engine"], anchors["tanuki"][1] / "nn.bin": fr["tanuki nn.bin"],
            anchors["aoba"][0]: fr["aoba engine"], anchors["aoba"][1] / "nn.bin": fr["aoba nn.bin"]}
    bad = [str(p) for p, h in want.items() if sha256(p) != h]
    if bad:
        raise SystemExit(f"T256: the local frame differs from Task 252's record: {bad}")


def check_frame_xeon():
    import xeon_frame
    _repo, _data, logs, *_ = std_frame.paths()
    files = json.loads((logs / "task252_models.json").read_text(encoding="utf-8"))["frame_xeon"]["files"]
    r = xeon_frame.ssh("cd " + xeon_frame.REMOTE + " && sha256sum " + " ".join(files), check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T256_XEON_UNREACHABLE rc={r.returncode} while checking the frame")
    got = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
    bad = [f for f, h in files.items() if got.get(f) != h]
    if bad:
        raise SystemExit(f"T256: the Xeon frame differs from Task 252's record: {bad}")


def preflight(xeon=True):
    _repo, _data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 11 * 144 or len(set(names)) != len(names) or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("T256: chunk names are not 1,584 unique t256_ names (11 arms x 3 levels x 48)")
    for n in ARMS:
        a, c4, c8 = answer_chunks(n), cheap_chunks(n, 4), cheap_chunks(n, 8)
        for div, cl in ((4, c4), (8, c8)):
            for (ca, _), (c1, t1) in zip(a, cl):
                if any(str(ca[ca.index(k) + 1]) != str(c1[c1.index(k) + 1]) for k in ("--seed", "--b-bin", "--b-eval")):
                    raise SystemExit(f"T256: {t1.name} is not on its answer chunk's seed and yardstick")
                nodes = (int(c1[c1.index("--a-nodes") + 1]), int(c1[c1.index("--b-nodes") + 1]))
                want = (std_frame.NODES // div, int(ca[ca.index("--b-nodes") + 1]) // div)
                if nodes != want or c1[-2:] != ["--isready-each-game", "1"]:
                    raise SystemExit(f"T256: {t1.name} plays {nodes}, expected {want} with --isready-each-game 1")
    check_frame_local()
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T256_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        check_frame_xeon()
    fresh_check(logs, remote)
    done = sum(t106.complete(t) for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8))
    print(f"T256_PREFLIGHT ok arms={len(ARMS)} chunks={len(names)} complete={done} xeon_checked={xeon}", flush=True)


def xeon(arm):
    """One exam arm's answer frame on the Xeon, with Task 250's reviewed lock and remote-run code (t250.remote_run,
    t250.pre_import; t250.PREFIX is set to this task's so pre_import finds t256_ chunks)."""
    import signal
    import xeon_frame
    if arm not in ARMS:
        raise SystemExit(f"T256: {arm} is not an arm")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    preflight()
    t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*) "
                        f"{t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; *) test -f $d/chunks.sh && "
                        f"! test -f $d/DONE && echo $d;; esac; done; true", check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T256_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]} "
                         f"(reports/task256_guarded.md 止まったとき)")
    a = answer_chunks(arm)
    t250.pre_import(xeon_frame, a, f"task256_{arm}_answer")
    t250.remote_run(xeon_frame, arm, a, xeon_frame.PARALLEL, f"task256_{arm}_answer")
    missing = [t.name for _, t in a if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T256_MISSING {arm}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T256_ARM_DONE {arm}", flush=True)


def enqueue():
    """One queue job per arm, named 260_t256_<i>_<arm>.sh: after Task 253's 250_t253_x8.sh."""
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    for i, n in enumerate(ARMS):
        name = f"260_t256_{i:02d}_{n}.sh"
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T256_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t256_guarded.py xeon {n}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T256_ENQUEUED {job}", flush=True)


def live_chunk_pids():
    """PIDs of local yane-vs-yane-ex processes playing one of this task's opening seeds (the cf520-cf522 seeds are
    this task's only: fresh_check), read from /proc without matching our own command line."""
    seeds = {str(x) for ss in SETS.values() for x in ss}
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            argv = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        a = [x.decode(errors="replace") for x in argv]
        if "yane-vs-yane-ex" in a and "--seed" in a and a.index("--seed") + 1 < len(a) and a[a.index("--seed") + 1] in seeds:
            out.append(int(d))
    return out


def play_local():
    """Task 255's local player for the exam's L4 and L8 (CPUs 4-27, nice 19, .part renamed on success), with
    (gpt-6.1-sol, 1st to 3rd rounds) an flock on a lock file that is never removed, its descriptor inherited by every
    chunk process (the kernel frees it only when this process and every chunk process have ended, so a second start
    cannot take it while any of them lives), a check after taking it that no process plays one of this task's seeds,
    and every chunk under `setpriv --pdeathsig KILL` so it dies with its parent thread."""
    import fcntl
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    lock_fh = open(logs / f"{TAG}_local.lock", "a+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("T256_LOCAL_RUNNING another `local` holds the lock") from None
    live = live_chunk_pids()
    if live:
        raise SystemExit(f"T256_LOCAL_LEFT processes still play this task's seeds: {live[:5]} (stop them by PID first)")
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
            # the lock's descriptor goes to the child too (gpt-6.1-sol, 3rd round): the flock holds while any chunk
            # process (or an engine it started) lives, so a restart cannot start even if this parent died between the
            # fork and setpriv's prctl
            rc = subprocess.run(["setpriv", "--pdeathsig", "KILL", "nice", "-n", "19", "taskset", "-c", "4-27",
                                 str(binbo), *map(str, cmd)], cwd=repo, stdout=fh, stderr=subprocess.STDOUT,
                                pass_fds=(lock_fh.fileno(),)).returncode
        t1 = time.time()
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            with open(logs / TIMING, "a", encoding="utf-8") as fh:
                fh.write(f"{tsv.name}\tL{div}\t{t0:.1f}\t{t1:.1f}\n")
                fh.flush()
                os.fsync(fh.fileno())
            part.rename(tsv)
            print(f"T256_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T256_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    items = [(div, c, t) for div in (4, 8) for n in ARMS for c, t in cheap_chunks(n, div)]
    print(f"T256_LOCAL_START chunks={len(items)} parallel={PARALLEL} binbo={t254.t244_sha(binbo)}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, items))
    lock_fh.close()
    if failed:
        raise SystemExit(f"T256_LOCAL_FAILED {len(failed)} chunks, e.g. {failed[:3]}")
    print("T256_LOCAL_DONE", flush=True)


def exam_levels():
    """Arm Elo (point, draws) at the answer, L4 and L8 on the openings every level and arm has. Every level reads
    through t246.padded_scores, so a chunk the harness's SPRT stopped drops its missing openings from all arms and
    levels (gpt-6.1-sol, 1st round: t240.pair_scores stops on a 99-game chunk)."""
    am = {n: t246.padded_scores(answer_chunks(n)) for n in ARMS}
    l4 = {n: t246.padded_scores(cheap_chunks(n, 4)) for n in ARMS}
    l8 = {n: t246.padded_scores(cheap_chunks(n, 8)) for n in ARMS}
    d = dict(answer=am, L4=l4, L8=l8)
    for name, x in d.items():
        if any(len(v) != N_OPEN for v in x.values()):
            raise SystemExit(f"T256: exam {name} has {sorted({len(v) for v in x.values()})} openings")
    keep = np.all([np.isfinite(v) for x in d.values() for v in x.values()], axis=0)
    m = int(keep.sum())
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    return {k: t244.arm_boot({n: v[keep] for n, v in x.items()}, idx) for k, x in d.items()}, N_OPEN - m


def seconds_per_game():
    _repo, _data, logs, *_ = std_frame.paths()
    want = {f"L{div}": {t.name for n in ARMS for _, t in cheap_chunks(n, div)} for div in (4, 8)}
    last = {}
    for line in open(logs / TIMING, encoding="utf-8"):
        name, kind, t0, t1 = line.rstrip("\n").split("\t")
        if kind not in want or name not in want[kind]:
            raise SystemExit(f"T256_TIMING_BAD {name} ({kind})")
        last[(kind, name)] = float(t1) - float(t0)
    acc = {}
    for (kind, name), sec in last.items():
        acc.setdefault(f"{kind}_{'tanuki' if '_tanuki' in name else 'aoba'}", []).append(sec / std_frame.CHUNK)
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


DEV_RANGE = (-100.3, 13.2)   # the dev answers' F204-relative range (Task 246: D2w_lazy -100.3, FD +13.2; Task 250 in it)
RANGE_MARGIN = 20.0          # an exam arm more than this outside DEV_RANGE is "outside the dev range"
UNTESTED_WITHIN = 40.0       # drop3000cp's base within this of F204 at the answer: the guard is not tested here
SPREAD_MIN = 6000.0          # the answers' sum of squares about their mean below this: the slope tests are weak


def readings(res, arms, K):
    """The pre-registered readings (report 6) that depend on the answer and on the rule's numbers only."""
    out = {}
    kb = "task252_base_drop3000cp"
    out["guard_untested"] = abs(arms[kb]["answer"]) <= UNTESTED_WITHIN
    # one-sided on the judge's residual z (its variance holds T4^2): an over-stated thinned base sits below the line
    # (reviewer-stats, 2nd round: the method - answer CI holds no quirk and fired 17% without a miss). "Untested"
    # comes first: if the guard was not tested, no miss is read.
    j0 = res.get("judge")
    if out["guard_untested"] or arms[kb]["flagged"] or not j0:
        out["guard_missed"] = False if (out["guard_untested"] or arms[kb]["flagged"]) else None
    else:
        out["guard_missed"] = bool(j0["residual_z"][kb] < -2.0)
    ans = np.array([arms[n]["answer"] for n in ARMS])
    out["answer_spread"] = float(((ans - ans.mean()) ** 2).sum())
    out["spread_small"] = out["answer_spread"] < SPREAD_MIN
    j = res.get("judge")
    if j:
        lo, hi = DEV_RANGE
        outside = [n for n in j["residual_z"] if arms[n]["answer"] < lo - RANGE_MARGIN or arms[n]["answer"] > hi + RANGE_MARGIN]
        top = max(j["residual_z"], key=lambda n: abs(j["residual_z"][n]))
        out["outside_dev_range"] = outside
        out["top_residual"] = [top, j["residual_z"][top]]
        if res["verdict"] == "NOT_CONFIRMED_BIASED":
            rest = [n for n in j["residual_z"] if n != top]
            sub = judge(LV_CACHE["answer"], LV_CACHE["L4"], rest, K["k4"], k4_sd_total(K, T4), T4)
            if top in outside and sub["chi2"] <= sub["chi2_line"]:
                out["biased_reading"] = "CURVES_OUTSIDE_RANGE"
            elif top not in outside and abs(j["residual_z"][top]) > 3 and sub["chi2"] <= sub["chi2_line"]:
                out["biased_reading"] = "ONE_HIDDEN_KIND"
            else:
                out["biased_reading"] = "QUIRK_LARGER_THAN_CLAIM"
    return out


LV_CACHE = {}


def decide():
    """Once, after every chunk of the 11 arms is there (gpt-6.1-sol, 1st round): a lock file taken with O_EXCL and an
    existing results file both stop a second run; T256_NO_WRITE=1 (dry runs) takes no lock and writes nothing. The
    constants are re-derived from the dev data without writing and must equal the frozen ones."""
    _repo, _data, logs, *_ = std_frame.paths()
    dry = os.environ.get("T256_NO_WRITE") == "1"
    results, lock = logs / "task256_results.json", logs / "task256_decide.lock"
    if not dry:
        if results.exists():
            raise SystemExit(f"T256_ALREADY_DECIDED {results} exists: the exam is used once")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise SystemExit(f"T256_DECIDE_LOCKED {lock} exists: another decide ran or runs") from None
    missing = [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8)
               if not t106.complete(t)]
    if missing:
        if not dry:
            lock.unlink()
        raise SystemExit(f"T256_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    frozen = json.loads((logs / "task256_dev.json").read_text(encoding="utf-8"))["constants"]
    K, _levels = dev(write=False)
    for key in ("c", "c_sd", "k4", "k4_sd", "sxx_dev", "sxx4_dev"):
        if abs(K[key] - frozen[key]) > 1e-9 * max(1.0, abs(frozen[key])):
            raise SystemExit(f"T256: dev constant {key} is {K[key]}, frozen {frozen[key]}")
    lv, dropped = exam_levels()
    LV_CACHE.update(lv)
    res = apply_rule(lv, ARMS, K, BOOT_SEED + 1)
    pa, ba = lv["answer"]
    p4, b4 = lv["L4"]
    p8, b8 = lv["L8"]
    nb = len(ba[REF])
    k4b = np.random.default_rng(BOOT_SEED + 2).normal(K["k4"], k4_sd_total(K, T4), nb)
    arms = {}
    for n in ARMS:
        flagged = n in res["flags"]
        meth = (pa[n] - pa[REF]) if flagged else (p4[n] - p4[REF]) / K["k4"]
        methb = (ba[n] - ba[REF]) if flagged else (b4[n] - b4[REF]) / k4b
        mma = methb - (ba[n] - ba[REF])
        arms[n] = dict(answer=pa[n] - pa[REF], L4=p4[n] - p4[REF], L8=p8[n] - p8[REF], z=res["z"][n],
                       e=res["e"][n], flagged=flagged, method=meth, method_minus_answer=meth - (pa[n] - pa[REF]),
                       method_minus_answer_ci=t240.ci(mma) if not flagged else [0.0, 0.0])
        arms[n]["L4_ratio_over_k4"] = arms[n]["L4"] / arms[n]["answer"] / K["k4"] if abs(arms[n]["answer"]) > 20 else None
    pairs = {}
    unflagged = [n for n in ARMS if n not in res["flags"]]
    for i, a in enumerate(unflagged):
        for b in unflagged[i + 1:]:
            lo, hi = t240.ci(ba[a] - ba[b])
            clo, chi = t240.ci((b4[a] - b4[b]) / K["k4"])
            pairs[f"{a} - {b}"] = dict(answer=pa[a] - pa[b], method=(p4[a] - p4[b]) / K["k4"],
                                       answer_label=t243.label(lo, hi), method_label=t243.label(clo, chi))
    agree = sum(v["answer_label"] == v["method_label"] for v in pairs.values())
    j = res.get("judge")
    exam_tau = None
    if j:
        names = list(j["residual"])
        r = np.array([j["residual"][n] for n in names])
        v0 = np.array([j["noise_var"][n] for n in names])
        exam_tau = list(quirk_tau(r, v0, len(names) - 2))
    l4_only = judge(lv["answer"], lv["L4"], ARMS, K["k4"], k4_sd_total(K, T4), T4)   # descriptive: no guard
    rd = readings(res, arms, K)
    sec = seconds_per_game()
    full = json.loads((logs / "task254_results.json").read_text(encoding="utf-8"))["seconds_per_game"]
    fsum = full["full_tanuki"] + full["full_aoba"]
    ratio = {div: (sec[f"L{div}_tanuki"] + sec[f"L{div}_aoba"]) / fsum for div in (4, 8)}
    cost = ratio[4] + ratio[8] + (len(res["flags"]) + (1 if res["flags"] else 0)) / len(ARMS)
    out = dict(verdict=res["verdict"], flags=res["flags"], judge=j, arms=arms, dropped=dropped,
               pairs=pairs, pairs_agree=[agree, len(pairs)], seconds_per_game=sec, constants=K, exam_tau4=exam_tau,
               l4_only=l4_only, readings=rd, time_ratio={f"L{d}": v for d, v in ratio.items()}, method_cost=cost,
               known_fail={n: arms[n] for n in KNOWN_FAIL}, new_kind={n: arms[n] for n in NEW_KIND},
               rule=dict(Z_FLAG=Z_FLAG, T4=T4, TD=TD, MAX_FLAGS=MAX_FLAGS, CHI2_Q=CHI2_Q, Z_SLOPE=Z_SLOPE, K_MIN=K_MIN))
    if not dry:
        results.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for n in ARMS:
        a = arms[n]
        print(f"T256_ARM {n}: answer={a['answer']:+.1f} L4={a['L4']:+.1f} L8={a['L8']:+.1f} z={a['z']:+.2f}"
              f"{' FLAG' if a['flagged'] else ''} method={a['method']:+.1f} method-answer={a['method_minus_answer']:+.1f} "
              f"[{a['method_minus_answer_ci'][0]:+.1f}, {a['method_minus_answer_ci'][1]:+.1f}]", flush=True)
    print(f"T256_PAIRS labels agree {agree}/{len(pairs)} (unflagged pairs); seconds/game {sec}; time ratio "
          f"L4 {ratio[4]:.3f} L8 {ratio[8]:.3f}; method cost {cost:.3f}", flush=True)
    print(f"T256_DESCRIBE L4 alone on all 11 arms: {l4_only['verdict']} k={l4_only['k']:.3f} "
          f"chi2={l4_only['chi2']:.2f}/{l4_only['chi2_line']:.2f} slope_z={l4_only['slope_z']:+.2f}; exam tau4 "
          f"(point, upper end) {exam_tau}; readings {rd}", flush=True)
    jj = j or {}
    print(f"T256_VERDICT {res['verdict']} flags={res['flags']} k={jj.get('k')} chi2={jj.get('chi2')}/"
          f"{jj.get('chi2_line')} slope_z={jj.get('slope_z')} dropped={dropped}", flush=True)


# ---------------------------------------------------------------- the simulated confirmation
F4_DEV, F8_DEV = 1.558, 2.233   # Task 255: the thinned bases at L4 / L8 against the normal arms' scaling


def noise_model(levels):
    """The arm Elo noise of (answer, L4, L8) from the dev draws: W = one arm's 3x3 covariance, C = two arms' 3x3
    cross-covariance (same openings), each averaged over the 18 dev arms / the arm pairs within a group."""
    W, C, nw, nc = np.zeros((3, 3)), np.zeros((3, 3)), 0, 0
    for g in DEV:
        arms = DEV[g]["arms"]
        X = np.array([[levels[g][lv][1][n] for lv in ("answer", "L4", "L8")] for n in arms])   # arms x 3 x B
        X = X - X.mean(axis=2, keepdims=True)
        B = X.shape[2]
        for i in range(len(arms)):
            W += X[i] @ X[i].T / (B - 1)
            nw += 1
            for j in range(i + 1, len(arms)):
                cc = X[i] @ X[j].T / (B - 1)
                C += (cc + cc.T) / 2
                nc += 1
    return W / nw, C / nc


def sampler(W, C, n, rng):
    """Draws of n arms x 3 levels from the exchangeable covariance (block W on the diagonal, C off it)."""
    S = np.kron(np.eye(n), W - C) + np.kron(np.ones((n, n)), C)
    val, vec = np.linalg.eigh(S)
    root = vec * np.sqrt(np.clip(val, 0, None))
    return lambda size: (rng.standard_normal((size, 3 * n)) @ root.T).reshape(size, n, 3)


def tau_confidence(K, key, u):
    """A draw from the Q-profile confidence distribution of a dev quirk SD (key "q4" or "qd"): P(tau <= t) =
    1 - F(Q(t)) with Q(t) = sum r^2 / (v + t^2) and F the chi-square cdf at the dev dof (13)."""
    r, v = np.array(K[key]["r"]), np.array(K[key]["v"])
    q = lambda t: float((r ** 2 / (v + t ** 2)).sum())
    target = chi2_ppf(1 - u, K["dof"])
    if q(0.0) <= target:
        return 0.0
    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if q(mid) > target else (lo, mid)
    return (lo + hi) / 2


def tau_below(K, key, t):
    r, v = np.array(K[key]["r"]), np.array(K[key]["v"])
    return 1 - chi2_cdf(float((r ** 2 / (v + t ** 2)).sum()), K["dof"])


def simulate(K, W, C, sims, draws, tau4, tau_d, kind=None, s=1.0, hidden=None, r=1.0, kscale=1.0, pred_scale=1.0,
             weighted=False, seed=0):
    """Verdict counts and flag rates of the confirmation on the 11 exam arms with PRED (x pred_scale) as the answer.
    kind: an arm whose L4 / L8 are F4_DEV / F8_DEV times the normal scaling (s scales the excess);
    hidden: an arm whose L4 and L8 are both r times the normal scaling (L8 = c L4, so no disagreement);
    kscale: every arm's true L4 slope is kscale x k4; weighted: each run draws tau4 and tau_d from their dev
    confidence distributions. The observed dev constants are drawn about K's with the openings' SD and the dev arms'
    quirks at the run's tau (reviewer-stats, 1st round: the quirk part was missing here though the rule has it)."""
    rng = np.random.default_rng(seed)
    n = len(ARMS)
    draw = sampler(W, C, n, rng)
    mu = pred_scale * np.array([PRED[a] for a in ARMS])
    counts, flagged, flag_n = {}, {a: 0 for a in ARMS}, []
    kind_flag_conf = kind_noflag_conf = 0
    for _ in range(sims):
        if weighted:
            tau4, tau_d = tau_confidence(K, "q4", rng.random()), tau_confidence(K, "qd", rng.random())
        t4 = kscale * K["k4"] * mu + rng.normal(0, tau4, n)
        t8 = K["c"] * t4 + rng.normal(0, tau_d, n)
        if kind is not None:
            i = ARMS.index(kind)
            t4[i] = K["k4"] * mu[i] * (1 + s * (F4_DEV - 1))
            t8[i] = K["c"] * K["k4"] * mu[i] * (1 + s * (F8_DEV - 1))
        if hidden is not None:
            i = ARMS.index(hidden)
            t4[i] = r * K["k4"] * mu[i]
            t8[i] = K["c"] * t4[i]
        truth = np.stack([mu, t4, t8], axis=1)
        obs = truth + draw(1)[0]
        boot = obs[None] + draw(draws)                         # draws x arms x 3
        lv = {name: ({a: float(obs[i, j]) for i, a in enumerate(ARMS)},
                     {a: boot[:, i, j] for i, a in enumerate(ARMS)})
              for j, name in enumerate(("answer", "L4", "L8"))}
        Ko = dict(K, c=float(rng.normal(K["c"], c_sd_total(K, tau_d))), k4=float(rng.normal(K["k4"], k4_sd_total(K, tau4))))
        res = apply_rule(lv, ARMS, Ko, int(rng.integers(1 << 30)))
        counts[res["verdict"]] = counts.get(res["verdict"], 0) + 1
        for a in res["flags"]:
            flagged[a] += 1
        flag_n.append(len(res["flags"]))
        if kind is not None and res["verdict"] == "CONFIRMED":
            if kind in res["flags"]:
                kind_flag_conf += 1
            else:
                kind_noflag_conf += 1
    return dict(verdicts={k: v / sims for k, v in sorted(counts.items())}, flag_rate={a: v / sims for a, v in flagged.items()},
                any_flag=float(np.mean(np.array(flag_n) > 0)), mean_flags=float(np.mean(flag_n)),
                kind_flagged_and_confirmed=kind_flag_conf / sims if kind else None,
                kind_unflagged_and_confirmed=kind_noflag_conf / sims if kind else None)


def power(sims=2000, draws=400):
    K, levels = dev(write=False)
    W, C = noise_model(levels)
    p4, pd = tau_below(K, "q4", T4), tau_below(K, "qd", TD)
    print(f"T256_NOISE sd answer/L4/L8 = {np.sqrt(np.diag(W)).round(2).tolist()} cross-arm cov diag = "
          f"{np.diag(C).round(2).tolist()}; P(tau4 <= {T4}) = {p4:.3f}, P(tau_d <= {TD}) = {pd:.3f}", flush=True)
    kb = "task252_base_drop3000cp"
    claim, point, hi = dict(tau4=T4, tau_d=TD), dict(tau4=K["tau4"], tau_d=K["tau_d"]), dict(tau4=K["tau4_hi"], tau_d=K["tau_d_hi"])
    cases = [
        ("G1_null_at_claim", dict(claim)),
        ("null_tau_point", dict(point)),
        ("null_tau_hi", dict(hi)),
        ("null_weighted", dict(claim, weighted=True)),
        ("null_pred0.6_at_claim", dict(claim, pred_scale=0.6)),
        ("G2_kind_s1_at_claim", dict(claim, kind=kb, s=1.0)),
        ("kind_s1_tau_point", dict(point, kind=kb, s=1.0)),
        ("kind_s1_tau_hi", dict(hi, kind=kb, s=1.0)),
        ("kind_s1_weighted", dict(claim, kind=kb, s=1.0, weighted=True)),
        ("kind_s1_pred0.6_at_claim", dict(claim, kind=kb, s=1.0, pred_scale=0.6)),
        ("kind_s0.75_at_claim", dict(claim, kind=kb, s=0.75)),
        ("kind_s0.5_at_claim", dict(claim, kind=kb, s=0.5)),
        ("hidden_power25_r1.5_at_claim", dict(claim, hidden="task252_base_power25", r=1.5)),
        ("hidden_half_r1.5_at_claim", dict(claim, hidden="task252_base_half", r=1.5)),
        ("hidden_quarter_r1.5_at_claim", dict(claim, hidden="task252_base_quarter", r=1.5)),
        ("slope_x0.8_at_claim", dict(claim, kscale=0.8)),
        ("slope_x1.2_at_claim", dict(claim, kscale=1.2)),
    ]
    out = {}
    for i, (name, kw) in enumerate(cases):
        res = simulate(K, W, C, sims, draws, seed=256100 + i, **kw)
        out[name] = res
        extra = (f" kind flagged&CONFIRMED={res['kind_flagged_and_confirmed']:.3f} unflagged&CONFIRMED="
                 f"{res['kind_unflagged_and_confirmed']:.3f} kind flag={res['flag_rate'][kb]:.3f}") if "kind" in kw else ""
        print(f"T256_POWER {name}: {res['verdicts']} any_flag={res['any_flag']:.3f}{extra}", flush=True)
    g1 = 1 - out["G1_null_at_claim"]["verdicts"].get("CONFIRMED", 0)
    g2f = out["G2_kind_s1_at_claim"]["flag_rate"][kb]
    g2 = out["G2_kind_s1_at_claim"]["kind_flagged_and_confirmed"]
    gates = dict(G1_false_fail=g1, G1_pass=bool(g1 <= 0.10), G2_flag=g2f, G2_flagged_and_confirmed=g2,
                 G2_pass=bool(g2 >= 0.8), P_tau4_le_T4=p4, P_tau_d_le_TD=pd,
                 weighted_false_fail=1 - out["null_weighted"]["verdicts"].get("CONFIRMED", 0))
    print(f"T256_GATES {gates}", flush=True)
    if os.environ.get("T256_NO_WRITE") != "1":
        _repo, _data, logs, *_ = std_frame.paths()
        (logs / "task256_power.json").write_text(json.dumps(dict(cases=out, gates=gates, sims=sims, draws=draws),
                                                            indent=1), encoding="utf-8")
    return gates


def selftest():
    """No game, no exam strength: names and pairing, the chi-square helper, the rule on the dev groups."""
    assert abs(chi2_ppf(0.95, 7) - 14.067) < 1e-3 and abs(chi2_ppf(0.99, 9) - 21.666) < 1e-3
    preflight(xeon=False)
    K, levels = dev(write=False)
    for g in DEV:
        r = apply_rule(levels[g], DEV[g]["arms"], K, DEV_SEEDS[g] + 100)
        want = sorted(DEV_FAR) if g == "g250" else []
        assert sorted(r["flags"]) == want and r["verdict"] == "CONFIRMED", (g, r["flags"], r["verdict"])
    print("T256_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "dev":
        dev(write=True)
    elif cmd == "power":
        power()
    elif cmd == "preflight":
        preflight()
    elif cmd == "xeon" and len(sys.argv) == 3:
        xeon(sys.argv[2])
    elif cmd == "enqueue":
        preflight()
        enqueue()
    elif cmd == "local":
        preflight(xeon=False)
        play_local()
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
