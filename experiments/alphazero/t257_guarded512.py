#!/usr/bin/env python3
"""Task 257: Task 256's guarded cheap judge, frozen as it is, on Task 247's 16 width-512 arms (F512 as the
reference, answers about -19 .. +60), to see whether it holds at width 512 and above the reference
(reports/task257_guarded512.md).

Nothing of the method changes: the constants (c, k4 from task256_dev.json, re-derived and compared), the rule
(t256_guarded.apply_rule: Z_FLAG, T4, TD, MAX_FLAGS, CHI2_Q, Z_SLOPE, K_MIN) and the levels (L4 = 1/4 and L8 = 1/8
of every node count, 64 MB hash on both sides, --isready-each-game 1, the answers' openings and sides).
The answers are three sets against the two routine yardsticks (tanuki 56k, aoba 20k; micro is not part of the
method), 4,800 games per arm like Task 256: Task 247's f247fresh (already played on the Xeon) and two new sets
cf570 / cf571 (played here on the Xeon queue with Task 250's reviewed remote code). The power simulation showed
that f247fresh alone (1,600 games per arm) falsely fails about 0.43 of the time. L4 and L8 play on this machine
with the same wide AVX2 build as the answers.

    python t257_guarded512.py preflight   fingerprints, local and Xeon frame, names, fresh openings (no strength)
    python t257_guarded512.py power       the simulated confirmation at this exam's size (gate G1)
    python t257_guarded512.py mock        the whole decide pipeline on made-up L4 / L8 (writes nothing)
    python t257_guarded512.py xeon <arm>  one arm's answer chunks on cf570 / cf571 on the Xeon (queue job)
    python t257_guarded512.py enqueue     one Xeon queue job per arm, and the decide job last
    python t257_guarded512.py local       the L4 and L8 chunks on this machine (CPU 4-27, 24 at a time)
    python t257_guarded512.py decide      once, after every chunk is there: the verdict
    python t257_guarded512.py selftest    names, counts, the frozen constants, the rule on the dev groups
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
import t247_factorial as t247  # noqa: E402
import t256_guarded as g  # noqa: E402

TAG = "task257"
PREFIX = "t257_"
REF = t247.F512                                                   # task219_F512
ARMS = [t247.fin_name(c, e) for c, e in t247.ARMS]                # 16, Task 247's order; none dropped or added
CELL = {t247.fin_name(c, e): (c, e) for c, e in t247.ARMS}
D_ARMS = [n for n in ARMS if "D" in CELL[n][0]]                   # data x2 (chunks 0-31): reported apart
SETS_OLD = dict(t247.SETS)                                        # f247fresh = spaced_set(20347000), Task 247's answers
SETS_NEW = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20570000, 20571000)}   # cf570, cf571
SETS = {**SETS_OLD, **SETS_NEW}
ROUTINE = dict(std_frame.ANCHORS_TASK203)                                 # tanuki 56k, aoba 20k (the method's yardsticks)
N_OPEN = len(SETS) * 8 * (std_frame.CHUNK // 2) * len(ROUTINE)    # 2,400 opening pairs per arm, as in Task 256
ENGINE = "engines/yaneuraou_wide/wide-avx2"                       # the answers' build (t219_wide.ENGINE_XEON)
BOOT, BOOT_SEED = 10000, 20571107
PARALLEL = int(os.environ.get("T257_LOCAL_PARALLEL", "24"))
TIMING = f"{TAG}_timing.tsv"
SPREAD_MIN = g.SPREAD_MIN                                         # 6,000 (Task 256 6), kept as it is
DEV_RANGE = (-100.3, 13.2)                                        # Task 256's dev range, relative to each group's reference
RANGE_MARGIN = 20.0
# fingerprints read on 11/7 before any L4 / L8 game of these arms (task247 ones equal work/task247/exports.json)
SHA = {
    "binbo-shogi": "0e33eb4a726369e1f24169e416fc4ca1e084dbb38406cfda873e0ab88d29d157",
    ENGINE: "d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942",
}
NN_PREFIX = {
    "task219_F512": "a876a447bbe5", "task247_fin_e1": "90ca5400b332", "task242_fin_c0-31": "5438d1f3bff7",
    "task247_fin_c0-31-e1": "aaca6bda1012", "task247_fin_lrdecay": "f02307fd2a73",
    "task247_fin_lrdecay-e1": "8f5d05f8e762", "task247_fin_lam07": "fb86eed585f4", "task247_fin_lam07-e1": "ff4be1ead21e",
    "task247_fin_c0-31-lrdecay": "130a9999fef2", "task247_fin_c0-31-lrdecay-e1": "af69c19df832",
    "task247_fin_c0-31-lam07": "63e0f0a3c40c", "task247_fin_c0-31-lam07-e1": "15686f905a1b",
    "task247_fin_lrdecay-lam07": "e9ac1d5ccee7", "task247_fin_lrdecay-lam07-e1": "b85f8fd0c998",
    "task247_fin_c0-31-lrdecay-lam07": "15c0e3d5b894", "task247_fin_c0-31-lrdecay-lam07-e1": "38237299e682",
}


# ---------------------------------------------------------------- names
def old_answer_chunks(name):
    """Task 247's f247fresh chunks of this arm against the two routine yardsticks (same names as t247.arm_chunks)."""
    return [([*c, "--isready-each-game", "1"], t) for c, t in w.chunk_list(name, 1, sets=SETS_OLD, which=ROUTINE,
                                                                           prefix_tag="")]


def new_answer_chunks(name):
    """This task's answer chunks on cf570 / cf571 (Task 247's frame: wide AVX2 build, 100k nodes, default hash)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS_NEW, which=ROUTINE, prefix_tag="", engine=data / ENGINE)]


def answer_chunks(name):
    return old_answer_chunks(name) + new_answer_chunks(name)


def cheap_chunks(name, div):
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, div, sets=SETS, which=ROUTINE, engine=data / ENGINE)]


def all_names():
    return [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8)]


def own_names():
    return set(all_names()) | t247.all_arm_tsvs()          # Task 247's micro chunks on f247fresh are its own too


def fresh_check(logs, remote_names=()):
    """The three sets' chunks do not overlap each other or the routine sets, and no TSV here or on the Xeon but
    Task 247's own and this task's plays their openings (a chunk with seed s draws openings s .. s + n/2 - 1)."""
    import re
    own = own_names()
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("T257: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("T257: the sets overlap a routine seed set")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T257: the sets' openings were played before: {other[:3]}")


# ---------------------------------------------------------------- frame
def check_frame():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    bad = []
    if g.sha256(repo / "target/release/binbo-shogi") != SHA["binbo-shogi"]:
        bad.append("target/release/binbo-shogi")
    if g.sha256(data / ENGINE) != SHA[ENGINE]:
        bad.append(ENGINE)
    exports = json.loads((data / t247.WORK / "exports.json").read_text(encoding="utf-8"))
    for n in ARMS:
        h = g.sha256(data / "eval_dirs" / n / "nn.bin")
        if not h.startswith(NN_PREFIX[n]) or (n in exports and exports[n] != h):
            bad.append(f"eval_dirs/{n}/nn.bin")
    fr = json.loads((logs / "task252_models.json").read_text(encoding="utf-8"))["frame"]
    want = {anchors["tanuki"][0]: fr["tanuki engine"], anchors["tanuki"][1] / "nn.bin": fr["tanuki nn.bin"],
            anchors["aoba"][0]: fr["aoba engine"], anchors["aoba"][1] / "nn.bin": fr["aoba nn.bin"]}
    bad += [str(p) for p, h in want.items() if g.sha256(p) != h]
    if bad:
        raise SystemExit(f"T257: the local frame differs from its record: {bad}")


def check_frame_xeon():
    """The Xeon's binbo-shogi and yardsticks as Task 252 recorded them (Task 256 played with them), and its wide
    AVX2 build as here (Task 247's answers played with it)."""
    import xeon_frame
    _repo, _data, logs, *_ = std_frame.paths()
    files = dict(json.loads((logs / "task252_models.json").read_text(encoding="utf-8"))["frame_xeon"]["files"])
    files.pop("eval_dirs/task205_F204/nn.bin", None)
    files[ENGINE] = SHA[ENGINE]
    r = xeon_frame.ssh("cd " + xeon_frame.REMOTE + " && sha256sum " + " ".join(files), check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T257_XEON_UNREACHABLE rc={r.returncode} while checking the frame")
    got = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
    bad = [f for f, h in files.items() if got.get(f) != h]
    if bad:
        raise SystemExit(f"T257: the Xeon frame differs from its record: {bad}")


def preflight(xeon=True):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 16 * 144 or len(set(names)) != len(names):
        raise SystemExit("T257: chunk names are not 2,304 unique names (16 arms x 3 levels x 48)")
    if not all(t.name.startswith(PREFIX) for n in ARMS for _, t in new_answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8)):
        raise SystemExit("T257: a chunk this task plays is not named t257_")
    for n in ARMS:
        if any(not t106.complete(t) for _, t in old_answer_chunks(n)):
            raise SystemExit(f"T257: Task 247's answer chunks of {n} are not all there")
        a = answer_chunks(n)
        for (ca, ta) in new_answer_chunks(n):
            hashes = [ca[i + 1] for i, x in enumerate(ca) if x in ("--a-opt", "--b-opt")]
            if hashes or int(ca[ca.index("--a-nodes") + 1]) != std_frame.NODES or ca[-2:] != ["--isready-each-game", "1"]:
                raise SystemExit(f"T257: {ta.name} is not Task 247's answer frame")
        for div in (4, 8):
            for (ca, _), (c1, t1) in zip(a, cheap_chunks(n, div)):
                if any(str(ca[ca.index(k) + 1]) != str(c1[c1.index(k) + 1]) for k in ("--seed", "--b-bin", "--b-eval", "--a-eval", "--a-bin")):
                    raise SystemExit(f"T257: {t1.name} is not on its answer chunk's seed, yardstick, arm and build")
                nodes = (int(c1[c1.index("--a-nodes") + 1]), int(c1[c1.index("--b-nodes") + 1]))
                want = (std_frame.NODES // div, int(ca[ca.index("--b-nodes") + 1]) // div)
                hashes = [c1[i + 1] for i, x in enumerate(c1) if x in ("--a-opt", "--b-opt")]
                if nodes != want or hashes != ["USI_Hash=64", "USI_Hash=64"] or c1[-2:] != ["--isready-each-game", "1"]:
                    raise SystemExit(f"T257: {t1.name} plays {nodes} {hashes}, expected {want}, 64 MB, no carry-over")
        if any(str(c[c.index("--a-bin") + 1]) != str(data / ENGINE) for c, _ in a):
            raise SystemExit(f"T257: an answer chunk of {n} does not play the wide AVX2 build")
    check_frame()
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T257_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        check_frame_xeon()
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for n in ARMS for _, t in f(n)) for k, f in
            (("new_answer", new_answer_chunks), ("L4", lambda n: cheap_chunks(n, 4)), ("L8", lambda n: cheap_chunks(n, 8)))}
    print(f"T257_PREFLIGHT ok arms={len(ARMS)} chunks={len(names)} complete={done} (of 512 / 768 / 768) "
          f"xeon_checked={xeon}", flush=True)


def xeon(arm):
    """One arm's cf570 / cf571 answer chunks on the Xeon, with Task 250's reviewed lock and remote-run code
    (t250.remote_run, t250.pre_import; t250.PREFIX set to this task's so pre_import finds t257_ chunks), as t256."""
    import signal
    import xeon_frame
    if arm not in ARMS:
        raise SystemExit(f"T257: {arm} is not an arm")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    preflight()
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; *) test -f $d/chunks.sh && "
                        f"! test -f $d/DONE && echo $d;; esac; done; true", check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T257_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]} "
                         f"(reports/task257_guarded512.md 止まったとき)")
    a = new_answer_chunks(arm)
    g.t250.pre_import(xeon_frame, a, f"task257_{arm}_answer")
    g.t250.remote_run(xeon_frame, arm, a, xeon_frame.PARALLEL, f"task257_{arm}_answer")
    missing = [t.name for _, t in a if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T257_MISSING {arm}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T257_ARM_DONE {arm}", flush=True)


def enqueue():
    """One queue job per arm (280_t257_<i>_<arm>.sh), then the decide job (290_t257_decide.sh), which stops with
    T257_INCOMPLETE (and frees its lock) if the local L4 / L8 are not done yet."""
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    jobs = [(f"280_t257_{i:02d}_{n}.sh", f"$VENV_PY experiments/alphazero/t257_guarded512.py xeon {n}")
            for i, n in enumerate(ARMS)]
    jobs.append(("290_t257_decide.sh", "$VENV_PY experiments/alphazero/t257_guarded512.py decide"))
    for name, line in jobs:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T257_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n{line}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T257_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- local games (Task 256's player, renamed)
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
    """t256_guarded.play_local with this task's names: an flock on a lock file that is never removed, its descriptor
    passed to every chunk process, a /proc check that nothing plays f247fresh's seeds, every chunk under
    `setpriv --pdeathsig KILL`, CPUs 4-27, nice 19, .part renamed on success."""
    import fcntl
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    lock_fh = open(logs / f"{TAG}_local.lock", "a+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("T257_LOCAL_RUNNING another `local` holds the lock") from None
    live = live_chunk_pids()
    if live:
        raise SystemExit(f"T257_LOCAL_LEFT processes still play f247fresh's seeds: {live[:5]} (stop them by PID first)")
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
            print(f"T257_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T257_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    items = [(div, c, t) for div in (4, 8) for n in ARMS for c, t in cheap_chunks(n, div)]
    print(f"T257_LOCAL_START chunks={len(items)} parallel={PARALLEL}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, items))
    lock_fh.close()
    if failed:
        raise SystemExit(f"T257_LOCAL_FAILED {len(failed)} chunks, e.g. {failed[:3]}")
    print("T257_LOCAL_DONE", flush=True)


# ---------------------------------------------------------------- reading
def raw_levels():
    """Per-opening pair scores (NaN where an SPRT stop cut a chunk) at the answer, L4 and L8."""
    import t246_more_arms as t246
    return {"answer": {n: t246.padded_scores(answer_chunks(n)) for n in ARMS},
            "L4": {n: t246.padded_scores(cheap_chunks(n, 4)) for n in ARMS},
            "L8": {n: t246.padded_scores(cheap_chunks(n, 8)) for n in ARMS}}


def levels_from(d):
    """Arm Elo (point, draws) on the openings every level and arm has, one shared resampling of the openings."""
    for name, x in d.items():
        if any(len(v) != N_OPEN for v in x.values()):
            raise SystemExit(f"T257: {name} has {sorted({len(v) for v in x.values()})} openings")
    keep = np.all([np.isfinite(v) for x in d.values() for v in x.values()], axis=0)
    m = int(keep.sum())
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    return {k: g.t244.arm_boot({n: v[keep] for n, v in x.items()}, idx) for k, x in d.items()}, N_OPEN - m


def effects(level):
    """Task 247's main effects on one level's arm Elo (point, draws): + arms' mean minus - arms' mean (8 vs 8)."""
    p, b = level
    out = {}
    for f, test in (("D", lambda c, e: "D" in c), ("W", lambda c, e: "W" in c), ("R", lambda c, e: "R" in c),
                    ("F (1 epoch - 2)", lambda c, e: e == 1)):
        plus = [n for n in ARMS if test(*CELL[n])]
        minus = [n for n in ARMS if not test(*CELL[n])]
        out[f] = (float(np.mean([p[n] for n in plus]) - np.mean([p[n] for n in minus])),
                  np.mean([b[n] for n in plus], axis=0) - np.mean([b[n] for n in minus], axis=0))
    return out


def secondaries(lv, K, res, k4b, c_draws):
    """The pre-registered secondaries (report 5 / 6, reviewer-stats 1st round, 3 and 4):
    - each factor's effect (8 vs 8 arms) at the answer and by the method (unflagged arms L4 / k4, flagged arms at
      the answer), method - answer with a CI that holds the method's quirk: D, W and R compare 4 bases with 4 bases
      and the two arms of a base share their quirk, so (T4 / k4)^2 (1/4 + 1/4) is added; F (within a base) gets none.
    - the disagreement contrast: mean over the D arms of d = L8 - c L4 minus the mean over the other arms, its CI
      with c drawn and TD^2 (1/4 + 1/4) added (the same base sharing). The median that the guard subtracts cancels."""
    pa, ba = lv["answer"]
    p4, b4 = lv["L4"]
    p8, b8 = lv["L8"]
    nb = len(ba[REF])
    rng = np.random.default_rng(BOOT_SEED + 4)
    meth_level = ({n: (pa[n] if n in res["flags"] else pa[REF] + (p4[n] - p4[REF]) / K["k4"]) for n in ARMS},
                  {n: (ba[n] if n in res["flags"] else ba[REF] + (b4[n] - b4[REF]) / k4b) for n in ARMS})
    ea, em = effects(lv["answer"]), effects(meth_level)
    q_sd = (g.T4 / K["k4"]) * np.sqrt(0.5)
    eff = {}
    for f in ea:
        extra = rng.normal(0, q_sd, nb) if f in ("D", "W", "R") else 0.0
        eff[f] = dict(answer=ea[f][0], answer_ci=g.t240.ci(ea[f][1]), method=em[f][0],
                      method_minus_answer=em[f][0] - ea[f][0],
                      method_minus_answer_ci=g.t240.ci(em[f][1] - ea[f][1] + extra))
    isd = np.array([n in D_ARMS for n in ARMS])
    d_pt = np.array([p8[n] - K["c"] * p4[n] for n in ARMS])
    d_b = np.array([b8[n] - c_draws * b4[n] for n in ARMS])
    con = float(d_pt[isd].mean() - d_pt[~isd].mean())
    con_b = d_b[isd].mean(0) - d_b[~isd].mean(0) + rng.normal(0, g.TD * np.sqrt(0.5), nb)
    return eff, dict(point=con, ci=g.t240.ci(con_b))


def readings(res, arms, lv, K):
    """The pre-registered readings (report 6) that depend on the answers and the rule's numbers only."""
    out = {}
    ans = np.array([arms[n]["answer"] for n in ARMS])
    out["answer_spread"] = float(((ans - ans.mean()) ** 2).sum())
    out["spread_small"] = out["answer_spread"] < SPREAD_MIN
    out["d_arms_flagged"] = [n for n in res["flags"] if n in D_ARMS]
    j = res.get("judge")
    if j:
        lo, hi = DEV_RANGE
        outside = [n for n in j["residual_z"] if arms[n]["answer"] < lo - RANGE_MARGIN or arms[n]["answer"] > hi + RANGE_MARGIN]
        top = max(j["residual_z"], key=lambda n: abs(j["residual_z"][n]))
        out["outside_dev_range"] = outside
        out["top_residual"] = [top, j["residual_z"][top]]
        rz = [j["residual_z"][n] for n in D_ARMS if n in j["residual_z"]]
        out["d_arms_mean_residual_z"] = float(np.mean(rz)) if rz else None
        if res["verdict"] == "NOT_CONFIRMED_BIASED":
            rest = [n for n in j["residual_z"] if n != top]
            sub = g.judge(lv["answer"], lv["L4"], rest, K["k4"], g.k4_sd_total(K, g.T4), g.T4)
            if top in outside and sub["chi2"] <= sub["chi2_line"]:
                out["biased_reading"] = "CURVES_OUTSIDE_RANGE"
            elif top not in outside and abs(j["residual_z"][top]) > 3 and sub["chi2"] <= sub["chi2_line"]:
                out["biased_reading"] = "ONE_HIDDEN_KIND"
            else:
                out["biased_reading"] = "QUIRK_LARGER_THAN_CLAIM"
    return out


def answer_by_set(raw):
    """Descriptive (report 5; gpt-6.1-sol 1st round): each arm's answer - F512 on f247fresh alone (seen before this
    task) and on cf570 + cf571 alone (new), on the openings every level and arm has. The answer and cheap chunk lists
    run set by set in SETS's order, f247fresh first (its first 8 x 50 x 2 = 800 pairs)."""
    keep = np.all([np.isfinite(v) for x in raw.values() for v in x.values()], axis=0)
    n_old = len(SETS_OLD) * 8 * (std_frame.CHUNK // 2) * len(ROUTINE)
    pos = np.arange(N_OPEN)
    out = {}
    for label, part in (("f247fresh", pos < n_old), ("cf570_cf571", pos >= n_old)):
        m = keep & part
        k = int(m.sum())
        idx = np.random.default_rng(BOOT_SEED + 3).integers(0, k, size=(BOOT, k))
        p, b = g.t244.arm_boot({n: raw["answer"][n][m] for n in ARMS}, idx)
        out[label] = {n: dict(diff=p[n] - p[REF], ci=g.t240.ci(b[n] - b[REF])) for n in ARMS}
    x = np.array([out["f247fresh"][n]["diff"] for n in ARMS if n != REF])
    y = np.array([out["cf570_cf571"][n]["diff"] for n in ARMS if n != REF])
    out["corr_15_arms"] = float(np.corrcoef(x, y)[0, 1])
    out["slope_new_on_old"] = float(g.t244.slope(x, y))
    return out


def rule_on_new_sets(raw, K):
    """Descriptive (reviewer-stats 1st round, optional): the frozen rule on cf570 + cf571 alone (1,600 pairs, its
    false-fail rate is higher than the three sets'). Not a verdict."""
    n_old = len(SETS_OLD) * 8 * (std_frame.CHUNK // 2) * len(ROUTINE)
    keep = np.all([np.isfinite(v) for x in raw.values() for v in x.values()], axis=0)
    m = keep & (np.arange(N_OPEN) >= n_old)
    k = int(m.sum())
    idx = np.random.default_rng(BOOT_SEED + 6).integers(0, k, size=(BOOT, k))
    lv = {lvl: g.t244.arm_boot({n: x[n][m] for n in ARMS}, idx) for lvl, x in raw.items()}
    r = g.apply_rule(lv, ARMS, K, BOOT_SEED + 7)
    j = r.get("judge") or {}
    return dict(verdict=r["verdict"], flags=r["flags"], k=j.get("k"), k_ci=j.get("k_ci"), chi2=j.get("chi2"),
                chi2_line=j.get("chi2_line"), slope_z=j.get("slope_z"))


def describe(lv, K, res, dropped):
    """Everything decide reports, from the levels and the rule's result (shared by decide and mock)."""
    pa, ba = lv["answer"]
    p4, b4 = lv["L4"]
    p8, _b8 = lv["L8"]
    nb = len(ba[REF])
    k4b = np.random.default_rng(BOOT_SEED + 2).normal(K["k4"], g.k4_sd_total(K, g.T4), nb)
    arms = {}
    for n in ARMS:
        flagged = n in res["flags"]
        meth = (pa[n] - pa[REF]) if flagged else (p4[n] - p4[REF]) / K["k4"]
        methb = (ba[n] - ba[REF]) if flagged else (b4[n] - b4[REF]) / k4b
        arms[n] = dict(answer=pa[n] - pa[REF], answer_ci=g.t240.ci(ba[n] - ba[REF]), L4=p4[n] - p4[REF],
                       L8=p8[n] - p8[REF], z=res["z"][n], e=res["e"][n], flagged=flagged, method=meth,
                       method_minus_answer=meth - (pa[n] - pa[REF]),
                       method_minus_answer_ci=g.t240.ci(methb - (ba[n] - ba[REF])) if not flagged else [0.0, 0.0])
        arms[n]["L4_ratio_over_k4"] = arms[n]["L4"] / arms[n]["answer"] / K["k4"] if abs(arms[n]["answer"]) > 20 else None
    unflagged = [n for n in ARMS if n not in res["flags"]]
    pairs = {}
    for i, a in enumerate(unflagged):
        for b in unflagged[i + 1:]:
            lo, hi = g.t240.ci(ba[a] - ba[b])
            clo, chi = g.t240.ci((b4[a] - b4[b]) / K["k4"])
            pairs[f"{a} - {b}"] = dict(answer=pa[a] - pa[b], method=(p4[a] - p4[b]) / K["k4"],
                                       answer_label=g.t243.label(lo, hi), method_label=g.t243.label(clo, chi))
    agree = sum(v["answer_label"] == v["method_label"] for v in pairs.values())
    reversed_ = sum({v["answer_label"], v["method_label"]} == {"A_ABOVE", "B_ABOVE"} for v in pairs.values())
    j = res.get("judge")
    exam_tau = None
    if j:
        names = list(j["residual"])
        exam_tau = list(g.quirk_tau(np.array([j["residual"][n] for n in names]),
                                    np.array([j["noise_var"][n] for n in names]), len(names) - 2))
    l4_only = g.judge(lv["answer"], lv["L4"], ARMS, K["k4"], g.k4_sd_total(K, g.T4), g.T4)
    # tau4 over all 16 arms (L4 alone's residuals, 14 dof; gpt-6.1-sol 1st round: the unflagged arms' value is
    # another number and is missing under NOT_CHEAP)
    exam_tau_all = list(g.quirk_tau(np.array([l4_only["residual"][n] for n in ARMS]),
                                    np.array([l4_only["noise_var"][n] for n in ARMS]), len(ARMS) - 2))
    c_draws = np.random.default_rng(BOOT_SEED + 5).normal(K["c"], g.c_sd_total(K, g.TD), nb)
    eff, e_contrast = secondaries(lv, K, res, k4b, c_draws)
    return dict(verdict=res["verdict"], flags=res["flags"], judge=j, arms=arms, dropped=dropped, pairs=pairs,
                pairs_agree=[agree, len(pairs)], pairs_reversed=reversed_, exam_tau4_unflagged=exam_tau,
                exam_tau4_all16=exam_tau_all, l4_only=l4_only,
                effects=eff, d_disagreement=e_contrast, readings=readings(res, arms, lv, K), constants=K,
                rule=dict(Z_FLAG=g.Z_FLAG, T4=g.T4, TD=g.TD, MAX_FLAGS=g.MAX_FLAGS, CHI2_Q=g.CHI2_Q,
                          Z_SLOPE=g.Z_SLOPE, K_MIN=g.K_MIN))


def frozen_constants():
    """task256_dev.json's constants, after re-deriving them from the dev data (no write) and comparing."""
    _repo, _data, logs, *_ = std_frame.paths()
    frozen = json.loads((logs / "task256_dev.json").read_text(encoding="utf-8"))["constants"]
    K, levels = g.dev(write=False)
    for key in ("c", "c_sd", "k4", "k4_sd", "sxx_dev", "sxx4_dev"):
        if abs(K[key] - frozen[key]) > 1e-9 * max(1.0, abs(frozen[key])):
            raise SystemExit(f"T257: dev constant {key} is {K[key]}, frozen {frozen[key]}")
    return K, levels


def seconds_per_game():
    _repo, _data, logs, *_ = std_frame.paths()
    last = {}
    for line in open(logs / TIMING, encoding="utf-8"):
        name, kind, t0, t1 = line.rstrip("\n").split("\t")
        last[(kind, name)] = float(t1) - float(t0)
    acc = {}
    for (kind, name), sec in last.items():
        acc.setdefault(f"{kind}_{'tanuki' if '_tanuki' in name else 'aoba'}", []).append(sec / std_frame.CHUNK)
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def report(out, tag="T257"):
    for n in ARMS:
        a = out["arms"][n]
        print(f"{tag}_ARM {n}: answer={a['answer']:+.1f} L4={a['L4']:+.1f} L8={a['L8']:+.1f} z={a['z']:+.2f}"
              f"{' FLAG' if a['flagged'] else ''} method={a['method']:+.1f} method-answer={a['method_minus_answer']:+.1f} "
              f"[{a['method_minus_answer_ci'][0]:+.1f}, {a['method_minus_answer_ci'][1]:+.1f}]", flush=True)
    for f, e in out["effects"].items():
        print(f"{tag}_EFFECT {f}: answer={e['answer']:+.1f} method={e['method']:+.1f} method-answer="
              f"{e['method_minus_answer']:+.1f} [{e['method_minus_answer_ci'][0]:+.1f}, {e['method_minus_answer_ci'][1]:+.1f}]",
              flush=True)
    e = out["d_disagreement"]
    print(f"{tag}_D_DISAGREEMENT mean d (= L8 - c L4) of the D arms - the others: {e['point']:+.1f} "
          f"[{e['ci'][0]:+.1f}, {e['ci'][1]:+.1f}]", flush=True)
    lo = out["l4_only"]
    print(f"{tag}_PAIRS labels agree {out['pairs_agree'][0]}/{out['pairs_agree'][1]} reversed {out['pairs_reversed']}; "
          f"seconds/game {out.get('seconds_per_game')}", flush=True)
    print(f"{tag}_DESCRIBE L4 alone on all 16 arms: {lo['verdict']} k={lo['k']:.3f} chi2={lo['chi2']:.2f}/"
          f"{lo['chi2_line']:.2f} slope_z={lo['slope_z']:+.2f}; exam tau4 (point, upper end) all 16 {out['exam_tau4_all16']} "
          f"unflagged {out['exam_tau4_unflagged']}; "
          f"readings {out['readings']}", flush=True)
    bs = out.get("answer_by_set")
    if bs:
        for n in ARMS:
            a, b = bs["f247fresh"][n], bs["cf570_cf571"][n]
            print(f"{tag}_BY_SET {n}: f247fresh {a['diff']:+.1f} [{a['ci'][0]:+.1f}, {a['ci'][1]:+.1f}] "
                  f"cf570+cf571 {b['diff']:+.1f} [{b['ci'][0]:+.1f}, {b['ci'][1]:+.1f}]", flush=True)
        print(f"{tag}_BY_SET corr (15 arms) {bs['corr_15_arms']:.3f} slope new on old {bs['slope_new_on_old']:.3f}; "
              f"the rule on cf570 + cf571 alone (descriptive): {out.get('rule_on_new_sets')}", flush=True)
    j = out["judge"] or {}
    print(f"{tag}_VERDICT {out['verdict']} flags={out['flags']} k={j.get('k')} k_ci={j.get('k_ci')} chi2={j.get('chi2')}/"
          f"{j.get('chi2_line')} slope_z={j.get('slope_z')} dropped={out['dropped']}", flush=True)


def decide():
    """Once, after every chunk is there: an existing results file or a lock taken with O_EXCL stops a second run;
    T257_NO_WRITE=1 takes no lock and writes nothing."""
    _repo, _data, logs, *_ = std_frame.paths()
    dry = os.environ.get("T257_NO_WRITE") == "1"
    results, lock = logs / "task257_results.json", logs / "task257_decide.lock"
    if not dry:
        if results.exists():
            raise SystemExit(f"T257_ALREADY_DECIDED {results} exists: the exam is used once")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise SystemExit(f"T257_DECIDE_LOCKED {lock} exists: another decide ran or runs") from None
    missing = [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n, 4) + cheap_chunks(n, 8)
               if not t106.complete(t)]
    if missing:
        if not dry:
            lock.unlink()
        raise SystemExit(f"T257_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    K, _dev_levels = frozen_constants()
    raw = raw_levels()
    lv, dropped = levels_from(raw)
    res = g.apply_rule(lv, ARMS, K, BOOT_SEED + 1)
    out = describe(lv, K, res, dropped)
    out["answer_by_set"] = answer_by_set(raw)
    out["rule_on_new_sets"] = rule_on_new_sets(raw, K)
    out["seconds_per_game"] = seconds_per_game()
    if not dry:
        results.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    report(out)


def mock():
    """decide's pipeline on made-up L4 / L8 (L4 = k4 x answer + noise, L8 = c x L4 + noise, per opening pair, from
    the answers' own pair scores): checks the code, writes nothing, says nothing about the method."""
    K, _ = frozen_constants()
    t246 = __import__("t246_more_arms")                 # f247fresh's answers three times over, for the code only
    raw = {"answer": {n: np.tile(t246.padded_scores(old_answer_chunks(n)), len(SETS)) for n in ARMS}}
    rng = np.random.default_rng(1)
    raw["L4"] = {n: np.clip(0.5 + K["k4"] * (v - 0.5) + rng.normal(0, 0.05, len(v)), 0, 1) for n, v in raw["answer"].items()}
    raw["L8"] = {n: np.clip(0.5 + K["c"] * (v - 0.5) + rng.normal(0, 0.05, len(v)), 0, 1) for n, v in raw["L4"].items()}
    lv, dropped = levels_from(raw)
    res = g.apply_rule(lv, ARMS, K, BOOT_SEED + 1)
    out = describe(lv, K, res, dropped)
    out["answer_by_set"] = answer_by_set(raw)
    out["rule_on_new_sets"] = rule_on_new_sets(raw, K)
    report(out, tag="T257_MOCK")


# ---------------------------------------------------------------- the simulated confirmation
def power(sims=2000, draws=400):
    """Task 256's simulation at this exam's size (16 arms, 2,400 opening pairs), with reviewer-stats' 1st-round
    corrections (the first version was optimistic):
    (a) the true answers are f247fresh's observed ones with their game noise taken out: the D contrast is kept and
        the spread within each D level shrinks by lam = sqrt(1 - noise SS / observed SS), the noise SS from the
        f247fresh draws;
    (b) the noise is width 512's: the dev (width 256) covariances times f_ans (f247fresh's answer variance over the
        dev answer's at the same size) for the answer and times f_cheap (= f_ans, and 1.5 as a check) for L4 / L8;
    (c) the quirks (L4's tau4 and d's tau_d) are shared by the two arms of a base with correlation rho (0, 0.8, 1).
    Cases: no special kind; slope x 0.8 / x 1.2; the data kind (the D arms' D gain shows at L4 as r4 of it and at
    L8 as r8 of it). Each run also gives the two secondaries (the D effect's method - answer CI and the D arms'
    disagreement contrast CI) as describe computes them."""
    K, levels = frozen_constants()
    W0, C0 = g.noise_model(levels)
    import t246_more_arms as t246
    old = {n: t246.padded_scores(old_answer_chunks(n)) for n in ARMS}
    m_old = len(old[REF])
    idx = np.random.default_rng(BOOT_SEED + 8).integers(0, m_old, size=(2000, m_old))
    po, bo = g.t244.arm_boot(old, idx)
    mu_obs = np.array([po[n] - po[REF] for n in ARMS])
    isd = np.array([n in D_ARMS for n in ARMS])
    B = np.array([bo[n] for n in ARMS]) - np.array([po[n] for n in ARMS])[:, None]          # arms x draws noise
    within = lambda x: np.where(isd[:, None] if x.ndim == 2 else isd, x - x[isd].mean(0), x - x[~isd].mean(0))
    ss_obs = float((within(mu_obs) ** 2).sum())
    ss_noise = float((within(B) ** 2).sum(0).mean())
    lam = float(np.sqrt(max(0.0, 1 - ss_noise / ss_obs)))
    mu = within(mu_obs) * lam + np.where(isd, mu_obs[isd].mean(), mu_obs[~isd].mean())
    mu = mu - mu[ARMS.index(REF)]
    d_eff = float(mu[isd].mean() - mu[~isd].mean())
    f_ans = float(np.var(B, axis=1).mean() / (3 * W0[0, 0]))       # f247fresh: 800 pairs = a third of 2,400
    cell = {c: i for i, c in enumerate(sorted({CELL[n][0] for n in ARMS}))}
    arm_cell = np.array([cell[CELL[n][0]] for n in ARMS])
    print(f"T257_POWER_SETUP lam {lam:.3f} (observed SS within the D levels {ss_obs:.0f}, noise {ss_noise:.0f}) "
          f"true answers {np.round(mu, 1).tolist()} D effect {d_eff:+.1f} f_ans {f_ans:.3f}", flush=True)

    def sim(seed, tau4, tau_d, rho=1.0, f_cheap=None, r4=1.0, r8=1.0, kscale=1.0, weighted=False):
        rng = np.random.default_rng(seed)
        fc = f_ans if f_cheap is None else f_cheap
        sc = np.sqrt(np.array([f_ans, fc, fc]))
        W, C = W0 * np.outer(sc, sc), C0 * np.outer(sc, sc)
        n = len(ARMS)
        draw = g.sampler(W, C, n, rng)
        counts, dflag, anyflag, d_out, d_low, e_out, e_low = {}, 0, 0, 0, 0, 0, 0
        shared = lambda sd: sd * (np.sqrt(rho) * rng.standard_normal(len(cell))[arm_cell]
                                  + np.sqrt(1 - rho) * rng.standard_normal(n))
        for _ in range(sims):
            if weighted:
                tau4, tau_d = g.tau_confidence(K, "q4", rng.random()), g.tau_confidence(K, "qd", rng.random())
            base = mu - isd * d_eff
            q4 = shared(tau4)
            t4 = kscale * K["k4"] * (base + isd * r4 * d_eff) + q4
            t8 = K["c"] * (kscale * K["k4"] * (base + isd * r8 * d_eff) + q4) + shared(tau_d)
            obs = np.stack([mu, t4, t8], axis=1) + draw(1)[0]
            boot = obs[None] + draw(draws)
            lv = {name: ({a: float(obs[i, j]) for i, a in enumerate(ARMS)}, {a: boot[:, i, j] for i, a in enumerate(ARMS)})
                  for j, name in enumerate(("answer", "L4", "L8"))}
            Ko = dict(K, c=float(rng.normal(K["c"], g.c_sd_total(K, tau_d))),
                      k4=float(rng.normal(K["k4"], g.k4_sd_total(K, tau4))))
            res = g.apply_rule(lv, ARMS, Ko, int(rng.integers(1 << 30)))
            counts[res["verdict"]] = counts.get(res["verdict"], 0) + 1
            dflag += any(a in D_ARMS for a in res["flags"])
            anyflag += bool(res["flags"])
            k4b = rng.normal(Ko["k4"], g.k4_sd_total(Ko, g.T4), draws)
            cdr = rng.normal(Ko["c"], g.c_sd_total(Ko, g.TD), draws)
            eff, con = secondaries(lv, Ko, res, k4b, cdr)
            lo, hi = eff["D"]["method_minus_answer_ci"]
            d_out += (lo > 0 or hi < 0)
            d_low += hi < 0
            e_out += (con["ci"][0] > 0 or con["ci"][1] < 0)
            e_low += con["ci"][1] < 0
        r = lambda x: round(x / sims, 4)
        return dict(verdicts={k: r(v) for k, v in sorted(counts.items())}, d_flag=r(dflag), any_flag=r(anyflag),
                    d_effect_ci_excludes_0=r(d_out), d_effect_ci_below_0=r(d_low),
                    d_disagreement_ci_excludes_0=r(e_out), d_disagreement_ci_below_0=r(e_low))

    claim = dict(tau4=g.T4, tau_d=g.TD)
    cases = [("G1_null_claim_rho1", dict(claim, rho=1.0)),
             ("null_claim_rho0.8", dict(claim, rho=0.8)),
             ("null_claim_rho0", dict(claim, rho=0.0)),
             ("null_claim_rho1_cheap_noise1.5", dict(claim, rho=1.0, f_cheap=1.5)),
             ("null_tau_point_rho1", dict(tau4=K["tau4"], tau_d=K["tau_d"], rho=1.0)),
             ("null_tau_hi_rho1", dict(tau4=K["tau4_hi"], tau_d=K["tau_d_hi"], rho=1.0)),
             ("null_weighted_rho1", dict(claim, rho=1.0, weighted=True)),
             ("slope_x0.8_rho1", dict(claim, rho=1.0, kscale=0.8)),
             ("slope_x1.2_rho1", dict(claim, rho=1.0, kscale=1.2)),
             ("data_r4_0.75_r8_0.75", dict(claim, rho=1.0, r4=0.75, r8=0.75)),
             ("data_r4_0.75_r8_0.5", dict(claim, rho=1.0, r4=0.75, r8=0.5)),
             ("data_r4_0.5_r8_0.5", dict(claim, rho=1.0, r4=0.5, r8=0.5)),
             ("data_r4_0.5_r8_0.25", dict(claim, rho=1.0, r4=0.5, r8=0.25)),
             ("data_r4_1_r8_0.5", dict(claim, rho=1.0, r4=1.0, r8=0.5)),
             ("data_r4_0.25_r8_0", dict(claim, rho=1.0, r4=0.25, r8=0.0))]
    out = {}
    for i, (name, kw) in enumerate(cases):
        out[name] = sim(257200 + i, **kw)
        print(f"T257_POWER {name}: {out[name]}", flush=True)
    g1 = {k: round(1 - out[k]["verdicts"].get("CONFIRMED", 0), 4)
          for k in ("G1_null_claim_rho1", "null_claim_rho0.8", "null_claim_rho0", "null_claim_rho1_cheap_noise1.5")}
    gates = dict(G1_false_fail=g1, G1_pass=bool(max(g1.values()) <= 0.10), lam=lam, f_ans=f_ans, d_effect=d_eff,
                 weighted_false_fail=round(1 - out["null_weighted_rho1"]["verdicts"].get("CONFIRMED", 0), 4))
    print(f"T257_GATES {gates}", flush=True)
    if os.environ.get("T257_NO_WRITE") != "1":
        _repo, _data, logs, *_ = std_frame.paths()
        (logs / "task257_power.json").write_text(json.dumps(dict(cases=out, gates=gates, sims=sims, draws=draws,
                                                                 version=2), indent=1), encoding="utf-8")
    return gates


def selftest():
    assert len(ARMS) == 16 and len(set(ARMS)) == 16 and REF in ARMS and len(D_ARMS) == 8
    assert set(ARMS) == set(NN_PREFIX)
    assert N_OPEN == 2400 and g.N_OPEN == N_OPEN and list(SETS) == ["f247fresh", "cf570", "cf571"]
    preflight()
    K, levels = frozen_constants()
    for gg in g.DEV:
        r = g.apply_rule(levels[gg], g.DEV[gg]["arms"], K, g.DEV_SEEDS[gg] + 100)
        want = sorted(g.DEV_FAR) if gg == "g250" else []
        assert sorted(r["flags"]) == want and r["verdict"] == "CONFIRMED", (gg, r["flags"], r["verdict"])
    print("T257_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "power":
        power()
    elif cmd == "mock":
        mock()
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
