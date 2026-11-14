#!/usr/bin/env python3
"""Task 266: Task 265's tatara base polished by our trainer on eight chunks, then the adopted finish
(reports/task266_tatara_polish.md).

Task 265: the adopted base's data trained by tatara (batch 65,536, 62,400 updates, Ranger, no mirror augmentation, no QAT
in the base) and given the adopted finish lost -173.3 [-184.1, -162.8] to the adopted eval, with the finish's held-out
loss about equal (the finish already ran our trainer on it for 33,226 updates at lr 1e-5). This task asks once whether
tatara + a polish by our trainer, at about the most the speed-up can pay for, reaches the adopted base's recipe:

  polish  = our trainer from task265_base_tatara-c0-31x2 (--init-weights), chunks 24-31 (the adopted base's last eight
            chunks; the data stays chunks 0-31), one epoch (499,616 updates at batch 1,024), the adopted base's flags
            unchanged (lr 6e-5 decaying linearly to 6e-7 over this run's updates, seed 20260625)
  finish  = the adopted finish unchanged, from the polished base
  judge   = Task 265's frame: Task 260's six sets x two yardsticks, 4,800 pairs against the adopted eval

    python t266_polish.py train      polish, check, finish, check, export, Xeon queue jobs
    python t266_polish.py xeon       the finished arm's 96 chunks on the Xeon (a queue job, after train)
    python t266_polish.py decide     the verdict (once; the report's rules)
    python t266_polish.py preflight  names, pairs, frames (no games); --local skips the Xeon
    python t266_polish.py selftest   arguments, names, the verdict rules on made-up numbers
    python t266_polish.py power      the report's power table
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t265_tatara512 as t265  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task266"
PREFIX = "t266_"
WORK = "work/task266"
CHUNKS = list(range(24, 32))                                # the adopted base's last eight chunks (both epochs end on them)
ADOPTED, ADOPTED_BASE = t258.ADOPTED, t258.CTRL_BASE        # task247_fin_c0-31-lrdecay, task247_base_c0-31-lrdecay
TATARA_BASE, T265_FIN = t265.BASE, t265.FIN                 # task265_base_tatara-c0-31x2, task265_fin_tatara-c0-31x2
T260_FIN = t260.FIN                                         # descriptive only
BASE = f"{TAG}_base_tatara-polish-c24-31"
FIN = f"{TAG}_fin_tatara-polish-c24-31"
SEED = t258.SEED                                            # 20260625, the adopted base's and finish's seed
SETS_OLD, SETS_NEW = t260.SETS_OLD, t260.SETS_NEW
ROUTINE = t260.ROUTINE
N_PAIRS, N_CHUNKS = t260.N_PAIRS, t260.N_CHUNKS             # 4,800 opening pairs, 96 chunks per arm
LOCK = "task266_decide.lock"
RESULTS = "task266_results.json"
BOOT, BOOT_SEED = 10000, 20661110
NONINF = -15.0                                              # the non-inferiority line (as Task 265)
STEP = t258.N // 4                                          # 15,987,500 rows per range (t199_lazy.ranges)
UPDATES = 4 * len(CHUNKS) * -(-STEP // 1024)                # 499,616: the trainer rounds each range up to whole batches


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- training
def polish_args(data):
    """The adopted base's arguments (t260.base_args with chunks 24-31, one epoch) plus the tatara base as the start."""
    args = w.base_args(data, ranges([t258.chunk_path(data, i) for i in CHUNKS], 4), 1,
                       [*w.WIDE, *t247.W_FLAGS, "--seed", str(SEED)])
    return [*args, "--init-weights", data / "models" / TATARA_BASE / "nnue_final.pt"]


def check_polish(data, repo):
    """Only the data (chunks 24-31, four ranges each), the epochs, the start weights, the validation cadence and the paths
    may differ from the adopted base; each chunk must carry docs/suisho5_chunks.tsv's sha256."""
    mine, ref = history(data, BASE), history(data, ADOPTED_BASE)
    t242.check_trained_hashes(mine, t258.table(repo), {i: t258.chunk_path(data, i) for i in CHUNKS})
    a, b = mine["run_identity"], ref["run_identity"]
    free = {"out", "psv_chunks", "chunks", "decoder_stamp", "epochs", "init_weights", "val_every_chunks"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    if a["init_weights"] != str(data / "models" / TATARA_BASE / "nnue_final.pt"):
        bad.append("init_weights")
    if a["epochs"] != 1 or a["psv_chunks"] != ",".join(ranges([t258.chunk_path(data, i) for i in CHUNKS], 4)):
        bad.append("epochs / psv_chunks")
    bad += [f"top {k}" for k in ("batch_size", "lr") if mine[k] != ref[k]]
    if mine["n_train"] != len(CHUNKS) * t258.N or mine["updates"] != UPDATES:
        bad.append(f"rows / updates ({mine['n_train']}, {mine['updates']})")
    if bad:
        raise RuntimeError(f"{BASE} is not the adopted base's run on chunks 24-31 from {TATARA_BASE}: {bad}")


def fin_args(data):
    a = t258.fin_args(data)
    a[a.index("--init-weights") + 1] = data / "models" / BASE / "nnue_final.pt"
    return a


def check_finish(data):
    mine, ref = history(data, FIN), history(data, ADOPTED)
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "init_weights") and a.get(k) != b.get(k)]
    if a["init_weights"] != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not the adopted eval's finish on {BASE}: {bad}")


def export(name, model_dir, data, logs, py, repo, env):
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "experiments/tatara",
                            "trainer", "src"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    check = json.loads((data / "models" / TATARA_BASE / "check.json").read_text(encoding="utf-8"))
    if abs(check["loss_rel_diff"]) > 1e-6:
        raise RuntimeError(f"{TATARA_BASE} is not Task 265's checked conversion")
    (data / WORK).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(repo))
    base = data / "models" / BASE
    if not t247.trained(base):
        t265.wait_disk(data, "the polish")
        secs = w.run_train(py, logs, repo, env, base, polish_args(data), BASE)
        print(f"T266_POLISHED {BASE} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_polish(data, repo)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        t265.wait_disk(data, "the finish")
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T266_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, (("343_t266_xeon.sh", "xeon"), ("344_t266_decide.sh", "decide")))
    print("T266_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T266_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t266_polish.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T266_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name, sets):
    """Task 257 / 258 / 260 / 265's answer frame on `sets`, named t266_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=sets, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def cand_chunks():
    """FIN on Task 260's six sets in Task 260's order (set outer, yardstick inner, 8 chunks each)."""
    return own_chunks(FIN, SETS_OLD) + own_chunks(FIN, SETS_NEW)


def ref_chunks():
    return t260.ref_chunks()


def bare(name):
    for p in (PREFIX, t265.PREFIX, t260.PREFIX, t258.PREFIX, t257.PREFIX):
        if name.startswith(p):
            return name[len(p):]
    return name


def check_pairs(theirs, other):
    """FIN's chunks must be `other`'s chunks with only the eval and the file name changed."""
    _repo, data, *_ = std_frame.paths()
    mine = cand_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T266: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a = [str(x) for x in ca]
        b = [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                b[i + 1] != str(data / "eval_dirs" / other) or not ta.name.startswith(PREFIX) or \
                bare(ta.name).replace(FIN, other) != bare(tb.name):
            raise SystemExit(f"T266: {ta.name} is not {tb.name} with FIN's eval")
    return mine


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = [t.name for _, t in cand_chunks()]
    if len(names) != N_CHUNKS or len(set(names)) != N_CHUNKS:
        raise SystemExit("T266: FIN's chunk names are not 96 unique names")
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t265.cand_chunks(), T265_FIN)
    check_pairs(t260.cand_chunks(), T260_FIN)
    for c, t in cand_chunks():
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T266: {t.name} is not Task 257's answer frame")
    if any(not t106.complete(t) for _, t in ref_chunks() + t265.cand_chunks()):
        raise SystemExit("T266: the adopted eval's or Task 265's chunks on the six sets are not all there")
    if any(t.exists() for _, t in cand_chunks()) and not need_fin:
        raise SystemExit("T266: FIN's chunks exist before training")
    t257.check_frame()
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T266: eval_dirs/{FIN}/nn.bin is not this task's export")
    if xeon:
        t257.check_frame_xeon()
    done = sum(t106.complete(t) for _, t in cand_chunks())
    print(f"T266_PREFLIGHT ok fin_complete={done}/96 xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; "
                        f"*) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T266_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t257 / t258 / t260 / t265)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task266_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task266_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T266_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T266_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def xeon():
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T266_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def noninferior(lo):
    return lo > NONINF


def reading(lo, hi):
    """The report's §3 (the main Δ's interval against the adopted eval and the -15 line; reviewer-stats 2nd round)."""
    if lo > NONINF:
        return "PARITY"            # propose tatara + this polish for the next bases
    if hi < NONINF:
        return "CLOSED"            # weaker than -15 within the games' noise: the route closes for now
    return "UNDECIDED"             # straddles -15: the one step fixed in the report's §5 (a second polish seed)


def compare(a, b, seed, sl=slice(None)):
    """Δ = Elo(a) - Elo(b) over the pairs in `sl` both arms have, with a 95% bootstrap interval (as Task 260 / 265)."""
    a, b = a[sl], b[sl]
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())
    idx = np.random.default_rng(seed).integers(0, m, size=(BOOT, m))
    d, db = t258.delta(a[keep], b[keep], idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=m, dropped=len(a) - m)


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T266: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T266: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    refs, t65s, t60s = ref_chunks(), t265.cand_chunks(), t260.cand_chunks()
    mine = check_pairs(refs, ADOPTED)
    check_pairs(t65s, T265_FIN)
    check_pairs(t60s, T260_FIN)
    missing = [t.name for _, t in mine + refs + t65s if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T266_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    t260.same_openings(mine, t65s)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, t65s))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T266: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all()):
        raise SystemExit("T266: a pair lacks a game (every chunk plays all its pairs in this frame)")
    old, new = slice(0, N_PAIRS // 2), slice(N_PAIRS // 2, N_PAIRS)
    main = compare(a, b, BOOT_SEED)
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, **main, verdict=verdict(*main["ci"]),
               noninferior=noninferior(main["ci"][0]), noninferior_line=NONINF, reading=reading(*main["ci"]))
    elo = t257.g.t240.elo
    res["elo"] = {"arm": float(elo(np.nanmean(a))), "ref": float(elo(np.nanmean(b))),
                  "t265_fin": float(elo(np.nanmean(c)))}
    res["desc"] = dict(vs_t265_fin=compare(a, c, BOOT_SEED + 1), main_old=compare(a, b, BOOT_SEED + 2, old),
                       main_new=compare(a, b, BOOT_SEED + 3, new))
    if all(t106.complete(t) for _, t in t60s):
        t260.same_openings(mine, t60s)
        res["desc"]["vs_t260_fin"] = compare(a, t246.padded_scores(t60s), BOOT_SEED + 4)
    parts = {}
    per = N_PAIRS // ((len(SETS_OLD) + len(SETS_NEW)) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in [*SETS_OLD, *SETS_NEW] for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T266: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T266_RESULT {FIN} - {ADOPTED} = {f(main)} -> {res['verdict']} noninferior={res['noninferior']} "
          f"reading={res['reading']}", flush=True)
    for k, v in res["desc"].items():
        print(f"T266_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T266_PART {k} {f(v)}", flush=True)


# ---------------------------------------------------------------- checks
def power():
    """P(PARITY) and P(CLOSED) for a true difference: games only (SE 5.6 and 5.9 on 4,800 pairs; Task 260 / 265's 5.6, the adopted
    vs Task 260's finish 5.92, reviewer-stats) and with the training noise 7.6 (Task 247) added for one base."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    sd = sqrt(5.6 ** 2 + 7.6 ** 2)
    print("true\tPARITY SE5.6\tPARITY SE5.9\tPARITY +train7.6\tCLOSED +train7.6\tUNDECIDED +train7.6")
    for true in (-60, -40, -30, -20, -15, -10, -5, 0, 5):
        par = 1 - cdf((NONINF + 1.96 * 5.6 - true) / sd)
        clo = cdf((NONINF - 1.96 * 5.6 - true) / sd)
        row = [1 - cdf((NONINF + 1.96 * 5.6 - true) / 5.6), 1 - cdf((NONINF + 1.96 * 5.9 - true) / 5.9), par, clo,
               1 - par - clo]
        print(f"{true:+d}\t" + "\t".join(f"{x:.3f}" for x in row))


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert (ADOPTED, ADOPTED_BASE) == ("task247_fin_c0-31-lrdecay", "task247_base_c0-31-lrdecay")
    assert (TATARA_BASE, T265_FIN) == ("task265_base_tatara-c0-31x2", "task265_fin_tatara-c0-31x2")
    assert list(SETS_OLD) == ["cf570", "cf571", "conf247fresh"] and list(SETS_NEW) == ["cf600", "cf601", "cf602"]
    assert N_PAIRS == 4800 and N_CHUNKS == 96 and SEED == 20260625
    h = history(data, ADOPTED_BASE)
    p = polish_args(data)
    ref = t260.base_args(data)                                  # the adopted base's flags (t260 = the same with 64 chunks)
    def strip(x, keys):
        x = [str(v) for v in x]
        for k in keys:
            if k in x:
                i = x.index(k)
                x = x[:i] + x[i + 2:]
        return x
    keys = ("--psv-chunks", "--epochs", "--val-every-chunks", "--init-weights")
    assert strip(p, keys) == strip(ref, keys), (strip(p, keys), strip(ref, keys))
    assert p[p.index("--epochs") + 1] == "1" and str(p[p.index("--init-weights") + 1]).endswith(
        f"{TATARA_BASE}/nnue_final.pt")
    assert p[p.index("--psv-chunks") + 1] == ",".join(ranges([t258.chunk_path(data, i) for i in CHUNKS], 4))
    assert h["lr_schedule"] == "wsd" and h["run_identity"]["lr_min_frac"] == 0.01 and h["lr"] == 6e-5
    files = [str(Path(c["source"]["path"]).resolve()) for c in h["chunks"]]
    assert [files[k] for k in range(len(files) - 32, len(files), 4)] == \
        [str(t258.chunk_path(data, i).resolve()) for i in CHUNKS]       # the adopted base ends on chunks 24-31
    assert 4 * STEP == t258.N and UPDATES == 499616
    hu = h["updates"] // h["epochs"]                            # the adopted base: 128 ranges x 15,613 per epoch
    assert hu == 128 * -(-STEP // 1024), hu
    f, g = fin_args(data), t258.fin_args(data)
    j = f.index("--init-weights")
    assert f[:j + 1] + f[j + 2:] == g[:j + 1] + g[j + 2:] and str(f[j + 1]).endswith(f"{BASE}/nnue_final.pt")
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    assert noninferior(-14.9) and not noninferior(-15.0)
    assert reading(-14.9, 5) == "PARITY" and reading(3.0, 30) == "PARITY" and reading(-15.0, -1) == "UNDECIDED"
    assert reading(-40, -15.0) == "UNDECIDED" and reading(-40, -15.1) == "CLOSED" and reading(-200, -150) == "CLOSED"
    names = [t.name for _, t in cand_chunks()]
    assert len(names) == 96 and len(set(names)) == 96 and all(n.startswith(PREFIX) for n in names)
    assert not set(names) & {t.name for _, t in t265.cand_chunks() + ref_chunks() + t260.cand_chunks()}
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t265.cand_chunks(), T265_FIN)
    check_pairs(t260.cand_chunks(), T260_FIN)
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    elo = t257.g.t240.elo
    r = compare(x, y, 5)
    assert abs(r["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9 and r["ci"][0] > 0
    print("T266_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "preflight":
        preflight(xeon="--local" not in sys.argv)
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
