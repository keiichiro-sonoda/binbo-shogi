#!/usr/bin/env python3
"""Task 260: Task 258's 64 chunks for TWO epochs from scratch, twice the updates (reports/task260_time2x.md).

The adopted eval task247_fin_c0-31-lrdecay = base task247_base_c0-31-lrdecay (512x2-8-96 from scratch, chunks 0-31 for
two epochs, 3,996,928 updates, lr 6e-5 decaying linearly to 6e-7 over every update, seed 20260625) + F204's finish.
Task 258 trained the same base on 64 chunks (0-31, 33-64) for ONE epoch (the same updates): -6.8 [-22.0, +8.8].
This task trains it on the same 64 chunks for TWO epochs (7,993,856 updates, the lr schedule stretched over all of
them), from scratch, with the same finish. The author's request (11/9 00:2x, "ゼロから回す").

Judging, in Task 257 / 258's answer frame (Xeon, wide AVX2 build, 100k nodes, default hash, --isready-each-game 1)
against tanuki 56k and aoba 20k, on six sets: the three of Task 258 (cf570, cf571, conf247fresh; the adopted eval
and Task 258's finish played them) and three sets nobody has played (cf600, cf601, cf602), which the adopted eval and
Task 258's finish play while the base trains (`prep`). 4,800 opening pairs per comparison.

    python t260_time2x.py prep       the Xeon: the adopted eval and Task 258's finish on cf600-602 (a queue job, now)
    python t260_time2x.py train      base, finish, exports, then the Xeon queue jobs (xeon, decide)
    python t260_time2x.py xeon       the finished arm's 96 chunks on the Xeon (a queue job, after train)
    python t260_time2x.py decide     the verdicts (once; the report's rules)
    python t260_time2x.py preflight  names, pairs, frames, fresh sets (no games)
    python t260_time2x.py selftest   names, chunk lists, ranges, the verdict rules on made-up numbers
    python t260_time2x.py power      the report's power table
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t259_fresh512 as t259  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task260"
PREFIX = "t260_"
WORK = "work/task260"
CHUNKS = t258.CHUNKS                                       # 64 chunks, as Task 258 (0-31, 33-64)
CTRL_BASE, ADOPTED, SEED = t258.CTRL_BASE, t258.ADOPTED, t258.SEED
T258_BASE, T258_FIN = t258.BASE, t258.FIN                  # task258_base_c64x1-lrdecay, task258_fin_c64x1-lrdecay
BASE = f"{TAG}_base_c64x2-lrdecay"
FIN = f"{TAG}_fin_c64x2-lrdecay"
SETS_OLD = dict(t258.SETS)                                 # cf570, cf571, conf247fresh (Task 258's frame)
SETS_NEW = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20600000, 20601000, 20602000)}  # cf600..cf602
ROUTINE = dict(std_frame.ANCHORS_TASK203)                          # tanuki 56k, aoba 20k
PER_SET = 8 * (std_frame.CHUNK // 2) * len(ROUTINE)        # 800 opening pairs per set
N_PAIRS = (len(SETS_OLD) + len(SETS_NEW)) * PER_SET        # 4,800 opening pairs
N_CHUNKS = (len(SETS_OLD) + len(SETS_NEW)) * 8 * len(ROUTINE)   # 96 chunks per arm
LOCK = "task260_decide.lock"
BOOT, BOOT_SEED = 10000, 20601109
RESULTS = "task260_results.json"
STAMPS = "work/task258/chunks.json"                        # Task 258's fetch: size, mtime, sha256 of the 64 chunks


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- training
def base_args(data):
    paths = [t258.chunk_path(data, i) for i in CHUNKS]
    args = w.base_args(data, ranges(paths, 4), 2, [*w.WIDE, *t247.W_FLAGS, "--seed", str(SEED)])
    args[args.index("--val-every-chunks") + 1] = "64"    # as the adopted base and Task 258's
    return args


def fin_args(data):
    a = t258.fin_args(data)
    a[a.index("--init-weights") + 1] = data / "models" / BASE / "nnue_final.pt"
    return a


def check_base(data, repo):
    """Only the data list (64 chunks, 256 ranges) and the paths may differ from the adopted base (both two epochs,
    twice the rows per epoch, twice the updates); against Task 258's base only the epochs and the output may differ."""
    mine, ctrl, t58 = history(data, BASE), history(data, CTRL_BASE), history(data, T258_BASE)
    t242.check_trained_hashes(mine, t258.table(repo), {i: t258.chunk_path(data, i) for i in CHUNKS})
    a, b, c = mine["run_identity"], ctrl["run_identity"], t58["run_identity"]
    free = {"out", "psv_chunks", "chunks", "decoder_stamp"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    bad += [f"vs {T258_BASE}: {k}" for k in sorted(set(a) | set(c)) if k not in ("out", "epochs") and a.get(k) != c.get(k)]
    want_specs = ranges([t258.chunk_path(data, i) for i in CHUNKS], 4)
    if len(want_specs) != 256 or a["psv_chunks"] != ",".join(want_specs):
        bad.append("psv_chunks (files, ranges or order)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    if (mine["epochs"], ctrl["epochs"], t58["epochs"]) != (2, 2, 1) or mine["updates"] != 2 * ctrl["updates"] or \
            mine["updates"] != 2 * t58["updates"] or mine["n_train"] != 2 * ctrl["n_train"] or \
            mine["n_train"] != t58["n_train"] or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']} vs "
                   f"{ctrl['epochs']}/{ctrl['updates']}/{ctrl['n_train']} and {t58['epochs']}/{t58['updates']}/{t58['n_train']}")
    bad += [f"top {k}" for k in ("batch_size", "lr") if mine[k] != ctrl[k]]
    if bad:
        raise RuntimeError(f"{BASE} is not {CTRL_BASE}'s recipe on 64 chunks x 2 epochs: {bad}")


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
    """t247.export with this task's stamp file (work/task260/exports.json) and gate directories."""
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def chunks_unchanged(data):
    stamp = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    return [p.name for p in (t258.chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in stamp or
            (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 258's fetch hashed them: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data), BASE)
        print(f"T260_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    check_base(data, repo)
    export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T260_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, (("321_t260_xeon.sh", "xeon"), ("322_t260_decide.sh", "decide")))
    print("T260_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T260_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t260_time2x.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T260_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name, sets):
    """Task 257 / 258's answer frame on `sets`, named t260_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=sets, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def cand_chunks():
    """FIN on the six sets: Task 258's three, then the three new ones (set outer, yardstick inner, 8 chunks each)."""
    return own_chunks(FIN, SETS_OLD) + own_chunks(FIN, SETS_NEW)


def ref_chunks():
    """The adopted eval: Tasks 257 / 247's chunks on the old sets (as Task 258's decide), this task's on the new."""
    return t258.ref_chunks() + own_chunks(ADOPTED, SETS_NEW)


def t258_chunks():
    """Task 258's finish: its answer chunks on the old sets, this task's on the new."""
    return t258.answer_chunks(T258_FIN) + own_chunks(T258_FIN, SETS_NEW)


def bare(name):
    for p in (PREFIX, t258.PREFIX, t257.PREFIX):
        if name.startswith(p):
            return name[len(p):]
    return name


def check_pairs(theirs, other):
    """FIN's chunks must be `other`'s chunks with only the eval and the file name changed."""
    _repo, data, *_ = std_frame.paths()
    mine = cand_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T260: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a = [str(x) for x in ca]
        b = [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                b[i + 1] != str(data / "eval_dirs" / other) or not ta.name.startswith(PREFIX) or \
                bare(ta.name).replace(FIN, other) != bare(tb.name):
            raise SystemExit(f"T260: {ta.name} is not {tb.name} with FIN's eval")
    return mine


def all_names():
    return [t.name for _, t in cand_chunks() + own_chunks(ADOPTED, SETS_NEW) + own_chunks(T258_FIN, SETS_NEW)]


def fresh_check(logs, remote_names=()):
    """The new sets do not overlap each other or any set of the routine frame, Tasks 247 / 257 / 258 / 259, and no
    TSV here or on the Xeon but this task's plays their openings (a chunk with seed s draws s .. s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS_NEW.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T260: the new sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    others = [u for d in (std_frame.SEED_SETS, t257.SETS, SETS_OLD, t247.CONF, t259.SETS) for ss in d.values() for u in ss]
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in others):
        raise SystemExit("T260: the new sets overlap a set of the routine frame or of Tasks 247 / 257 / 258 / 259")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T260: the new sets' openings were played before: {other[:3]}")


def check_evals(data, need_fin):
    """The adopted eval's nn.bin as Task 257 recorded it (t257.check_frame), Task 258's finish as its export stamped
    it, and (after train) FIN as this task's export stamped it."""
    p = data / t258.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(T258_FIN) != t242.sha256(data / "eval_dirs" / T258_FIN / "nn.bin"):
        raise SystemExit(f"T260: eval_dirs/{T258_FIN}/nn.bin is not Task 258's export")
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T260: eval_dirs/{FIN}/nn.bin is not this task's export")


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 3 * N_CHUNKS // 2 + N_CHUNKS // 2 or len(set(names)) != len(names):
        raise SystemExit("T260: chunk names are not 192 unique names (FIN 96, adopted 48, Task 258 48)")
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t258_chunks(), T258_FIN)
    for c, t in own_chunks(ADOPTED, SETS_NEW) + own_chunks(T258_FIN, SETS_NEW) + cand_chunks():
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T260: {t.name} is not Task 257's answer frame")
    old_ref = t258.ref_chunks() + t258.answer_chunks(T258_FIN)
    if any(not t106.complete(t) for _, t in old_ref):
        raise SystemExit("T260: the adopted eval's or Task 258's chunks on the old sets are not all there")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T260_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in
            (("fin", cand_chunks()), ("adopted_new", own_chunks(ADOPTED, SETS_NEW)),
             ("t258_new", own_chunks(T258_FIN, SETS_NEW)))}
    print(f"T260_PREFLIGHT ok chunks={len(names)} complete={done} (of 96 / 48 / 48) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*) {g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; "
                        f"*) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T260_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t257.xeon, t258.xeon)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task260_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task260_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T260_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T260_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep():
    preflight()
    play([(ADOPTED, own_chunks(ADOPTED, SETS_NEW)), (T258_FIN, own_chunks(T258_FIN, SETS_NEW))])
    print("T260_PREP_DONE", flush=True)


def xeon():
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T260_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi, names=("STRONGER", "WEAKER", "NOT_SHOWN")):
    return names[0] if lo > 0 else (names[1] if hi < 0 else names[2])


def delta(scores_a, scores_b, idx):
    """Elo(A) - Elo(B) on shared openings: point and bootstrap draws (one resampling for both arms)."""
    return t258.delta(scores_a, scores_b, idx)


def same_openings(mine, theirs):
    """Both arms' game rows must be the same openings, opening seeds and colours, chunk by chunk."""
    for (_, ta), (_, tb) in zip(mine, theirs):
        ra, rb = t106.load_yane_tsv(ta), t106.load_yane_tsv(tb)
        n = min(len(ra), len(rb))
        key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows[:n]]
        if key(ra) != key(rb):
            raise SystemExit(f"T260: {ta.name} and {tb.name} do not play the same openings")


def compare(a, b, seed, sl=slice(None)):
    """Δ = Elo(a) - Elo(b) over the pairs in `sl` both arms have, with a 95% bootstrap interval."""
    a, b = a[sl], b[sl]
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())
    idx = np.random.default_rng(seed).integers(0, m, size=(BOOT, m))
    d, db = delta(a[keep], b[keep], idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=m, dropped=len(a) - m)


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T260: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T260: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    refs, t58s = ref_chunks(), t258_chunks()
    mine = check_pairs(refs, ADOPTED)
    check_pairs(t58s, T258_FIN)
    missing = [t.name for _, t in mine + refs + t58s if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T260_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    same_openings(mine, refs)
    same_openings(mine, t58s)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, t58s))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T260: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    old, new = slice(0, N_PAIRS // 2), slice(N_PAIRS // 2, N_PAIRS)
    main = compare(a, b, BOOT_SEED)
    time2 = compare(a, c, BOOT_SEED)
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, t258=T258_FIN, **main, verdict=verdict(*main["ci"]),
               time=dict(**time2, verdict=verdict(*time2["ci"], names=("TIME_HELPS", "TIME_HURTS", "NOT_SHOWN"))))
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in (("arm", a), ("ref", b), ("t258", c))}
    # descriptive: old / new halves, Task 258's finish against the adopted eval on the new sets, each set x yardstick
    res["desc"] = dict(main_old=compare(a, b, BOOT_SEED + 1, old), main_new=compare(a, b, BOOT_SEED + 2, new),
                       time_old=compare(a, c, BOOT_SEED + 3, old), time_new=compare(a, c, BOOT_SEED + 4, new),
                       t258_vs_ref_new=compare(c, b, BOOT_SEED + 5, new))
    parts = {}
    per = N_PAIRS // ((len(SETS_OLD) + len(SETS_NEW)) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in [*SETS_OLD, *SETS_NEW] for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T260: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        sl = slice(j * per, (j + 1) * per)
        parts[f"{s}_{y}"] = dict(main=compare(a, b, BOOT_SEED + 10 + j, sl), time=compare(a, c, BOOT_SEED + 40 + j, sl))
    res["parts"] = parts
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T260_RESULT {FIN} - {ADOPTED} = {f(main)} -> {res['verdict']}", flush=True)
    print(f"T260_TIME {FIN} - {T258_FIN} = {f(time2)} -> {res['time']['verdict']}", flush=True)
    for k, v in res["desc"].items():
        print(f"T260_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T260_PART {k} main {f(v['main'])} time {f(v['time'])}", flush=True)


# ---------------------------------------------------------------- checks
def power(se=5.6):
    """P(verdict) for a true difference. Task 258's 2,400-pair interval was [-22.0, +8.8] (half-width 15.4, SE about
    7.9; its pre-registration put 8.3); 4,800 pairs: 7.9 / sqrt(2) = 5.6."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print("true\tP(STRONGER)\tP(WEAKER)")
    for true in (-20, -10, 0, 5, 10, 15, 20, 25, 30):
        print(f"{true:+d}\t{1 - cdf(1.96 - true / se):.3f}\t{cdf(-1.96 - true / se):.3f}")


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert (CTRL_BASE, ADOPTED, SEED) == ("task247_base_c0-31-lrdecay", "task247_fin_c0-31-lrdecay", 20260625)
    assert (T258_BASE, T258_FIN) == ("task258_base_c64x1-lrdecay", "task258_fin_c64x1-lrdecay")
    assert list(SETS_OLD) == ["cf570", "cf571", "conf247fresh"] and list(SETS_NEW) == ["cf600", "cf601", "cf602"]
    assert len(CHUNKS) == 64 and 32 not in CHUNKS and len(set(CHUNKS)) == 64
    a = base_args(data)
    b = t258.base_args(data)
    assert a[a.index("--epochs") + 1] == "2" and a[a.index("--val-every-chunks") + 1] == "64"
    i = a.index("--epochs")
    assert a[:i + 1] + a[i + 2:] == b[:i + 1] + b[i + 2:]          # only the epochs differ from Task 258's base
    assert len(a[1].split(",")) == 256 and a[1] == ",".join(ranges([t258.chunk_path(data, k) for k in CHUNKS], 4))
    f, g = fin_args(data), t258.fin_args(data)
    j = f.index("--init-weights")
    assert f[:j + 1] + f[j + 2:] == g[:j + 1] + g[j + 2:] and str(f[j + 1]).endswith(f"{BASE}/nnue_final.pt")
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    names = all_names()
    assert len(names) == 192 and len(set(names)) == 192 and all(n.startswith(PREFIX) for n in names)
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t258_chunks(), T258_FIN)
    assert [t.name for _, t in t258_chunks()[:48]] == [t.name for _, t in t258.answer_chunks(T258_FIN)]
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    elo = t257.g.t240.elo
    r = compare(x, y, 5)
    assert abs(r["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9 and r["ci"][0] > 0
    z = x.copy()
    z[:10] = np.nan
    assert compare(z, y, 5)["pairs"] == N_PAIRS - 10 and compare(z, y, 5, slice(N_PAIRS // 2, None))["dropped"] == 0
    print("T260_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prep":
        prep()
    elif cmd == "train":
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
    elif cmd == "enqueue-prep":
        enqueue(data, (("320_t260_prep.sh", "prep"),))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
