#!/usr/bin/env python3
"""Task 279: the adopted base's recipe (64 chunks, from scratch) for FOUR epochs on the fast trainer path
(reports/task279_four_epochs_fast.md).

Task 275 trained the adopted base's recipe for three epochs on the reference path (16.3 GPU hours) and its eval beat
the adopted eval by +20.8 [+12.3, +29.4]. Tasks 276-278 made the trainer 3.3 times faster (--fused-ft
--checkpoint-on-timer --chunk-ahead; the guard on two seeds said GUARD_OK). This task trains the same recipe for four
epochs (15,987,712 updates, the lr schedule stretched over all of them) on the fast path, about 6.7 GPU hours, with
the same finish on the same path, and plays it against the adopted eval (the verdict) and against Task 275's
three-epoch eval (a second reading).

Judging, in Task 260's answer frame (Xeon, wide AVX2 build, 100k nodes, default hash, --isready-each-game 1) against
tanuki 56k and aoba 20k, on twelve sets nobody has played (cf762 .. cf773). The adopted eval and Task 275's eval play
them while the base trains (`prep`). 9,600 opening pairs per arm.

    python t279_four_epochs_fast.py enqueue-prep  the queue job for prep
    python t279_four_epochs_fast.py prep       the Xeon: the two reference evals on the twelve sets (a queue job, now)
    python t279_four_epochs_fast.py train      base, finish, exports, then the Xeon queue jobs (xeon, decide)
    python t279_four_epochs_fast.py xeon       the finished arm's 192 chunks on the Xeon (a queue job, after train)
    python t279_four_epochs_fast.py decide     the verdict (once; the report's rules)
    python t279_four_epochs_fast.py preflight  names, pairs, frames, fresh sets (no games)
    python t279_four_epochs_fast.py selftest   names, chunk lists, ranges, the verdict rules on made-up numbers
    python t279_four_epochs_fast.py power      the report's power table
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
import t260_time2x as t260  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t275_three_epochs_full as t275  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task279"
PREFIX = "t279_"
WORK = "work/task279"
EPOCHS = 4
FLAGS = ["--fused-ft", "--checkpoint-on-timer", "--chunk-ahead"]   # Task 276; Task 278: GUARD_OK
FREE_GIB = 10.0                                            # as Task 277: a base's peak on disk is about 4.75 GiB
CHUNKS = t260.CHUNKS                                       # 64 chunks, as Tasks 258 / 260 (0-31, 33-64)
SEED = t260.SEED                                           # 20260625
CTRL_BASE, ADOPTED = t260.BASE, t260.FIN                   # task260_base_c64x2-lrdecay, task260_fin_c64x2-lrdecay
BASE = f"{TAG}_base_c64x4-fx"
FIN = f"{TAG}_fin_c64x4-fx"
REF3 = t275.FIN                                            # task275_fin_c64x3-lrdecay (three epochs, reference path)
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20762000, 20774000, 1000)}  # cf762 .. cf773
ROUTINE = dict(std_frame.ANCHORS_TASK203)                          # tanuki 56k, aoba 20k
PER_SET = 8 * (std_frame.CHUNK // 2) * len(ROUTINE)        # 800 opening pairs per set
N_PAIRS = len(SETS) * PER_SET                              # 9,600 opening pairs
N_CHUNKS = len(SETS) * 8 * len(ROUTINE)                    # 192 chunks per arm
LOCK = "task279_decide.lock"
BOOT, BOOT_SEED = 10000, 20791118
RESULTS = "task279_results.json"
STAMPS = t260.STAMPS                                       # Task 258's fetch: size, mtime, sha256 of the 64 chunks


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- training
def base_args(data):
    """Task 260's base arguments (no kernel flag) with four epochs and the fast path's flags. The output directory
    is run_train's `out`."""
    a = list(t260.base_args(data))
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return [*a, *FLAGS]


def fin_args(data):
    a = list(t260.fin_args(data))
    a[a.index("--init-weights") + 1] = data / "models" / BASE / "nnue_final.pt"
    return [*a, *FLAGS]


def same_identity(mine, control, skip):
    """run_identity: the control's plus fused_ft (as t277: checkpoint_on_timer and chunk_ahead are not in it)."""
    a, b = dict(mine["run_identity"]), dict(control["run_identity"])
    extra = {k: a.pop(k, None) for k in ("fused_ft", "ft_state_half")}
    bad = [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]
    if extra != {"fused_ft": True, "ft_state_half": None}:
        bad.append(f"path keys {extra}")
    return bad


def check_base(data, repo):
    """Only the epochs, the path and the output may differ from the adopted base: twice the updates, the same rows."""
    mine, ctrl = history(data, BASE), history(data, CTRL_BASE)
    t242.check_trained_hashes(mine, t258.table(repo), {i: t258.chunk_path(data, i) for i in CHUNKS})
    a = mine["run_identity"]
    bad = same_identity(mine, ctrl, ("out", "epochs"))
    want_specs = ranges([t258.chunk_path(data, i) for i in CHUNKS], 4)
    if len(want_specs) != 256 or a["psv_chunks"] != ",".join(want_specs):
        bad.append("psv_chunks (files, ranges or order)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    if (mine["epochs"], ctrl["epochs"]) != (EPOCHS, 2) or mine["updates"] != 2 * ctrl["updates"] or \
            mine["n_train"] != ctrl["n_train"] or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']} vs "
                   f"{ctrl['epochs']}/{ctrl['updates']}/{ctrl['n_train']}")
    bad += [f"top {k}" for k in ("batch_size", "lr") if mine[k] != ctrl[k]]
    if bad:
        raise RuntimeError(f"{BASE} is not {CTRL_BASE}'s recipe for {EPOCHS} epochs on the fast path: {bad}")


def check_finish(data):
    mine, ref = history(data, FIN), history(data, ADOPTED)
    bad = same_identity(mine, ref, ("out", "init_weights"))
    if mine["run_identity"]["init_weights"] != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not the adopted eval's finish on {BASE} on the fast path: {bad}")


def export(name, model_dir, data, logs, py, repo, env):
    """t247.export with this task's stamp file (work/task279/exports.json) and gate directories."""
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    import shutil
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T279_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = t260.chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 258's fetch hashed them: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data), BASE)
        print(f"T279_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, repo)
    print(f"T279_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(Task 275's three epochs: {['%.6f' % e['val_loss'] for e in history(data, t275.BASE)['history']]})", flush=True)
    export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T279_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, (("399_t279_xeon.sh", "xeon"), ("400_t279_decide.sh", "decide")))
    print("T279_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    """As t278.enqueue: a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again (the games reuse the chunks already played; decide stops if a results file exists)."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T279_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T279_ENQUEUE already done: {name}", flush=True)
                continue
            stamp = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
            print(f"T279_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T279: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t279_four_epochs_fast.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T279_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name):
    """Task 260's answer frame on the twelve sets, named t279_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def cand_chunks():
    return own_chunks(FIN)


def ref_chunks():
    return own_chunks(ADOPTED)


def ref3_chunks():
    return own_chunks(REF3)


def check_pairs():
    """FIN's chunks and REF3's chunks must each be the adopted eval's chunks with only the eval and the file name
    changed. Returns (FIN's, the adopted eval's, REF3's)."""
    _repo, data, *_ = std_frame.paths()
    theirs = ref_chunks()
    out = []
    for name, mine in ((FIN, cand_chunks()), (REF3, ref3_chunks())):
        if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
            raise SystemExit(f"T279: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
        for (ca, ta), (cb, tb) in zip(mine, theirs):
            a = [str(x) for x in ca]
            b = [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / name) or \
                    b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                    ta.name.replace(name, ADOPTED) != tb.name:
                raise SystemExit(f"T279: {ta.name} is not {tb.name} with {name}'s eval")
        out.append(mine)
    return out[0], theirs, out[1]


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks() + ref3_chunks()]


def fresh_check(logs, remote_names=()):
    """The twelve sets do not overlap each other or any named set of the routine frame and Tasks 247 / 257 / 258 /
    259 / 260, and no TSV here or on the Xeon but this task's plays their openings (a chunk with seed s draws s ..
    s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T279: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    others = [u for d in (std_frame.SEED_SETS, t257.SETS, t258.SETS, t247.CONF, t259.SETS, t260.SETS_NEW, t275.SETS)
              for ss in d.values() for u in ss] + list(std_frame.spaced_set(20603000))     # Task 260's cf603
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in others):
        raise SystemExit("T279: the sets overlap a named set of the routine frame or of Tasks 247 / 257-260")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T279: the sets' openings were played before: {other[:3]}")


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def check_evals(data, need_fin):
    """The adopted eval's nn.bin as Task 260's export stamped it, Task 275's eval as Task 275's export did, and
    (after train) FIN as this task's export did."""
    for work, name in ((t260.WORK, ADOPTED), (t275.WORK, REF3)):
        p = data / work / "exports.json"
        if json.loads(p.read_text(encoding="utf-8")).get(name) != t242.sha256(data / "eval_dirs" / name / "nn.bin"):
            raise SystemExit(f"T279: eval_dirs/{name}/nn.bin is not its task's export")
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T279: eval_dirs/{FIN}/nn.bin is not this task's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 3 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T279: chunk names are not {3 * N_CHUNKS} unique names")
    check_pairs()
    for c, t in cand_chunks() + ref_chunks() + ref3_chunks():
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T279: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T279_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in (("fin", cand_chunks()), ("adopted", ref_chunks()), ("ref3", ref3_chunks()))}
    print(f"T279_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t272's patterns: the jobs of Tasks 262-272 end with DONE_<nonce>, not DONE (11/16 09:58 the first prep stopped
    on Task 262's finished jobs with t260's shorter list)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|*/task279_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T279_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t260.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task279_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task279_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T279_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T279_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep():
    preflight()
    play([(ADOPTED, ref_chunks()), (REF3, ref3_chunks())])
    print("T279_PREP_DONE", flush=True)


def xeon():
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T279_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def compare(a, b, seed, sl=slice(None)):
    return t260.compare(a, b, seed, sl)


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T279: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T279: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(data, logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(data, logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs, refs3 = check_pairs()
    missing = [t.name for _, t in mine + refs + refs3 if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T279_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    t260.same_openings(mine, refs3)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, refs3))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T279: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    main = compare(a, b, BOOT_SEED)                    # the verdict: FIN - the adopted eval
    second = compare(a, c, BOOT_SEED + 3)              # the second reading: FIN - Task 275's three-epoch eval
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, **main, verdict=verdict(*main["ci"]),
               second=dict(ref=REF3, **second, reading=verdict(*second["ci"])))
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in (("arm", a), ("ref", b), ("ref3", c))}
    half = N_PAIRS // 2
    res["desc"] = dict(first6=compare(a, b, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, b, BOOT_SEED + 2, slice(half, N_PAIRS)),
                       ref3_minus_adopted=compare(c, b, BOOT_SEED + 4))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T279: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T279_RESULT {FIN} - {ADOPTED} = {f(main)} -> {res['verdict']}", flush=True)
    print(f"T279_SECOND {FIN} - {REF3} = {f(second)} -> {res['second']['reading']}", flush=True)
    for k, v in res["desc"].items():
        print(f"T279_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T279_PART {k} {f(v)}", flush=True)


# ---------------------------------------------------------------- checks
def power(se=11.7 / 1.96 / 2 ** 0.5):
    """P(verdict) for a true difference. Task 260's 4,800 pairs in this frame gave +24.9 [+13.0, +36.4] (half-width
    11.7, SE about 5.97); 9,600 pairs: 5.97 / sqrt(2) = 4.22."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print(f"se={se:.2f}\ntrue\tP(STRONGER)\tP(WEAKER)")
    for true in (-10, -5, 0, 5, 8, 11, 15, 20):
        print(f"{true:+d}\t{1 - cdf(1.96 - true / se):.3f}\t{cdf(-1.96 - true / se):.3f}")


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert (CTRL_BASE, ADOPTED, SEED) == ("task260_base_c64x2-lrdecay", "task260_fin_c64x2-lrdecay", 20260625)
    assert REF3 == "task275_fin_c64x3-lrdecay" and (BASE, FIN) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx")
    assert list(SETS) == [f"cf{k}" for k in range(762, 774)] and len(CHUNKS) == 64 and 32 not in CHUNKS
    assert not set(u for ss in SETS.values() for u in ss) & set(u for ss in t275.SETS.values() for u in ss)
    a, b = base_args(data), t260.base_args(data)
    assert a[-3:] == FLAGS and len(a) == len(b) + 3 and not set(FLAGS) & set(map(str, b)) and "--lazy-ft-kernel" not in a
    diff = [str(b[k - 1]) for k, (x, y) in enumerate(zip(a, b)) if str(x) != str(y)]
    assert diff == ["--epochs"] and a[a.index("--epochs") + 1] == "4" and b[b.index("--epochs") + 1] == "2", diff
    f, g = fin_args(data), t260.fin_args(data)
    assert f[-3:] == FLAGS and len(f) == len(g) + 3 and not set(FLAGS) & set(map(str, g))
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert diff == ["--init-weights"] and str(f[f.index("--init-weights") + 1]).endswith(f"{BASE}/nnue_final.pt"), diff
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    names = all_names()
    assert len(names) == 576 and len(set(names)) == 576 and all(n.startswith(PREFIX) for n in names)
    check_pairs()
    ok = dict(run_identity=dict(x=1, out="a", fused_ft=True))
    assert same_identity(ok, dict(run_identity=dict(x=1, out="b")), ("out",)) == []
    assert same_identity(dict(run_identity=dict(x=1)), dict(run_identity=dict(x=1)), ()) != []
    assert same_identity(dict(run_identity=dict(x=2, fused_ft=True)), dict(run_identity=dict(x=1)), ()) == ["x"]
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    elo = t257.g.t240.elo
    r = compare(x, y, 5)
    assert abs(r["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9 and r["ci"][0] > 0
    print("T279_SELFTEST ok", flush=True)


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
        enqueue(data, (("398_t279_prep.sh", "prep"),))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
