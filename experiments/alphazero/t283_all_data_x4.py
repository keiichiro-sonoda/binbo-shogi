#!/usr/bin/env python3
"""Task 283: Task 282's base (ALL the public data, chunks 0-124, 7,992,906,415 positions, fast trainer path) with
FOUR epochs instead of two (reports/task283_all_data_four_epochs.md).

Everything but the number of epochs is Task 282's: width 512x2-8-96, --fused-ft --checkpoint-on-timer --chunk-ahead,
lr 6e-5 linearly to 1% over all updates (now 31,222,704), seed 20260625, the same 500 ranges in the same order, the
same validation rows, the F204 finish on the same path. The verdict plays the new eval against the adopted eval
(task279_fin_c64x4-fx) on twelve sets nobody has played (cf794 .. cf805) in Task 279's frame (Xeon, wide AVX2 build,
100k nodes, default hash, --isready-each-game 1, tanuki 56k and aoba 20k), 9,600 opening pairs per arm. A third arm,
Task 282's eval (task282_fin_c0-124x2-fx), plays the same twelve sets for the second reading (two -> four epochs on
all the data). The adopted eval and Task 282's eval play while the base trains (`prep`).

The code is t282_all_data.py's, loaded a second time as a private module (`core`) whose constants are set to this
task's (the imported t282_all_data module itself is left as it is and is read only for Task 282's names). Only what
names Task 282's queue jobs, Xeon jobs and two arms is written again here. A stop raised inside `core` says "T282";
main() prints it as "T283".

    python t283_all_data_x4.py enqueue-prep the queue job for prep (408)
    python t283_all_data_x4.py prep         the Xeon: the adopted eval, then Task 282's eval, on the twelve sets
    python t283_all_data_x4.py train        base, finish, exports, then the Xeon queue jobs (409 xeon, 410 decide)
    python t283_all_data_x4.py xeon         the new eval's 192 chunks on the Xeon (a queue job, after train)
    python t283_all_data_x4.py decide       the verdict (once; the report's rules)
    python t283_all_data_x4.py preflight [--local]  names, pairs, frames, fresh sets (no games)
    python t283_all_data_x4.py selftest     names, chunk lists, ranges, updates, the verdict rules on made-up numbers
    python t283_all_data_x4.py power        the report's power table
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t219_wide as w  # noqa: E402
import t282_all_data as t282  # noqa: E402  (Task 282's own names; never modified)

TAG = "task283"
PREFIX = "t283_"
WORK = "work/task283"
EPOCHS = 4
BASE = f"{TAG}_base_c0-124x4-fx"
FIN = f"{TAG}_fin_c0-124x4-fx"
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20794000, 20806000, 1000)}  # cf794 .. cf805
LOCK = "task283_decide.lock"
BOOT_SEED = 20831119
RESULTS = "task283_results.json"
UPDATES = 31_222_704                                       # 4 epochs x 7,805,676 (twice Task 282's 15,611,352)
JOBS = dict(prep="408_t283_prep.sh", xeon="409_t283_xeon.sh", decide="410_t283_decide.sh")
SCRIPT = "experiments/alphazero/t283_all_data_x4.py"


def _load_core():
    """t282_all_data.py as a second, private module with this task's constants. Its functions read these globals, so
    base_args, planned_updates, check_base_h, check_finish, export, own_chunks, fresh_check, decide ... become this
    task's. STAMPS stays Task 282's stamp file (read only: `train` checks the chunks' size and mtime against it)."""
    spec = importlib.util.spec_from_file_location("t283_core", os.path.join(HERE, "t282_all_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.TAG, m.PREFIX, m.WORK, m.EPOCHS, m.BASE, m.FIN = TAG, PREFIX, WORK, EPOCHS, BASE, FIN
    m.SETS, m.LOCK, m.BOOT_SEED, m.RESULTS = SETS, LOCK, BOOT_SEED, RESULTS
    return m


core = _load_core()
CTRL_BASE, ADOPTED = core.CTRL_BASE, core.ADOPTED          # task279_base_c64x4-fx, task279_fin_c64x4-fx
REF2_BASE, REF2 = t282.BASE, t282.FIN                      # task282_base_c0-124x2-fx, task282_fin_c0-124x2-fx
ROUTINE, N_PAIRS, N_CHUNKS, N_TOTAL = core.ROUTINE, core.N_PAIRS, core.N_CHUNKS, core.N_TOTAL
history = core.history


# ---------------------------------------------------------------- training
def check_vs_282(mine, two):
    """Only the epochs and the output differ from Task 282's base record: the same 500 ranges in the same order, the
    same files (sha256), the same validation rows, twice the updates."""
    a, b = mine["run_identity"], two["run_identity"]
    bad = core.same_identity(mine, two, ("out", "epochs", "chunks"))
    key = lambda h: [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"]) for c in h["run_identity"]["chunks"]]
    if key(mine) != key(two):
        bad.append("chunks (path, range, sha256 or order)")
    if (a["epochs"], b["epochs"]) != (EPOCHS, 2) or (mine["epochs"], two["epochs"]) != (EPOCHS, 2) or \
            mine["updates"] != 2 * two["updates"] or mine.get("planned_updates") != 2 * two["planned_updates"] or \
            mine["updates"] != UPDATES or mine["n_train"] != two["n_train"]:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']} vs "
                   f"{two['epochs']}/{two['updates']}/{two['n_train']}")
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv",
                                 "val_every_chunks", "chunk_order", "max_steps") if mine.get(k) != two.get(k)]
    if bad:
        raise RuntimeError(f"{BASE} is not {REF2_BASE} with only the epochs changed: {bad}")


def check_base(data, repo):
    mine = history(data, BASE)
    core.check_base_h(mine, history(data, CTRL_BASE), repo, data)      # Task 279's recipe on all the data, 4 epochs
    check_vs_282(mine, history(data, REF2_BASE))                       # Task 282's base with only the epochs changed


def check_finish(data):
    """The adopted eval's finish on this base (core) and, but for the base, the same record as Task 282's finish."""
    core.check_finish(data)
    mine, two = history(data, FIN), history(data, REF2)
    bad = core.same_identity(mine, two, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != two[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not {REF2}'s finish on {BASE}: {bad}")


def train(repo, data, logs, py):
    """t282.train with this task's names and queue jobs (the steps and their order are the same)."""
    import shutil
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < core.FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T283_DISK free {free:.1f} GiB < {core.FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = core.chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 282's stamp ({core.STAMPS}) hashed them: {changed[:3]}")
        secs = w.run_train(py, logs, repo, env, out, core.base_args(data, repo), BASE)
        print(f"T283_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, repo)
    print(f"T283_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(Task 282's two epochs: {['%.6f' % e['val_loss'] for e in history(data, REF2_BASE)['history']]})", flush=True)
    core.export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, core.fin_args(data), FIN)
        print(f"T283_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    core.export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")))
    print("T283_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    """As t282.enqueue (a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again), writing this task's script into the job."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T283_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T283_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T283_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T283: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T283_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def cand_chunks():
    return core.own_chunks(FIN)


def ref_chunks():
    return core.own_chunks(ADOPTED)


def ref2_chunks():
    return core.own_chunks(REF2)


def check_pairs():
    """FIN's chunks and REF2's chunks must each be the adopted eval's chunks with only the eval and the file name
    changed (as t279.check_pairs). Returns (FIN's, the adopted eval's, REF2's)."""
    _repo, data, *_ = std_frame.paths()
    theirs = ref_chunks()
    out = []
    for name, mine in ((FIN, cand_chunks()), (REF2, ref2_chunks())):
        if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
            raise SystemExit(f"T283: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
        for (ca, ta), (cb, tb) in zip(mine, theirs):
            a = [str(x) for x in ca]
            b = [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / name) or \
                    b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                    ta.name.replace(name, ADOPTED) != tb.name:
                raise SystemExit(f"T283: {ta.name} is not {tb.name} with {name}'s eval")
        out.append(mine)
    return out[0], theirs, out[1]


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks() + ref2_chunks()]


def declared_sets():
    """Every set declared for the frames of Tasks 247-282: t282's list (... cf762-773, cf780, cf781) plus Task 282's
    own twelve (cf782 .. cf793)."""
    return [*t282.declared_sets(), t282.SETS]


core.all_names, core.declared_sets = all_names, declared_sets      # core.fresh_check reads these two and core.SETS


def check_evals(data, need_fin):
    """The adopted eval as Task 279's export stamped it, Task 282's eval as Task 282's export did, and (after train)
    FIN as this task's export did."""
    core.check_evals(data, need_fin)
    p = data / t282.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(REF2) != t242.sha256(data / "eval_dirs" / REF2 / "nn.bin"):
        raise SystemExit(f"T283: eval_dirs/{REF2}/nn.bin is not Task 282's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 3 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T283: chunk names are not {3 * N_CHUNKS} unique names")
    check_pairs()
    arms = (("fin", cand_chunks()), ("adopted", ref_chunks()), ("ref2", ref2_chunks()))
    for _, chunks in arms:
        for c, t in chunks:
            c = [str(x) for x in c]
            if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                    c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
                raise SystemExit(f"T283: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T283_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    core.fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in arms}
    print(f"T283_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t282's patterns with task283_ added (these tasks' jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T283_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def stamped_sha(data, name):
    """The nn.bin sha256 the eval's own task stamped at export (Task 279's, Task 282's, this task's exports.json)."""
    work = {ADOPTED: core.t279.WORK, REF2: t282.WORK, FIN: WORK}[name]
    return json.loads((data / work / "exports.json").read_text(encoding="utf-8"))[name]


def check_xeon_eval(xeon_frame, data, name):
    """The Xeon's eval_dirs/<name>/nn.bin has the stamped sha256 (gpt-6.2-sol, 2nd round: rsync -a skips a file of
    the same size and mtime, so the local check alone does not prove the Xeon's copy). Raises RuntimeError, an
    Exception, so that t250.remote_run cancels the unstarted run and frees the shared lock."""
    want = stamped_sha(data, name)
    if t242.sha256(data / "eval_dirs" / name / "nn.bin") != want:
        raise RuntimeError(f"T283_XEON_EVAL eval_dirs/{name}/nn.bin here is not its task's export")
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{name}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T283_XEON_EVAL {name}: the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T283_XEON_EVAL {name} ok {want[:12]}", flush=True)


def guarded_remote_run(xeon_frame, g, data, name, chunks):
    """t250.remote_run with its one transfer of the eval (rsync -a --relative eval_dirs/<name>, made while it holds
    the shared lock, before any game) replaced: the adopted eval and Task 282's eval, which Task 282 played on the
    Xeon, are NOT sent, only checked there against their stamps; this task's new eval is sent by that same rsync and
    then checked (gpt-6.2-sol, 3rd round: check inside the lock, send the shared files never). subprocess.run is
    wrapped only for the duration of the call; every other command passes through. A failed check raises inside
    remote_run's try, which cancels the unstarted run and frees the lock."""
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T283_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
            seen.append(name)
            if name == FIN:
                real(cmd, *a, **k)
            check_xeon_eval(xeon_frame, data, name)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    todo = not all(t106.complete(t) for _, t in chunks)
    subprocess.run = run
    try:
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"{TAG}_{name}")
    finally:
        subprocess.run = real
    if todo and seen != [name]:
        raise SystemExit(f"T283_XEON_EVAL {name}: games were sent without the eval check ({seen})")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t282.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"{TAG}_{name}")
        guarded_remote_run(xeon_frame, g, std_frame.paths()[1], name, chunks)   # after pre_import (3rd round)
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T283_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T283_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep():
    """Task 282's eval goes to the Xeon again (t250.remote_run: rsync -a of eval_dirs/<name>, a no-op for an unchanged
    file) only after Task 282's own games (queue job 406) ended with rc 0; no_job_left also stops while any task's
    job runs there. The local nn.bin is the one Task 282's export stamped (check_evals)."""
    _repo, data, *_ = std_frame.paths()
    rc = data / "work/queue/xeon/done" / "406_t282_xeon.sh.rc"
    if not rc.exists() or rc.read_text(encoding="utf-8").split()[0] != "0":
        raise SystemExit(f"T283_WAIT_282 {rc.name} is not there with rc 0: Task 282's games have not ended; "
                         f"queue prep again afterwards")
    preflight()
    play([(ADOPTED, ref_chunks()), (REF2, ref2_chunks())])
    print("T283_PREP_DONE", flush=True)


def xeon():
    """The candidate's games start only when both reference arms (prep, job 408) are complete: if prep failed, this
    job fails at once instead of playing 4.9 hours that decide could not use yet (gpt-6.2-sol, 1st round)."""
    preflight(need_fin=True)
    missing = [t.name for _, t in ref_chunks() + ref2_chunks() if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T283_PREP_INCOMPLETE {len(missing)} reference chunks missing, e.g. {missing[:2]}: "
                         f"queue prep again (enqueue-prep), then xeon and decide (train)")
    play([(FIN, cand_chunks())])
    print("T283_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
verdict, compare = core.verdict, core.compare
SIGMAS = (0.0, 7.6)                                        # the report's training noise (one seed per arm)


def widened(r):
    """delta +- 1.96 sqrt(SE^2 + sigma^2) for the report's sigmas; SE is the bootstrap interval's width / (2 x 1.96)
    (the way Task 279 section 9 read it)."""
    se = (r["ci"][1] - r["ci"][0]) / (2 * 1.96)
    return dict(se=se, **{f"sigma{s:g}": [r["delta"] - 1.96 * (se * se + s * s) ** 0.5,
                                          r["delta"] + 1.96 * (se * se + s * s) ** 0.5] for s in SIGMAS})


def _decide(data, logs):
    """Called by core.decide (once: the results file and the O_EXCL lock are this task's)."""
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs, refs2 = check_pairs()
    missing = [t.name for _, t in mine + refs + refs2 if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T283_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    t260.same_openings(mine, refs2)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, refs2))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T283: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    short = {k: int(np.isnan(v).sum()) for k, v in ((FIN, a), (ADOPTED, b), (REF2, c))}
    if any(short.values()):
        # a chunk the harness's SPRT stopped early leaves pairs unplayed; dropping them would depend on the results.
        # No verdict is written: the report's section 6 says what to do (gpt-6.2-sol, 1st round)
        raise SystemExit(f"T283_SHORT pairs not played (SPRT stops): {short}; no results file written")
    main_ = compare(a, b, BOOT_SEED)                   # the verdict: FIN - the adopted eval
    second = compare(a, c, BOOT_SEED + 3)              # the second reading: FIN - Task 282's two-epoch eval
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, **main_, verdict=verdict(*main_["ci"]),
               second=dict(ref=REF2, **second, reading=verdict(*second["ci"])))
    res["with_training_noise"] = dict(main=widened(main_), second=widened(second))
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in (("arm", a), ("ref", b), ("ref2", c))}
    half = N_PAIRS // 2
    res["desc"] = dict(first6=compare(a, b, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, b, BOOT_SEED + 2, slice(half, N_PAIRS)),
                       ref2_minus_adopted=compare(c, b, BOOT_SEED + 4))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T283: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange((2 * s + k) * per, (2 * s + k + 1) * per) for s in range(len(SETS))])
        res["desc"][y] = compare(a[idx], b[idx], BOOT_SEED + 5 + k)
        res["desc"][f"second_{y}"] = compare(a[idx], c[idx], BOOT_SEED + 7 + k)
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T283_RESULT {FIN} - {ADOPTED} = {f(main_)} -> {res['verdict']}", flush=True)
    print(f"T283_SECOND {FIN} - {REF2} = {f(second)} -> {res['second']['reading']}", flush=True)
    for k, v in res["with_training_noise"].items():
        print(f"T283_WIDE {k} se={v['se']:.2f} " + " ".join(
            f"sigma={s:g}: [{v[f'sigma{s:g}'][0]:+.1f}, {v[f'sigma{s:g}'][1]:+.1f}]" for s in SIGMAS), flush=True)
    for k, v in res["desc"].items():
        print(f"T283_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T283_PART {k} {f(v)}", flush=True)


core._decide = _decide


# ---------------------------------------------------------------- checks
def selftest():
    repo, data, *_ = std_frame.paths()
    # Task 282's module is untouched; the private copy has this task's constants
    assert (t282.TAG, t282.EPOCHS, t282.BASE, t282.FIN, t282.WORK, t282.RESULTS, t282.LOCK, t282.PREFIX) == \
        ("task282", 2, "task282_base_c0-124x2-fx", "task282_fin_c0-124x2-fx", "work/task282", "task282_results.json",
         "task282_decide.lock", "t282_")
    assert list(t282.SETS) == [f"cf{k}" for k in range(782, 794)] and core is not t282
    assert (core.TAG, core.EPOCHS, core.BASE, core.FIN, core.WORK, core.RESULTS, core.LOCK, core.PREFIX) == \
        (TAG, 4, BASE, FIN, WORK, RESULTS, LOCK, PREFIX)
    assert (BASE, FIN) == ("task283_base_c0-124x4-fx", "task283_fin_c0-124x4-fx")
    assert (CTRL_BASE, ADOPTED, core.SEED) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx", 20260625)
    assert core.STAMPS == t282.STAMPS == "work/task282/chunks.json"
    assert list(SETS) == [f"cf{k}" for k in range(794, 806)] and core.SETS is SETS and len(core.CHUNKS) == 125
    assert (N_PAIRS, N_CHUNKS, BOOT_SEED, core.BOOT_SEED) == (9600, 192, 20831119, 20831119)
    used = {u for d in declared_sets() for ss in d.values() for u in ss}
    assert set(u for ss in t282.SETS.values() for u in ss) <= used
    assert not set(u for ss in SETS.values() for u in ss) & used
    # training arguments: Task 282's with only --epochs changed
    rows = {i: r for i, (r, _) in core.table(repo).items()}
    assert core.planned_updates(rows) == UPDATES == 2 * t282.planned_updates(rows) == 2 * 15_611_352
    a, b = core.base_args(data, repo), t282.base_args(data, repo)
    assert len(a) == len(b) and a[-3:] == core.FLAGS
    diff = [str(b[k - 1]) for k, (x, y) in enumerate(zip(a, b)) if str(x) != str(y)]
    assert diff == ["--epochs"] and (a[a.index("--epochs") + 1], b[b.index("--epochs") + 1]) == ("4", "2"), diff
    f, g = core.fin_args(data), t282.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    assert str(f[f.index("--init-weights") + 1]).endswith(f"models/{BASE}/nnue_final.pt")
    # games: three arms on the twelve new sets, none of Task 282's names
    names = all_names()
    assert len(names) == 576 and len(set(names)) == 576 and all(n.startswith(PREFIX) for n in names)
    assert not set(names) & set(t282.all_names())
    mine, refs, refs2 = check_pairs()
    for (c1, t1), (c2, t2) in zip(refs, t282.ref_chunks()):          # the adopted arm: Task 282's command, new seeds
        c1, c2 = [str(x) for x in c1], [str(x) for x in c2]
        assert len(c1) == len(c2) and c1[c1.index("--a-eval") + 1] == c2[c2.index("--a-eval") + 1]
        assert c1[c1.index("--a-nodes") + 1] == c2[c2.index("--a-nodes") + 1] and c1[-2:] == c2[-2:]
    assert all(str(data / "eval_dirs" / REF2) in [str(x) for x in c] for c, _ in refs2)
    assert stamped_sha(data, ADOPTED) == t242.sha256(data / "eval_dirs" / ADOPTED / "nn.bin")
    assert stamped_sha(data, REF2) == t242.sha256(data / "eval_dirs" / REF2 / "nn.bin")
    # guarded_remote_run on fakes: the reference evals are checked and never sent, the new eval is sent then checked,
    # a wrong sha on the Xeon raises an Exception before any game, subprocess.run is restored
    import types
    real_run, calls = subprocess.run, []
    host, remote = "fakehost", "/fake"

    def fake_xeon(sha_of):
        def ssh(cmd, check=True, capture=False):
            calls.append(("ssh", cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{sha_of}  x\n")
        return types.SimpleNamespace(HOST=host, REMOTE=remote, PARALLEL=1, ssh=ssh)

    def fake_remote_run(xf, name, chunks, parallel, tag):
        subprocess.run(["git", "--version"], capture_output=True)                      # passes through
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xf.HOST}:{xf.REMOTE}/"], check=True)
        calls.append(("games", name))

    fake_g = types.SimpleNamespace(t250=types.SimpleNamespace(remote_run=fake_remote_run))
    nowhere = [([], Path("/nonexistent/t283_selftest.tsv"))]
    for nm in (ADOPTED, REF2):
        calls.clear()
        guarded_remote_run(fake_xeon(stamped_sha(data, nm)), fake_g, data, nm, nowhere)
        assert [c[0] for c in calls] == ["ssh", "games"] and subprocess.run is real_run, calls
        calls.clear()
        try:
            guarded_remote_run(fake_xeon("0" * 64), fake_g, data, nm, nowhere)
        except RuntimeError:
            assert ("games", nm) not in calls and subprocess.run is real_run
        else:
            raise AssertionError("a wrong nn.bin on the Xeon was accepted")
    assert sorted(JOBS.values()) == ["408_t283_prep.sh", "409_t283_xeon.sh", "410_t283_decide.sh"]
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    r = compare(x, y, 5)
    assert r["ci"][0] > 0 and r["dropped"] == 0
    wd = widened(dict(delta=10.0, ci=[10 - 1.96 * 4.0, 10 + 1.96 * 4.0]))
    assert abs(wd["se"] - 4.0) < 1e-9 and abs(wd["sigma0"][0] - (10 - 1.96 * 4.0)) < 1e-9
    assert abs(wd["sigma7.6"][1] - (10 + 1.96 * (16 + 7.6 ** 2) ** 0.5)) < 1e-9
    # check_base on a made-up history: Task 282's base record with four epochs and twice the updates
    two, ctrl = history(data, REF2_BASE), history(data, CTRL_BASE)
    fake = copy.deepcopy(two)
    fake["run_identity"].update(out=str(data / "models" / BASE), epochs=EPOCHS)
    fake.update(epochs=EPOCHS, updates=UPDATES, planned_updates=UPDATES)
    core.check_base_h(fake, ctrl, repo, data)
    check_vs_282(fake, two)
    for breaker in (lambda h: h["run_identity"].update(seed=1), lambda h: h["run_identity"]["chunks"][7].update(hi=1),
                    lambda h: h["run_identity"]["chunks"].pop(), lambda h: h.update(updates=UPDATES - 1),
                    lambda h: h["run_identity"].update(lr=1e-4), lambda h: h.update(epochs=2),
                    lambda h: h["run_identity"]["chunks"][499]["source"].update(sha256="0" * 64),
                    lambda h: h["run_identity"].update(val_every_chunks=32),
                    lambda h: h["run_identity"]["chunks"].reverse()):
        bad = copy.deepcopy(fake)
        breaker(bad)
        bad["chunks"] = bad["run_identity"]["chunks"]
        for check in (lambda: core.check_base_h(bad, ctrl, repo, data), lambda: check_vs_282(bad, two)):
            try:
                check()
            except RuntimeError:
                break
        else:
            raise AssertionError("both base checks passed a broken history")
    try:                                                    # Task 282's own two-epoch record is not this task's base
        check_vs_282(two, two)
    except RuntimeError:
        pass
    else:
        raise AssertionError("check_vs_282 passed a two-epoch history")
    print("T283_SELFTEST ok", flush=True)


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
        core.decide()
    elif cmd == "preflight":
        preflight(xeon="--local" not in sys.argv)
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        core.power()
    elif cmd == "enqueue-prep":
        enqueue(data, ((JOBS["prep"], "prep"),))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:                                 # a stop raised inside the private copy says "T282"
        if isinstance(e.code, str):
            raise SystemExit(e.code.replace("T282", "T283")) from None
        raise
    except RuntimeError as e:
        raise RuntimeError(str(e).replace("T282", "T283")) from None
