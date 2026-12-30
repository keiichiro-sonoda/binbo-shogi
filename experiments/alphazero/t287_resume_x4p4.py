#!/usr/bin/env python3
"""Task 287: Task 283's base (ALL the public data, chunks 0-124, four epochs) CONTINUED for four more epochs
(reports/task287_resume_four_plus_four.md). The pre-registered next step of Task 285 if its reading is USABLE.

Task 283's finished base (task283_base_c0-124x4-fx, its learning rate already down at 1%) is loaded with
--init-weights (a fresh optimizer: no Adam history survives) and trained for four more epochs on the same 500 ranges
in the same order, with the learning rate of the SECOND HALF of an eight-epoch schedule: 3.03e-5 linearly down to 6e-7
over the added 31,222,704 updates (--lr 3.03e-5 --lr-schedule wsd --lr-decay-frac 1 --lr-min-frac 0.0198019801980198,
no warm-up). Everything else is Task 283's (512x2-8-96, the fast path, seed 20260625, the F204 finish).

Three arms play twelve sets nobody has played (cf807 .. cf818; cf806 is Task 283's confirmation set) in Task 279's
frame (Xeon, wide AVX2 build, 100k nodes, default hash, --isready-each-game 1, tanuki 56k and aoba 20k), 9,600 opening
pairs per arm: the new eval, Task 283's four-epoch eval (task283_fin_c0-124x4-fx) and the adopted eval
(task279_fin_c64x4-fx). THE VERDICT IS THE NEW EVAL MINUS TASK 283'S EVAL (four more epochs, continued); the new eval
minus the adopted eval is the second reading. The two reference arms play while the base trains (`prep`).

The code is t286_all_data_x8.py's text (never run; itself t283_all_data_x4.py's with the names changed) with the
names, the queue jobs and the bootstrap seed changed, and its training part replaced by t285_resume_x2p2.py's
(init_path, base_args, check_init, check_resume, nonfinite, check_finite, check_base: Task 285's text with Task 282's
two epochs replaced by Task 283's four). t282_all_data.py is loaded a second time as a private module (`core`) whose
constants are set to this task's (EPOCHS is 4, so core.base_args is Task 283's own argument list). A stop raised
inside `core` says "T282"; main() prints it as "T287".

    python t287_resume_x4p4.py enqueue-prep the queue job for prep (419)
    python t287_resume_x4p4.py prep         the Xeon: the adopted eval, then Task 283's eval, on the twelve sets
    python t287_resume_x4p4.py train        base (four more epochs), finish, exports, then the queue jobs (420, 421)
    python t287_resume_x4p4.py xeon         the new eval's 192 chunks on the Xeon (a queue job, after train)
    python t287_resume_x4p4.py decide       the verdict (once; the report's rules)
    python t287_resume_x4p4.py preflight [--local]  names, pairs, frames, fresh sets (no games)
    python t287_resume_x4p4.py selftest     arguments, the learning-rate curve, names, the rules on made-up numbers
    python t287_resume_x4p4.py power        the report's power table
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
import t283_all_data_x4 as t283  # noqa: E402  (Task 283's own names; never modified)

TAG = "task287"
PREFIX = "t287_"
WORK = "work/task287"
EPOCHS = 4                                                 # the ADDED epochs
BASE = f"{TAG}_base_c0-124x4p4-rs"                         # four epochs + four more, the learning rate raised again
FIN = f"{TAG}_fin_c0-124x4p4-rs"
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20807000, 20819000, 1000)}  # cf807 .. cf818
LOCK = "task287_decide.lock"
BOOT_SEED = 20871121
RESULTS = "task287_results.json"
UPDATES = 31_222_704                                       # 4 added epochs x 7,805,676 (the second half of eight epochs)
CF806 = {"cf806": std_frame.spaced_set(20806000)}          # Task 283's confirmation set (declared, not played here)
JOBS = dict(prep="419_t287_prep.sh", xeon="420_t287_xeon.sh", decide="421_t287_decide.sh")
SCRIPT = "experiments/alphazero/t287_resume_x4p4.py"
CONFIRM_JOBS = ("411_t283_confirm.sh", "412_t283_confirm_decide.sh")   # t283_confirm.py's queue jobs (never touched)
LR, MIN_FRAC = "3.03e-5", "0.0198019801980198"             # 6e-5 x 0.505 down to 6e-7: updates 31,222,705 .. of eight epochs
INIT_SHA = "93d414b59ca095a9b2ccc47225d38877d0c855b318c8c7f599da79ec7a7b7006"   # task283_base's nnue_final.pt, 11/21


def _load_core():
    """t282_all_data.py as a second, private module with this task's constants. Its functions read these globals, so
    base_args, planned_updates, check_base_h, check_finish, export, own_chunks, fresh_check, decide ... become this
    task's. STAMPS stays Task 282's stamp file (read only: `train` checks the chunks' size and mtime against it)."""
    spec = importlib.util.spec_from_file_location("t287_core", os.path.join(HERE, "t282_all_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.TAG, m.PREFIX, m.WORK, m.EPOCHS, m.BASE, m.FIN = TAG, PREFIX, WORK, EPOCHS, BASE, FIN
    m.SETS, m.LOCK, m.BOOT_SEED, m.RESULTS = SETS, LOCK, BOOT_SEED, RESULTS
    return m


core = _load_core()
CTRL_BASE, ADOPTED = core.CTRL_BASE, core.ADOPTED          # task279_base_c64x4-fx, task279_fin_c64x4-fx
REF2_BASE, REF2 = t283.BASE, t283.FIN                      # task283_base_c0-124x4-fx, task283_fin_c0-124x4-fx
ROUTINE, N_PAIRS, N_CHUNKS, N_TOTAL = core.ROUTINE, core.N_PAIRS, core.N_CHUNKS, core.N_TOTAL
history = core.history


# ---------------------------------------------------------------- training
def init_path(data):
    return data / "models" / REF2_BASE / "nnue_final.pt"


def base_args(data, repo):
    """Task 283's base arguments (four epochs, the same 500 ranges, seed, flags) with three changes: --lr, --lr-min-frac
    and --init-weights (inserted before the three fast-path flags)."""
    a = list(core.base_args(data, repo))
    a[a.index("--lr") + 1] = LR
    a[a.index("--lr-min-frac") + 1] = MIN_FRAC
    if a[-3:] != core.FLAGS or "--init-weights" in a:
        raise RuntimeError("T287: Task 283's base arguments are not as expected")
    return [*a[:-3], "--init-weights", init_path(data), *a[-3:]]


def check_init(data):
    """The weights the run continues from are Task 283's finished base: the file hashed when this task was written."""
    got = t242.sha256(init_path(data))
    if got != INIT_SHA:
        raise RuntimeError(f"T287: {init_path(data)} is {got[:12]}, not the file this task registered ({INIT_SHA[:12]})")


def check_resume(mine, two, data):
    """The trainer's record is Task 283's base record with only the output, the learning rate (its start and its
    floor) and the initial weights changed: the same 500 ranges, files (sha256) and order, the same validation rows,
    four epochs, the same number of updates."""
    a = mine["run_identity"]
    bad = core.same_identity(mine, two, ("out", "lr", "lr_min_frac", "init_weights", "chunks"))
    key = lambda h: [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"]) for c in h["run_identity"]["chunks"]]
    if key(mine) != key(two):
        bad.append("chunks (path, range, sha256 or order)")
    if (a["lr"], a["lr_min_frac"]) != (float(LR), float(MIN_FRAC)) or mine["lr"] != float(LR):
        bad.append(f"lr/lr_min_frac {a['lr']}/{a['lr_min_frac']}")
    if a["init_weights"] != str(init_path(data)) or two["run_identity"]["init_weights"] is not None:
        bad.append("init_weights")
    if (mine["epochs"], two["epochs"], a["epochs"]) != (EPOCHS, 4, EPOCHS) or mine["updates"] != UPDATES or \
            mine.get("planned_updates") != UPDATES or two["updates"] != UPDATES or mine["n_train"] != two["n_train"]:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']}")
    bad += [f"top {k}" for k in ("batch_size", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv",
                                 "val_every_chunks", "chunk_order", "max_steps") if mine.get(k) != two.get(k)]
    if bad:
        raise RuntimeError(f"{BASE} is not {REF2_BASE}'s run continued with only the learning rate changed: {bad}")


def nonfinite(node, where="history"):
    """Every number anywhere in a history.json (but run_identity, which holds arguments) that is not finite."""
    import math
    if isinstance(node, dict):
        return [x for k, v in node.items() if k != "run_identity" for x in nonfinite(v, f"{where}.{k}")]
    if isinstance(node, list):
        return [x for i, v in enumerate(node) for x in nonfinite(v, f"{where}[{i}]")]
    return [where] if isinstance(node, float) and not math.isfinite(node) else []


def check_finite(data, name):
    """t272.check_finite (each epoch's and each chunk's training loss, the best validation loss) and every other
    number the trainer recorded: the validation loss before training and those inside the epochs (gpt-6.2-sol, 1st
    round: a NaN there passed)."""
    t272.check_finite(data, name)
    bad = nonfinite(history(data, name))
    if bad:
        raise RuntimeError(f"T287: {name} has non-finite numbers in its record: {bad[:3]}; stop and look into it")


def check_base(data, repo):
    mine = history(data, BASE)
    core.check_trained_chunks(mine, repo, data)                # the 500 ranges with the table's sha256, in order
    check_resume(mine, history(data, REF2_BASE), data)


def check_finish(data):
    """The adopted eval's finish on this base (core) and, but for the base, the same record as Task 283's finish."""
    core.check_finish(data)
    mine, two = history(data, FIN), history(data, REF2)
    bad = core.same_identity(mine, two, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != two[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not {REF2}'s finish on {BASE}: {bad}")


def train(repo, data, logs, py):
    """t282.train with this task's names, arguments and queue jobs (the steps and their order are the same), plus
    the check of the weights it continues from (as t285.train)."""
    import shutil
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < core.FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T287_DISK free {free:.1f} GiB < {core.FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = core.chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 282's stamp ({core.STAMPS}) hashed them: {changed[:3]}")
        check_init(data)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo), BASE)
        print(f"T287_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    check_finite(data, BASE)
    check_base(data, repo)
    print(f"T287_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(init {history(data, BASE)['init_val_loss']:.6f}; Task 283's four epochs: "
          f"{['%.6f' % e['val_loss'] for e in history(data, REF2_BASE)['history']]})", flush=True)
    core.export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, core.fin_args(data), FIN)
        print(f"T287_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finite(data, FIN)
    check_finish(data)
    core.export(FIN, fin, data, logs, py, repo, env)
    enqueue_prep(data)           # a no-op if prep is queued or done; queues it now if t287_run.sh could not (2nd round)
    enqueue(data, ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")))
    print("T287_TRAIN_DONE", flush=True)


def confirm_queued(data):
    """Both of Task 283's confirmation jobs are in the queue (pending, running or done): job 419 queued before them
    would be taken first and stop at once in prep (T287_WAIT_283), and the candidate's job would then stop too."""
    q = data / "work/queue/xeon"
    return all(any((q / d / n).exists() for d in ("pending", "running", "done")) for n in CONFIRM_JOBS)


def enqueue_prep(data):
    if not confirm_queued(data):
        raise SystemExit(f"T287_CONFIRM_NOT_QUEUED {CONFIRM_JOBS} are not in the Xeon queue: queue Task 283's "
                         f"confirmation first (python experiments/alphazero/t283_confirm.py; report section 4)")
    enqueue(data, ((JOBS["prep"], "prep"),))


def enqueue(data, jobs):
    """As t282.enqueue (a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again), writing this task's script into the job."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T287_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T287_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T287_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T287: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T287_ENQUEUED {job}", flush=True)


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
            raise SystemExit(f"T287: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
        for (ca, ta), (cb, tb) in zip(mine, theirs):
            a = [str(x) for x in ca]
            b = [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / name) or \
                    b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                    ta.name.replace(name, ADOPTED) != tb.name:
                raise SystemExit(f"T287: {ta.name} is not {tb.name} with {name}'s eval")
        out.append(mine)
    return out[0], theirs, out[1]


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks() + ref2_chunks()]


def declared_sets():
    """Every set declared for the frames of Tasks 247-283: t283's list (... cf781, cf782-793) plus Task 283's own
    twelve (cf794 .. cf805) and its confirmation set (cf806)."""
    return [*t283.declared_sets(), t283.SETS, CF806]


core.all_names, core.declared_sets = all_names, declared_sets      # core.fresh_check reads these two and core.SETS


def check_evals(data, need_fin):
    """The adopted eval as Task 279's export stamped it, Task 283's eval as Task 283's export did, and (after train)
    FIN as this task's export did."""
    core.check_evals(data, need_fin)
    p = data / t283.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(REF2) != t242.sha256(data / "eval_dirs" / REF2 / "nn.bin"):
        raise SystemExit(f"T287: eval_dirs/{REF2}/nn.bin is not Task 283's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 3 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T287: chunk names are not {3 * N_CHUNKS} unique names")
    check_pairs()
    arms = (("fin", cand_chunks()), ("adopted", ref_chunks()), ("ref2", ref2_chunks()))
    for _, chunks in arms:
        for c, t in chunks:
            c = [str(x) for x in c]
            if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                    c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
                raise SystemExit(f"T287: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T287_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    core.fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in arms}
    print(f"T287_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t283's patterns with task285_ and task287_ added (these tasks' jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task287_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T287_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def stamped_sha(data, name):
    """The nn.bin sha256 the eval's own task stamped at export (Task 279's, Task 283's, this task's exports.json)."""
    work = {ADOPTED: core.t279.WORK, REF2: t283.WORK, FIN: WORK}[name]
    return json.loads((data / work / "exports.json").read_text(encoding="utf-8"))[name]


def check_xeon_eval(xeon_frame, data, name):
    """The Xeon's eval_dirs/<name>/nn.bin has the stamped sha256 (gpt-6.2-sol, 2nd round: rsync -a skips a file of
    the same size and mtime, so the local check alone does not prove the Xeon's copy). Raises RuntimeError, an
    Exception, so that t250.remote_run cancels the unstarted run and frees the shared lock."""
    want = stamped_sha(data, name)
    if t242.sha256(data / "eval_dirs" / name / "nn.bin") != want:
        raise RuntimeError(f"T287_XEON_EVAL eval_dirs/{name}/nn.bin here is not its task's export")
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{name}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T287_XEON_EVAL {name}: the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T287_XEON_EVAL {name} ok {want[:12]}", flush=True)


def guarded_remote_run(xeon_frame, g, data, name, chunks):
    """t250.remote_run with its one transfer of the eval (rsync -a --relative eval_dirs/<name>, made while it holds
    the shared lock, before any game) replaced: the adopted eval and Task 283's eval, which Task 283 played on the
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
                raise RuntimeError(f"T287_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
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
        raise SystemExit(f"T287_XEON_EVAL {name}: games were sent without the eval check ({seen})")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t283.play)."""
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
            raise SystemExit(f"T287_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T287_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep_waits(data):
    """The queue records prep needs with rc 0 and does not find: Task 283's games (409), its confirmation's (411)."""
    out = []
    for job in ("409_t283_xeon.sh", CONFIRM_JOBS[0]):
        rc = data / "work/queue/xeon/done" / (job + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            out.append(rc.name)
    return out


def prep():
    """The two reference evals are the files Task 283 played on the Xeon (its queue jobs 408 and 409); they are not
    sent again, only checked there against their export stamps (guarded_remote_run). As in Task 283, prep starts only
    when the job that played REF2 there (409) ended with rc 0; no_job_left also stops while any task's job runs
    there. It also starts only after the games of Task 283's confirmation (queue job 411) ended with rc 0: that
    job's own no_job_left does not know this task's Xeon jobs (they end with DONE_<nonce>) and would refuse to play
    after them (gpt-6.2-sol, 1st round)."""
    _repo, data, *_ = std_frame.paths()
    waiting = prep_waits(data)
    if waiting:
        raise SystemExit(f"T287_WAIT_283 {waiting} not there with rc 0: Task 283's games (409) or its "
                         f"confirmation's games (411) have not ended; queue prep again afterwards")
    preflight()
    play([(ADOPTED, ref_chunks()), (REF2, ref2_chunks())])
    print("T287_PREP_DONE", flush=True)


def xeon():
    """The candidate's games start only when both reference arms (prep, job 419) are complete: if prep failed, this
    job fails at once instead of playing 4.9 hours that decide could not use yet (Task 283's 1st review round)."""
    preflight(need_fin=True)
    missing = [t.name for _, t in ref_chunks() + ref2_chunks() if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T287_PREP_INCOMPLETE {len(missing)} reference chunks missing, e.g. {missing[:2]}: "
                         f"queue prep again (enqueue-prep), then xeon and decide (train)")
    play([(FIN, cand_chunks())])
    print("T287_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
verdict, compare = core.verdict, core.compare
SIGMAS = (0.0, 7.6)                                        # the report's training noise (one seed per arm)


def widened(r):
    """delta +- 1.96 sqrt(SE^2 + sigma^2) for the report's sigmas; SE is the bootstrap interval's width / (2 x 1.96)
    (the way Task 279 section 9 read it)."""
    se = (r["ci"][1] - r["ci"][0]) / (2 * 1.96)
    return dict(se=se, **{f"sigma{s:g}": [r["delta"] - 1.96 * (se * se + s * s) ** 0.5,
                                          r["delta"] + 1.96 * (se * se + s * s) ** 0.5] for s in SIGMAS})


def readings(a, b, c):
    """a = FIN, b = the adopted eval, c = REF2 (Task 283's four-epoch eval). Unlike Task 283, the verdict is against
    c; the second reading is against b. The Elo against the yardsticks is keyed by the eval's own name (gpt-6.2-sol,
    1st round: "ref" would not say which)."""
    main_ = compare(a, c, BOOT_SEED)                   # the verdict: FIN - Task 283's four-epoch eval
    second = compare(a, b, BOOT_SEED + 3)              # the second reading: FIN - the adopted eval
    res = dict(task=TAG, arm=FIN, ref=REF2, **main_, verdict=verdict(*main_["ci"]),
               second=dict(ref=ADOPTED, **second, reading=verdict(*second["ci"])))
    res["with_training_noise"] = dict(main=widened(main_), second=widened(second))
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in ((FIN, a), (ADOPTED, b), (REF2, c))}
    res["desc"] = dict(ref2_minus_adopted=compare(c, b, BOOT_SEED + 4))   # REF2 - the adopted eval (description)
    return res, main_, second


def _decide(data, logs):
    """Called by core.decide (once: the results file and the O_EXCL lock are this task's)."""
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs, refs2 = check_pairs()
    missing = [t.name for _, t in mine + refs + refs2 if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T287_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    t260.same_openings(mine, refs2)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, refs2))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T287: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    short = {k: int(np.isnan(v).sum()) for k, v in ((FIN, a), (ADOPTED, b), (REF2, c))}
    if any(short.values()):
        # a chunk the harness's SPRT stopped early leaves pairs unplayed; dropping them would depend on the results.
        # No verdict is written: the report's section 6 says what to do (gpt-6.2-sol, 1st round). The message does
        # not say which eval is short or by how much: an SPRT stop needs a one-sided score, so the count per eval
        # would show results before the verdict (gpt-6.2-sol, 2nd round)
        raise SystemExit("T287_SHORT some pairs were not played (SPRT stops); no results file written")
    res, main_, second = readings(a, b, c)
    half = N_PAIRS // 2
    res["desc"].update(first6=compare(a, c, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, c, BOOT_SEED + 2, slice(half, N_PAIRS)))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T287: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, c, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange((2 * s + k) * per, (2 * s + k + 1) * per) for s in range(len(SETS))])
        res["desc"][y] = compare(a[idx], c[idx], BOOT_SEED + 5 + k)
        res["desc"][f"second_{y}"] = compare(a[idx], b[idx], BOOT_SEED + 7 + k)
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T287_RESULT {FIN} - {REF2} = {f(main_)} -> {res['verdict']}", flush=True)
    print(f"T287_SECOND {FIN} - {ADOPTED} = {f(second)} -> {res['second']['reading']}", flush=True)
    for k, v in res["with_training_noise"].items():
        print(f"T287_WIDE {k} se={v['se']:.2f} " + " ".join(
            f"sigma={s:g}: [{v[f'sigma{s:g}'][0]:+.1f}, {v[f'sigma{s:g}'][1]:+.1f}]" for s in SIGMAS), flush=True)
    for k, v in res["desc"].items():
        print(f"T287_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T287_PART {k} {f(v)}", flush=True)


core._decide = _decide


# ---------------------------------------------------------------- checks
def selftest():
    repo, data, *_ = std_frame.paths()
    # Task 282's module is untouched; the private copy has this task's constants
    assert (t282.TAG, t282.EPOCHS, t282.BASE, t282.FIN, t282.WORK, t282.RESULTS, t282.LOCK, t282.PREFIX) == \
        ("task282", 2, "task282_base_c0-124x2-fx", "task282_fin_c0-124x2-fx", "work/task282", "task282_results.json",
         "task282_decide.lock", "t282_")
    assert list(t282.SETS) == [f"cf{k}" for k in range(782, 794)] and core is not t282
    # Task 283's module and its private copy are untouched too
    assert (t283.TAG, t283.EPOCHS, t283.BASE, t283.FIN, t283.WORK, t283.RESULTS, t283.LOCK, t283.PREFIX) == \
        ("task283", 4, "task283_base_c0-124x4-fx", "task283_fin_c0-124x4-fx", "work/task283", "task283_results.json",
         "task283_decide.lock", "t283_")
    assert list(t283.SETS) == [f"cf{k}" for k in range(794, 806)] and t283.core is not core and t283.core is not t282
    assert (t283.core.TAG, t283.core.EPOCHS, t283.core.BASE, t283.core.SETS is t283.SETS, t283.core.BOOT_SEED) == \
        ("task283", 4, t283.BASE, True, 20831119)
    assert (REF2_BASE, REF2) == ("task283_base_c0-124x4-fx", "task283_fin_c0-124x4-fx")
    assert (core.TAG, core.EPOCHS, core.BASE, core.FIN, core.WORK, core.RESULTS, core.LOCK, core.PREFIX) == \
        (TAG, 4, BASE, FIN, WORK, RESULTS, LOCK, PREFIX)
    assert (TAG, BASE, FIN) == ("task287", "task287_base_c0-124x4p4-rs", "task287_fin_c0-124x4p4-rs")
    assert (CTRL_BASE, ADOPTED, core.SEED) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx", 20260625)
    assert core.STAMPS == t282.STAMPS == "work/task282/chunks.json"
    assert list(SETS) == [f"cf{k}" for k in range(807, 819)] and core.SETS is SETS and len(core.CHUNKS) == 125
    assert [ss[0] for ss in SETS.values()] == list(range(20807000, 20819000, 1000))
    assert (N_PAIRS, N_CHUNKS, BOOT_SEED, core.BOOT_SEED) == (9600, 192, 20871121, 20871121)
    used = {u for d in declared_sets() for ss in d.values() for u in ss}
    assert set(u for ss in t282.SETS.values() for u in ss) <= used
    assert set(u for ss in t283.SETS.values() for u in ss) <= used and set(CF806["cf806"]) <= used   # cf794 .. cf806
    assert CF806["cf806"][0] == 20806000 and len(CF806["cf806"]) == 8
    assert not set(u for ss in SETS.values() for u in ss) & used
    # training arguments: Task 283's with --lr, --lr-min-frac changed and --init-weights added
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    rows = {i: r for i, (r, _) in core.table(repo).items()}
    assert core.planned_updates(rows) == UPDATES == t283.core.planned_updates(rows) == 31_222_704 == t283.UPDATES
    assert UPDATES == 2 * t282.planned_updates(rows)
    a, b = [str(x) for x in base_args(data, repo)], [str(x) for x in t283.core.base_args(data, repo)]
    assert a[-3:] == b[-3:] == core.FLAGS and a[-5:-3] == ["--init-weights", str(init_path(data))]
    rest = a[:-5] + a[-3:]
    assert len(rest) == len(b) and "--lr-warmup-updates" not in a and a.count("--init-weights") == 1
    diff = [(b[k - 1], x, y) for k, (x, y) in enumerate(zip(rest, b)) if x != y]
    assert diff == [("--lr", LR, "6e-5"), ("--lr-min-frac", MIN_FRAC, "0.01")], diff
    assert (a[a.index("--lr-schedule") + 1], a[a.index("--lr-decay-frac") + 1], a[a.index("--epochs") + 1],
            a[a.index("--seed") + 1]) == ("wsd", "1", "4", "20260625")
    assert str(init_path(data)).endswith("models/task283_base_c0-124x4-fx/nnue_final.pt")
    check_init(data)
    # the learning rate: update k here is update 31,222,704 + k of an eight-epoch schedule (6e-5 down to 1%)
    for k in (1, 2, 1000, UPDATES // 3, UPDATES // 2, UPDATES - 1, UPDATES):
        mine = learning_rate("wsd", k, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC))
        eight = learning_rate("wsd", UPDATES + k, 2 * UPDATES, 6e-5, 0, 1.0, 0.01)
        assert abs(mine - eight) <= 1e-9 * eight, (k, mine, eight)
    assert abs(learning_rate("wsd", UPDATES, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 6e-7) < 1e-15
    assert abs(learning_rate("wsd", 1, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 3.03e-5) < 1e-11
    f, g = core.fin_args(data), t282.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    assert str(f[f.index("--init-weights") + 1]).endswith(f"models/{BASE}/nnue_final.pt")
    g = t283.core.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    # games: three arms on the twelve new sets, none of Task 282's or Task 283's names
    names = all_names()
    assert len(names) == 576 and len(set(names)) == 576 and all(n.startswith(PREFIX) for n in names)
    assert not set(names) & (set(t282.all_names()) | set(t283.all_names()))
    mine, refs, refs2 = check_pairs()
    for (c1, t1), (c2, t2) in zip(refs, t283.ref_chunks()):          # the adopted arm: Task 283's command, new seeds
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
    nowhere = [([], Path("/nonexistent/t287_selftest.tsv"))]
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
    assert sorted(JOBS.values()) == ["419_t287_prep.sh", "420_t287_xeon.sh", "421_t287_decide.sh"]
    assert not set(JOBS.values()) & set(t283.JOBS.values())
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    r = compare(x, y, 5)
    assert r["ci"][0] > 0 and r["dropped"] == 0
    # the roles: the verdict is FIN - REF2 (c), the second reading FIN - the adopted eval (b)
    z = y.copy()
    z[::3] = 0.0                                            # c: weaker than a (x); b (y) is in between
    res, m1, m2 = readings(x, y, z)
    assert (res["arm"], res["ref"], res["second"]["ref"]) == (FIN, REF2, ADOPTED)
    assert m1 == compare(x, z, BOOT_SEED) and m2 == compare(x, y, BOOT_SEED + 3) and m1["delta"] > m2["delta"] > 0
    assert res["verdict"] == "STRONGER" and res["delta"] == m1["delta"] and res["second"]["delta"] == m2["delta"]
    assert set(res["elo"]) == {FIN, ADOPTED, REF2} and res["elo"][FIN] > res["elo"][ADOPTED] > res["elo"][REF2]
    assert res["desc"]["ref2_minus_adopted"] == compare(z, y, BOOT_SEED + 4)      # REF2 - adopted: here negative
    assert res["desc"]["ref2_minus_adopted"]["delta"] < 0 and res["desc"]["ref2_minus_adopted"]["ci"][1] < 0
    res, m1, _ = readings(z, x, y)                          # a weaker than c: WEAKER although nothing else changed
    assert res["verdict"] == "WEAKER" and m1["delta"] < 0
    # the queue guard: prep is not queued before Task 283's confirmation jobs
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for d in ("pending", "running", "done"):
            (td / "work/queue/xeon" / d).mkdir(parents=True)
        try:
            enqueue_prep(td)
        except SystemExit as e:
            assert "T287_CONFIRM_NOT_QUEUED" in str(e) and not list((td / "work/queue/xeon/pending").iterdir())
        else:
            raise AssertionError("prep was queued before Task 283's confirmation")
        (td / "work/queue/xeon/pending" / CONFIRM_JOBS[0]).write_text("", encoding="utf-8")
        assert not confirm_queued(td)
        (td / "work/queue/xeon/done" / CONFIRM_JOBS[1]).write_text("", encoding="utf-8")
        enqueue_prep(td)
        assert [f.name for f in (td / "work/queue/xeon/pending").iterdir() if f.name.startswith("419")] == [JOBS["prep"]]
        # prep's gate: both rc files with 0
        done = td / "work/queue/xeon/done"
        assert prep_waits(td) == ["409_t283_xeon.sh.rc", CONFIRM_JOBS[0] + ".rc"]
        (done / "409_t283_xeon.sh.rc").write_text("0 x\n", encoding="utf-8")
        (done / (CONFIRM_JOBS[0] + ".rc")).write_text("1 x\n", encoding="utf-8")
        assert prep_waits(td) == [CONFIRM_JOBS[0] + ".rc"]
        (done / (CONFIRM_JOBS[0] + ".rc")).write_text("0 x\n", encoding="utf-8")
        assert prep_waits(td) == []
    wd = widened(dict(delta=10.0, ci=[10 - 1.96 * 4.0, 10 + 1.96 * 4.0]))
    assert abs(wd["se"] - 4.0) < 1e-9 and abs(wd["sigma0"][0] - (10 - 1.96 * 4.0)) < 1e-9
    assert abs(wd["sigma7.6"][1] - (10 + 1.96 * (16 + 7.6 ** 2) ** 0.5)) < 1e-9
    # every recorded number must be finite: the real records pass, a NaN before training or inside an epoch does not
    for nm in (REF2_BASE, REF2, t282.BASE, t282.FIN):
        assert nonfinite(history(data, nm)) == [], nm
    h = copy.deepcopy(history(data, REF2_BASE))
    h["init_val_loss"] = float("nan")
    assert nonfinite(h) == ["history.init_val_loss"]
    h = copy.deepcopy(history(data, REF2_BASE))
    vals = [c for c in h["history"][0]["chunks"] if isinstance(c.get("validation"), dict)]
    assert vals, "no chunk validation in Task 283's record"
    vals[0]["validation"]["val_loss"] = float("inf")
    assert len(nonfinite(h)) == 1 and nonfinite(dict(run_identity=dict(x=float("nan")))) == []
    # check_resume on a made-up history: Task 283's real base record with this task's learning rate and weights
    two = history(data, REF2_BASE)
    fake = copy.deepcopy(two)
    fake["run_identity"].update(out=str(data / "models" / BASE), lr=float(LR), lr_min_frac=float(MIN_FRAC),
                                init_weights=str(init_path(data)))
    fake.update(lr=float(LR))
    check_resume(fake, two, data)
    core.check_trained_chunks(fake, repo, data)
    for breaker in (lambda h: h["run_identity"].update(seed=1), lambda h: h["run_identity"]["chunks"][7].update(hi=1),
                    lambda h: h["run_identity"]["chunks"].pop(), lambda h: h.update(updates=UPDATES - 1),
                    lambda h: h["run_identity"].update(lr=6e-5), lambda h: h["run_identity"].update(lr_min_frac=0.01),
                    lambda h: h["run_identity"].update(init_weights=None), lambda h: h.update(epochs=2),
                    lambda h: h["run_identity"].update(init_weights=str(data / "models" / t282.BASE / "nnue_final.pt")),
                    lambda h: h["run_identity"]["chunks"][499]["source"].update(sha256="0" * 64),
                    lambda h: h["run_identity"].update(val_every_chunks=32), lambda h: h["run_identity"].update(lr_warmup_updates=1000),
                    lambda h: h["run_identity"]["chunks"].reverse()):
        bad = copy.deepcopy(fake)
        breaker(bad)
        bad["chunks"] = bad["run_identity"]["chunks"]
        try:
            check_resume(bad, two, data)
        except RuntimeError:
            continue
        raise AssertionError("check_resume passed a broken history")
    for other in (two, history(data, t282.BASE)):           # Task 283's and Task 282's own records are not this base
        try:
            check_resume(other, two, data)
        except RuntimeError:
            pass
        else:
            raise AssertionError("check_resume passed another task's history")
    print("T287_SELFTEST ok", flush=True)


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
        enqueue_prep(data)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:                                 # a stop raised inside the private copy says "T282"
        if isinstance(e.code, str):
            raise SystemExit(e.code.replace("T282", "T287")) from None
        raise
    except RuntimeError as e:
        raise RuntimeError(str(e).replace("T282", "T287")) from None
