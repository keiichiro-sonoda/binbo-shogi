#!/usr/bin/env python3
"""Task 285: can a base be CONTINUED from finished weights? (reports/task285_resume_from_weights.md)

Task 282's base (task282_base_c0-124x2-fx: all the public data, chunks 0-124, two epochs, its learning rate already
down at 1%) is loaded with --init-weights (a fresh optimizer: no Adam history survives) and trained for two more
epochs on the same 500 ranges in the same order, with the learning rate of the SECOND HALF of Task 283's four-epoch
schedule: 3.03e-5 linearly down to 6e-7 over the added 15,611,352 updates (--lr 3.03e-5 --lr-schedule wsd
--lr-decay-frac 1 --lr-min-frac 0.0198019801980198, no warm-up). Everything else is Task 282's/283's (512x2-8-96,
the fast path, seed 20260625, the F204 finish). The question has a known answer to aim at: Task 283 trained the same
four epochs from scratch (task283_fin_c0-124x4-fx).

Only the new eval plays (192 chunks, the Xeon): Task 283's twelve sets cf794 .. cf805 in Task 283's frame, against
the TSVs Task 283 already has for its three arms (the from-scratch eval, Task 282's two-epoch eval the run continues
from, the adopted eval). The reading is delta = the new eval - the from-scratch eval: USABLE if the point estimate is
above -14 (the break-even of GPU hours), NOT_USABLE otherwise. It is not an adoption verdict and the new eval is never a candidate.

The code is t283_all_data_x4.py's: t282_all_data.py is loaded once more as a private module (`core`) with this
task's constants; train, enqueue, no_job_left, check_xeon_eval, guarded_remote_run, play and widened are t283's text
with the names changed. t282_all_data and t283_all_data_x4 themselves are imported for their names and never modified.

    python t285_resume_x2p2.py train        base (two more epochs), finish, exports, then the Xeon queue jobs (413, 414)
    python t285_resume_x2p2.py xeon         the new eval's 192 chunks on the Xeon (queue job 413)
    python t285_resume_x2p2.py decide       the reading (once; the report's rules; queue job 414)
    python t285_resume_x2p2.py preflight [--local]  names, pairs, frames, the reference TSVs (no games)
    python t285_resume_x2p2.py selftest     arguments, the learning-rate curve, names, the rules on made-up numbers
    python t285_resume_x2p2.py power        the report's table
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
import t283_all_data_x4 as t283  # noqa: E402  (Task 283's own names and chunk lists; never modified)

TAG = "task285"
PREFIX = "t285_"
WORK = "work/task285"
EPOCHS = 2                                                 # the ADDED epochs
BASE = f"{TAG}_base_c0-124x2p2-rs"                         # two epochs + two more, the learning rate raised again
FIN = f"{TAG}_fin_c0-124x2p2-rs"
SETS = t283.SETS                                           # cf794 .. cf805: Task 283's twelve sets, played again
LOCK = "task285_decide.lock"
BOOT_SEED = 20851120
RESULTS = "task285_results.json"
UPDATES = 15_611_352                                       # 2 epochs x 7,805,676 (the second half of Task 283's 31,222,704)
JOBS = dict(xeon="413_t285_xeon.sh", decide="414_t285_decide.sh")
SCRIPT = "experiments/alphazero/t285_resume_x2p2.py"
CONFIRM_GAMES = "411_t283_confirm.sh"                      # t283_confirm.py's games on the Xeon (never touched)
LR, MIN_FRAC = "3.03e-5", "0.0198019801980198"             # 6e-5 x 0.505 down to 6e-7: Task 283's updates 15,611,353 ..
INIT_SHA = "ef3374397b02fdb47521d39da881ae3a14f37fd583af81f18031ff823e39ef96"   # task282_base's nnue_final.pt, 11/20
MARGIN = 14.0                                              # USABLE: the point estimate > -MARGIN (the report, 3)
SIGMAS = (0.0, 7.6)                                        # the report's training noise (one seed per arm)


def _load_core():
    """t282_all_data.py as a second, private module with this task's constants (as t283._load_core). EPOCHS is 2, so
    core.base_args is Task 282's own argument list; base_args below changes the learning rate and adds the weights."""
    spec = importlib.util.spec_from_file_location("t285_core", os.path.join(HERE, "t282_all_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.TAG, m.PREFIX, m.WORK, m.EPOCHS, m.BASE, m.FIN = TAG, PREFIX, WORK, EPOCHS, BASE, FIN
    m.SETS, m.LOCK, m.BOOT_SEED, m.RESULTS = SETS, LOCK, BOOT_SEED, RESULTS
    return m


core = _load_core()
CTRL_BASE, ADOPTED = core.CTRL_BASE, core.ADOPTED          # task279_base_c64x4-fx, task279_fin_c64x4-fx
REF2_BASE, REF2 = t282.BASE, t282.FIN                      # the run continues from REF2_BASE; REF2 is its finish
REF4_BASE, REF4 = t283.BASE, t283.FIN                      # the same four epochs from scratch (the known answer)
ROUTINE, N_PAIRS, N_CHUNKS, N_TOTAL = core.ROUTINE, core.N_PAIRS, core.N_CHUNKS, core.N_TOTAL
history = core.history
verdict, compare = core.verdict, core.compare


# ---------------------------------------------------------------- training
def init_path(data):
    return data / "models" / REF2_BASE / "nnue_final.pt"


def base_args(data, repo):
    """Task 282's base arguments (two epochs, the same 500 ranges, seed, flags) with three changes: --lr, --lr-min-frac
    and --init-weights (inserted before the three fast-path flags)."""
    a = list(core.base_args(data, repo))
    a[a.index("--lr") + 1] = LR
    a[a.index("--lr-min-frac") + 1] = MIN_FRAC
    if a[-3:] != core.FLAGS or "--init-weights" in a:
        raise RuntimeError("T285: Task 282's base arguments are not as expected")
    return [*a[:-3], "--init-weights", init_path(data), *a[-3:]]


def check_init(data):
    """The weights the run continues from are Task 282's finished base: the file hashed when this task was written."""
    got = t242.sha256(init_path(data))
    if got != INIT_SHA:
        raise RuntimeError(f"T285: {init_path(data)} is {got[:12]}, not the file this task registered ({INIT_SHA[:12]})")


def check_resume(mine, two, data):
    """The trainer's record is Task 282's base record with only the output, the learning rate (its start and its
    floor) and the initial weights changed: the same 500 ranges, files (sha256) and order, the same validation rows,
    two epochs, the same number of updates."""
    a = mine["run_identity"]
    bad = core.same_identity(mine, two, ("out", "lr", "lr_min_frac", "init_weights", "chunks"))
    key = lambda h: [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"]) for c in h["run_identity"]["chunks"]]
    if key(mine) != key(two):
        bad.append("chunks (path, range, sha256 or order)")
    if (a["lr"], a["lr_min_frac"]) != (float(LR), float(MIN_FRAC)) or mine["lr"] != float(LR):
        bad.append(f"lr/lr_min_frac {a['lr']}/{a['lr_min_frac']}")
    if a["init_weights"] != str(init_path(data)) or two["run_identity"]["init_weights"] is not None:
        bad.append("init_weights")
    if (mine["epochs"], two["epochs"], a["epochs"]) != (EPOCHS, 2, EPOCHS) or mine["updates"] != UPDATES or \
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
        raise RuntimeError(f"T285: {name} has non-finite numbers in its record: {bad[:3]}; stop and look into it")


def check_base(data, repo):
    mine = history(data, BASE)
    core.check_trained_chunks(mine, repo, data)                # the 500 ranges with the table's sha256, in order
    check_resume(mine, history(data, REF2_BASE), data)


def check_finish(data):
    """The adopted eval's finish on this base (core) and, but for the base, the same record as Task 283's finish."""
    core.check_finish(data)
    mine, four = history(data, FIN), history(data, REF4)
    bad = core.same_identity(mine, four, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != four[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not {REF4}'s finish on {BASE}: {bad}")


def train(repo, data, logs, py):
    """t283.train with this task's names, arguments and queue jobs (the steps and their order are the same), plus the
    check of the weights it continues from."""
    import shutil
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < core.FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T285_DISK free {free:.1f} GiB < {core.FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = core.chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 282's stamp ({core.STAMPS}) hashed them: {changed[:3]}")
        check_init(data)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo), BASE)
        print(f"T285_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    check_finite(data, BASE)
    check_base(data, repo)
    print(f"T285_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(init {history(data, BASE)['init_val_loss']:.6f}; Task 283's four epochs: "
          f"{['%.6f' % e['val_loss'] for e in history(data, REF4_BASE)['history']]})", flush=True)
    core.export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, core.fin_args(data), FIN)
        print(f"T285_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finite(data, FIN)
    check_finish(data)
    core.export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")))
    print("T285_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    """As t283.enqueue (a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again), writing this task's script into the job."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T285_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T285_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T285_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T285: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T285_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def cand_chunks():
    return core.own_chunks(FIN)


def ref_arms():
    """The three arms Task 283 played on these sets (its TSVs, complete since 11/20 18:25): name -> chunks."""
    return {REF4: t283.cand_chunks(), REF2: t283.ref2_chunks(), ADOPTED: t283.ref_chunks()}


def check_pairs():
    """FIN's chunks must be each reference arm's chunks with only the eval and the file name changed (t285_ for
    t283_, FIN for the arm's name). Returns (FIN's, REF4's, REF2's, the adopted eval's)."""
    _repo, data, *_ = std_frame.paths()
    mine, arms = cand_chunks(), ref_arms()
    for name, theirs in arms.items():
        if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
            raise SystemExit(f"T285: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
        for (ca, ta), (cb, tb) in zip(mine, theirs):
            a = [str(x) for x in ca]
            b = [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                    b[i + 1] != str(data / "eval_dirs" / name) or not ta.name.startswith(PREFIX) or \
                    not tb.name.startswith(t283.PREFIX) or \
                    t283.PREFIX + ta.name[len(PREFIX):].replace(FIN, name) != tb.name:
                raise SystemExit(f"T285: {ta.name} is not {tb.name} with {FIN}'s eval")
    return mine, arms[REF4], arms[REF2], arms[ADOPTED]


def all_names():
    """This task's own TSVs and the 576 of Task 283 it is compared with (core.fresh_check: no other TSV may play
    these openings)."""
    return [t.name for _, t in cand_chunks()] + t283.all_names()


core.all_names, core.declared_sets = all_names, t283.declared_sets   # t283's list does not hold cf794 .. cf805


def check_evals(data, need_fin):
    """The three reference evals as their own tasks' exports stamped them, and (after train) FIN as this task's."""
    core.check_evals(data, need_fin)                                  # the adopted eval (Task 279's stamp), FIN
    for name, work in ((REF2, t282.WORK), (REF4, t283.WORK)):
        p = data / work / "exports.json"
        if json.loads(p.read_text(encoding="utf-8")).get(name) != t242.sha256(data / "eval_dirs" / name / "nn.bin"):
            raise SystemExit(f"T285: eval_dirs/{name}/nn.bin is not its task's export")


def refs_as_judged(logs):
    """The reference TSVs are the ones Task 283's verdict read: all 576 complete, and the same bootstrap on them gives
    task283_results.json's two numbers again (the verdict and the second reading), to the last digit."""
    import t246_more_arms as t246
    arms = ref_arms()
    missing = [t.name for chunks in arms.values() for _, t in chunks if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T285: {len(missing)} of Task 283's TSVs are not complete, e.g. {missing[:2]}")
    r4, r2, ad = (t246.padded_scores(arms[k]) for k in (REF4, REF2, ADOPTED))
    old = json.loads((logs / t283.RESULTS).read_text(encoding="utf-8"))
    again = compare(r4, ad, t283.BOOT_SEED), compare(r4, r2, t283.BOOT_SEED + 3)
    for new, was in zip(again, (old, old["second"])):
        if (new["delta"], new["ci"], new["pairs"], new["dropped"]) != (was["delta"], was["ci"], N_PAIRS, 0):
            raise SystemExit("T285: Task 283's TSVs do not give Task 283's results again")
    return r4, r2, ad


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    mine = cand_chunks()
    names = [t.name for _, t in mine]
    if len(names) != N_CHUNKS or len(set(names)) != len(names) or set(names) & set(t283.all_names()):
        raise SystemExit(f"T285: chunk names are not {N_CHUNKS} unique names of this task")
    if SETS != t283.SETS or list(SETS) != [f"cf{k}" for k in range(794, 806)]:
        raise SystemExit("T285: the sets are not Task 283's twelve")
    check_pairs()
    for c, t in mine:
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T285: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    refs_as_judged(logs)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T285_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    core.fresh_check(logs, remote)
    done = sum(t106.complete(t) for _, t in mine)
    print(f"T285_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS}) references=576 complete "
          f"xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t283's patterns with task285_ added (these tasks' jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T285_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def stamped_sha(data, name):
    """The nn.bin sha256 this task stamped at export (only this task's eval is played here)."""
    if name != FIN:
        raise RuntimeError(f"T285: {name} is not this task's eval")
    return json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))[name]


def check_xeon_eval(xeon_frame, data, name):
    """The Xeon's eval_dirs/<name>/nn.bin has the stamped sha256 (gpt-6.2-sol, 2nd round: rsync -a skips a file of
    the same size and mtime, so the local check alone does not prove the Xeon's copy). Raises RuntimeError, an
    Exception, so that t250.remote_run cancels the unstarted run and frees the shared lock."""
    want = stamped_sha(data, name)
    if t242.sha256(data / "eval_dirs" / name / "nn.bin") != want:
        raise RuntimeError(f"T285_XEON_EVAL eval_dirs/{name}/nn.bin here is not its task's export")
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{name}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T285_XEON_EVAL {name}: the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T285_XEON_EVAL {name} ok {want[:12]}", flush=True)


def guarded_remote_run(xeon_frame, g, data, name, chunks):
    """t250.remote_run with its one transfer of the eval (rsync -a --relative eval_dirs/<name>, made while it holds
    the shared lock, before any game) replaced: an eval another task played on the Xeon would
    NOT be sent, only checked there against its stamp; this task's new eval (the only arm it plays) is sent by that
    same rsync and then checked (gpt-6.2-sol, 3rd round: check inside the lock, send the shared files never). subprocess.run is
    wrapped only for the duration of the call; every other command passes through. A failed check raises inside
    remote_run's try, which cancels the unstarted run and frees the lock."""
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T285_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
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
        raise SystemExit(f"T285_XEON_EVAL {name}: games were sent without the eval check ({seen})")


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
            raise SystemExit(f"T285_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T285_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def rc0(data, job):
    rc = data / "work/queue/xeon/done" / (job + ".rc")
    return rc.exists() and rc.read_text(encoding="utf-8").split()[:1] == ["0"]


def xeon():
    """The new eval's games. They start only after the games of Task 283's confirmation (queue job 411) ended with
    rc 0: that job's own no_job_left does not know this task's Xeon jobs and would refuse to play after them
    (gpt-6.2-sol on Task 286, 1st round)."""
    _repo, data, *_ = std_frame.paths()
    if not rc0(data, CONFIRM_GAMES):
        raise SystemExit(f"T285_WAIT_283 {CONFIRM_GAMES}.rc is not there with rc 0: Task 283's confirmation games "
                         f"have not ended; queue xeon and decide again afterwards (train)")
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T285_XEON_DONE", flush=True)


# ---------------------------------------------------------------- reading
def widened(r):
    """delta +- 1.96 sqrt(SE^2 + sigma^2) for the report's sigmas; SE is the bootstrap interval's width / (2 x 1.96)
    (the way Task 279 section 9 read it)."""
    se = (r["ci"][1] - r["ci"][0]) / (2 * 1.96)
    return dict(se=se, **{f"sigma{s:g}": [r["delta"] - 1.96 * (se * se + s * s) ** 0.5,
                                          r["delta"] + 1.96 * (se * se + s * s) ** 0.5] for s in SIGMAS})


def reading(delta):
    """The report's rule: USABLE if the point estimate is above -MARGIN (the break-even of GPU hours)."""
    return "USABLE" if delta > -MARGIN else "NOT_USABLE"


def clear(lo, hi):
    """A description beside the reading: whether the 95% interval lies on one side of -MARGIN."""
    return "CLEARLY_USABLE" if lo > -MARGIN else ("CLEARLY_NOT_USABLE" if hi < -MARGIN else "INTERVAL_STRADDLES")


def readings(a, c4, c2, ad):
    """a = FIN, c4 = REF4 (four epochs from scratch), c2 = REF2 (the two epochs the run continues from), ad = the
    adopted eval. The reading is a - c4; a - c2 and a - ad are descriptions. Elo by the eval's own name."""
    main_ = compare(a, c4, BOOT_SEED)
    res = dict(task=TAG, arm=FIN, ref=REF4, **main_, margin=MARGIN, reading=reading(main_["delta"]),
               interval=clear(*main_["ci"]),
               vs_two_epochs=dict(ref=REF2, **compare(a, c2, BOOT_SEED + 3)),
               vs_adopted=dict(ref=ADOPTED, **compare(a, ad, BOOT_SEED + 4)))
    res["with_training_noise"] = widened(main_)
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in ((FIN, a), (REF4, c4), (REF2, c2), (ADOPTED, ad))}
    return res, main_


def _decide(data, logs):
    """Called by core.decide (once: the results file and the O_EXCL lock are this task's)."""
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs4, refs2, refsad = check_pairs()
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T285_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    check_evals(data, True)
    c4, c2, ad = refs_as_judged(logs)
    for theirs in (refs4, refs2, refsad):
        t260.same_openings(mine, theirs)
    a = t246.padded_scores(mine)
    if not len(a) == len(c4) == len(c2) == len(ad) == N_PAIRS:
        raise SystemExit(f"T285: {len(a)} pairs, expected {N_PAIRS}")
    if np.isnan(a).any():
        # a chunk the harness's SPRT stopped early leaves pairs unplayed; dropping them would depend on the results.
        # No reading is written (the report's section 6); the message does not say how many
        raise SystemExit("T285_SHORT some pairs were not played (SPRT stops); no results file written")
    res, main_ = readings(a, c4, c2, ad)
    half = N_PAIRS // 2
    res["desc"] = dict(first6=compare(a, c4, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, c4, BOOT_SEED + 2, slice(half, N_PAIRS)))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T285: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, c4, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange((2 * s + k) * per, (2 * s + k + 1) * per) for s in range(len(SETS))])
        res["desc"][y] = compare(a[idx], c4[idx], BOOT_SEED + 5 + k)
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T285_RESULT {FIN} - {REF4} = {f(main_)} -> {res['reading']} (point > {-MARGIN:g}?) "
          f"{res['interval']}", flush=True)
    v = res["with_training_noise"]
    print(f"T285_WIDE se={v['se']:.2f} " + " ".join(
        f"sigma={s:g}: [{v[f'sigma{s:g}'][0]:+.1f}, {v[f'sigma{s:g}'][1]:+.1f}]" for s in SIGMAS), flush=True)
    for k in ("vs_two_epochs", "vs_adopted"):
        print(f"T285_DESC {k} {FIN} - {res[k]['ref']} = {f(res[k])}", flush=True)
    for k, v in res["desc"].items():
        print(f"T285_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T285_PART {k} {f(v)}", flush=True)


core._decide = _decide


# ---------------------------------------------------------------- checks
def power(se=4.5):
    """P(USABLE) for a true difference of the two finished evals, and for a true difference of the two recipes
    (training noise sigma 7.6 added). SE 4.5: Task 283's own two comparisons on these sets (4.48, 4.51)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print(f"se={se:.2f} margin={MARGIN:g}\ntrue\tP(USABLE)\tP(USABLE), sigma 7.6")
    for true in (-30, -25, -20, -14, -10, -5, 0, 5):
        print(f"{true:+d}\t{cdf((true + MARGIN) / se):.3f}\t{cdf((true + MARGIN) / sqrt(se * se + 7.6 ** 2)):.3f}")


def selftest():
    import tempfile
    import types
    repo, data, *_ = std_frame.paths()
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    # Task 282's and Task 283's modules are untouched; the private copy has this task's constants
    assert (t282.TAG, t282.EPOCHS, t282.BASE, t282.FIN, t282.WORK, t282.RESULTS, t282.LOCK, t282.PREFIX) == \
        ("task282", 2, "task282_base_c0-124x2-fx", "task282_fin_c0-124x2-fx", "work/task282", "task282_results.json",
         "task282_decide.lock", "t282_")
    assert (t283.TAG, t283.EPOCHS, t283.BASE, t283.FIN, t283.WORK, t283.RESULTS, t283.LOCK, t283.PREFIX) == \
        ("task283", 4, "task283_base_c0-124x4-fx", "task283_fin_c0-124x4-fx", "work/task283", "task283_results.json",
         "task283_decide.lock", "t283_")
    assert (t283.core.TAG, t283.core.EPOCHS, t283.core.SETS is t283.SETS, t283.BOOT_SEED) == ("task283", 4, True, 20831119)
    assert core is not t282 and core is not t283.core
    assert (core.TAG, core.EPOCHS, core.BASE, core.FIN, core.WORK, core.RESULTS, core.LOCK, core.PREFIX) == \
        (TAG, 2, BASE, FIN, WORK, RESULTS, LOCK, PREFIX)
    assert (TAG, BASE, FIN) == ("task285", "task285_base_c0-124x2p2-rs", "task285_fin_c0-124x2p2-rs")
    assert (CTRL_BASE, ADOPTED, core.SEED) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx", 20260625)
    assert (REF2_BASE, REF2, REF4_BASE, REF4) == (t282.BASE, t282.FIN, t283.BASE, t283.FIN)
    assert SETS is t283.SETS is core.SETS and list(SETS) == [f"cf{k}" for k in range(794, 806)]
    assert (N_PAIRS, N_CHUNKS, BOOT_SEED, core.BOOT_SEED, MARGIN) == (9600, 192, 20851120, 20851120, 14.0)
    assert BOOT_SEED + 33 < 20861120 and not {BOOT_SEED + k for k in range(34)} & {t283.BOOT_SEED + k for k in range(34)}
    # training arguments: Task 282's with --lr, --lr-min-frac changed and --init-weights added
    rows = {i: r for i, (r, _) in core.table(repo).items()}
    assert core.planned_updates(rows) == UPDATES == t282.planned_updates(rows) == 15_611_352 == t283.UPDATES // 2
    a, b = [str(x) for x in base_args(data, repo)], [str(x) for x in t282.base_args(data, repo)]
    assert a[-3:] == b[-3:] == core.FLAGS and a[-5:-3] == ["--init-weights", str(init_path(data))]
    rest = a[:-5] + a[-3:]
    assert len(rest) == len(b) and "--lr-warmup-updates" not in a and a.count("--init-weights") == 1
    diff = [(b[k - 1], x, y) for k, (x, y) in enumerate(zip(rest, b)) if x != y]
    assert diff == [("--lr", LR, "6e-5"), ("--lr-min-frac", MIN_FRAC, "0.01")], diff
    assert (a[a.index("--lr-schedule") + 1], a[a.index("--lr-decay-frac") + 1], a[a.index("--epochs") + 1],
            a[a.index("--seed") + 1]) == ("wsd", "1", "2", "20260625")
    assert str(init_path(data)).endswith("models/task282_base_c0-124x2-fx/nnue_final.pt")
    check_init(data)
    # the learning rate: update k here is update 15,611,352 + k of Task 283's four-epoch schedule
    for k in (1, 2, 1000, UPDATES // 3, UPDATES // 2, UPDATES - 1, UPDATES):
        mine = learning_rate("wsd", k, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC))
        four = learning_rate("wsd", UPDATES + k, 2 * UPDATES, 6e-5, 0, 1.0, 0.01)
        assert abs(mine - four) <= 1e-9 * four, (k, mine, four)
    assert abs(learning_rate("wsd", UPDATES, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 6e-7) < 1e-15
    assert abs(learning_rate("wsd", 1, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 3.03e-5) < 1e-11
    f, g = core.fin_args(data), t283.core.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    assert str(f[f.index("--init-weights") + 1]).endswith(f"models/{BASE}/nnue_final.pt")
    # games: one arm, Task 283's sets, names of this task only; the three reference arms are Task 283's own lists
    mine, r4, r2, ad = check_pairs()
    names = [t.name for _, t in mine]
    assert len(names) == 192 and len(set(names)) == 192 and all(n.startswith(PREFIX) and FIN in n for n in names)
    assert not set(names) & (set(t282.all_names()) | set(t283.all_names()))
    assert [t.name for _, t in r4 + r2 + ad] == [t.name for _, t in t283.cand_chunks() + t283.ref2_chunks() + t283.ref_chunks()]
    assert len(all_names()) == 768 and len(set(all_names())) == 768
    for (c1, _), (c2, _) in zip(mine, r4):                             # Task 283's command but for the eval
        c1, c2 = [str(x) for x in c1], [str(x) for x in c2]
        assert [x for x in c1 if FIN not in x] == [x for x in c2 if REF4 not in x] and len(c1) == len(c2)
    used = {u for d in core.declared_sets() for ss in d.values() for u in ss}
    assert not set(u for ss in SETS.values() for u in ss) & used
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # the queue records and the new eval's transfer, on fakes
        q = td / "work/queue/xeon"
        for d in ("pending", "running", "done"):
            (q / d).mkdir(parents=True)
        assert not rc0(td, CONFIRM_GAMES)
        (q / "done" / (CONFIRM_GAMES + ".rc")).write_text("1 x\n", encoding="utf-8")
        assert not rc0(td, CONFIRM_GAMES)
        (q / "done" / (CONFIRM_GAMES + ".rc")).write_text("0 x\n", encoding="utf-8")
        assert rc0(td, CONFIRM_GAMES)
        (td / "eval_dirs" / FIN).mkdir(parents=True)
        (td / "eval_dirs" / FIN / "nn.bin").write_bytes(b"selftest")
        (td / WORK).mkdir(parents=True)
        sha = hashlib.sha256(b"selftest").hexdigest()
        (td / WORK / "exports.json").write_text(json.dumps({FIN: sha}), encoding="utf-8")
        real_run, calls = subprocess.run, []

        def fake_xeon(sha_of):
            def ssh(cmd, check=True, capture=False):
                calls.append(("ssh", cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{sha_of}  x\n")
            return types.SimpleNamespace(HOST="fakehost", REMOTE="/fake", PARALLEL=1, ssh=ssh)

        def recorder(cmd, *a, **k):                                    # stands in for the real subprocess.run
            calls.append(("run", [str(x) for x in cmd][0]))
            return subprocess.CompletedProcess(cmd, 0)

        def fake_remote_run(xf, name, chunks, parallel, tag):
            subprocess.run(["rsync", "-a", "--relative", f"{td}/./eval_dirs/{name}", f"{xf.HOST}:{xf.REMOTE}/"], check=True)
            calls.append(("games", name, tag))

        fake_g = types.SimpleNamespace(t250=types.SimpleNamespace(remote_run=fake_remote_run))
        nowhere = [([], Path("/nonexistent/t285_selftest.tsv"))]
        subprocess.run = recorder
        try:
            guarded_remote_run(fake_xeon(sha), fake_g, td, FIN, nowhere)
            assert [c[0] for c in calls] == ["run", "ssh", "games"] and calls[0][1] == "rsync", calls   # sent, checked
            assert calls[2] == ("games", FIN, f"{TAG}_{FIN}") and subprocess.run is recorder
            calls.clear()
            try:
                guarded_remote_run(fake_xeon("0" * 64), fake_g, td, FIN, nowhere)
            except RuntimeError:
                assert not [c for c in calls if c[0] == "games"] and subprocess.run is recorder
            else:
                raise AssertionError("a wrong nn.bin on the Xeon was accepted")
        finally:
            subprocess.run = real_run
        try:
            stamped_sha(td, REF4)
        except RuntimeError:
            pass
        else:
            raise AssertionError("stamped_sha answered for another task's eval")
    assert sorted(JOBS.values()) == ["413_t285_xeon.sh", "414_t285_decide.sh"]
    assert not set(JOBS.values()) & set(t283.JOBS.values())
    # the rule on made-up numbers
    assert reading(-13.99) == "USABLE" and reading(-14.0) == "NOT_USABLE" and reading(-30) == "NOT_USABLE"
    assert reading(0.1) == "USABLE"
    assert (clear(-13.9, 3), clear(-20, -14.1), clear(-20, -5), clear(-14.0, 0)) == \
        ("CLEARLY_USABLE", "CLEARLY_NOT_USABLE", "INTERVAL_STRADDLES", "INTERVAL_STRADDLES")
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0                                             # weaker than x
    z = y.copy()
    z[::3] = 0.0                                             # weaker still
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    res, m = readings(x, y, z, z)                            # the new eval stronger than the from-scratch one
    assert (res["arm"], res["ref"], res["vs_two_epochs"]["ref"], res["vs_adopted"]["ref"]) == (FIN, REF4, REF2, ADOPTED)
    assert m == compare(x, y, BOOT_SEED) and res["delta"] == m["delta"] > 0 and res["reading"] == "USABLE"
    assert res["vs_two_epochs"]["delta"] == compare(x, z, BOOT_SEED + 3)["delta"] > m["delta"]
    assert set(res["elo"]) == {FIN, REF4, REF2, ADOPTED} and res["elo"][FIN] > res["elo"][REF4] > res["elo"][REF2]
    res, m = readings(z, x, y, y)                            # far weaker than the from-scratch one
    assert m["ci"][1] < -MARGIN and res["reading"] == "NOT_USABLE" and res["interval"] == "CLEARLY_NOT_USABLE"
    res, m = readings(x, x, z, z)                            # the same games: delta 0, lower end 0 > -14
    assert m["delta"] == 0 and res["reading"] == "USABLE" and res["interval"] == "CLEARLY_USABLE"
    assert res["reading"] == reading(res["delta"])           # the point estimate, not the interval
    wd = widened(dict(delta=10.0, ci=[10 - 1.96 * 4.0, 10 + 1.96 * 4.0]))
    assert abs(wd["se"] - 4.0) < 1e-9 and abs(wd["sigma0"][0] - (10 - 1.96 * 4.0)) < 1e-9
    assert abs(wd["sigma7.6"][1] - (10 + 1.96 * (16 + 7.6 ** 2) ** 0.5)) < 1e-9
    # every recorded number must be finite: the real records pass, a NaN before training or inside an epoch does not
    for nm in (REF2_BASE, REF4_BASE, REF4, REF2):
        assert nonfinite(history(data, nm)) == [], nm
    h = copy.deepcopy(history(data, REF2_BASE))
    h["init_val_loss"] = float("nan")
    assert nonfinite(h) == ["history.init_val_loss"]
    h = copy.deepcopy(history(data, REF2_BASE))
    vals = [c for c in h["history"][0]["chunks"] if isinstance(c.get("validation"), dict)]
    assert vals, "no chunk validation in Task 282's record"
    vals[0]["validation"]["val_loss"] = float("inf")
    assert len(nonfinite(h)) == 1 and nonfinite(dict(run_identity=dict(x=float("nan")))) == []
    # check_resume on a made-up history: Task 282's real base record with this task's learning rate and weights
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
                    lambda h: h["run_identity"].update(init_weights=None), lambda h: h.update(epochs=4),
                    lambda h: h["run_identity"].update(init_weights=str(data / "models" / REF4_BASE / "nnue_final.pt")),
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
    for other in (two, history(data, REF4_BASE)):           # Task 282's and Task 283's own records are not this base
        try:
            check_resume(other, two, data)
        except RuntimeError:
            pass
        else:
            raise AssertionError("check_resume passed another task's history")
    print("T285_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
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
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:                                 # a stop raised inside the private copy says "T282"
        if isinstance(e.code, str):
            raise SystemExit(e.code.replace("T282", "T285")) from None
        raise
    except RuntimeError as e:
        raise RuntimeError(str(e).replace("T282", "T285")) from None
