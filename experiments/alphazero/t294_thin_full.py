#!/usr/bin/env python3
"""Task 294: Task 283's base (ALL the public data, four epochs, fast trainer path) with the data THINNED and the same
number of updates (reports/task294_thin_full.md). The pre-registered next step of Tasks 292 and 293.

The rows are make_full.py's file: one row per position over the whole public data (the copies' mean target), for
KIND "both" also only |mean score| <= 3000, with a share of the positions left out (make_full.py --keep) so that a
whole number of epochs gives Task 283's 31,222,704 updates within 0.5%. Which KIND is trained is fixed by Task 293's
verdict before the launch (the report's section 1). Everything else is Task 283's: width 512x2-8-96, --fused-ft
--checkpoint-on-timer --chunk-ahead, lr 6e-5 linearly to 1% over all updates, seed 20260625, ranges of 15,987,500
rows in file order, the same validation rows, the F204 finish on the same path.

Three arms play twelve sets nobody has played (cf819 .. cf830) in Task 279's frame (Xeon, wide AVX2 build, 100k
nodes, default hash, --isready-each-game 1, tanuki 56k and aoba 20k), 9,600 opening pairs per arm: the new eval,
Task 283's eval (task283_fin_c0-124x4-fx, every row, four epochs) and the adopted eval (task279_fin_c64x4-fx). THE
VERDICT IS THE NEW EVAL MINUS TASK 283'S EVAL (thinned rows against every row, the same updates); the new eval minus
the adopted eval is the second reading. The two reference arms play while the base trains (`prep`).

The code is t286_all_data_x8.py's text (itself t283_all_data_x4.py's with the names changed; its games and verdict
part ran as Task 287) with the names, the sets, the queue jobs and the bootstrap seed changed, and its data part
(the training arguments, the check of the data before training, the check of the base's record) written for the
thin file. t282_all_data.py is loaded a second time as a private module (`core`) whose constants are set to this
task's. A stop raised inside `core` says "T282"; main() prints it as "T294".

    python t294_thin_full.py enqueue-prep the queue job for prep (446)
    python t294_thin_full.py prep         the Xeon: the adopted eval, then Task 283's eval, on the twelve sets
    python t294_thin_full.py train        base, finish, exports, then the Xeon queue jobs (447 xeon, 448 decide)
    python t294_thin_full.py xeon         the new eval's 192 chunks on the Xeon (a queue job, after train)
    python t294_thin_full.py decide       the verdict (once; the report's rules)
    python t294_thin_full.py preflight [--local]  names, pairs, frames, fresh sets (no games)
    python t294_thin_full.py selftest [--quick]  names, chunk lists, ranges, updates, the verdict rules on made-up
                                          numbers (--quick: only the checks that need no model and no data)
    python t294_thin_full.py power        the report's power table
    python t294_thin_full.py names        the base's and the finish's names (for the run script)
    python t294_thin_full.py data         the code stamp, and the thin file's checks (its record; once, its sha256
                                          read back)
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
import t287_resume_x4p4 as t287  # noqa: E402  (Task 287's sets and names, declared; never modified)
import t290_thin_data as t290  # noqa: E402  (ranges of RANGE rows, the planned updates, the throttled sha256)

TAG = "task294"
PREFIX = "t294_"
WORK = "work/task294"
KIND = "both"                                              # "dedup" or "both": fixed by Task 293's verdict (report section 1)
KEEP_OF = 1_000_000
# per kind: epochs, make_full.py's --cut and --keep T/KEEP_OF, and the small frame's file its residue-0 rows must be
THIN = {"dedup": dict(epochs=7, cut=None, keep=(956794, KEEP_OF), small=("work/task290/slice/finish.json", "dedup")),
        "both": dict(epochs=10, cut=3000, keep=(939355, KEEP_OF), small=("work/task293/both.json", "both"))}
EPOCHS = THIN[KIND]["epochs"]
BASE = f"{TAG}_base_full-{KIND}-e{EPOCHS}-fx"
FIN = f"{TAG}_fin_full-{KIND}-e{EPOCHS}-fx"
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20819000, 20831000, 1000)}  # cf819 .. cf830
LOCK = "task294_decide.lock"
BOOT_SEED = 20941123
RESULTS = "task294_results.json"
UPDATES_REF = 31_222_704                                   # Task 283's base: every row, four epochs
DATA_STAMP = f"{WORK}/thin_stamp.json"                     # the thin file's identity when its sha256 was checked
CODE_STAMP = f"{WORK}/start_code.json"                     # the sha256 of this task's code files at the start
CF806 = {"cf806": std_frame.spaced_set(20806000)}          # Task 283's confirmation set (declared, not played here)
JOBS = dict(prep="446_t294_prep.sh", xeon="447_t294_xeon.sh", decide="448_t294_decide.sh")
SCRIPT = "experiments/alphazero/t294_thin_full.py"
CONFIRM_JOBS = ("411_t283_confirm.sh", "412_t283_confirm_decide.sh")   # t283_confirm.py's queue jobs (never touched)


def _load_core():
    """t282_all_data.py as a second, private module with this task's constants. Its functions read these globals, so
    base_args, planned_updates, check_base_h, check_finish, export, own_chunks, fresh_check, decide ... become this
    task's. STAMPS stays Task 282's stamp file (read only: `train` checks the chunks' size and mtime against it)."""
    spec = importlib.util.spec_from_file_location("t294_core", os.path.join(HERE, "t282_all_data.py"))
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
def thin_dir(data, kind=None):
    return data / f"{WORK}/thin-{kind or KIND}"            # make_full.py write's output directory


def specs(data, info, kind=None):
    """--psv-chunks: the thin file in ranges of t290.RANGE rows (Task 283's range length), in file order."""
    path = thin_dir(data, kind) / info["file"]
    return ",".join(f"{path}:{lo}:{hi}" for lo, hi in t290.ranges(info["rows"]))


def updates_off(u):
    """More than 0.5% away from Task 283's updates (whole numbers compared; exactly 0.5% passes)."""
    return 200 * abs(u - UPDATES_REF) > UPDATES_REF


def keep_t(rows_before_keep, epochs):
    """The report's keep share (section 1): T = floor(KEEP_OF x R / rows before the keep step), R being the rows
    for which `epochs` epochs are Task 283's updates (floor(UPDATES_REF x 1024 / epochs))."""
    return KEEP_OF * (UPDATES_REF * 1024 // epochs) // rows_before_keep


def thin_info(data, repo, kind=None):
    """make_full.py's record of the thin file, checked: made from all the rows of the ledger's chunks, with this
    kind's line and keep share, the share being the report's formula on the rows before the keep step; its
    residue-0 rows before the keep step are the small frame's file (Task 290's slice_dedup.bin or Task 293's
    slice_both.bin) byte for byte; the file on disk has the recorded size; the planned updates are Task 283's
    within 0.5%."""
    kind = kind or KIND
    spec, d = THIN[kind], thin_dir(data, kind)
    rec = json.loads((d / "full.json").read_text(encoding="utf-8"))
    small = json.loads((data / spec["small"][0]).read_text(encoding="utf-8"))[spec["small"][1]]
    ledger = hashlib.sha256((repo / "docs/suisho5_chunks.tsv").read_bytes()).hexdigest()
    bad = []
    if rec.get("file") != "full_thin.bin" or rec.get("rows_in") != N_TOTAL or rec.get("ledger_sha256") != ledger or \
            len(rec.get("chunks", [])) != len(core.CHUNKS) or sum(c["rows_in"] for c in rec["chunks"]) != N_TOTAL or \
            sum(c["rows"] for c in rec["chunks"]) != rec.get("rows"):
        bad.append("source (the ledger's chunks, every row)")
    if rec.get("cut_line") != spec["cut"] or rec.get("keep") != list(spec["keep"]):
        bad.append(f"line / keep {rec.get('cut_line')} / {rec.get('keep')}")
    elif not rec.get("rows_before_keep") or spec["keep"][0] != keep_t(rec["rows_before_keep"], spec["epochs"]):
        bad.append(f"the keep share {spec['keep'][0]} is not the report's formula on {rec.get('rows_before_keep')} rows")
    if rec.get("res0_before_keep") != {"rows": small["rows"], "sha256": small["sha256"]} or \
            rec.get("res0_checked") is not True:
        bad.append("the residue-0 rows are not the small frame's file")
    p = d / "full_thin.bin"
    if not p.exists() or p.stat().st_size != rec.get("rows", -1) * 40:
        bad.append("size on disk")
    elif updates_off(t290.planned_updates(rec["rows"], spec["epochs"])):
        bad.append(f"updates {t290.planned_updates(rec['rows'], spec['epochs'])} not within 0.5% of {UPDATES_REF}")
    if bad:
        raise SystemExit(f"T294: {d} is not this task's data: {bad}")
    return rec


def thin_stamp(data, info):
    """What says the file at this path is still the one that was hashed: size, mtime, inode and ctime (a file put
    in its place, changed in place, or moved away and back has another inode or ctime), the same of its directory
    (a directory put in its place, or moved away and back, likewise), and the record's sha256."""
    st, sd = (thin_dir(data) / info["file"]).stat(), thin_dir(data).stat()
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns, ino=st.st_ino,
                dir_ino=sd.st_ino, dir_ctime_ns=sd.st_ctime_ns, dir_mtime_ns=sd.st_mtime_ns, sha256=info["sha256"])


def stamp_problem(data, info):
    f = data / DATA_STAMP
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != thin_stamp(data, info):
        return (f"the thin file is not the one whose sha256 was checked (size, mtime, inode, ctime or record). If the "
                f"data was made again on purpose, move {f} aside (...void-<time>) so that it is read back again")
    return None


def mark_data(data, repo):
    """Before the base trains: the record's checks (thin_info) and, once, the file's sha256 read back from the
    medium against make_full.py's record (about ten minutes). The stamp file is written only after that sha256
    matched; afterwards the file's identity is compared with the stamp (also after the training, check_base)."""
    info = thin_info(data, repo)
    f = data / DATA_STAMP
    if not f.exists():
        path = thin_dir(data) / info["file"]
        os.chmod(path, 0o444)                              # before the stamp: chmod changes the ctime
        now = thin_stamp(data, info)
        got = t290.file_sha256(path, mbps=400.0)
        if got != info["sha256"]:
            raise SystemExit(f"T294: {info['file']} is not the file make_full.py wrote (sha256 {got[:12]})")
        if thin_stamp(data, info) != now:
            raise SystemExit("T294: the thin file changed while it was being read")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
        print(f"T294_DATA_SHA {info['file']} ok", flush=True)
    why = stamp_problem(data, info)
    if why:
        raise SystemExit(f"T294: {why}")
    print(f"T294_DATA_STAMP {info['file']} sha256 {info['sha256'][:12]} read back and matched at "
          f"{json.loads(f.read_text(encoding='utf-8'))['checked_at']}", flush=True)
    print(f"T294_DATA kind={KIND} rows={info['rows']} epochs={EPOCHS} "
          f"updates={t290.planned_updates(info['rows'], EPOCHS)} (Task 283: {UPDATES_REF})", flush=True)
    return info


def code_files(repo):
    """This repository's files loaded as modules once the verdict's and the Xeon's modules are in (this script, the
    private core's file, everything they import) and every .py under trainer/ (the trainer runs as another process),
    relative to the repository."""
    import t246_more_arms  # noqa: F401
    import xeon_frame  # noqa: F401
    root = str(Path(repo).resolve()) + os.sep
    out = {os.path.realpath(__file__), os.path.realpath(os.path.join(HERE, "t282_all_data.py"))}
    out |= {os.path.realpath(f) for f in (Path(repo) / "trainer").rglob("*.py")}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(root) and f.endswith(".py"):
            out.add(os.path.realpath(f))
    return sorted(f[len(root):] for f in out)


def mark_code(data, repo):
    """Once, before anything is queued or trained: the sha256 of the code files, written down."""
    f = data / CODE_STAMP
    if not f.exists():
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), kind=KIND,
                                       files={k: t242.sha256(Path(repo) / k) for k in code_files(repo)}), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    check_code(data, repo)


def check_code(data, repo):
    """The stamped files are still the start's (the queue jobs run hours later, from the working tree of that time).
    Prints no result of any game."""
    want = json.loads((data / CODE_STAMP).read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items()
                 if not (Path(repo) / k).exists() or t242.sha256(Path(repo) / k) != v)
    if bad or want.get("kind") != KIND:
        raise SystemExit(f"T294_CODE_CHANGED {bad[:5]} kind={want.get('kind')}->{KIND} since the start "
                         f"({want['head'][:7]}); the report's section 6")
    print(f"T294_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


def base_args_of(data, repo, info):
    """Task 283's base arguments with the thin file's ranges and this kind's epochs; nothing else changes."""
    a = list(t283.core.base_args(data, repo))
    a[a.index("--psv-chunks") + 1] = specs(data, info)
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return a


def base_args(data, repo):
    return base_args_of(data, repo, thin_info(data, repo))


def check_base_h(mine, two, data, info):
    """mine is Task 283's base record (`two`) but for the output, the rows and the epochs: the rows are the thin
    file, whole, in ranges of t290.RANGE in file order, the file is the one make_full.py wrote (its sha256 and size
    in the trainer's own record of what it read), the epochs are this kind's and the updates Task 283's within 0.5%."""
    rows, sha, path = info["rows"], info["sha256"], str((thin_dir(data) / info["file"]).resolve())
    a = mine["run_identity"]
    bad = core.same_identity(mine, two, ("out", "epochs", "psv_chunks", "chunks"))
    if a.get("psv_chunks") != specs(data, info):
        bad.append("psv_chunks (file, ranges or order)")
    got = [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    if got != [(path, lo, hi, sha, rows * 40) for lo, hi in t290.ranges(rows)] or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    want = t290.planned_updates(rows, EPOCHS)
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == want) or updates_off(want) or \
            mine.get("n_train") != rows:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{want}/{rows}")
    per = [hi - lo for lo, hi in t290.ranges(rows)]
    for k, e in enumerate(mine["history"]):                # every epoch: every range, in order, whole (the
        c = e.get("chunks") or []                          # trainer's `updates` is the running total)
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * (want // EPOCHS):
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv",
                                 "val_every_chunks", "chunk_order", "max_steps") if mine.get(k) != two.get(k)]
    if bad:
        raise RuntimeError(f"{BASE} is not {REF2_BASE} with only the rows and the epochs changed: {bad}")


def check_base(data, repo):
    info = thin_info(data, repo)
    why = stamp_problem(data, info)
    if why:
        # the trainer hashes the file when it starts and opens the path again for every range; a file put in its
        # place meanwhile (even if the first one is back by now) leaves another inode or ctime
        raise RuntimeError(f"after training: {why}")
    check_base_h(history(data, BASE), history(data, REF2_BASE), data, info)


def check_finish(data):
    """The adopted eval's finish on this base (core) and, but for the base, the same record as Task 283's finish."""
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
        raise SystemExit(f"T294_DISK free {free:.1f} GiB < {core.FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        mark_code(data, repo)
        mark_data(data, repo)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo), BASE)
        print(f"T294_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, repo)
    print(f"T294_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(Task 283's four epochs: {['%.6f' % e['val_loss'] for e in history(data, REF2_BASE)['history']]})", flush=True)
    core.export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        check_code(data, repo)
        secs = w.run_train(py, logs, repo, env, fin, core.fin_args(data), FIN)
        print(f"T294_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    core.export(FIN, fin, data, logs, py, repo, env)
    enqueue_prep(data)           # a no-op if prep is queued or done; queues it now if t294_run.sh could not (2nd round)
    enqueue(data, ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")))
    print("T294_TRAIN_DONE", flush=True)


def confirm_queued(data):
    """Both of Task 283's confirmation jobs are in the queue (pending, running or done): job 416 queued before them
    would be taken first and stop at once in prep (T294_WAIT_283), and the candidate's job would then stop too."""
    q = data / "work/queue/xeon"
    return all(any((q / d / n).exists() for d in ("pending", "running", "done")) for n in CONFIRM_JOBS)


def enqueue_prep(data):
    if not confirm_queued(data):
        raise SystemExit(f"T294_CONFIRM_NOT_QUEUED {CONFIRM_JOBS} are not in the Xeon queue: queue Task 283's "
                         f"confirmation first (python experiments/alphazero/t283_confirm.py; report section 4)")
    enqueue(data, ((JOBS["prep"], "prep"),))


def enqueue(data, jobs):
    """As t282.enqueue (a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again), writing this task's script into the job."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T294_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T294_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T294_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T294: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T294_ENQUEUED {job}", flush=True)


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
            raise SystemExit(f"T294: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
        for (ca, ta), (cb, tb) in zip(mine, theirs):
            a = [str(x) for x in ca]
            b = [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / name) or \
                    b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                    ta.name.replace(name, ADOPTED) != tb.name:
                raise SystemExit(f"T294: {ta.name} is not {tb.name} with {name}'s eval")
        out.append(mine)
    return out[0], theirs, out[1]


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks() + ref2_chunks()]


def declared_sets():
    """Every set declared for the frames of Tasks 247-283: t283's list (... cf781, cf782-793) plus Task 283's own
    twelve (cf794 .. cf805) and its confirmation set (cf806)."""
    return [*t283.declared_sets(), t283.SETS, CF806, t287.SETS]


core.all_names, core.declared_sets = all_names, declared_sets      # core.fresh_check reads these two and core.SETS


def check_evals(data, need_fin):
    """The adopted eval as Task 279's export stamped it, Task 283's eval as Task 283's export did, and (after train)
    FIN as this task's export did."""
    core.check_evals(data, need_fin)
    p = data / t283.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(REF2) != t242.sha256(data / "eval_dirs" / REF2 / "nn.bin"):
        raise SystemExit(f"T294: eval_dirs/{REF2}/nn.bin is not Task 283's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 3 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T294: chunk names are not {3 * N_CHUNKS} unique names")
    check_pairs()
    arms = (("fin", cand_chunks()), ("adopted", ref_chunks()), ("ref2", ref2_chunks()))
    for _, chunks in arms:
        for c, t in chunks:
            c = [str(x) for x in c]
            if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                    c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
                raise SystemExit(f"T294: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T294_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    core.fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in arms}
    print(f"T294_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t283's patterns with task285_, task287_ and task294_ added (these tasks' jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task287_*|*/task294_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T294_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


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
        raise RuntimeError(f"T294_XEON_EVAL eval_dirs/{name}/nn.bin here is not its task's export")
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{name}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T294_XEON_EVAL {name}: the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T294_XEON_EVAL {name} ok {want[:12]}", flush=True)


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
                raise RuntimeError(f"T294_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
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
        raise SystemExit(f"T294_XEON_EVAL {name}: games were sent without the eval check ({seen})")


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
            raise SystemExit(f"T294_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T294_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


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
        raise SystemExit(f"T294_WAIT_283 {waiting} not there with rc 0: Task 283's games (409) or its "
                         f"confirmation's games (411) have not ended; queue prep again afterwards")
    preflight()
    play([(ADOPTED, ref_chunks()), (REF2, ref2_chunks())])
    print("T294_PREP_DONE", flush=True)


def xeon():
    """The candidate's games start only when both reference arms (prep, job 416) are complete: if prep failed, this
    job fails at once instead of playing 4.9 hours that decide could not use yet (Task 283's 1st review round)."""
    preflight(need_fin=True)
    missing = [t.name for _, t in ref_chunks() + ref2_chunks() if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T294_PREP_INCOMPLETE {len(missing)} reference chunks missing, e.g. {missing[:2]}: "
                         f"queue prep again (enqueue-prep), then xeon and decide (train)")
    play([(FIN, cand_chunks())])
    print("T294_XEON_DONE", flush=True)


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
        raise SystemExit(f"T294_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    t260.same_openings(mine, refs2)
    a, b, c = (t246.padded_scores(x) for x in (mine, refs, refs2))
    if not len(a) == len(b) == len(c) == N_PAIRS:
        raise SystemExit(f"T294: {len(a)} / {len(b)} / {len(c)} pairs, expected {N_PAIRS}")
    short = {k: int(np.isnan(v).sum()) for k, v in ((FIN, a), (ADOPTED, b), (REF2, c))}
    if any(short.values()):
        # a chunk the harness's SPRT stopped early leaves pairs unplayed; dropping them would depend on the results.
        # No verdict is written: the report's section 6 says what to do (gpt-6.2-sol, 1st round). The message does
        # not say which eval is short or by how much: an SPRT stop needs a one-sided score, so the count per eval
        # would show results before the verdict (gpt-6.2-sol, 2nd round)
        raise SystemExit("T294_SHORT some pairs were not played (SPRT stops); no results file written")
    res, main_, second = readings(a, b, c)
    half = N_PAIRS // 2
    res["desc"].update(first6=compare(a, c, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, c, BOOT_SEED + 2, slice(half, N_PAIRS)))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T294: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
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
    print(f"T294_RESULT {FIN} - {REF2} = {f(main_)} -> {res['verdict']}", flush=True)
    print(f"T294_SECOND {FIN} - {ADOPTED} = {f(second)} -> {res['second']['reading']}", flush=True)
    for k, v in res["with_training_noise"].items():
        print(f"T294_WIDE {k} se={v['se']:.2f} " + " ".join(
            f"sigma={s:g}: [{v[f'sigma{s:g}'][0]:+.1f}, {v[f'sigma{s:g}'][1]:+.1f}]" for s in SIGMAS), flush=True)
    for k, v in res["desc"].items():
        print(f"T294_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T294_PART {k} {f(v)}", flush=True)


core._decide = _decide


# ---------------------------------------------------------------- checks
def quicktest():
    """The checks that need no trained model and no data: the keep share, the record of the thin file, the stamps."""
    import tempfile
    repo = std_frame.paths()[0]
    assert KIND in THIN and EPOCHS == THIN[KIND]["epochs"] and UPDATES_REF == 31_222_704
    assert not updates_off(UPDATES_REF) and not updates_off(UPDATES_REF + 156_113) and updates_off(UPDATES_REF + 156_114)
    assert not updates_off(UPDATES_REF - 156_113) and updates_off(UPDATES_REF - 156_114)       # 0.5% = 156,113.52
    assert keep_t(4_760_000_000, 7) == 959_545 and keep_t(3_390_000_000, 10) == 943_128          # 4,567,435,556 and 3,197,204,889 rows
    goods = {}
    # thin_info on made-up records, both kinds: the right record passes; a wrong line, keep share, source, small
    # frame, size or number of updates stops
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ledger = hashlib.sha256((repo / "docs/suisho5_chunks.tsv").read_bytes()).hexdigest()
        for kind, spec in THIN.items():
            n = -(-UPDATES_REF * 1024 // spec["epochs"]) // 40 * 40           # rows for about Task 283's updates
            (td / spec["small"][0]).parent.mkdir(parents=True, exist_ok=True)
            (td / spec["small"][0]).write_text(json.dumps({spec["small"][1]: dict(file="x", rows=7, sha256="cd" * 32)}))
            d = thin_dir(td, kind)
            d.mkdir(parents=True)
            with open(d / "full_thin.bin", "wb") as fh:
                fh.truncate(n * 40)
            rbk = KEEP_OF * (UPDATES_REF * 1024 // spec["epochs"]) // spec["keep"][0]     # a count the formula maps to T
            assert keep_t(rbk, spec["epochs"]) == spec["keep"][0] != keep_t(rbk // 2, spec["epochs"])
            good = dict(file="full_thin.bin", rows=n, sha256="ab" * 32, rows_in=N_TOTAL, ledger_sha256=ledger,
                        rows_before_keep=rbk, res0_checked=True,
                        chunks=[dict(rows=n if k == 0 else 0, rows_in=N_TOTAL if k == 0 else 0) for k in range(125)],
                        cut_line=spec["cut"], keep=list(spec["keep"]), res0_before_keep=dict(rows=7, sha256="cd" * 32))
            (d / "full.json").write_text(json.dumps(good))
            assert thin_info(td, repo, kind)["rows"] == n
            goods[kind] = good
            for change in (dict(cut_line=2000), dict(keep=[1, 2]), dict(rows_in=N_TOTAL - 1), dict(ledger_sha256="0" * 64),
                           dict(res0_before_keep=dict(rows=7, sha256="00" * 32)), dict(rows=n - 1),
                           dict(rows_before_keep=rbk // 2), dict(rows_before_keep=None), dict(res0_checked=False),
                           dict(rows=n // 2, chunks=[dict(rows=n // 2, rows_in=N_TOTAL)] + [dict(rows=0, rows_in=0)] * 124),
                           dict(chunks=good["chunks"][:-1]), dict(file="other.bin")):
                (d / "full.json").write_text(json.dumps({**good, **change}))
                try:
                    thin_info(td, repo, kind)
                except SystemExit as e:
                    assert "not this task's data" in str(e)
                else:
                    raise AssertionError(f"thin_info passed {change}")
        assert THIN["dedup"]["cut"] is None and THIN["both"]["cut"] == 3000
        assert all(0 < sp_["keep"][0] < sp_["keep"][1] == KEEP_OF for sp_ in THIN.values())
        # the stamp: the same file passes; one moved away and back, or another put in its place, does not
        (thin_dir(td) / "full.json").write_text(json.dumps(goods[KIND]))
        d, info = thin_dir(td), dict(file="full_thin.bin", sha256="ab" * 32)
        p = d / "full_thin.bin"
        st = thin_stamp(td, info)
        assert thin_stamp(td, info) == st
        time.sleep(0.01)
        os.rename(p, d / "away.bin")
        os.rename(d / "away.bin", p)
        back = thin_stamp(td, info)
        assert back != st and (back["ino"], back["size"], back["mtime_ns"]) == (st["ino"], st["size"], st["mtime_ns"])
        time.sleep(0.01)
        os.rename(d, d.with_name("away_dir"))              # the directory moved away and back: the file's own
        os.rename(d.with_name("away_dir"), d)              # inode and ctime are as before, the directory's are not
        again = thin_stamp(td, info)
        assert again != back and all(again[k] == back[k] for k in ("ino", "ctime_ns", "size", "mtime_ns"))
        back = again
        os.rename(p, d / "first.bin")
        with open(p, "wb") as fh:
            fh.truncate(st["size"])
        os.utime(p, ns=(st["mtime_ns"], st["mtime_ns"]))
        other = thin_stamp(td, info)
        assert other != back and (other["size"], other["mtime_ns"]) == (st["size"], st["mtime_ns"])
        (td / DATA_STAMP).parent.mkdir(parents=True, exist_ok=True)
        (td / DATA_STAMP).write_text(json.dumps(dict(stamp=other, checked_at="x")))
        assert stamp_problem(td, info) is None
        (td / DATA_STAMP).write_text(json.dumps(dict(stamp=back, checked_at="x")))
        assert "not the one whose sha256 was checked" in stamp_problem(td, info)
        # the code stamp: written once, the same files pass, a changed sha256 or another KIND stops
        mark_code(td, repo)
        want = json.loads((td / CODE_STAMP).read_text())
        files = want["files"]
        for name in ("t294_thin_full.py", "t282_all_data.py", "t246_more_arms.py", "t260_time2x.py", "xeon_frame.py",
                     "t283_all_data_x4.py", "t290_thin_data.py", "std_frame.py", "t106_filter.py", "t219_wide.py"):
            assert f"experiments/alphazero/{name}" in files, name
        for name in ("train_nnue.py", "psv_stream.py", "update_lr.py"):
            assert f"trainer/{name}" in files, name
        assert want["kind"] == KIND and all(len(v) == 64 for v in files.values())
        check_code(td, repo)
        for change in (dict(files={**files, "experiments/alphazero/t260_time2x.py": "0" * 64}), dict(kind="other"),
                       dict(files={**files, "experiments/alphazero/no_such_file.py": "0" * 64})):
            os.unlink(td / CODE_STAMP)
            (td / CODE_STAMP).write_text(json.dumps({**want, **change}))
            try:
                check_code(td, repo)
            except SystemExit as e:
                assert "T294_CODE_CHANGED" in str(e)
            else:
                raise AssertionError(f"check_code passed {list(change)}")
    print("T294_QUICKTEST ok", flush=True)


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
        (TAG, EPOCHS, BASE, FIN, WORK, RESULTS, LOCK, PREFIX)
    assert (TAG, BASE, FIN) in (("task294", "task294_base_full-dedup-e7-fx", "task294_fin_full-dedup-e7-fx"),
                                ("task294", "task294_base_full-both-e10-fx", "task294_fin_full-both-e10-fx"))
    assert KIND in THIN and EPOCHS == THIN[KIND]["epochs"] and core.EPOCHS == EPOCHS
    assert (CTRL_BASE, ADOPTED, core.SEED) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx", 20260625)
    assert core.STAMPS == t282.STAMPS == "work/task282/chunks.json"
    assert list(SETS) == [f"cf{k}" for k in range(819, 831)] and core.SETS is SETS and len(core.CHUNKS) == 125
    assert [ss[0] for ss in SETS.values()] == list(range(20819000, 20831000, 1000))
    assert (N_PAIRS, N_CHUNKS, BOOT_SEED, core.BOOT_SEED) == (9600, 192, 20941123, 20941123)
    used = {u for d in declared_sets() for ss in d.values() for u in ss}
    assert set(u for ss in t282.SETS.values() for u in ss) <= used
    assert set(u for ss in t283.SETS.values() for u in ss) <= used and set(CF806["cf806"]) <= used   # cf794 .. cf806
    assert CF806["cf806"][0] == 20806000 and len(CF806["cf806"]) == 8
    assert set(u for ss in t287.SETS.values() for u in ss) <= used and list(t287.SETS) == [f"cf{k}" for k in range(807, 819)]
    assert not set(u for ss in SETS.values() for u in ss) & used
    # training arguments on a made-up record of the thin file: Task 283's with only the rows and --epochs changed
    fake_rows = 5 * t290.RANGE + 12345
    info = dict(file="full_thin.bin", rows=fake_rows, sha256="ab" * 32)
    rg = t290.ranges(fake_rows)
    assert len(rg) == 6 and rg[0] == (0, t290.RANGE) and rg[-1] == (5 * t290.RANGE, fake_rows) and t290.RANGE == 15_987_500
    a, b = base_args_of(data, repo, info), t283.core.base_args(data, repo)
    assert len(a) == len(b) and a[-3:] == core.FLAGS
    diff = [str(b[k - 1]) for k, (x, y) in enumerate(zip(a, b)) if str(x) != str(y)]
    assert diff == ["--psv-chunks", "--epochs"], diff
    assert (a[a.index("--epochs") + 1], b[b.index("--epochs") + 1]) == (str(EPOCHS), "4")
    sp = a[a.index("--psv-chunks") + 1].split(",")
    assert sp == [f"{data / WORK / ('thin-' + KIND) / 'full_thin.bin'}:{lo}:{hi}" for lo, hi in rg]
    rows = {i: r for i, (r, _) in core.table(repo).items()}
    assert t283.core.planned_updates(rows) == UPDATES_REF == t283.UPDATES == 31_222_704
    assert t290.planned_updates(fake_rows, 3) == 3 * (5 * 15613 + 13)          # ceil(15,987,500 / 1024) = 15,613
    assert not updates_off(UPDATES_REF) and not updates_off(UPDATES_REF + 156_113) and updates_off(UPDATES_REF + 156_114)
    assert not updates_off(UPDATES_REF - 156_113) and updates_off(UPDATES_REF - 156_114)       # 0.5% = 156,113.52
    f, g = core.fin_args(data), t283.core.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    assert str(f[f.index("--init-weights") + 1]).endswith(f"models/{BASE}/nnue_final.pt")
    # games: three arms on the twelve new sets, none of Task 282's or Task 283's names
    names = all_names()
    assert len(names) == 576 and len(set(names)) == 576 and all(n.startswith(PREFIX) for n in names)
    assert not set(names) & (set(t282.all_names()) | set(t283.all_names()) | set(t287.all_names()))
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
    nowhere = [([], Path("/nonexistent/t294_selftest.tsv"))]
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
    assert sorted(JOBS.values()) == ["446_t294_prep.sh", "447_t294_xeon.sh", "448_t294_decide.sh"]
    assert not set(JOBS.values()) & (set(t283.JOBS.values()) | set(t287.JOBS.values()))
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
            assert "T294_CONFIRM_NOT_QUEUED" in str(e) and not list((td / "work/queue/xeon/pending").iterdir())
        else:
            raise AssertionError("prep was queued before Task 283's confirmation")
        (td / "work/queue/xeon/pending" / CONFIRM_JOBS[0]).write_text("", encoding="utf-8")
        assert not confirm_queued(td)
        (td / "work/queue/xeon/done" / CONFIRM_JOBS[1]).write_text("", encoding="utf-8")
        enqueue_prep(td)
        assert [f.name for f in (td / "work/queue/xeon/pending").iterdir() if f.name.startswith("446")] == [JOBS["prep"]]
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
    # check_base on a made-up history: Task 283's real base record with the thin file's ranges and this kind's epochs
    two = history(data, REF2_BASE)
    n = -(-UPDATES_REF * 1024 // EPOCHS) // 40 * 40
    info = dict(file="full_thin.bin", rows=n, sha256="ab" * 32)
    path = str((thin_dir(data) / "full_thin.bin").resolve())
    c0 = two["run_identity"]["chunks"][0]
    fake = copy.deepcopy(two)
    fake["run_identity"].update(out=str(data / "models" / BASE), epochs=EPOCHS, psv_chunks=specs(data, info),
                                chunks=[{**copy.deepcopy(c0), "lo": lo, "hi": hi,
                                         "source": {**c0["source"], "path": path, "sha256": "ab" * 32, "size": n * 40}}
                                        for lo, hi in t290.ranges(n)])
    u = t290.planned_updates(n, EPOCHS)
    assert not updates_off(u)
    assert u % EPOCHS == 0
    ep = {**two["history"][0], "partial_epoch": False,
          "chunks": [dict(chunk=k, rows=hi - lo) for k, (lo, hi) in enumerate(t290.ranges(n))]}
    fake.update(epochs=EPOCHS, updates=u, planned_updates=u, n_train=n, chunks=fake["run_identity"]["chunks"],
                history=[{**copy.deepcopy(ep), "epoch": k + 1, "updates": (k + 1) * (u // EPOCHS)} for k in range(EPOCHS)])
    # the shape of the real record this check reads: Task 283's own epochs pass the same per-epoch test
    assert all([x["chunk"] for x in e["chunks"]] == list(range(500)) and e["partial_epoch"] is False and
               e["epoch"] == k + 1 and e["updates"] == (k + 1) * 7_805_676 for k, e in enumerate(two["history"]))
    check_base_h(fake, two, data, info)
    for breaker in (lambda h: h["run_identity"].update(seed=1), lambda h: h["run_identity"]["chunks"][7].update(hi=1),
                    lambda h: h["run_identity"]["chunks"].pop(), lambda h: h.update(updates=u - 1),
                    lambda h: h["run_identity"].update(lr=1e-4), lambda h: h.update(epochs=4),
                    lambda h: h["run_identity"]["chunks"][3]["source"].update(sha256="0" * 64),
                    lambda h: h["run_identity"]["chunks"][3]["source"].update(size=1),
                    lambda h: h["run_identity"]["chunks"][3]["source"].update(path="/elsewhere/full_thin.bin"),
                    lambda h: h["run_identity"].update(val_every_chunks=32), lambda h: h.update(n_train=n - 1),
                    lambda h: h.update(history=h["history"][:-1]), lambda h: h["run_identity"].update(psv_chunks="x"),
                    lambda h: h["history"][-1]["chunks"][2].update(rows=1), lambda h: h["history"][1].update(partial_epoch=True),
                    lambda h: h["history"][0]["chunks"].reverse(), lambda h: h["history"][2].update(updates=1),
                    lambda h: h["history"][1].update(updates=u // EPOCHS), lambda h: h["history"][3].update(epoch=3),
                    lambda h: h["history"][-1]["chunks"].pop(),
                    lambda h: h["run_identity"]["chunks"].reverse()):
        bad = copy.deepcopy(fake)
        breaker(bad)
        bad["chunks"] = bad["run_identity"]["chunks"]
        try:
            check_base_h(bad, two, data, info)
        except RuntimeError:
            pass
        else:
            raise AssertionError("check_base_h passed a broken history")
    for other in (two, history(data, t282.BASE)):           # Task 283's and Task 282's own records are not this base
        try:
            check_base_h(other, two, data, info)
        except RuntimeError:
            pass
        else:
            raise AssertionError("check_base_h passed another task's history")
    print("T294_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("prep", "xeon", "decide"):                   # the queue jobs: the code is still the start's
        check_code(data, repo)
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
        quicktest()
        if "--quick" not in sys.argv:
            selftest()
    elif cmd == "power":
        core.power()
    elif cmd == "enqueue-prep":
        enqueue_prep(data)
    elif cmd == "names":
        print(BASE)
        print(FIN)
    elif cmd == "data":
        mark_code(data, repo)
        mark_data(data, repo)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:                                 # a stop raised inside the private copy says "T282"
        if isinstance(e.code, str):
            raise SystemExit(e.code.replace("T282", "T294")) from None
        raise
    except RuntimeError as e:
        raise RuntimeError(str(e).replace("T282", "T294")) from None
