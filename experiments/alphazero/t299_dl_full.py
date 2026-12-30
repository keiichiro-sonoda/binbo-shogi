#!/usr/bin/env python3
"""Task 299: the adopted eval's base recipe (Task 294's: width 512x2-8-96, the fast trainer path, lr 6e-5 linearly to
1% over all updates, seed 20260625, ranges of 15,987,500 rows in file order, the same validation rows, the F204 finish)
on the public DL Suisho 15b data, all eight downloaded files with the scores divided by 1.75 (Task 295's DK rule),
eight epochs: 30,560,768 updates, 2.12% fewer than the adopted base's 31,223,180 (reports/task299_dl_full.md).

The rows are the eight DK files in order, 001 .. 008 (Task 295's work/task295/dk/ for 001-002, Task 298's
work/task298/dk/ for 003-008), each whole, in ranges of 15,987,500 rows. Nothing is removed or added.

Two arms play twelve sets nobody has played (cf832 .. cf843) in Task 279's frame (Xeon, wide AVX2 build, 100k nodes,
default hash, --isready-each-game 1, tanuki 56k and aoba 20k), 9,600 opening pairs each: the new eval and the
adopted eval (task294_fin_full-both-e10-fx). THE VERDICT IS THE NEW EVAL MINUS THE ADOPTED EVAL. The adopted eval
plays while the base trains (`prep`).

The code is t294_thin_full.py's with the third arm (Task 283's eval) taken out, the names, the sets, the queue jobs and
the bootstrap seed changed, the reference made the adopted eval, and the data part written for the eight DK files.
t282_all_data.py is loaded a second time as a private module (`core`) whose constants are set to this task's, its
ADOPTED being Task 294's finish, so that core.decide's two-arm verdict (FIN - ADOPTED) is this task's. A stop raised
inside `core` says "T282"; main() prints it as "T299".

    python t299_dl_full.py enqueue-prep the queue job for prep (470)
    python t299_dl_full.py prep         the Xeon: the adopted eval on the twelve sets
    python t299_dl_full.py train        base, finish, exports, then the Xeon queue jobs (471 xeon, 472 decide)
    python t299_dl_full.py xeon         the new eval's 192 chunks on the Xeon (a queue job, after train)
    python t299_dl_full.py decide       the verdict (once; the report's rules)
    python t299_dl_full.py preflight [--local]  names, pairs, frames, fresh sets (no games)
    python t299_dl_full.py selftest [--quick]  names, chunk lists, ranges, updates, the verdict rules on made-up
                                        numbers (--quick: only the checks that need no model and no data)
    python t299_dl_full.py power        the report's power table
    python t299_dl_full.py names        the base's and the finish's names (for the run script)
    python t299_dl_full.py data         the code stamp, and the eight files' checks (their records; once, their
                                        sha256 read back)
"""

from __future__ import annotations

import copy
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
import t283_all_data_x4 as t283  # noqa: E402  (Task 283's own names and base arguments; never modified)
import t290_thin_data as t290  # noqa: E402  (ranges of RANGE rows, the planned updates, the throttled sha256)
import t294_thin_full as t294  # noqa: E402  (the adopted eval: its names, its records, its sets; never modified)
import t294_confirm as t294c  # noqa: E402  (its set cf831, declared; never modified)

TAG = "task299"
PREFIX = "t299_"
WORK = "work/task299"
KIND = "dk8"                                               # the report's section 1 (the mix branch is not this code)
EPOCHS = 8
BASE = f"{TAG}_base_dl15b-k175-x8-e{EPOCHS}-fx"
FIN = f"{TAG}_fin_dl15b-k175-x8-e{EPOCHS}-fx"
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20832000, 20844000, 1000)}  # cf832 .. cf843
LOCK = "task299_decide.lock"
BOOT_SEED = 20991124
RESULTS = "task299_results.json"
UPDATES_REF = 31_223_180                                   # the adopted base (Task 294): its history.json's updates
UPDATES_TOL = 3                                            # percent; the small frame's rule (Tasks 295-297)
DATA_STAMP = f"{WORK}/data_stamp.json"                     # the eight files' identity when their sha256 was checked
CODE_STAMP = f"{WORK}/start_code.json"                     # the sha256 of this task's code files at the start
JOBS = dict(prep="470_t299_prep.sh", xeon="471_t299_xeon.sh", decide="472_t299_decide.sh")
SCRIPT = "experiments/alphazero/t299_dl_full.py"
# the eight DK files: (the record that made them, the numbers in it). The record's DL sources must have these sha256
# (Task 295 section 1 and make_dk6.SOURCES: the dataset's LFS values, checked at download).
DK_ROWS = 488_964_981
DK_RECORDS = (("work/task295/dl.json", (1, 2)), ("work/task298/dl.json", (3, 4, 5, 6, 7, 8)))
DL_SHA = {
    1: "85a0930e4d572e3081ac9c2007a3e4029b3e2be825afe59bd9b2e129a1c606b2",
    2: "cd05959dbcf8a1b8561b475b54f3b4d1f8a265540ec8d8c97cd4534e7b4dd45a",
    3: "d851b562e2d889859d56652792cd9541c72b7b2980c2476d6d3f8e8a971b1b83",
    4: "a8a52670489c04d55f697f1292c924546e7b1d4d354e4232dc093aeb3787037c",
    5: "21d75b8b932b7055d595e00db933dfb38b9ecd4e55e69e178311e98c53a1abc8",
    6: "fb984a90f08b4416c4e4ac102bbbf9c519f0bfa05b1de24d793b585cf006be9b",
    7: "05d5e38522f9a4383832c4e0705dbac1cf8fc979879c7ab31a87340c424f2614",
    8: "cceae26541f33c819b01e76e821965e6a0512b32703d1f36f8c1d3dcb1998241",
}
K, MATE_CP = 1.75, 30000


def _load_core():
    """t282_all_data.py as a second, private module with this task's constants. Its functions read these globals, so
    fin_args, same_identity, check_finish, export, own_chunks, fresh_check, decide ... become this task's, and its
    ADOPTED (the reference arm) is Task 294's finish, the adopted eval."""
    spec = importlib.util.spec_from_file_location("t299_core", os.path.join(HERE, "t282_all_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.TAG, m.PREFIX, m.WORK, m.EPOCHS, m.BASE, m.FIN = TAG, PREFIX, WORK, EPOCHS, BASE, FIN
    m.SETS, m.LOCK, m.BOOT_SEED, m.RESULTS = SETS, LOCK, BOOT_SEED, RESULTS
    m.CTRL_BASE, m.ADOPTED = t294.BASE, t294.FIN
    return m


core = _load_core()
REF_BASE, REF = core.CTRL_BASE, core.ADOPTED              # task294_base_full-both-e10-fx, task294_fin_full-both-e10-fx
ROUTINE, N_PAIRS, N_CHUNKS = core.ROUTINE, core.N_PAIRS, core.N_CHUNKS
history = core.history


# ---------------------------------------------------------------- data
def dk_files(data):
    """The eight DK files from their records, in order 001 .. 008, each checked: the DK rule (k 1.75, mates kept), the
    DL source's sha256, the name, the rows, the size on disk. Returns [(path, rows, sha256)]."""
    out, bad = [], []
    for rec_path, nums in DK_RECORDS:
        rec = json.loads((data / rec_path).read_text(encoding="utf-8"))
        dk, dl = rec["dk"], rec["dl"]["files"]
        if dk.get("k") != K or dk.get("mate_cp") != MATE_CP or len(dk["files"]) != len(nums) or len(dl) != len(nums) \
                or dk.get("from_sha256") != [f["sha256"] for f in dl]:
            bad.append(f"{rec_path}: not the DK rule's record of {len(nums)} files")
            continue
        for n, f, src in zip(nums, dk["files"], dl):
            p = data / f["file"]
            if Path(f["file"]).name != f"dlsuisho_unique_{n:03d}_k175.bin" or Path(src["file"]).name != \
                    f"dlsuisho_unique_{n:03d}.bin" or src["sha256"] != DL_SHA[n] or f["rows"] != DK_ROWS or \
                    src["rows"] != DK_ROWS or len(f["sha256"]) != 64:
                bad.append(f"{rec_path}: file {n}")
            elif not p.exists() or p.stat().st_size != DK_ROWS * 40:
                bad.append(f"{p}: missing or not {DK_ROWS} rows")
            out.append((p, f["rows"], f["sha256"]))
    if not bad and [p.name for p, _, _ in out] != [f"dlsuisho_unique_{n:03d}_k175.bin" for n in range(1, 9)]:
        bad.append("not the files 001 .. 008 in order")
    if bad:
        raise SystemExit(f"T299: the DK files are not this task's data: {bad}")
    return out


def specs(files):
    """--psv-chunks: every file in ranges of t290.RANGE rows, the files in order."""
    return ",".join(f"{p}:{lo}:{hi}" for p, rows, _ in files for lo, hi in t290.ranges(rows))


def planned_updates(files, epochs=EPOCHS):
    return sum(t290.planned_updates(rows, epochs) for _, rows, _ in files)


def updates_off(u):
    """More than UPDATES_TOL percent away from the adopted base's updates (exactly the line passes)."""
    return 100 * abs(u - UPDATES_REF) > UPDATES_TOL * UPDATES_REF


def data_stamp(files):
    """What says each file at its path is still the one that was hashed: size, mtime, inode, ctime, the same of its
    directory, and the record's sha256."""
    out = []
    for p, _, sha in files:
        st, sd = p.stat(), p.parent.stat()
        out.append(dict(file=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns, ino=st.st_ino,
                        dir_ino=sd.st_ino, dir_ctime_ns=sd.st_ctime_ns, dir_mtime_ns=sd.st_mtime_ns, sha256=sha))
    return out


def stamp_problem(data, files):
    f = data / DATA_STAMP
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != data_stamp(files):
        return (f"the DK files are not the ones whose sha256 was checked (size, mtime, inode, ctime or record). If "
                f"the data was made again on purpose, move {f} aside (...void-<time>) so that it is read back again")
    return None


def mark_data(data, repo):
    """Before the base trains: the records' checks (dk_files) and, once, every file's sha256 read back from the medium
    against its record (about eight minutes). The stamp file is written only after all eight matched; afterwards the
    files' identity is compared with the stamp (also after the training, check_base)."""
    files = dk_files(data)
    f = data / DATA_STAMP
    if not f.exists():
        for p, _, _ in files:
            if os.stat(p).st_mode & 0o222:
                os.chmod(p, 0o444)                         # before the stamp: chmod changes the ctime
        now = data_stamp(files)
        for p, _, sha in files:
            got = t290.file_sha256(p, mbps=400.0)
            if got != sha:
                raise SystemExit(f"T299: {p.name} is not the file its record names (sha256 {got[:12]})")
            print(f"T299_DATA_SHA {p.name} ok", flush=True)
        if data_stamp(files) != now:
            raise SystemExit("T299: a DK file changed while it was being read")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    why = stamp_problem(data, files)
    if why:
        raise SystemExit(f"T299: {why}")
    u = planned_updates(files)
    if updates_off(u):
        raise SystemExit(f"T299: {u} updates are not within {UPDATES_TOL}% of {UPDATES_REF}")
    print(f"T299_DATA_STAMP {len(files)} files read back and matched at "
          f"{json.loads(f.read_text(encoding='utf-8'))['checked_at']}", flush=True)
    print(f"T299_DATA kind={KIND} files={len(files)} rows={sum(r for _, r, _ in files)} epochs={EPOCHS} "
          f"updates={u} (the adopted base: {UPDATES_REF}, {100 * (u / UPDATES_REF - 1):+.2f}%)", flush=True)
    return files


# ---------------------------------------------------------------- code stamp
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
        raise SystemExit(f"T299_CODE_CHANGED {bad[:5]} kind={want.get('kind')}->{KIND} since the start "
                         f"({want['head'][:7]}); the report's section 6")
    print(f"T299_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args_of(data, repo, files):
    """The adopted base's arguments (Task 294's: Task 283's base arguments with its thin file's ranges and ten epochs)
    with the eight files' ranges and eight epochs; nothing else changes."""
    a = list(t283.core.base_args(data, repo))
    a[a.index("--psv-chunks") + 1] = specs(files)
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return a


def base_args(data, repo):
    return base_args_of(data, repo, dk_files(data))


def check_base_h(mine, ref, files):
    """mine is the adopted base's record (`ref`) but for the output, the rows and the epochs: the rows are the eight
    files, whole, in ranges of t290.RANGE, the files in order, each the recorded one (its sha256 and size in the
    trainer's own record of what it read), the epochs eight and the updates within UPDATES_TOL percent."""
    a = mine["run_identity"]
    bad = core.same_identity(mine, ref, ("out", "epochs", "psv_chunks", "chunks"))
    if a.get("psv_chunks") != specs(files):
        bad.append("psv_chunks (files, ranges or order)")
    want_c = [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in t290.ranges(rows)]
    got = [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    if got != want_c or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    rows = sum(r for _, r, _ in files)
    want = planned_updates(files)
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == want) or updates_off(want) or \
            mine.get("n_train") != rows:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{want}/{rows}")
    per = [hi - lo for _, r, _ in files for lo, hi in t290.ranges(r)]
    for k, e in enumerate(mine["history"]):                # every epoch: every range, in order, whole (the
        c = e.get("chunks") or []                          # trainer's `updates` is the running total)
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * (want // EPOCHS):
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv",
                                 "val_every_chunks", "chunk_order", "max_steps") if mine.get(k) != ref.get(k)]
    if bad:
        raise RuntimeError(f"{BASE} is not {REF_BASE} with only the rows and the epochs changed: {bad}")


def check_base(data, repo):
    files = dk_files(data)
    why = stamp_problem(data, files)
    if why:
        # the trainer hashes each file when it starts and opens the path again for every range; a file put in its
        # place meanwhile (even if the first one is back by now) leaves another inode or ctime
        raise RuntimeError(f"after training: {why}")
    check_base_h(history(data, BASE), history(data, REF_BASE), files)


def check_finish(data):
    """The adopted eval's finish on this base: core.check_finish compares FIN's record with the adopted eval's (all
    but the output and the initial weights, which must be this base's)."""
    core.check_finish(data)


def train(repo, data, logs, py):
    """t294.train's steps and order with this task's names and data."""
    import shutil
    import hashlib
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < core.FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T299_DISK free {free:.1f} GiB < {core.FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        mark_code(data, repo)
        mark_data(data, repo)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo), BASE)
        print(f"T299_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, repo)
    print(f"T299_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(the adopted base's ten epochs: {['%.6f' % e['val_loss'] for e in history(data, REF_BASE)['history']]})",
          flush=True)
    core.export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        check_code(data, repo)
        secs = w.run_train(py, logs, repo, env, fin, core.fin_args(data), FIN)
        print(f"T299_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    core.export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, ((JOBS["prep"], "prep"),))   # a no-op if prep is queued or done
    enqueue(data, ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")))
    print("T299_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    """As t294.enqueue (a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again), writing this task's script into the job."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T299_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T299_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T299_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T299: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T299_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
cand_chunks, ref_chunks, check_pairs = core.cand_chunks, core.ref_chunks, core.check_pairs


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks()]


def declared_sets():
    """Every set declared for the frames of Tasks 247-294: t294_confirm's list (... cf819-830) plus its cf831."""
    return [*t294c.declared_sets(), t294c.SETS]


core.all_names, core.declared_sets = all_names, declared_sets      # core.fresh_check reads these two and core.SETS


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def check_evals(data, need_fin):
    """The adopted eval as Task 294's export stamped it and (after train) FIN as this task's export did."""
    p = data / t294.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(REF) != t242.sha256(data / "eval_dirs" / REF / "nn.bin"):
        raise SystemExit(f"T299: eval_dirs/{REF}/nn.bin is not Task 294's export")
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T299: eval_dirs/{FIN}/nn.bin is not this task's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 2 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T299: chunk names are not {2 * N_CHUNKS} unique names")
    check_pairs()
    arms = (("fin", cand_chunks()), ("adopted", ref_chunks()))
    for _, chunks in arms:
        for c, t in chunks:
            c = [str(x) for x in c]
            if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                    c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
                raise SystemExit(f"T299: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T299_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    core.fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in arms}
    print(f"T299_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t294's patterns with task299_ added (these tasks' jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task287_*|*/task294_*|"
                        f"*/task299_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T299_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def stamped_sha(data, name):
    """The nn.bin sha256 the eval's own task stamped at export (Task 294's, this task's exports.json)."""
    work = {REF: t294.WORK, FIN: WORK}[name]
    return json.loads((data / work / "exports.json").read_text(encoding="utf-8"))[name]


def check_xeon_eval(xeon_frame, data, name):
    """The Xeon's eval_dirs/<name>/nn.bin has the stamped sha256 (rsync -a skips a file of the same size and mtime,
    so the local check alone does not prove the Xeon's copy). Raises RuntimeError, an Exception, so that
    t250.remote_run cancels the unstarted run and frees the shared lock."""
    want = stamped_sha(data, name)
    if t242.sha256(data / "eval_dirs" / name / "nn.bin") != want:
        raise RuntimeError(f"T299_XEON_EVAL eval_dirs/{name}/nn.bin here is not its task's export")
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{name}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T299_XEON_EVAL {name}: the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T299_XEON_EVAL {name} ok {want[:12]}", flush=True)


def guarded_remote_run(xeon_frame, g, data, name, chunks):
    """As t294.guarded_remote_run: t250.remote_run with its one transfer of the eval (rsync -a --relative
    eval_dirs/<name>, made while it holds the shared lock, before any game) replaced: the adopted eval, which Task 294
    played on the Xeon, is NOT sent, only checked there against its stamp; this task's new eval is sent by that same
    rsync and then checked. A failed check raises inside remote_run's try, which cancels the unstarted run and frees
    the lock."""
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T299_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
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
        raise SystemExit(f"T299_XEON_EVAL {name}: games were sent without the eval check ({seen})")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t294.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"{TAG}_{name}")
        guarded_remote_run(xeon_frame, g, std_frame.paths()[1], name, chunks)   # after pre_import
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T299_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T299_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep():
    """The adopted eval is the file Task 294 played on the Xeon; it is not sent again, only checked there against its
    export stamp (guarded_remote_run). no_job_left stops while any task's job runs there."""
    preflight()
    play([(REF, ref_chunks())])
    print("T299_PREP_DONE", flush=True)


def xeon():
    """The candidate's games start only when the reference arm (prep, job 470) is complete."""
    preflight(need_fin=True)
    missing = [t.name for _, t in ref_chunks() if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T299_PREP_INCOMPLETE {len(missing)} reference chunks missing, e.g. {missing[:2]}: "
                         f"queue prep again (enqueue-prep), then xeon and decide (train)")
    play([(FIN, cand_chunks())])
    print("T299_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
verdict, compare = core.verdict, core.compare
SIGMAS = (0.0, 7.6)                                        # the report's training noise (one seed per arm)


def widened(r):
    """delta +- 1.96 sqrt(SE^2 + sigma^2) for the report's sigmas; SE is the bootstrap interval's width / (2 x 1.96)."""
    se = (r["ci"][1] - r["ci"][0]) / (2 * 1.96)
    return dict(se=se, **{f"sigma{s:g}": [r["delta"] - 1.96 * (se * se + s * s) ** 0.5,
                                          r["delta"] + 1.96 * (se * se + s * s) ** 0.5] for s in SIGMAS})


def _decide(data, logs):
    """core._decide's verdict (FIN - the adopted eval, once) plus the widened ranges, written as one results file.
    Called by core.decide (the results file and the O_EXCL lock are this task's)."""
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs = check_pairs()
    missing = [t.name for _, t in mine + refs if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T299_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    a, b = (t246.padded_scores(x) for x in (mine, refs))
    if not len(a) == len(b) == N_PAIRS:
        raise SystemExit(f"T299: {len(a)} / {len(b)} pairs, expected {N_PAIRS}")
    if int(np.isnan(a).sum()) or int(np.isnan(b).sum()):
        # a chunk the harness's SPRT stopped early leaves pairs unplayed; dropping them would depend on the results.
        # No verdict is written, and the message does not say which eval is short (t294's rule)
        raise SystemExit("T299_SHORT some pairs were not played (SPRT stops); no results file written")
    main_ = compare(a, b, BOOT_SEED)                       # the verdict: FIN - the adopted eval
    res = dict(task=TAG, arm=FIN, ref=REF, **main_, verdict=verdict(*main_["ci"]))
    res["with_training_noise"] = widened(main_)
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in ((FIN, a), (REF, b))}
    half = N_PAIRS // 2
    res["desc"] = dict(first6=compare(a, b, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, b, BOOT_SEED + 2, slice(half, N_PAIRS)))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T299: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange((2 * s + k) * per, (2 * s + k + 1) * per) for s in range(len(SETS))])
        res["desc"][y] = compare(a[idx], b[idx], BOOT_SEED + 5 + k)
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    # the queue log (shown on the monitor page) says only that the file was written: the values are read from the
    # file after the post-run check (the reviews' suggestion, as Task 297's announce)
    print(f"T299_RESULT written to {RESULTS} pairs={main_['pairs']} dropped={main_.get('dropped', 0)}", flush=True)


core._decide = _decide


# ---------------------------------------------------------------- checks
def _fake_files(td):
    """Eight made-up DK records and files (sparse) under td, as the two real records lay them out."""
    for rec_path, nums in DK_RECORDS:
        dks, dls = [], []
        for n in nums:
            sub = "work/task295/dk" if n <= 2 else "work/task298/dk"
            p = td / sub / f"dlsuisho_unique_{n:03d}_k175.bin"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as fh:
                fh.truncate(DK_ROWS * 40)
            dks.append(dict(file=f"{sub}/{p.name}", rows=DK_ROWS, sha256=f"{n:02d}" * 32))
            dls.append(dict(file=f"x/dlsuisho_unique_{n:03d}.bin", rows=DK_ROWS, sha256=DL_SHA[n]))
        rec = dict(dl=dict(files=dls), dk=dict(files=dks, k=K, mate_cp=MATE_CP, from_sha256=[d["sha256"] for d in dls]))
        (td / rec_path).parent.mkdir(parents=True, exist_ok=True)
        (td / rec_path).write_text(json.dumps(rec), encoding="utf-8")


def quicktest():
    """The checks that need no trained model and no data: the updates, the records of the eight files, the stamps."""
    import tempfile
    repo = std_frame.paths()[0]
    assert (KIND, EPOCHS, UPDATES_REF, UPDATES_TOL) == ("dk8", 8, 31_223_180, 3)
    assert not updates_off(UPDATES_REF) and not updates_off(UPDATES_REF + 936_695) and updates_off(UPDATES_REF + 936_696)
    assert not updates_off(UPDATES_REF - 936_695) and updates_off(UPDATES_REF - 936_696)       # 3% = 936,695.4
    assert t290.RANGE == 15_987_500 and len(t290.ranges(DK_ROWS)) == 31
    assert t290.planned_updates(DK_ROWS, 1) == 30 * 15_613 + 9_122 == 477_512
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _fake_files(td)
        files = dk_files(td)
        assert [p.name for p, _, _ in files] == [f"dlsuisho_unique_{n:03d}_k175.bin" for n in range(1, 9)]
        u = planned_updates(files)
        assert u == 8 * 8 * 477_512 == 30_560_768 and not updates_off(u) and round(100 * (u / UPDATES_REF - 1), 2) == -2.12
        assert planned_updates(files, 7) == 26_740_672 and updates_off(planned_updates(files, 7))
        assert planned_updates(files, 9) == 34_380_864 and updates_off(planned_updates(files, 9))
        sp = specs(files).split(",")
        assert len(sp) == 8 * 31 and sp[0] == f"{files[0][0]}:0:{t290.RANGE}" and sp[31] == f"{files[1][0]}:0:{t290.RANGE}"
        assert sp[-1] == f"{files[-1][0]}:{30 * t290.RANGE}:{DK_ROWS}"
        # a wrong record stops: the rule, a DL source, a name, the rows, the size, the order
        good = {r: json.loads((td / r).read_text()) for r, _ in DK_RECORDS}
        breakers = [
            ("work/task295/dl.json", lambda r: r["dk"].update(k=1.0)),
            ("work/task298/dl.json", lambda r: r["dk"].update(mate_cp=1)),
            ("work/task298/dl.json", lambda r: r["dl"]["files"][2].update(sha256="0" * 64)),
            ("work/task295/dl.json", lambda r: r["dl"]["files"][0].update(sha256="0" * 64)),
            ("work/task298/dl.json", lambda r: r["dk"]["files"][0].update(rows=DK_ROWS - 1)),
            ("work/task298/dl.json", lambda r: r["dk"]["files"][1].update(file="work/task298/dk/dlsuisho_unique_009_k175.bin")),
            ("work/task298/dl.json", lambda r: r["dk"]["files"].reverse()),
            ("work/task298/dl.json", lambda r: r["dk"]["files"].pop()),
            ("work/task298/dl.json", lambda r: r["dk"].update(from_sha256=[])),
        ]
        for rec_path, br in breakers:
            bad = copy.deepcopy(good[rec_path])
            br(bad)
            (td / rec_path).write_text(json.dumps(bad))
            try:
                dk_files(td)
            except SystemExit as e:
                assert "not this task's data" in str(e)
            else:
                raise AssertionError(f"dk_files passed a broken record ({rec_path})")
            (td / rec_path).write_text(json.dumps(good[rec_path]))
        p5 = files[4][0]
        os.truncate(p5, DK_ROWS * 40 - 40)
        try:
            dk_files(td)
        except SystemExit as e:
            assert "missing or not" in str(e)
        else:
            raise AssertionError("dk_files passed a short file")
        os.truncate(p5, DK_ROWS * 40)
        files = dk_files(td)
        # the stamp: the same files pass; one moved away and back, or another put in its place, does not
        st = data_stamp(files)
        assert data_stamp(files) == st
        time.sleep(0.01)
        p = files[3][0]
        os.rename(p, p.with_name("away.bin"))
        os.rename(p.with_name("away.bin"), p)
        back = data_stamp(files)
        assert back != st and (back[3]["ino"], back[3]["size"]) == (st[3]["ino"], st[3]["size"])
        (td / DATA_STAMP).parent.mkdir(parents=True, exist_ok=True)
        (td / DATA_STAMP).write_text(json.dumps(dict(stamp=back, checked_at="x")))
        assert stamp_problem(td, files) is None
        (td / DATA_STAMP).write_text(json.dumps(dict(stamp=st, checked_at="x")))
        assert "not the ones whose sha256 was checked" in stamp_problem(td, files)
        # the code stamp: written once, the same files pass, a changed sha256 or another KIND stops
        mark_code(td, repo)
        want = json.loads((td / CODE_STAMP).read_text())
        fs = want["files"]
        for name in ("t299_dl_full.py", "t282_all_data.py", "t294_thin_full.py", "t246_more_arms.py", "t260_time2x.py",
                     "xeon_frame.py", "t283_all_data_x4.py", "t290_thin_data.py", "std_frame.py", "t106_filter.py"):
            assert f"experiments/alphazero/{name}" in fs, name
        for name in ("train_nnue.py", "psv_stream.py", "update_lr.py"):
            assert f"trainer/{name}" in fs, name
        assert want["kind"] == KIND and all(len(v) == 64 for v in fs.values())
        check_code(td, repo)
        for change in (dict(files={**fs, "experiments/alphazero/t260_time2x.py": "0" * 64}), dict(kind="other"),
                       dict(files={**fs, "experiments/alphazero/no_such_file.py": "0" * 64})):
            os.unlink(td / CODE_STAMP)
            (td / CODE_STAMP).write_text(json.dumps({**want, **change}))
            try:
                check_code(td, repo)
            except SystemExit as e:
                assert "T299_CODE_CHANGED" in str(e)
            else:
                raise AssertionError(f"check_code passed {list(change)}")
    print("T299_QUICKTEST ok", flush=True)


def selftest():
    repo, data, *_ = std_frame.paths()
    # the modules this one reads are untouched; the private copy has this task's constants
    assert (t282.TAG, t282.ADOPTED, t282.CTRL_BASE) == ("task282", "task279_fin_c64x4-fx", "task279_base_c64x4-fx")
    assert (t294.TAG, t294.BASE, t294.FIN, t294.WORK) == ("task294", "task294_base_full-both-e10-fx",
                                                          "task294_fin_full-both-e10-fx", "work/task294")
    assert t294.core is not core and t282 is not core and t294.core.ADOPTED == "task279_fin_c64x4-fx"
    assert (core.TAG, core.EPOCHS, core.BASE, core.FIN, core.WORK, core.RESULTS, core.LOCK, core.PREFIX) == \
        (TAG, EPOCHS, BASE, FIN, WORK, RESULTS, LOCK, PREFIX)
    assert (BASE, FIN) == ("task299_base_dl15b-k175-x8-e8-fx", "task299_fin_dl15b-k175-x8-e8-fx")
    assert (REF_BASE, REF, core.SEED) == ("task294_base_full-both-e10-fx", "task294_fin_full-both-e10-fx", 20260625)
    two = history(data, REF_BASE)
    assert two["updates"] == two["planned_updates"] == UPDATES_REF and two["epochs"] == 10
    assert two["run_identity"]["seed"] == core.SEED
    assert list(SETS) == [f"cf{k}" for k in range(832, 844)] and core.SETS is SETS
    assert [ss[0] for ss in SETS.values()] == list(range(20832000, 20844000, 1000))
    assert (N_PAIRS, N_CHUNKS, BOOT_SEED, core.BOOT_SEED) == (9600, 192, 20991124, 20991124)
    used = {u for d in declared_sets() for ss in d.values() for u in ss}
    assert set(u for ss in t294.SETS.values() for u in ss) <= used and set(t294c.SETS["cf831"]) <= used
    assert set(u for ss in t283.SETS.values() for u in ss) <= used
    assert not set(u for ss in SETS.values() for u in ss) & used
    # the real records: the eight files as recorded (no file read)
    files = dk_files(data)
    assert planned_updates(files) == 30_560_768 and sum(r for _, r, _ in files) == 3_911_719_848
    # training arguments: Task 283's (the adopted base's) with only the rows and --epochs changed
    a, b = base_args_of(data, repo, files), t283.core.base_args(data, repo)
    assert len(a) == len(b) and a[-3:] == core.FLAGS
    diff = [str(b[k - 1]) for k, (x, y) in enumerate(zip(a, b)) if str(x) != str(y)]
    assert diff == ["--psv-chunks", "--epochs"], diff
    assert (a[a.index("--epochs") + 1], b[b.index("--epochs") + 1]) == (str(EPOCHS), "4")
    # the adopted base's record is Task 283's arguments with its thin file and ten epochs (so the arguments above
    # are the adopted base's but for the rows and the epochs)
    t2 = history(data, t283.BASE)
    assert core.same_identity(two, t2, ("out", "epochs", "psv_chunks", "chunks")) == []
    f, g = core.fin_args(data), t294.core.fin_args(data)
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert len(f) == len(g) and diff == ["--init-weights"], diff
    assert str(f[f.index("--init-weights") + 1]).endswith(f"models/{BASE}/nnue_final.pt")
    # games: two arms on the twelve new sets, none of another task's names
    names = all_names()
    assert len(names) == 384 and len(set(names)) == 384 and all(n.startswith(PREFIX) for n in names)
    assert not set(names) & set(t294.all_names())
    mine, refs = check_pairs()
    for (c1, t1), (c2, t2_) in zip(refs, t294.ref_chunks()):   # the adopted arm: Task 294's frame, new seeds
        c1, c2 = [str(x) for x in c1], [str(x) for x in c2]
        assert len(c1) == len(c2) and c1[c1.index("--a-nodes") + 1] == c2[c2.index("--a-nodes") + 1] and c1[-2:] == c2[-2:]
        assert c1[c1.index("--a-eval") + 1] == str(data / "eval_dirs" / REF)
    assert stamped_sha(data, REF) == t242.sha256(data / "eval_dirs" / REF / "nn.bin")
    # guarded_remote_run on fakes: the reference eval is checked and never sent; a wrong sha on the Xeon raises before
    # any game; subprocess.run is restored
    import types
    real_run, calls = subprocess.run, []

    def fake_xeon(sha_of):
        def ssh(cmd, check=True, capture=False):
            calls.append(("ssh", cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{sha_of}  x\n")
        return types.SimpleNamespace(HOST="fakehost", REMOTE="/fake", PARALLEL=1, ssh=ssh)

    def fake_remote_run(xf, name, chunks, parallel, tag):
        subprocess.run(["git", "--version"], capture_output=True)                      # passes through
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xf.HOST}:{xf.REMOTE}/"], check=True)
        calls.append(("games", name))

    fake_g = types.SimpleNamespace(t250=types.SimpleNamespace(remote_run=fake_remote_run))
    nowhere = [([], Path("/nonexistent/t299_selftest.tsv"))]
    calls.clear()
    guarded_remote_run(fake_xeon(stamped_sha(data, REF)), fake_g, data, REF, nowhere)
    assert [c[0] for c in calls] == ["ssh", "games"] and subprocess.run is real_run, calls
    calls.clear()
    try:
        guarded_remote_run(fake_xeon("0" * 64), fake_g, data, REF, nowhere)
    except RuntimeError:
        assert ("games", REF) not in calls and subprocess.run is real_run
    else:
        raise AssertionError("a wrong nn.bin on the Xeon was accepted")
    assert sorted(JOBS.values()) == ["470_t299_prep.sh", "471_t299_xeon.sh", "472_t299_decide.sh"]
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    wd = widened(dict(delta=10.0, ci=[10 - 1.96 * 4.0, 10 + 1.96 * 4.0]))
    assert abs(wd["se"] - 4.0) < 1e-9 and abs(wd["sigma7.6"][1] - (10 + 1.96 * (16 + 7.6 ** 2) ** 0.5)) < 1e-9
    # _decide on made-up scores through fakes: FIN - REF is the verdict, a short arm writes nothing
    import tempfile
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    import t246_more_arms as t246
    is_fin = lambda ch: FIN in ch[0][1].name
    saved = (t246.padded_scores, t106.complete, t260.same_openings)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / WORK).mkdir(parents=True)
        (td / WORK / "exports.json").write_text("{}")
        import contextlib
        import io
        quiet = contextlib.redirect_stdout(io.StringIO())   # the fake verdict's lines stay out of the run's log
        try:
            quiet.__enter__()
            t106.complete = lambda t: True
            t260.same_openings = lambda m, r: None
            t246.padded_scores = lambda ch: x if is_fin(ch) else y
            _decide(td, td)
            res = json.loads((td / RESULTS).read_text())
            assert (res["arm"], res["ref"], res["verdict"]) == (FIN, REF, "STRONGER") and res["delta"] > 0
            assert res["delta"] == compare(x, y, BOOT_SEED)["delta"] and set(res["elo"]) == {FIN, REF}
            os.unlink(td / RESULTS)
            t246.padded_scores = lambda ch: y if is_fin(ch) else x
            _decide(td, td)
            assert json.loads((td / RESULTS).read_text())["verdict"] == "WEAKER"
            os.unlink(td / RESULTS)
            z = x.copy()
            z[5] = np.nan
            t246.padded_scores = lambda ch: z if is_fin(ch) else y
            try:
                _decide(td, td)
            except SystemExit as e:
                assert "T299_SHORT" in str(e) and not (td / RESULTS).exists()
            else:
                raise AssertionError("a short arm wrote a verdict")
        finally:
            quiet.__exit__(None, None, None)
            t246.padded_scores, t106.complete, t260.same_openings = saved
    # check_base on a made-up history: the adopted base's real record with the eight files' ranges and eight epochs
    path_of = {p: str(p.resolve()) for p, _, _ in files}
    c0 = two["run_identity"]["chunks"][0]
    fake = copy.deepcopy(two)
    fake["run_identity"].update(out=str(data / "models" / BASE), epochs=EPOCHS, psv_chunks=specs(files),
                                chunks=[{**copy.deepcopy(c0), "lo": lo, "hi": hi,
                                         "source": {**c0["source"], "path": path_of[p], "sha256": sha, "size": r * 40}}
                                        for p, r, sha in files for lo, hi in t290.ranges(r)])
    u = planned_updates(files)
    per = [hi - lo for _, r, _ in files for lo, hi in t290.ranges(r)]
    ep = {**two["history"][0], "partial_epoch": False, "chunks": [dict(chunk=k, rows=n) for k, n in enumerate(per)]}
    fake.update(epochs=EPOCHS, updates=u, planned_updates=u, n_train=sum(r for _, r, _ in files),
                chunks=fake["run_identity"]["chunks"],
                history=[{**copy.deepcopy(ep), "epoch": k + 1, "updates": (k + 1) * (u // EPOCHS)} for k in range(EPOCHS)])
    assert u % EPOCHS == 0
    check_base_h(fake, two, files)
    for breaker in (lambda h: h["run_identity"].update(seed=1), lambda h: h["run_identity"]["chunks"][7].update(hi=1),
                    lambda h: h["run_identity"]["chunks"].pop(), lambda h: h.update(updates=u - 1),
                    lambda h: h["run_identity"].update(lr=1e-4), lambda h: h.update(epochs=10),
                    lambda h: h["run_identity"]["chunks"][40]["source"].update(sha256="0" * 64),
                    lambda h: h["run_identity"]["chunks"][40]["source"].update(size=1),
                    lambda h: h["run_identity"]["chunks"][40]["source"].update(path="/elsewhere/x.bin"),
                    lambda h: h["run_identity"].update(val_every_chunks=32), lambda h: h.update(n_train=1),
                    lambda h: h.update(history=h["history"][:-1]), lambda h: h["run_identity"].update(psv_chunks="x"),
                    lambda h: h["history"][-1]["chunks"][2].update(rows=1), lambda h: h["history"][1].update(partial_epoch=True),
                    lambda h: h["history"][0]["chunks"].reverse(), lambda h: h["history"][2].update(updates=1),
                    lambda h: h["history"][3].update(epoch=3), lambda h: h["history"][-1]["chunks"].pop(),
                    lambda h: h["run_identity"]["chunks"].reverse()):
        bad = copy.deepcopy(fake)
        breaker(bad)
        bad["chunks"] = bad["run_identity"]["chunks"]
        try:
            check_base_h(bad, two, files)
        except RuntimeError:
            pass
        else:
            raise AssertionError("check_base_h passed a broken history")
    try:
        check_base_h(two, two, files)                       # the adopted base's own record is not this base
    except RuntimeError:
        pass
    else:
        raise AssertionError("check_base_h passed another task's history")
    print("T299_SELFTEST ok", flush=True)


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
        core.power(5.0)                                     # the report's SE for these two arms
        core.power()                                        # Task 279-294's SE 4.36, for comparison
    elif cmd == "enqueue-prep":
        enqueue(data, ((JOBS["prep"], "prep"),))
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
            raise SystemExit(e.code.replace("T282", "T299")) from None
        raise
    except RuntimeError as e:
        raise RuntimeError(str(e).replace("T282", "T299")) from None
