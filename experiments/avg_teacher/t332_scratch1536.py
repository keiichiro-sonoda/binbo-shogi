#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run: it reads the copies beside it and the shared
modules of experiments/alphazero; nothing else differs.

Task 332 (reports/task332_avg1536_scratch.md): the adopted recipe (Task 313's base: SFNN 1536, lr 6e-5 linearly
down to 1% over all updates, batch 1,024, eight epochs, seed 20260625, no finish) trained FROM SCRATCH on part of the
rows, in two arms that differ ONLY in each row's value, at two sizes:

    size 4  Task 328's 399,648,336 rows (position hash 0 mod 8): work/task328/data/{dk,av}.bin (read only)
    size 8  residues 0 and 1, 799,314,952 rows in full_thin.bin's order: work/task332/data8/{dk,av}.bin
            (make_t332.py; its record work/task332/data8.json)
    dk      DL Suisho 15b / 1.75 (the adopted eval's own targets on these rows; the control)
    av      ((DL Suisho 15b + AobaZero) / 2) / 1.75 (Task 328's teacher)

Both arms of a size: the same command but for the file (the seed, the ranges in the same order, the learning rate, the
fast options), trained one after the other (dk first). The sizes' seeds differ: size 4 the recipe's 20260625, size 8
20260626 (the two pairs' initial weights independent; report 3.3). The verdict is a later step (t332_judge.py, report section 3).

A copy of t329_cont_teacher.py (Task 329: reviewed, run and checked) with the first-range line of t327_all_rows.py.
What changed against t329_cont_teacher.py:

    size    an argument (4 or 8); names, work/task332/s<size>, the files and the rows per size
    rows    size 4: as Task 329 (Task 328's data.json and both files' sha256); size 8: make_t332.py's record (made by
            today's make_t332.py, rows, residue-0 sub-streams = Task 328's files), the files' sha256 read back once
            in `start` (from the external disk: about 25 minutes), then their identity stamp before and after
    recipe  Task 313's base command but for the rows: no --init-weights, --epochs 8, --lr 6e-5, --lr-min-frac 0.01
            (Task 313's own values); + the fast options (as Task 322 / 329) and the stop file
    checks  each arm's run_identity is Task 313's base's but for out, psv_chunks, chunks and the two fast keys (and
            the seed in size 8 only, which must be 20260626); the arms differ only in out, psv_chunks and chunks (the
            file); init_val_loss is the fresh seeded model's (size 4: Task 313's and 327's 0.10412754...; size 8:
            the dk arm's, recorded at its first check in work/task332/s8/fresh_dk.json, the av arm's within 1e-9 of
            it); at least 12 GB free on the data root's disk before an arm not exported yet (T332_DISK_LOW); the first range's train loss below 2 x Task 313's first range
            scaled by the file's first-range target variance (Task 327's line)
    names   task332_*, work/task332/s<size>, T332_

    python t332_scratch1536.py SIZE start         the code stamp, the data's checks (sha256 read back once)
    python t332_scratch1536.py SIZE train ARM     ARM's base and export (GPU; resumes from the checkpoint)
    python t332_scratch1536.py SIZE trained ARM   exit 0 when ARM's export is done
    python t332_scratch1536.py SIZE done          both arms exported and the two records compared: T332_TRAIN_DONE
    python t332_scratch1536.py SIZE name ARM      ARM's model name
    python t332_scratch1536.py SIZE limit ARM     ARM's first-range line (for the run script's watcher)
    python t332_scratch1536.py selftest
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "alphazero"))   # the modules shared with the other runs
sys.path.insert(0, HERE)

import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t299_dl_full as t299  # noqa: E402  (the adopted eval's recipe; never modified)

TAG = "task332"
SIZES = ("4", "8")
ARMS = ("dk", "av")                                        # trained in this order
NAMES = {"4": {"dk": f"{TAG}_base_dk15b-r0-sfnn1536-e8", "av": f"{TAG}_base_avg-dl15b-aoba25-r0-sfnn1536-e8"},
         "8": {"dk": f"{TAG}_base_dk15b-r01-sfnn1536-e8-seed20260626",
               "av": f"{TAG}_base_avg-dl15b-aoba25-r01-sfnn1536-e8-seed20260626"}}
# the two arms of a size share a seed; the sizes do not (report 3.3: the two pairs' training noise independent by their
# initial weights). Size 4 keeps the recipe's seed (Task 313's); size 8's is the next one.
REF_SEED = 20260625
SEEDS = {"4": 20260625, "8": 20260626}
KIND = {"dk": "DK", "av": "AV"}                            # the keys of the data records' "files"
REF_BASE = "task313_base_dk15b-full-sfnn1536-e8"           # the adopted eval (no finish): the recipe
T299_BASE = t299.BASE
SHAPE_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]       # Task 313's EXTRA_ARGS
FAST_ARGS = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]          # as Task 322's and 329's
FAST = {"sfnn_fused_tail": True, "ft_warps": "4,4,16,4"}   # their run_identity keys (absent in Task 313's record)
EPOCHS = 8                                                 # = Task 313's
# size 4: Task 328's data (as Task 329)
DATA_REC4 = "work/task328/data.json"
DATA_REC4_SHA = "e044358193a0f264d933d15243a848092636acfba9c24f99dd046500bf551722"
FILES4 = {"DK": ("work/task328/data/dk.bin", "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426"),
          "AV": ("work/task328/data/av.bin", "68daceb3d7b52194030848d9871b715ce38a769bc29ea364d24f83764e0bc576")}
# size 8: make_t332.py's record
DATA_REC8 = "work/task332/data8.json"
FILES8 = {"DK": "work/task332/data8/dk.bin", "AV": "work/task332/data8/av.bin"}
ROWS = {"4": 399_648_336, "8": 799_314_952}
N_RANGES = {"4": 25, "8": 50}
PER_EPOCH = {"4": 390_287, "8": 780_592}                   # sum of ceil(range rows / 1024)
UPDATES = {s: EPOCHS * PER_EPOCH[s] for s in SIZES}        # 3,122,296 and 6,244,736
REF_UPDATES = 24_978_544                                   # Task 313's base
REF_FIRST = 0.034605901          # Task 313's base: epoch 1, range 1's train_loss (its log; Task 327's line)
REF_FIRST_VAR = 0.07637622299941355   # Task 313's dk_full.json first_range_var
DIVERGED = t272.DIVERGED         # 2.0
FRESH_VAL = 0.10412754375219345  # Task 313's (and 327's) init_val_loss: the fresh model of seed 20260625 (size 4)
FRESH_TOL = 1e-9
FREE_GB = 12.0                   # the SSD (models, checkpoints, eval_dirs) before an arm that is not exported yet
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/avg_teacher/t332_run.sh", "experiments/alphazero/t282_all_data.py",
        "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
        "experiments/avg_teacher/make_t332.py", "experiments/avg_teacher/make_t328.py",
        "experiments/avg_teacher/relabel_aoba_res.py", "experiments/avg_teacher/relabel_aoba.py",
        "experiments/avg_teacher/aoba_probe.py", "experiments/teacher_dl/make_t311.py", "scripts/env.sh")
# + every module of this repository loaded by this script (t299_dl_full and what it imports) and trainer/*.py


def stop(msg):
    raise SystemExit(msg)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def size_of(s):
    if s not in SIZES:
        stop(f"T332: the size is one of {SIZES}, not {s!r}")
    return s


def arm_of(a):
    if a not in ARMS:
        stop(f"T332: the arm is one of {ARMS}, not {a!r}")
    return a


def work(s):
    return f"work/{TAG}/s{s}"


def stop_file(s):
    return f"{work(s)}/STOP"                               # --stop-file: pause (checkpoint, exit 75); remove and rerun


def ranges(s):
    full = t290.ranges(ROWS[s])
    assert len(full) == N_RANGES[s], "not the registered number of ranges"
    return full


# ---------------------------------------------------------------- data
def rec_of(data, s):
    return json.loads((data / (DATA_REC4 if s == "4" else DATA_REC8)).read_text(encoding="utf-8"))


def data_problems(rec, data, s, code_now=None):
    """Why the size's data record is not the one this task registered; [] if it is."""
    bad = []
    if s == "4":
        r = rec.get("rule", {})
        if (r.get("k"), r.get("mate_cp"), r.get("residue"), r.get("mod")) != (t299.K, t299.MATE_CP, 0, 8):
            bad.append("rule")
        if rec.get("dk_is_task311") is not True:
            bad.append("dk_is_task311")
        for kind, (rel, sha) in FILES4.items():
            f = rec.get("files", {}).get(kind, {})
            if (f.get("file"), f.get("rows"), f.get("sha256")) != (rel, ROWS[s], sha):
                bad.append(f"files.{kind}")
    else:
        r = rec.get("rule", {})
        if (r.get("k"), r.get("mate_cp"), r.get("residues"), r.get("mod")) != (t299.K, t299.MATE_CP, [0, 1], 8):
            bad.append("rule")
        if rec.get("residue0_is_task328") is not True or \
                [rec.get("residue_sha256", {}).get(k, {}).get("0") for k in ("DK", "AV")] != \
                [FILES4["DK"][1], FILES4["AV"][1]] or rec.get("residue_rows") != {"0": 399_648_336, "1": 399_666_616}:
            bad.append("residues (the residue-0 rows must be Task 328's files)")
        for kind, rel in FILES8.items():
            f = rec.get("files", {}).get(kind, {})
            if Path(f.get("file", "/")).resolve() != (data / rel).resolve() or f.get("rows") != ROWS[s] or \
                    len(f.get("sha256") or "") != 64:
                bad.append(f"files.{kind}")
        if code_now is not None and rec.get("code") != code_now:
            bad.append("made by other code than today's make_t332.py and the tools it reads")
    for kind in KIND.values():
        f = rec.get("files", {}).get(kind, {})
        if not isinstance(f.get("first_range_var"), float) or not 0.01 < f["first_range_var"] < 0.25:
            bad.append(f"files.{kind}.first_range_var")
        p = data / (FILES4[kind][0] if s == "4" else FILES8[kind])
        if not p.is_file() or p.stat().st_size != ROWS[s] * 40:
            bad.append(f"{p}: missing or not {ROWS[s]} rows")
    if len({(rec.get("files", {}).get(k) or {}).get("sha256") for k in KIND.values()}) != 2:
        bad.append("the two files are the same")
    return bad


def make_t332_code():
    sys.path.insert(0, str(Path(HERE).parents[1] / "experiments/avg_teacher"))
    import make_t332                                   # noqa: PLC0415  (numpy; only for size 8)
    return make_t332.own_code()


def data_files(data, s, arm=None, create=False):
    """{arm: [(path, rows, sha256)]} (or the one arm's list) from the size's record, checked."""
    if s == "4":
        p = data / DATA_REC4
        if not p.is_file() or sha256(p) != DATA_REC4_SHA:
            stop(f"T332: {p} is not Task 328's data record (sha256 {DATA_REC4_SHA[:12]})")
        code = None
    else:
        p = data / DATA_REC8
        if not p.is_file():
            stop(f"T332: {p} is missing (make_t332.py build has not finished)")
        rec_pin(data, s, create=create)                  # only `start` fixes it (create); later steps check
        code = make_t332_code()
    rec = rec_of(data, s)
    bad = data_problems(rec, data, s, code)
    if bad:
        stop(f"T332: the size-{s} data is not as registered: {bad}")
    rel = {k: (FILES4[k][0] if s == "4" else FILES8[k]) for k in KIND.values()}
    out = {a: [(data / rel[KIND[a]], ROWS[s], rec["files"][KIND[a]]["sha256"])] for a in ARMS}
    return out[arm] if arm else out


def all_files(files):
    return [x for a in ARMS for x in files[a]]


def rec_pin(data, s, create=False):
    """Size 8: data8.json's sha256 fixed at the first check (`start`: work/task332/s8/data_rec_sha.json) and compared at
    every later step (size 4: DATA_REC4_SHA, written down). Returns the sha256; stops when it differs or is not fixed."""
    p = data / (DATA_REC4 if s == "4" else DATA_REC8)
    got = sha256(p)
    if s == "4":
        want = DATA_REC4_SHA
    else:
        pin = data / work(s) / "data_rec_sha.json"
        if not pin.exists():
            if not create:
                stop(f"T332: {pin} is missing (`{s} start` fixes the data record first)")
            pin.parent.mkdir(parents=True, exist_ok=True)
            tmp = pin.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(sha256=got, at=time.strftime("%F %T")), indent=1), encoding="utf-8")
            os.link(tmp, pin)
            os.unlink(tmp)
            print(f"T332_DATA_REC_FIXED {s} {got[:12]}", flush=True)
        want = json.loads(pin.read_text(encoding="utf-8"))["sha256"]
    if got != want:
        stop(f"T332: {p} changed since it was fixed (sha256 {got[:12]}, fixed {want[:12]})")
    return got


def first_limit(data, s, arm):
    """Task 327's first-range line: 2 x Task 313's first range loss x (this file's first-range target variance /
    Task 313's). The record is the one fixed at `start` (rec_pin)."""
    rec_pin(data, s)
    return DIVERGED * REF_FIRST * rec_of(data, s)["files"][KIND[arm]]["first_range_var"] / REF_FIRST_VAR


def planned_updates(files, s, epochs=EPOCHS):
    return epochs * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in ranges(s))


def mark_data(data, s, create=False):
    """Once: both files' sha256 read back from the medium against the record, then a stamp of their identity (size,
    mtime, inode, ctime and the directory's; t299.data_stamp), compared before and after each arm. No chmod."""
    files = data_files(data, s, create=create)
    flat = all_files(files)
    f = data / work(s) / "data_stamp.json"
    if not f.exists():
        now = t299.data_stamp(flat)
        for p, _, want in flat:
            got = t290.file_sha256(p, mbps=400.0)
            if got != want:
                stop(f"T332: {p.name} is not the registered file (sha256 {got[:12]})")
        if t299.data_stamp(flat) != now:
            stop("T332: a data file changed while it was being read")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(flat):
        stop(f"T332: the data files are not the ones whose sha256 was checked ({f})")
    print(f"T332_DATA size={s} rows={ROWS[s]} ranges={N_RANGES[s]} updates={planned_updates(files['dk'], s)} "
          f"dk={files['dk'][0][2][:12]} av={files['av'][0][2][:12]}", flush=True)
    return files


# ---------------------------------------------------------------- code stamp
def code_files(repo):
    """CODE, every .py under trainer/, and every .py of this repository loaded as a module now."""
    root = str(Path(repo).resolve()) + os.sep
    out = {str(Path(repo).resolve() / k) for k in CODE} | {str(p.resolve()) for p in (repo / "trainer").rglob("*.py")}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(root) and f.endswith(".py"):
            out.add(os.path.realpath(f))
    return sorted(f[len(root):] for f in out)


def mark_code(repo, data, s):
    f = data / work(s) / "start_code.json"
    if not f.exists():
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
        files = code_files(repo)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), files={k: sha256(repo / k) for k in files},
                                       engine={ENGINE[0]: ENGINE[1]}), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    check_code(repo, data, s)


def check_code(repo, data, s):
    want = json.loads((data / work(s) / "start_code.json").read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T332_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T332_ENGINE_CHANGED")
    print(f"T332_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files, s):
    """Task 313's base command (Task 299's base arguments with the file's ranges, then the shape) with the fast options
    before this task's stop file, and the size's seed (size 4: the recipe's; size 8: SEEDS["8"]); nothing else (the
    selftest checks it against t313_sfnn_full.base_args)."""
    a = list(t299.base_args_of(data, repo, files))
    if "--init-weights" in [str(x) for x in a]:
        raise RuntimeError("T332: Task 299's base arguments hold --init-weights")
    i = [str(x) for x in a].index("--seed") + 1
    if str(a[i]) != str(REF_SEED):
        raise RuntimeError(f"T332: Task 299's seed is {a[i]}, not {REF_SEED}")
    a[i] = str(SEEDS[s])
    return [*a, *SHAPE_ARGS, *FAST_ARGS, "--stop-file", data / stop_file(s)]


TOP_KEYS = ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv", "val_every_chunks",
            "chunk_order", "max_steps", "epochs")
CHANGED = ("out", "psv_chunks", "chunks")                  # differ from Task 313's (and the two FAST keys added)


def identity_problem(mine, ref, skip, extra=None):
    """mine's run_identity is ref's but for `skip` and the `extra` keys, which must have their values in mine and be
    absent in ref."""
    extra = extra or {}
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in (*skip, *extra) and a.get(k) != b.get(k)]
    for key, value in extra.items():
        if a.get(key) != value or key in b:
            bad.append(f"{key}={a.get(key)} (ref {b.get(key)})")
    bad += [f"top {k}" for k in TOP_KEYS if mine.get(k) != ref.get(k)]
    return bad


def chunk_rows(chunks):
    return [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in chunks]


def want_chunks(files, s):
    return [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in ranges(s)]


def check_base_h(mine, ref, files, s):
    """mine against Task 313's base record: the same but for CHANGED and FAST; the rows the arm's file in the size's
    ranges with the sha256 the trainer read; the epochs (8), lr (6e-5 to 1%), no initial weights; the updates and the
    per-epoch ranges as planned."""
    bad = identity_problem(mine, ref, (*CHANGED, *(("seed",) if s != "4" else ())), FAST)
    a, b = mine["run_identity"], ref["run_identity"]
    if a.get("seed") != SEEDS[s] or b.get("seed") != REF_SEED:
        bad.append(f"seed {a.get('seed')} (want {SEEDS[s]}; ref {b.get('seed')})")
    if (a.get("epochs"), b.get("epochs"), a.get("lr"), a.get("lr_min_frac"), a.get("init_weights")) != \
            (EPOCHS, EPOCHS, 6e-5, 0.01, None) or b.get("init_weights") is not None:
        bad.append(f"epochs/lr/lr_min_frac/init_weights {a.get('epochs')}/{a.get('lr')}/{a.get('lr_min_frac')}/"
                   f"{a.get('init_weights')}")
    if a.get("psv_chunks") != t299.specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    if chunk_rows(a.get("chunks") or []) != want_chunks(files, s) or mine.get("chunks") != a.get("chunks"):
        bad.append("chunks (the trainer's record of what it read)")
    per = [hi - lo for _, r, _ in files for lo, hi in ranges(s)]
    if (mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == planned_updates(files, s) == UPDATES[s]) or \
            mine.get("n_train") != ROWS[s] or ref.get("updates") != REF_UPDATES:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{UPDATES[s]}/{ROWS[s]}")
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * PER_EPOCH[s]:
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def arms_problem(hd, ha, files, s):
    """The two arms' records differ only in what they read: run_identity the same but for out, psv_chunks and chunks;
    the chunks the same but for the file's path and sha256."""
    a, b = hd["run_identity"], ha["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in CHANGED and a.get(k) != b.get(k)]
    ca = [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(a.get("chunks") or [])]
    cb = [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(b.get("chunks") or [])]
    if ca != cb or not ca:
        bad.append("chunks (ranges or sizes)")
    if chunk_rows(a.get("chunks") or []) != want_chunks(files["dk"], s) or \
            chunk_rows(b.get("chunks") or []) != want_chunks(files["av"], s):
        bad.append("chunks (files)")
    bad += [f"top {k}" for k in (*TOP_KEYS, "updates", "planned_updates", "n_train") if hd.get(k) != ha.get(k)]
    vd, va = hd.get("init_val_loss"), ha.get("init_val_loss")   # the same tolerance as fresh_problem
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (vd, va)) or abs(vd - va) > FRESH_TOL:
        bad.append("top init_val_loss")
    return bad


def fresh_problem(mine, want=FRESH_VAL):
    """The validation loss before the first update is the fresh seeded model's: size 4 Task 313's and 327's (no weights
    were loaded and the seed is the recipe's); size 8 its dk arm's, recorded at the dk arm's first check (fresh_ref)."""
    v = mine.get("init_val_loss")
    if not isinstance(v, (int, float)) or not math.isfinite(v) or not isinstance(want, (int, float)) or \
            abs(v - want) > FRESH_TOL:
        return [f"init_val_loss {v} is not the fresh model's {want} (+-{FRESH_TOL})"]
    return []


def fresh_ref(data, s, arm, mine):
    """The init_val_loss the arm must have. Size 4: FRESH_VAL. Size 8 (another seed, no earlier record): the dk arm's
    value is written once to work/task332/s8/fresh_dk.json at its first check (a finite value) and read back after;
    the av arm (the same seed, so the same initial net) must equal it."""
    if s == "4":
        return FRESH_VAL
    f = data / work(s) / "fresh_dk.json"
    if arm == "dk" and not f.exists():
        v = mine.get("init_val_loss")
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(init_val_loss=v, name=NAMES[s]["dk"], seed=SEEDS[s],
                                       at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
        print(f"T332_FRESH_RECORDED {s} dk init_val_loss={v:.12f}", flush=True)
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8")).get("init_val_loss")


def disk_check(data, s, name):
    """Before an arm that is not exported yet: at least FREE_GB on the data root's disk (the SSD: models, checkpoints,
    eval_dirs; the size-8 row files are on another disk through a link). Checked before each arm."""
    free = shutil.disk_usage(data).free / 1e9
    if free < FREE_GB and not exported_ok(data, s, name):
        stop(f"T332_DISK_LOW free={free:.1f} GB < {FREE_GB} GB on the data root's disk ({name} not started)")
    return free


def check_base(data, files, s, arm):
    flat = all_files(files)
    if json.loads((data / work(s) / "data_stamp.json").read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(flat):
        raise RuntimeError("after training: the data files are not the ones whose sha256 was checked")
    mine = t258.history(data, NAMES[s][arm])
    bad = check_base_h(mine, t258.history(data, REF_BASE), files[arm], s) + \
        fresh_problem(mine, fresh_ref(data, s, arm, mine))
    if bad:
        raise RuntimeError(f"{NAMES[s][arm]} is not {REF_BASE}'s recipe on the arm's rows with the fast options: {bad}")
    print(f"T332_FRESH {s} {arm} init_val_loss={mine['init_val_loss']:.12f}", flush=True)


def check_losses(logs, data, s, arm):
    name = NAMES[s][arm]
    h, ref = t272.first_chunk_loss(logs, name), t272.first_chunk_loss(logs, REF_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 313's first range loss {ref} is not the recorded {REF_FIRST}")
    lim = first_limit(data, s, arm)
    ok = math.isfinite(h) and h < lim
    print(f"T332_DIVERGENCE_CHECK {s} {arm} first={h:.6f} ref_first={ref:.6f} limit={lim:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = (t258.history(data, n)["history"][-1]["val_loss"] for n in (name, REF_BASE))
    print(f"T332_VAL_DESCRIBED {s} {arm} val={vb:.6f} t313={vr:.6f} (a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T332_LOSS_STOP: stop before the export and report (report section 4)")


def stage_gate(logs, data, s, name):
    """Before the export: no non-finite loss anywhere in the arm's log and no stop file."""
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T332_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / stop_file(s)).exists():
        raise RuntimeError(f"T332_STOP_PRESENT {data / stop_file(s)}: not going on")
    print(f"T332_STAGE_GATE {name} ok", flush=True)


def exports(s):
    return f"{work(s)}/exports.json"


def exported_ok(data, s, name):
    p = data / exports(s)
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, s, name):
    """Task 313's export (as t329): export_sfnn.py export into a fresh directory and its gate, then an atomic move to
    eval_dirs/<name> and the stamp in work/task332/s<size>/exports.json."""
    if exported_ok(data, s, name):
        return
    model, tmp = data / "models" / name, data / work(s) / f"export_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tool = repo / "experiments/net_shape/export_sfnn.py"
    for cmd in (["export", "--model-dir", model, "--out", tmp],
                ["gate", "--model-dir", model, "--eval-dir", tmp, "--engine", data / ENGINE[0], "--n", "300",
                 "--cpus", "12-15"]):
        log = logs / f"{name}_{cmd[0]}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        with open(log, "w") as f:
            r = subprocess.run([py, str(tool), *map(str, cmd)], cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8")
        if r.returncode != 0 or (cmd[0] == "gate" and not text.splitlines()[-1].startswith("SFNN_GATE_OK")):
            raise RuntimeError(f"{name}: {cmd[0]} failed ({log})")
    want = sha256(tmp / "nn.bin")
    dst = data / "eval_dirs" / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp / "nn.bin", dst / "nn.bin.part")
    if sha256(dst / "nn.bin.part") != want:
        raise RuntimeError(f"{name}: nn.bin differs after the copy")
    os.replace(dst / "nn.bin.part", dst / "nn.bin")
    p = data / exports(s)
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    stamps[name] = want
    p.with_suffix(".tmp").write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    os.replace(p.with_suffix(".tmp"), p)
    print(f"T332_EXPORTED {name} sha256={want}", flush=True)


def stop_present(data, s, what):
    if (data / stop_file(s)).exists():
        raise RuntimeError(f"T332_STOP_PRESENT {data / stop_file(s)}: {what} not started")


def train(repo, data, logs, py, s, arm):
    name = NAMES[s][arm_of(arm)]
    check_code(repo, data, s)
    files = mark_data(data, s)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    if arm == "av" and not exported_ok(data, s, NAMES[s]["dk"]):
        raise RuntimeError("T332_ORDER the dk arm is not exported yet (dk first)")
    free = shutil.disk_usage(data).free / 2 ** 30
    disk_check(data, s, name)
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / name
    if not t247.trained(out):
        check_code(repo, data, s)
        stop_present(data, s, name)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files[arm], s), name)
        print(f"T332_BASE_TRAINED {name} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, name)
    check_base(data, files, s, arm)
    check_losses(logs, data, s, arm)
    check_code(repo, data, s)
    if not exported_ok(data, s, name):
        stage_gate(logs, data, s, name)
    export(repo, data, logs, py, env, s, name)
    mark_data(data, s)                                # the data's identity once more after the arm
    print(f"T332_ARM_DONE {s} {arm} {name} {time.strftime('%F %T')}", flush=True)


def done(repo, data, s):
    """Both arms exported; their records differ only in the file they read."""
    check_code(repo, data, s)
    files = mark_data(data, s)
    for a in ARMS:
        if not exported_ok(data, s, NAMES[s][a]):
            raise RuntimeError(f"T332_NOT_EXPORTED {NAMES[s][a]}")
    bad = arms_problem(t258.history(data, NAMES[s]["dk"]), t258.history(data, NAMES[s]["av"]), files, s)
    if bad:
        raise RuntimeError(f"T332_ARMS_DIFFER the two arms differ in more than the file they read: {bad}")
    f = data / work(s) / "train_done"
    if not f.exists():                                # the judge's start needs this mark (t332_judge.py)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({n: json.loads((data / exports(s)).read_text(encoding="utf-8"))[n]
                                   for n in NAMES[s].values()}, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, f)
    print(f"T332_TRAIN_DONE size={s} {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    """Its inner calls' T332_ lines go to a buffer, so that the run log holds only the real run's lines."""
    import contextlib
    import io
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        _selftest(repo, data)
    print(f"T332_SELFTEST ok (updates {UPDATES['4']} / {UPDATES['8']} per arm; {time.time() - t0:.1f} s)", flush=True)


def _selftest(repo, data):
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    import t313_sfnn_full as t313                     # read only, for these comparisons (not loaded by train)
    ref = t258.history(data, REF_BASE)
    for s in SIZES:
        fk = {a: [(Path(f"/x/{a}{s}.bin"), ROWS[s], ("d" if a == "dk" else "a") * 64)] for a in ARMS}
        a = [str(x) for x in base_args(data, repo, fk["dk"], s)]
        b13 = [str(x).replace("work/task313/STOP", stop_file(s)) for x in t313.base_args(data, repo, fk["dk"])]
        cut = b13.index("--stop-file")
        # Task 313's base command with the fast options before the stop file; nothing else
        b13[b13.index("--seed") + 1] = str(SEEDS[s])        # the size's seed (size 4: the recipe's own)
        assert a == [*b13[:cut], *FAST_ARGS, *b13[cut:]], (s, [x for x in a if x not in b13])
        assert a[a.index("--epochs") + 1] == "8" and a[a.index("--lr") + 1] == "6e-5" and \
            a[a.index("--lr-min-frac") + 1] == "0.01" and a[a.index("--seed") + 1] == str(SEEDS[s])
        for k in ("--epochs", "--lr", "--lr-min-frac", "--psv-chunks", "--seed", "--lr-schedule", "--stop-file"):
            assert a.count(k) == 1, k
        for k in ("--init-weights", "--lr-warmup-updates", "--max-steps", "--ft-state-half", "--wdl-weight"):
            assert k not in a, k
        for k in ("--fused-ft", "--lazy-ft-adam", "--checkpoint-on-timer", "--chunk-ahead", "--resume", "--halfka-hm"):
            assert k in a, k
        assert a[a.index("--psv-chunks") + 1] == ",".join(f"/x/dk{s}.bin:{lo}:{hi}" for lo, hi in t290.ranges(ROWS[s]))
        # the two arms' commands differ only in the file
        bv = [str(x) for x in base_args(data, repo, fk["av"], s)]
        dd = [i for i in range(len(a)) if a[i] != bv[i]]
        assert len(a) == len(bv) and dd == [a.index("--psv-chunks") + 1]
        assert bv[dd[0]] == a[dd[0]].replace(f"/x/dk{s}.bin", f"/x/av{s}.bin")
        # the updates and the learning rate: 6e-5 at the first update, linear, 1% at the last
        assert planned_updates(fk["dk"], s) == UPDATES[s] == t290.planned_updates(ROWS[s], EPOCHS)
        assert abs(learning_rate("wsd", UPDATES[s], UPDATES[s], 6e-5, 0, 1.0, 0.01) - 6e-7) < 1e-15
        rr = ranges(s)
        assert rr[0][0] == 0 and rr[-1][1] == ROWS[s] and all(rr[i][1] == rr[i + 1][0] for i in range(len(rr) - 1))
        # identity: Task 313's record with the rows and the fast keys changed passes; any other key fails
        per = [hi - lo for lo, hi in rr]

        def record(arm, s=s, per=per, fk=fk):
            g = json.loads(json.dumps(ref))
            ch = [dict(source=dict(path=p, sha256=x, size=z), lo=lo, hi=hi) for p, lo, hi, x, z in want_chunks(fk[arm], s)]
            g["run_identity"].update(FAST, out=f"o_{arm}", psv_chunks=t299.specs(fk[arm]), chunks=ch, seed=SEEDS[s])
            g.update(updates=UPDATES[s], planned_updates=UPDATES[s], n_train=ROWS[s], chunks=ch, init_val_loss=FRESH_VAL,
                     history=[dict(epoch=k + 1, partial_epoch=False, updates=(k + 1) * PER_EPOCH[s],
                                   chunks=[dict(chunk=i, rows=x) for i, x in enumerate(per)]) for k in range(EPOCHS)])
            return g
        good, gav = record("dk"), record("av")
        assert check_base_h(good, ref, fk["dk"], s) == [], check_base_h(good, ref, fk["dk"], s)
        assert check_base_h(gav, ref, fk["av"], s) == [] and check_base_h(gav, ref, fk["dk"], s) != []
        assert fresh_problem(good) == [] and arms_problem(good, gav, fk, s) == [], arms_problem(good, gav, fk, s)
        other = json.loads(json.dumps(good))                 # the other size's seed fails in either size
        other["run_identity"]["seed"] = SEEDS["8" if s == "4" else "4"]
        assert any(x.startswith("seed") for x in check_base_h(other, ref, fk["dk"], s)), s
        for key, val, want in (("lr", 1.0, "lr"), ("ft_warps", "4,4,4,4", "ft_warps"), ("sfnn", False, "sfnn"),
                               ("seed", 1, "seed"), ("lr_min_frac", 0.02, "lr_min_frac"),
                               ("init_weights", "/x.pt", "init_weights"), ("epochs", 7, "epochs")):
            bad = json.loads(json.dumps(good))
            bad["run_identity"][key] = val
            assert any(x.startswith(want) for x in check_base_h(bad, ref, fk["dk"], s)), key
            assert arms_problem(bad, gav, fk, s), key
        bad = json.loads(json.dumps(good))
        del bad["run_identity"]["sfnn_fused_tail"]
        assert "sfnn_fused_tail=None (ref None)" in check_base_h(bad, ref, fk["dk"], s)
        bad = json.loads(json.dumps(good))
        bad["batch_size"] = 2048
        assert "top batch_size" in check_base_h(bad, ref, fk["dk"], s)
        bad = json.loads(json.dumps(good))
        bad["history"][7]["chunks"][-1]["rows"] = 1
        assert check_base_h(bad, ref, fk["dk"], s) == ["epoch 8: ranges, order or updates"]
        bad = json.loads(json.dumps(good))
        bad["history"] = bad["history"][:7]
        assert any("epochs/updates/n_train" in x for x in check_base_h(bad, ref, fk["dk"], s))
        bad = json.loads(json.dumps(gav))
        bad["run_identity"]["chunks"][3]["hi"] += 1
        assert any(x.startswith("chunks") for x in arms_problem(good, bad, fk, s))
        for v in (None, float("nan"), 0.0160904, FRESH_VAL + 2e-9):
            assert fresh_problem(dict(good, init_val_loss=v)) != [], v
        assert arms_problem(good, dict(gav, init_val_loss=0.2), fk, s) == ["top init_val_loss"]
        assert arms_problem(dict(good, init_val_loss=0.11), dict(gav, init_val_loss=0.1100000005), fk, s) == []
        assert arms_problem(dict(good, init_val_loss=0.11), dict(gav, init_val_loss=0.110000002), fk, s) == \
            ["top init_val_loss"]
    assert UPDATES == {"4": 3_122_296, "8": 6_244_736} and PER_EPOCH["4"] == 390_287
    del sys.modules["t313_sfnn_full"]
    # the recipe's reference record and numbers
    assert ref["updates"] == REF_UPDATES and ref["run_identity"]["init_weights"] is None
    assert ref["run_identity"]["epochs"] == 8 and ref["run_identity"]["lr"] == 6e-5 and \
        ref["run_identity"]["lr_min_frac"] == 0.01 and abs(ref["init_val_loss"] - FRESH_VAL) < 1e-15
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), REF_BASE) - REF_FIRST) < 1e-9
    t313rec = json.loads((data / "work/task313/data/dk_full.json").read_text(encoding="utf-8"))
    assert t313rec["file"]["first_range_var"] == REF_FIRST_VAR
    # size 4: Task 328's real record (no data read); mutated records fail
    rec4 = rec_of(data, "4")
    assert data_problems(rec4, data, "4") == [], data_problems(rec4, data, "4")
    assert [x[2] for x in data_files(data, "4")["av"]] == [FILES4["AV"][1]]
    for mutate in (lambda x: x["files"]["AV"].update(sha256="0" * 64), lambda x: x["rule"].update(k=2.0),
                   lambda x: x.update(dk_is_task311=False), lambda x: x["files"]["DK"].update(rows=1),
                   lambda x: x["files"]["AV"].update(first_range_var=None)):
        bad = json.loads(json.dumps(rec4))
        mutate(bad)
        assert data_problems(bad, data, "4"), "a wrong size-4 record passed"
    # first-range lines: Task 313's own variance gives 2 x its first range
    lim4 = {a: first_limit(data, "4", a) for a in ARMS}
    assert 0.06 < lim4["dk"] < lim4["av"] < 0.08, lim4
    # size 8: a made-up record and files
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for k, rel in FILES8.items():
            (td / rel).parent.mkdir(parents=True, exist_ok=True)
            with open(td / rel, "wb") as f:
                f.truncate(ROWS["8"] * 40)                 # sparse
        r8 = dict(rule=dict(k=t299.K, mate_cp=t299.MATE_CP, residues=[0, 1], mod=8), residue0_is_task328=True,
                  residue_rows={"0": 399_648_336, "1": 399_666_616},
                  residue_sha256={"DK": {"0": FILES4["DK"][1], "1": "1" * 64}, "AV": {"0": FILES4["AV"][1], "1": "2" * 64}},
                  files={k: dict(file=str(td / FILES8[k]), rows=ROWS["8"], sha256=c * 64, first_range_var=v)
                         for k, c, v in (("DK", "d", 0.077), ("AV", "a", 0.082))}, code={"x": "y"})
        assert data_problems(r8, td, "8", {"x": "y"}) == [], data_problems(r8, td, "8", {"x": "y"})
        assert data_problems(r8, td, "8", {"x": "z"}) == ["made by other code than today's make_t332.py and the "
                                                          "tools it reads"]
        for mutate in (lambda x: x["residue_sha256"]["AV"].update({"0": "0" * 64}),
                       lambda x: x.update(residue0_is_task328=False), lambda x: x["rule"].update(residues=[0]),
                       lambda x: x["files"]["AV"].update(sha256="d" * 64), lambda x: x["files"]["DK"].update(rows=5),
                       lambda x: x["files"]["DK"].update(file="/elsewhere/dk.bin")):
            bad = json.loads(json.dumps(r8))
            mutate(bad)
            assert data_problems(bad, td, "8", {"x": "y"}), "a wrong size-8 record passed"
        (td / FILES8["AV"]).unlink()
        assert any("missing" in x for x in data_problems(r8, td, "8", {"x": "y"}))
        (td / DATA_REC8).write_text(json.dumps(r8))
        for fn in (lambda: rec_pin(td, "8"), lambda: data_files(td, "8")):   # later steps never fix it themselves
            try:
                fn()
                raise AssertionError("a step other than start fixed the record")
            except SystemExit as e:
                assert "data_rec_sha.json is missing" in str(e), e
        assert not (td / work("8") / "data_rec_sha.json").exists()
        try:                                                # not fixed by `start` yet: the line is refused
            first_limit(td, "8", "av")
            raise AssertionError("first_limit passed without the fixed record")
        except SystemExit as e:
            assert "data_rec_sha.json" in str(e), e
        rec_pin(td, "8", create=True)
        assert abs(first_limit(td, "8", "av") - DIVERGED * REF_FIRST * 0.082 / REF_FIRST_VAR) < 1e-15
        r8v = json.loads(json.dumps(r8))
        r8v["files"]["AV"]["first_range_var"] = 0.0821              # only the variance changed after `start`
        (td / DATA_REC8).write_text(json.dumps(r8v))
        for fn in (lambda: first_limit(td, "8", "av"), lambda: rec_pin(td, "8", create=True)):
            try:
                fn()
                raise AssertionError("a changed data8.json passed")
            except SystemExit as e:
                assert "changed since it was fixed" in str(e), e
        (td / DATA_REC8).write_text(json.dumps(r8))
        (td / work("8") / "data_rec_sha.json").unlink()              # the pin lost after `start`: later steps stop
        try:
            first_limit(td, "8", "dk")
            raise AssertionError("a lost pin passed")
        except SystemExit as e:
            assert "data_rec_sha.json is missing" in str(e), e
        assert not (td / work("8") / "data_rec_sha.json").exists()
        # stage_gate and the stop file (size 8's work directory)
        (td / "logs").mkdir()
        (td / stop_file("8")).parent.mkdir(parents=True, exist_ok=True)
        (td / "logs" / "x.log").write_text("epoch=1 chunk=1/2 rows=1 train_loss=0.03\n", encoding="utf-8")
        stage_gate(td / "logs", td, "8", "x")
        for badl, why in (("chunk_validation chunk=2 val_loss=nan\n", "NONFINITE"), ("", "STOP_PRESENT")):
            if why == "STOP_PRESENT":
                (td / stop_file("8")).touch()
            else:
                with open(td / "logs" / "x.log", "a", encoding="utf-8") as fh:
                    fh.write(badl)
            try:
                stage_gate(td / "logs", td, "8", "x")
                raise AssertionError(f"stage_gate passed: {why}")
            except RuntimeError as e:
                assert why in str(e), e
            (td / "logs" / "x.log").write_text("ok\n", encoding="utf-8")
        try:
            stop_present(td, "8", "x")
            raise AssertionError("stop_present passed")
        except RuntimeError as e:
            assert "T332_STOP_PRESENT" in str(e)
        assert not (td / stop_file("4")).exists()           # the sizes' stop files are separate
    cf = code_files(repo)
    for k in ("experiments/avg_teacher/t332_scratch1536.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py",
              "trainer/sfnn_tail.py", "trainer/ft_fused.py", "experiments/net_shape/export_sfnn.py",
              "experiments/avg_teacher/t332_run.sh", "experiments/avg_teacher/make_t332.py"):
        assert k in cf, k
    for x in SIZES:
        assert size_of(x) == x and set(NAMES[x]) == set(ARMS)
    names = [n for x in SIZES for n in NAMES[x].values()]
    assert len(set(names)) == 4 and all(n.startswith("task332_base_") for n in names)
    assert all(n.endswith("-sfnn1536-e8") for n in NAMES["4"].values()) and \
        all(n.endswith("-sfnn1536-e8-seed20260626") for n in NAMES["8"].values()) and SEEDS["8"] == 20260626
    # size 8's fresh value: the dk arm's recorded once, the av arm's against it; size 4 the recipe's
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        assert fresh_ref(td, "4", "av", {}) == FRESH_VAL
        assert fresh_ref(td, "8", "av", dict(init_val_loss=0.2)) is None               # dk not recorded: av fails
        assert fresh_problem(dict(init_val_loss=0.2), None) != []
        assert fresh_ref(td, "8", "dk", dict(init_val_loss=float("nan"))) is None
        assert fresh_ref(td, "8", "dk", dict(init_val_loss=0.11)) == 0.11
        assert fresh_ref(td, "8", "dk", dict(init_val_loss=0.5)) == 0.11                # written once
        v = fresh_ref(td, "8", "av", {})
        assert fresh_problem(dict(init_val_loss=0.11 + 5e-10), v) == [] and \
            fresh_problem(dict(init_val_loss=0.11 + 2e-9), v) != []
        # the disk guard: below FREE_GB stops before an arm not exported; an exported arm passes
        real = shutil.disk_usage
        try:
            shutil.disk_usage = lambda p: real(p)._replace(free=int(11.9e9))
            try:
                disk_check(td, "8", NAMES["8"]["dk"])
                raise AssertionError("disk_check passed")
            except SystemExit as e:
                assert "T332_DISK_LOW free=11.9" in str(e), e
            shutil.disk_usage = lambda p: real(p)._replace(free=int(12.1e9))
            assert disk_check(td, "8", NAMES["8"]["dk"]) > 12
        finally:
            shutil.disk_usage = real
    for badv, fn in (("az", arm_of), ("2", size_of)):
        try:
            fn(badv)
            raise AssertionError(f"{fn.__name__} passed")
        except SystemExit:
            pass


def main():
    a = sys.argv[1:]
    repo = Path(HERE).parents[1]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if a == ["selftest"]:
        selftest(repo, data)
        return
    if len(a) < 2:
        stop(__doc__)
    s, cmd, rest = size_of(a[0]), a[1], a[2:]
    if cmd == "start" and not rest:
        mark_code(repo, data, s)
        mark_data(data, s, create=True)
    elif cmd == "train" and len(rest) == 1:
        train(repo, data, logs, py, s, rest[0])
    elif cmd == "trained" and len(rest) == 1:
        sys.exit(0 if exported_ok(data, s, NAMES[s][arm_of(rest[0])]) else 1)
    elif cmd == "done" and not rest:
        done(repo, data, s)
    elif cmd == "name" and len(rest) == 1:
        print(NAMES[s][arm_of(rest[0])])
    elif cmd == "limit" and len(rest) == 1:
        print(f"{first_limit(data, s, arm_of(rest[0])):.9f}")
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
