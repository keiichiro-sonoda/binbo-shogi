#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run: it reads the copies beside it and the shared
modules of experiments/alphazero; besides that only two messages differ.

Task 334 (reports/task334_avg_full.md): the adopted eval's recipe (Task 313's base: SFNN 1536, lr 6e-5 linearly down to
1% over all updates, batch 1,024, eight epochs, seed 20260625, no finish) trained FROM SCRATCH on the adopted eval's own
rows in the same order (3,197,210,834 rows, 200 ranges, 24,978,544 updates), with each row's value changed: DK (DL Suisho
15b / 1.75) -> AV (((DL Suisho 15b + AobaZero) / 2) / 1.75, Task 328's and 332's teacher; work/task334/data/av_full.bin,
make_t334.py), and the FT Adam moments held in float16 (--ft-state-half --ft-half-scales 25,34: Task 324's C_PASS). Two
nets to compare with, neither trained here: the adopted eval (task313_base_dk15b-full-sfnn1536-e8: DK, float32) and Task
324's task324_base_dk15b-full-sfnn1536-e8-halfst (DK, float16: only the values differ). TRAINING ONLY: the games are
t334_judge.py.

The gate of Task 324 section 2 (3), needed at every use of the float16 moments: `gate32` first trains the same command
with the float32 moments for 24 ranges (its own directory; stopped by itself), then the real run starts, and as soon as
its 24th range is logged the run script's watcher calls `gate`: the mean over ranges 1-24 of (float16 - float32) train
loss must be <= 1.644e-4 (Task 324's gate_line_train). PASS: the training simply goes on. STOP: the stop file, and no
later start goes on. Clipped (65504) or NaN moments are counted every 1,000 updates by the trainer (FT_HALF_CLIP); any
stops the run the same way, and all 24,978 points must be there and clean at the end.

A copy of t332_scratch1536.py (Task 332: reviewed, run and checked) with one size and one arm. What changed:

    data    make_t334.py's record (work/task334/data.json: make_t334.record_problems - made by today's tool, the three
            hashes that tie the file to dk_full.bin and Task 332's / 328's files, the block list); its sha256 fixed at
            `start` (data_rec_sha.json). The whole file is not read back again here nor at the trainer's starts
            (50 minutes each from the external disk, the GPU idle): make_t334.py read it back once after writing, making
            the 16 MiB block list from the same read, and the trainer checks every range's blocks when it reads the
            range (--psv-block-stamps, reports/psv_block_stamp.md: bit-identical training, run_identity unchanged)
    recipe  Task 313's base command but for the rows' file and the output; + the fast options (as Task 332), the float16
            moments (as Task 324), the block list and the stop file
    checks  run_identity is Task 313's base's but for out, psv_chunks, chunks, the two fast keys and the two float16 keys
            (and Task 324's net's but for out, psv_chunks and chunks), the seed INCLUDED;
            the ranges (rows, order, sizes) are Task 313's own record's; init_val_loss is the fresh seeded model's
            0.10412754... (Task 313's); the first range's loss under Task 327's line; the block list named in history.json
            and at every start of the trainer's log is the record's, every training range was checked

    python t334_avg_full.py start      the code stamp and the data's checks (no GPU, seconds)
    python t334_avg_full.py gate32     the float32 run of 24 ranges (GPU, ~25 minutes; resumes): T334_GATE32_DONE
    python t334_avg_full.py gate       the gate's verdict once (no GPU): T334_GATE PASS | STOP (exit 0 | 9)
    python t334_avg_full.py train      base and export (GPU; resumes from the checkpoint): T334_TRAIN_DONE
    python t334_avg_full.py trained    exit 0 when the export is done
    python t334_avg_full.py name       the model's name
    python t334_avg_full.py limit      the first range's line (for the run script's watcher)
    python t334_avg_full.py selftest
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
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

TAG = "task334"
WORK = f"work/{TAG}"
NAME = f"{TAG}_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst"
SEED = 20260625                                            # Task 313's base's (the adopted eval's)
REF_BASE = "task313_base_dk15b-full-sfnn1536-e8"           # the adopted eval (no finish): the recipe
REF_HALF = "task324_base_dk15b-full-sfnn1536-e8-halfst"    # the same recipe and rows' order, DK, the float16 moments
SHAPE_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]       # Task 313's EXTRA_ARGS
FAST_ARGS = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]          # as Task 322's, 329's and 332's
HALF_ARGS = ["--ft-state-half", "--ft-half-scales", "25,34", "--ft-half-clip-every", "1000"]   # as Task 324's (c)
FAST32 = {"sfnn_fused_tail": True, "ft_warps": "4,4,16,4"}   # their run_identity keys (absent in Task 313's record)
FAST = {**FAST32, "ft_state_half": True, "ft_half_scales": "25,34"}
CLIP_EVERY = 1000
GATE_RANGES, GATE_LINE = 24, 1.644e-4                      # Task 324 sections 2 (3) and 5: gate_line_train
G32 = f"{WORK}/gate32"                                     # the float32 run of 24 ranges
G32_LOG, G32_REC, GATE_REC = "task334_gate32.log", f"{WORK}/gate32.json", f"{WORK}/gate.json"
EPOCHS = 8                                                 # = Task 313's
DATA_FILE = f"{WORK}/data/av_full.bin"                     # through the link to the external disk
DATA_REC = f"{WORK}/data.json"                             # make_t334.py's record
BLOCKS = f"{WORK}/av_full.blocks.json"                     # its block list (the trainer's --psv-block-stamps)
ROWS = 3_197_210_834
N_RANGES = 200
PER_EPOCH = 3_122_318                                      # sum of ceil(range rows / 1024)
UPDATES = 24_978_544                                       # = Task 313's base's
STAMP, REC_PIN, START = f"{WORK}/data_stamp.json", f"{WORK}/data_rec_sha.json", f"{WORK}/start_code.json"
EXPORTS, DONE, STOP_FILE = f"{WORK}/exports.json", f"{WORK}/train_done", f"{WORK}/STOP"
REF_FIRST = 0.034605901          # Task 313's base: epoch 1, range 1's train_loss (its log; Task 327's line)
REF_FIRST_VAR = 0.07637622299941355   # Task 313's dk_full.json first_range_var
DIVERGED = t272.DIVERGED         # 2.0
FRESH_VAL = 0.10412754375219345  # Task 313's (and 327's, 332's size 4) init_val_loss: the fresh model of this seed
FRESH_TOL = 1e-9
FREE_GB = 12.0                   # the SSD (models, checkpoints, eval_dirs) before the training
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/avg_teacher/t334_run.sh", "experiments/alphazero/t282_all_data.py",
        "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
        "experiments/avg_teacher/make_t334.py", "experiments/avg_teacher/make_t328.py",
        "experiments/avg_teacher/relabel_aoba_res.py", "experiments/avg_teacher/relabel_aoba.py",
        "experiments/avg_teacher/aoba_probe.py", "experiments/avg_teacher/fill_res6_home.py",
        "experiments/avg_teacher/kaggle/kaggle_relabel_aoba.py", "experiments/teacher_dl/make_t311.py",
        "scripts/env.sh")
# + every module of this repository loaded by this script (t299_dl_full and what it imports) and trainer/*.py


def stop(msg):
    raise SystemExit(msg)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def ranges():
    full = t290.ranges(ROWS)
    assert len(full) == N_RANGES, "not the registered number of ranges"
    return full


# ---------------------------------------------------------------- data
def rec_of(data):
    return json.loads((data / DATA_REC).read_text(encoding="utf-8"))


def make_t334():
    sys.path.insert(0, str(Path(HERE).parents[1] / "experiments/avg_teacher"))
    import make_t334 as m                                  # noqa: PLC0415  (numpy)
    return m


def rec_pin(data, create=False):
    """data.json's sha256 fixed once by `start` and compared at every later step; stops when it differs or is not fixed."""
    p, pin = data / DATA_REC, data / REC_PIN
    if not p.is_file():
        stop(f"T334: {p} is missing (make_t334.py build has not finished)")
    got = sha256(p)
    if not pin.exists():
        if not create:
            stop(f"T334: {pin} is missing (`start` fixes the data record first)")
        tmp = pin.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(sha256=got, at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, pin)
        os.unlink(tmp)
        print(f"T334_DATA_REC_FIXED {got[:12]}", flush=True)
    want = json.loads(pin.read_text(encoding="utf-8"))["sha256"]
    if got != want:
        stop(f"T334: {p} changed since it was fixed (sha256 {got[:12]}, fixed {want[:12]})")
    return got


def first_limit(data):
    """Task 327's first-range line: 2 x Task 313's first range loss x (this file's first-range target variance /
    Task 313's). The record is the one fixed at `start` (rec_pin)."""
    rec_pin(data)
    v = rec_of(data)["file"]["first_range_var"]
    if not isinstance(v, float) or not 0.01 < v < 0.25:
        stop(f"T334: first_range_var {v}")
    return DIVERGED * REF_FIRST * v / REF_FIRST_VAR


def planned_updates(files, epochs=EPOCHS):
    return epochs * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in ranges())


def stamp_of(files, data):
    """The data file's and the block list's identity (size, mtime, ctime, inode, their directory's; the sha256)."""
    b = data / BLOCKS
    return dict(data=t299.data_stamp(files), blocks=dict(size=b.stat().st_size, sha256=sha256(b)))


def mark_data(data, create=False):
    """The record's checks and the identity stamp (made by `start` only; compared before and after the training). The
    file's bytes were read back by make_t334.py and are checked range by range by the trainer. No chmod, no big read."""
    rec_pin(data, create=create)
    rec = rec_of(data)
    m = make_t334()
    bad = m.record_problems(rec, out=data / DATA_FILE, blocks=data / BLOCKS)
    if bad:
        stop(f"T334: the data is not as registered: {bad}")
    files = [(data / DATA_FILE, ROWS, rec["file"]["sha256"])]
    f = data / STAMP
    if not f.exists():
        if not create:
            stop(f"T334: {f} is missing (`start` makes it)")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=stamp_of(files, data), checked_at=time.strftime("%F %T")), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != stamp_of(files, data):
        stop(f"T334: the data file or its block list is not the one of the start ({f})")
    print(f"T334_DATA rows={ROWS} ranges={N_RANGES} updates={planned_updates(files)} av={files[0][2][:12]} "
          f"blocks={rec['blocks']['sha256'][:12]}", flush=True)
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


def mark_code(repo, data):
    f = data / START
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
    check_code(repo, data)


def check_code(repo, data):
    want = json.loads((data / START).read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T334_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T334_ENGINE_CHANGED")
    print(f"T334_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files, half=True):
    """Task 313's base command (Task 299's base arguments with the file's ranges, then the shape) with the fast options,
    the float16 moments (half; without them and with its own stop file: gate32) and the block list before the stop file;
    nothing else (the selftest checks it against t313_sfnn_full.base_args)."""
    a = list(t299.base_args_of(data, repo, files))
    if "--init-weights" in [str(x) for x in a]:
        raise RuntimeError("T334: Task 299's base arguments hold --init-weights")
    if str(a[[str(x) for x in a].index("--seed") + 1]) != str(SEED):
        raise RuntimeError(f"T334: Task 299's seed is not {SEED}")
    return [*a, *SHAPE_ARGS, *FAST_ARGS, *(HALF_ARGS if half else ()), "--psv-block-stamps", data / BLOCKS,
            "--stop-file", data / (STOP_FILE if half else f"{G32}/STOP")]


TOP_KEYS = ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv", "val_every_chunks",
            "chunk_order", "max_steps", "epochs")
CHANGED = ("out", "psv_chunks", "chunks")                  # differ from Task 313's (and the FAST keys added)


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


def want_chunks(files):
    return [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in ranges()]


def check_base_h(mine, ref, files, half_ref=None):
    """mine against Task 313's base record: the same but for CHANGED and FAST (the seed too is the same); the rows the
    file in the ranges of Task 313's own record (same order and sizes) with the record's sha256; the epochs (8), lr (6e-5
    to 1%), no initial weights; the updates and the per-epoch ranges as planned and as Task 313's. half_ref: Task 324's
    record, equal but for CHANGED."""
    bad = identity_problem(mine, ref, CHANGED, FAST)
    a, b = mine["run_identity"], ref["run_identity"]
    if not a.get("seed") == b.get("seed") == SEED:
        bad.append(f"seed {a.get('seed')} (ref {b.get('seed')})")
    if (a.get("epochs"), b.get("epochs"), a.get("lr"), a.get("lr_min_frac"), a.get("init_weights")) != \
            (EPOCHS, EPOCHS, 6e-5, 0.01, None) or b.get("init_weights") is not None:
        bad.append(f"epochs/lr/lr_min_frac/init_weights {a.get('epochs')}/{a.get('lr')}/{a.get('lr_min_frac')}/"
                   f"{a.get('init_weights')}")
    if a.get("psv_chunks") != t299.specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    if chunk_rows(a.get("chunks") or []) != want_chunks(files) or mine.get("chunks") != a.get("chunks"):
        bad.append("chunks (the trainer's record of what it read)")
    if [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(a.get("chunks") or [])] != \
            [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(b.get("chunks") or [])]:
        bad.append("chunks (ranges, order or sizes are not Task 313's)")
    if half_ref is not None:                               # Task 324's net: the same run but for the values
        bad += [f"task324: {x}" for x in identity_problem(mine, half_ref, CHANGED)]
        if [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(a.get("chunks") or [])] != \
                [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(half_ref["run_identity"].get("chunks") or [])]:
            bad.append("task324: chunks (ranges, order or sizes)")
    per = [hi - lo for lo, hi in ranges()]
    if (mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == planned_updates(files) == UPDATES ==
                 ref.get("updates")) or mine.get("n_train") != ROWS:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{UPDATES}/{ROWS}")
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * PER_EPOCH:
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def blocks_problem(mine, text, blocks, blocks_sha, want=None, epochs=EPOCHS):
    """The trainer checked every range with this block list: history.json names it, every start's psv_source line of
    the data file does, every range trained to its end (`epoch=E chunk=C/N` line; all epochs x ranges must be there) has
    its own psv_blocks_ok in the same start since the range's last training, no training range was decoded without one,
    and no check failed (reports/psv_block_stamp.md 3.5). want: [(lo, hi)] in order, default this run's ranges."""
    bad = []
    h = mine.get("psv_block_stamps") or []
    if [(x.get("stamps_sha256"), Path(x.get("stamps") or "/")) for x in h] != [(blocks_sha, Path(blocks).resolve())]:
        bad.append("history.json's psv_block_stamps")
    lines = text.splitlines()
    starts = [x for x in lines if x.startswith("psv_chunks order=")]
    src = [x for x in lines if x.startswith("psv_source") and "check=per-range blocks" in x]
    if not starts or len(src) < len(starts) or any(f"list_sha256={blocks_sha}" not in x for x in src):
        bad.append(f"psv_source lines {len(src)} of {len(starts)} starts")
    plain = [x for x in lines if x.startswith("psv_compact") and "psv_blocks_ok" not in x]
    if not 1 <= len(plain) <= len(starts):                 # the validation file only, once a start (it has no list)
        bad.append(f"{len(plain)} ranges decoded without a check in {len(starts)} starts (one a start: validation)")
    want = [tuple(x) for x in (ranges() if want is None else want)]
    checked, trained, missing = set(), set(), []
    for x in lines:                                        # the log is in the order things happened, all starts in one
        if x.startswith("psv_chunks order="):
            checked = set()                                # a new start decodes what it trains again
        elif m := re.search(r"psv_blocks_ok chunk-(\d+) rows=\[(\d+),(\d+)\)", x):
            c = int(m[1])
            if c >= len(want) or want[c] != (int(m[2]), int(m[3])):
                missing.append(f"unknown range {m[0]}")
            checked.add(c)
        elif m := re.match(r"epoch=(\d+) chunk=(\d+)/\d+ rows=", x):
            c = int(m[2]) - 1
            if c not in checked:
                missing.append(f"epoch {m[1]} range {c + 1} trained without its check")
            checked.discard(c)
            trained.add((int(m[1]), c))
    if missing:
        bad.append(f"{len(missing)} block checks, e.g. {missing[:2]}")
    if trained != {(e + 1, c) for e in range(epochs) for c in range(len(want))}:
        bad.append(f"{len(trained)} epoch x range lines in the log, want {epochs * len(want)}")
    if re.search(r"differs from the block list|file changed while", text):
        bad.append("a block check failed")
    return bad


CLIP_RE = re.compile(r"^FT_HALF_CLIP updates=(\d+) "                # as t324_c_train.CLIP_RE, whole lines only
                     r"(m_at_max=\S+ m_nan=\S+ m_max=\S+ v_at_max=\S+ v_nan=\S+ v_max=\S+)$")


def clip_points(text):
    """{update: {m_at_max, m_nan, m_max, v_at_max, v_nan, v_max}} from the trainer's FT_HALF_CLIP lines (a resumed start
    writes the points after its checkpoint again; a bad one is never overwritten by a clean one). A line cut by a crash
    is skipped: its point is written again after the checkpoint, and clip_problem sees any point still missing."""
    out = {}
    for line in text.splitlines():
        if m := CLIP_RE.match(line):
            try:
                c = {k: float(v) for k, v in (x.split("=") for x in m[2].split())}
            except ValueError:
                continue
            if not (int(m[1]) in out and clip_bad(out[int(m[1])])):
                out[int(m[1])] = c
    return out


def clip_bad(c):
    return any(not c.get(k) == 0 for k in ("m_at_max", "v_at_max", "m_nan", "v_nan"))


def clip_problem(text, updates=UPDATES, every=CLIP_EVERY):
    """At the end: a point every 1,000 updates over the whole training, none with a clipped or NaN moment."""
    c = clip_points(text)
    want = set(range(every, updates + 1, every))
    bad = [n for n in sorted(c) if clip_bad(c[n])]
    out = [f"clipped or NaN moments at {len(bad)} points, first {bad[0]}"] if bad else []
    if set(c) != want:
        out.append(f"{len(want - set(c))} of {len(want)} FT_HALF_CLIP points missing, {len(set(c) - want)} unknown")
    return out


# ---------------------------------------------------------------- the gate (Task 324 section 2 (3))
def range_losses(text):
    """{range: train_loss} of epoch 1's ranges 1..GATE_RANGES finished in a trainer's log."""
    out = {}
    for m in re.finditer(r"^epoch=1 chunk=(\d+)/\d+ rows=(\d+) train_loss=(\S+)\n", text, re.M):
        if int(m[1]) <= GATE_RANGES:
            out[int(m[1])] = float(m[3])
    return out


def upto_last_gate_range(text):
    """The log up to its last finished range GATE_RANGES of epoch 1 ("" when there is none): while a resumed start trains
    the earlier ranges again, the losses are still those of the last whole set, never old and new ones mixed."""
    m = list(re.finditer(rf"^epoch=1 chunk={GATE_RANGES}/\d+ rows=\d+ train_loss=\S+\n", text, re.M))
    return text[:m[-1].end()] if m else ""


def gate_verdict(half, full, n=GATE_RANGES, line=GATE_LINE):
    """The mean over ranges 1..n of (float16 - float32) train loss against the line: PASS at or below it (1e-12), STOP
    above it or when a loss is not finite. None while either side lacks a range."""
    ks = range(1, n + 1)
    if any(k not in half or k not in full for k in ks):
        return None
    gaps = [half[k] - full[k] for k in ks]
    g = sum(gaps) / n
    return dict(verdict="PASS" if math.isfinite(g) and g <= line + 1e-12 else "STOP", mean_gap=g, line=line, ranges=n,
                gaps=gaps)


def gate32_identity(rid, ref, files):
    """The float32 run is the real run without the float16 moments: Task 313's identity but for CHANGED + FAST32, on the
    AV file."""
    b = ref["run_identity"]
    bad = [k for k in sorted(set(rid) | set(b)) if k not in (*CHANGED, *FAST32) and rid.get(k) != b.get(k)]
    bad += [k for k, v in FAST32.items() if rid.get(k) != v]
    if rid.get("psv_chunks") != t299.specs(files) or chunk_rows(rid.get("chunks") or []) != want_chunks(files):
        bad.append("chunks")
    return bad


def gate_updates():
    """The updates of ranges 1..GATE_RANGES (24: 374,712)."""
    return sum(-(-(hi - lo) // 1024) for lo, hi in ranges()[:GATE_RANGES])


def gate32(repo, data, logs, py):
    """The float32 run up to the end of range 24: the trainer in its own directory, stopped (its own stop file) once the
    24th range is logged, its checkpoint's run identity checked, the 24 losses fixed in gate32.json. The task's STOP
    pauses it too (exit 75); the same command goes on from its checkpoint."""
    rec, log, d = data / G32_REC, logs / G32_LOG, data / G32
    if rec.exists():
        print("T334_GATE32_DONE (already)", flush=True)
        return 0
    check_code(repo, data)
    files = mark_data(data)
    disk_check(data)
    read = lambda: log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""  # noqa: E731
    import torch                                           # noqa: PLC0415
    ck = d / "model/train_state.pt"
    state = lambda: torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else {}  # noqa: E731
    if state().get("updates", 0) < gate_updates():         # else: a crash after the clean stop, only the record is left
        stop_present(data, "gate32")
        d.mkdir(parents=True, exist_ok=True)
        own = d / "STOP"
        own.unlink(missing_ok=True)
        cmd = [py, "-m", "trainer.train_nnue", "--out", str(d / "model"),
               *(str(x) for x in base_args(data, repo, files, half=False))]
        n0 = len(read())                                   # this start's lines only: a resume trains range 24 again
        with open(log, "a", encoding="utf-8") as f:
            pr = subprocess.Popen(cmd, cwd=repo, env=dict(os.environ, PYTHONPATH=str(repo)), stdout=f,
                                  stderr=subprocess.STDOUT)
        while pr.poll() is None:
            if GATE_RANGES in range_losses(read()[n0:]) or (data / STOP_FILE).exists():
                own.touch()
            time.sleep(2)
        if pr.returncode != 75:                            # the trainer's own exit code of a saved pause
            raise RuntimeError(f"T334_GATE32_FAILED rc={pr.returncode} ({log})")
        if state().get("updates", 0) < gate_updates():
            if (data / STOP_FILE).exists():
                print("T334_GATE32_PAUSED", flush=True)
                return 75
            raise RuntimeError(f"T334_GATE32_FAILED stopped before range {GATE_RANGES} ended ({log})")
    if len(range_losses(read())) != GATE_RANGES:
        raise RuntimeError(f"T334_GATE32_FAILED the log lacks a range's loss ({log})")
    st = state()
    bad = gate32_identity(st["run_identity"], t258.history(data, REF_BASE), files) + fresh_problem(st)
    if bad:
        raise RuntimeError(f"T334_GATE32_IDENTITY {bad[:5]}")
    x = range_losses(read())
    tmp = rec.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(losses=[x[k] for k in range(1, GATE_RANGES + 1)], log=str(log),
                                   at=time.strftime("%F %T")), indent=1), encoding="utf-8")
    os.link(tmp, rec)
    os.unlink(tmp)
    print(f"T334_GATE32_DONE {time.strftime('%F %T')}", flush=True)
    return 0


def gate(data, logs):
    """By the watcher once in each start that logs range 24 (a start resumed from before it trains it again), and by
    train at the end: the verdict from the two logs, written to gate.json.
    Only the word is printed. Returns the verdict."""
    out = data / GATE_REC
    x = json.loads((data / G32_REC).read_text(encoding="utf-8"))["losses"]
    log = logs / f"{NAME}.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    v = gate_verdict(range_losses(upto_last_gate_range(text)),
                     {k + 1: y for k, y in enumerate(x)})
    if v is None:
        raise RuntimeError("T334_GATE_NOT_READY 24 ranges are not there yet")
    if out.exists():
        if json.loads(out.read_text(encoding="utf-8"))["verdict"] != v["verdict"]:
            raise RuntimeError(f"T334_GATE_CHANGED {out} says otherwise than the logs")
        return v["verdict"]
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(**v, at=time.strftime("%F %T")), indent=1), encoding="utf-8")
    os.replace(tmp, out)
    print(f"T334_GATE {v['verdict']} {time.strftime('%F %T')}", flush=True)
    return v["verdict"]


def not_stopped_for_good(data, logs):
    """No start goes on after the gate said STOP or a clipped / NaN moment was logged (report section 4)."""
    p, log = data / GATE_REC, logs / f"{NAME}.log"
    if p.exists() and json.loads(p.read_text(encoding="utf-8"))["verdict"] != "PASS":
        raise RuntimeError("T334_GATE_STOPPED the gate said STOP: not trained further (report to the maintainer)")
    if log.exists() and any(map(clip_bad, clip_points(log.read_text(encoding="utf-8", errors="replace")).values())):
        raise RuntimeError("T334_CLIPPED a clipped or NaN moment was logged: not trained further (report)")


def fresh_problem(mine):
    """The validation loss before the first update is the fresh seeded model's: Task 313's (no weights were loaded and
    the seed is the recipe's)."""
    v = mine.get("init_val_loss")
    if not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v - FRESH_VAL) > FRESH_TOL:
        return [f"init_val_loss {v} is not the fresh model's {FRESH_VAL} (+-{FRESH_TOL})"]
    return []


def disk_check(data):
    """Before the training: at least FREE_GB on the data root's disk (the SSD: models, checkpoints, eval_dirs; the row
    file is on another disk through a link)."""
    free = shutil.disk_usage(data).free / 1e9
    if free < FREE_GB and not exported_ok(data, NAME):
        stop(f"T334_DISK_LOW free={free:.1f} GB < {FREE_GB} GB on the data root's disk ({NAME} not started)")
    return free


def check_base(data, logs, files):
    mine = t258.history(data, NAME)
    text = (logs / f"{NAME}.log").read_text(encoding="utf-8", errors="replace")
    bad = check_base_h(mine, t258.history(data, REF_BASE), files, t258.history(data, REF_HALF)) + \
        fresh_problem(mine) + clip_problem(text) + blocks_problem(mine, text, data / BLOCKS, rec_of(data)["blocks"]["sha256"])
    if bad:
        raise RuntimeError(f"{NAME} is not {REF_BASE}'s recipe on the AV rows with the fast options: {bad}")
    print(f"T334_FRESH init_val_loss={mine['init_val_loss']:.12f}", flush=True)


def check_losses(logs, data):
    h, ref = t272.first_chunk_loss(logs, NAME), t272.first_chunk_loss(logs, REF_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 313's first range loss {ref} is not the recorded {REF_FIRST}")
    lim = first_limit(data)
    ok = math.isfinite(h) and h < lim
    print(f"T334_DIVERGENCE_CHECK first={h:.6f} ref_first={ref:.6f} limit={lim:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = (t258.history(data, n)["history"][-1]["val_loss"] for n in (NAME, REF_BASE))
    print(f"T334_VAL_DESCRIBED val={vb:.6f} t313={vr:.6f} (a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T334_LOSS_STOP: stop before the export and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the export: no non-finite loss anywhere in the log and no stop file."""
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T334_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T334_STOP_PRESENT {data / STOP_FILE}: not going on")
    print(f"T334_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """Task 313's export (as t332): export_sfnn.py export into a fresh directory and its gate, then an atomic move to
    eval_dirs/<name> and the stamp in work/task334/exports.json."""
    if exported_ok(data, name):
        return
    model, tmp = data / "models" / name, data / WORK / f"export_{name}"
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
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    stamps[name] = want
    p.with_suffix(".tmp").write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    os.replace(p.with_suffix(".tmp"), p)
    print(f"T334_EXPORTED {name} sha256={want}", flush=True)


def stop_present(data, what):
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T334_STOP_PRESENT {data / STOP_FILE}: {what} not started")


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    disk_check(data)
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / NAME
    if not (data / G32_REC).exists():
        raise RuntimeError("T334_ORDER gate32 comes first")
    not_stopped_for_good(data, logs)
    if not t247.trained(out):
        check_code(repo, data)
        stop_present(data, NAME)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files), NAME)
        print(f"T334_BASE_TRAINED {NAME} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    not_stopped_for_good(data, logs)
    if gate(data, logs) != "PASS":
        raise RuntimeError("T334_GATE_STOPPED the gate said STOP: not exported (report to the maintainer)")
    t272.check_finite(data, NAME)
    check_base(data, logs, files)
    check_losses(logs, data)
    check_code(repo, data)
    if not exported_ok(data, NAME):
        stage_gate(logs, data, NAME)
    export(repo, data, logs, py, env, NAME)
    mark_data(data)                                   # the data's identity and the code once more after the export
    check_code(repo, data)
    f = data / DONE
    if not f.exists():                                # the judge's start needs this mark (t334_judge.py)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({NAME: json.loads((data / EXPORTS).read_text(encoding="utf-8"))[NAME]}, indent=1) +
                       "\n", encoding="utf-8")
        os.replace(tmp, f)
    print(f"T334_TRAIN_DONE {NAME} {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    """Its inner calls' T334_ lines go to a buffer, so that the run log holds only the real run's lines."""
    import contextlib
    import io
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        _selftest(repo, data)
    print(f"T334_SELFTEST ok (updates {UPDATES}; {time.time() - t0:.1f} s)", flush=True)


def expect(fn, word):
    try:
        fn()
    except (SystemExit, RuntimeError) as e:
        assert word in str(e), (word, str(e))
        return
    raise AssertionError(f"no stop with {word}")


def _selftest(repo, data):
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    import t313_sfnn_full as t313                     # read only, for these comparisons (not loaded by train)
    ref = t258.history(data, REF_BASE)
    fk = [(Path("/x/av_full.bin"), ROWS, "a" * 64)]
    a = [str(x) for x in base_args(data, repo, fk)]
    b13 = [str(x).replace("work/task313/STOP", STOP_FILE) for x in t313.base_args(data, repo, fk)]
    cut = b13.index("--stop-file")
    # Task 313's base command with the fast options, the float16 moments and the block list before the stop file;
    # gate32's: the same without the float16 moments and with its own stop file; nothing else
    assert a == [*b13[:cut], *FAST_ARGS, *HALF_ARGS, "--psv-block-stamps", str(data / BLOCKS), *b13[cut:]], \
        [x for x in a if x not in b13]
    a32 = [str(x) for x in base_args(data, repo, fk, half=False)]
    i, j = a.index("--ft-state-half"), a.index("--stop-file") + 1
    assert a32 == [*a[:i], *a[i + len(HALF_ARGS):j], str(data / G32 / "STOP"), *a[j + 1:]]
    # the float16 options are Task 324's stage (c)'s
    import t324_b1 as b1
    h = b1.trainer_args("h", Path("/s"))
    assert h[h.index("--ft-state-half"):][:5] == HALF_ARGS and h[h.index("--lr") + 1] == "6e-5"
    assert [x for x in FAST_ARGS if x not in h] == []
    del sys.modules["t324_b1"]
    assert a[a.index("--epochs") + 1] == "8" and a[a.index("--lr") + 1] == "6e-5" and \
        a[a.index("--lr-min-frac") + 1] == "0.01" and a[a.index("--seed") + 1] == str(SEED)
    for k in ("--epochs", "--lr", "--lr-min-frac", "--psv-chunks", "--seed", "--lr-schedule", "--stop-file",
              "--psv-block-stamps"):
        assert a.count(k) == 1, k
    for k in ("--init-weights", "--lr-warmup-updates", "--max-steps", "--wdl-weight"):
        assert k not in a, k
    for k in ("--fused-ft", "--lazy-ft-adam", "--checkpoint-on-timer", "--chunk-ahead", "--resume", "--halfka-hm"):
        assert k in a, k
    rr = ranges()
    assert a[a.index("--psv-chunks") + 1] == ",".join(f"/x/av_full.bin:{lo}:{hi}" for lo, hi in rr)
    # the real record of the adopted eval: the same ranges of its own file
    assert [(c["lo"], c["hi"]) for c in ref["run_identity"]["chunks"]] == rr
    assert planned_updates(fk) == UPDATES == t290.planned_updates(ROWS, EPOCHS) == ref["updates"]
    assert PER_EPOCH * EPOCHS == UPDATES and ref["run_identity"]["seed"] == SEED
    assert abs(learning_rate("wsd", UPDATES, UPDATES, 6e-5, 0, 1.0, 0.01) - 6e-7) < 1e-15
    assert rr[0][0] == 0 and rr[-1][1] == ROWS and all(rr[i][1] == rr[i + 1][0] for i in range(len(rr) - 1))
    # identity: Task 313's record with the file and the fast keys changed passes; any other key fails
    good = json.loads(json.dumps(ref))
    ch = [dict(source=dict(path=p, sha256=x, size=z), lo=lo, hi=hi) for p, lo, hi, x, z in want_chunks(fk)]
    good["run_identity"].update(FAST, out="o", psv_chunks=t299.specs(fk), chunks=ch)
    good["chunks"] = ch
    refh = t258.history(data, REF_HALF)
    assert check_base_h(good, ref, fk, refh) == [], check_base_h(good, ref, fk, refh)
    other = json.loads(json.dumps(refh))
    other["run_identity"]["ft_half_scales"] = "28,39"       # not the float16 moments of the net compared with
    assert check_base_h(good, ref, fk, other) == ["task324: ft_half_scales"]
    assert fresh_problem(good) == []
    for key, val, want in (("lr", 1.0, "lr"), ("ft_warps", "4,4,4,4", "ft_warps"), ("sfnn", False, "sfnn"),
                           ("seed", 20260626, "seed"), ("lr_min_frac", 0.02, "lr_min_frac"),
                           ("init_weights", "/x.pt", "init_weights"), ("epochs", 7, "epochs")):
        bad = json.loads(json.dumps(good))
        bad["run_identity"][key] = val
        assert any(x.startswith(want) for x in check_base_h(bad, ref, fk)), key
    bad = json.loads(json.dumps(good))
    del bad["run_identity"]["sfnn_fused_tail"]
    assert "sfnn_fused_tail=None (ref None)" in check_base_h(bad, ref, fk)
    bad = json.loads(json.dumps(good))
    del bad["run_identity"]["ft_state_half"]               # float32 moments would show here
    assert "ft_state_half=None (ref None)" in check_base_h(bad, ref, fk)
    bad = json.loads(json.dumps(good))
    bad["batch_size"] = 2048
    assert "top batch_size" in check_base_h(bad, ref, fk)
    bad = json.loads(json.dumps(good))
    bad["history"][7]["chunks"][-1]["rows"] = 1
    assert check_base_h(bad, ref, fk) == ["epoch 8: ranges, order or updates"]
    bad = json.loads(json.dumps(good))
    bad["run_identity"]["chunks"][3]["hi"] += 1
    assert sum(x.startswith("chunks") for x in check_base_h(bad, ref, fk)) == 2
    assert check_base_h(json.loads(json.dumps(ref)), ref, fk) != []        # the adopted eval's own record is not it
    for v in (None, float("nan"), 0.0160904, FRESH_VAL + 2e-9):
        assert fresh_problem(dict(good, init_val_loss=v)) != [], v
    assert abs(ref["init_val_loss"] - FRESH_VAL) < 1e-15
    r32 = {k: v for k, v in good["run_identity"].items() if k not in ("ft_state_half", "ft_half_scales")}
    assert gate32_identity(r32, ref, fk) == [] and gate32_identity(good["run_identity"], ref, fk) == \
        ["ft_half_scales", "ft_state_half"] and gate32_identity(dict(r32, seed=1), ref, fk) == ["seed"]
    # the clip points: all there and clean; a clipped, NaN or missing point fails, also when a resume wrote it again
    cl = lambda n, **k: f"FT_HALF_CLIP updates={n} " + " ".join(f"{a_}={b_}" for a_, b_ in dict(  # noqa: E731
        m_at_max=0, m_nan=0, m_max=4.5e-05, v_at_max=0, v_nan=0, v_max=9.6e-09, **k).items())
    pts = [cl(n) for n in (1000, 2000, 3000)]
    assert clip_problem("\n".join([*pts, pts[2]]), 3456) == []
    for k_ in range(20, len(pts[1])):                       # a line cut anywhere by a crash, then written again
        assert clip_problem("\n".join([pts[0], pts[1][:k_], pts[1], pts[2]]), 3456) == [], pts[1][:k_]
        assert clip_points(pts[1][:k_] + "psv_source x y\n" + pts[0]).keys() == {1000}
    assert clip_problem("\n".join([pts[0], pts[1][:60], pts[2]]), 3456)
    assert gate_updates() == 374_712
    for t in (pts[:2], [*pts, cl(4000)], [pts[0], cl(2000).replace("v_at_max=0", "v_at_max=3"), pts[1], pts[2]],
              [pts[0], pts[1], cl(3000).replace("m_nan=0", "m_nan=1")]):
        assert clip_problem("\n".join(t), 3456), t
    real_c = data / "work/task324/c/train.log"              # the real log of Task 324's epochs 2-8
    if real_c.exists():
        c_ = clip_points(real_c.read_text(encoding="utf-8", errors="replace"))
        assert set(c_) == set(range(3_123_000, UPDATES + 1, 1000)) and not any(map(clip_bad, c_.values()))
    # the gate: the mean of 24 gaps against Task 324's line; not ready without a range; a NaN stops
    f32 = {k: 0.03 for k in range(1, 25)}
    up = lambda g_: {k: v + g_ for k, v in f32.items()}  # noqa: E731
    assert gate_verdict(up(1.64e-4), f32)["verdict"] == "PASS" and gate_verdict(up(1.65e-4), f32)["verdict"] == "STOP"
    assert gate_verdict(up(-1e-3), f32)["verdict"] == "PASS" and gate_verdict({**f32, 7: float("nan")}, f32)["verdict"] == "STOP"
    assert gate_verdict({k: v for k, v in f32.items() if k != 24}, f32) is None
    ga = json.loads((data / "work/task324/t324_stage_a.json").read_text(encoding="utf-8"))
    assert abs(ga["gate_line_train"] - GATE_LINE) < 1e-7
    la = {n: range_losses((data / f"work/task324/{n}.log").read_text(encoding="utf-8", errors="replace"))
          for n in ("j1", "h1")}                            # the real logs of stage (a)
    v = gate_verdict(la["h1"], la["j1"])
    assert v["verdict"] == "PASS" and abs(v["mean_gap"] - (6.09e-5 - 1.092e-4)) < 2e-7, v["mean_gap"]
    # the block list: named in history.json and at every start; every training range checked
    bl, sh = Path("/y/b.json"), "b" * 64
    head = ["psv_chunks order=fixed rows=[1]", f"psv_source /x/av_full.bin check=per-range blocks list={bl} list_sha256={sh}",
            "psv_source /x/val.bin check=whole file at start", "psv_compact rows=200000"]
    ok = [f"psv_compact rows=5 psv_blocks_ok chunk-{c} rows=[{5 * c},{5 * c + 5}) blocks=1" for c in range(3)]
    ep = {(e, c): f"epoch={e} chunk={c + 1}/3 rows=5 train_loss=0.03" for e in (1, 2) for c in range(3)}
    e1 = [ok[0], ok[1], ep[1, 0], ok[2], ep[1, 1], ok[0], ep[1, 2]]              # read ahead, as the trainer logs it
    e2 = [ok[1], ep[2, 0], ok[2], ep[2, 1], ep[2, 2]]
    hb = dict(psv_block_stamps=[dict(stamps=str(bl), stamps_sha256=sh)])
    w3 = dict(want=[(0, 5), (5, 10), (10, 15)], epochs=2)
    whole = [*head, *e1, *e2]
    resumed = [*head, *e1, *e2[:3], *head, ok[1], ok[2], ep[2, 1], ep[2, 2]]     # stopped inside epoch 2's second range
    for t in (whole, resumed):
        assert blocks_problem(hb, "\n".join(t), bl, sh, **w3) == [], blocks_problem(hb, "\n".join(t), bl, sh, **w3)
    assert blocks_problem({}, "\n".join(whole), bl, sh, **w3) == ["history.json's psv_block_stamps"]
    lost = [*head, *e1, *e2[:3], *head, ok[1], ep[2, 1], ep[2, 2]]               # range 3's record lost, seen before the stop
    lost2 = [*head, *e1, ok[1], ep[2, 0], *head, ok[1], ok[1], ep[2, 1], ep[2, 2]]    # ... behind a repeat (code r2)
    for t in (lost, lost2, [*whole, head[3]], [x.replace(sh, "c" * 64) for x in whole], [whole[0], *whole[2:]],
              whole[:-1], whole[:4], [x for x in whole if x != ok[2]], [*whole, "block 3 differs from the block list"],
              [*whole, ok[0].replace("[0,5)", "[0,4)")], []):
        assert blocks_problem(hb, "\n".join(t), bl, sh, **w3), t
    # the real log of a short run with a block list (12/14, 4 ranges trained of 200, 6 decoded): only the count of the
    # trained ranges is short; without the check lines each trained range is named
    real = data / "work/psv_blocks/speed/blocks.log"
    if real.exists():
        text = real.read_text(encoding="utf-8", errors="replace")
        lsha = re.search(r"list_sha256=([0-9a-f]{64})", text)[1]
        hr = dict(psv_block_stamps=[dict(stamps=str(bl), stamps_sha256=lsha)])
        got = blocks_problem(hr, text, bl, lsha, epochs=1)
        assert got == ["4 epoch x range lines in the log, want 200"], got
        cut_ = "\n".join(x for x in text.splitlines() if "psv_blocks_ok" not in x)
        assert "4 block checks" in blocks_problem(hr, cut_, bl, lsha, epochs=1)[0]
    del sys.modules["t313_sfnn_full"]
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), REF_BASE) - REF_FIRST) < 1e-9
    t313rec = json.loads((data / "work/task313/data/dk_full.json").read_text(encoding="utf-8"))
    assert t313rec["file"]["first_range_var"] == REF_FIRST_VAR and t313rec["file"]["rows"] == ROWS
    m = make_t334()
    assert m.ROWS == ROWS and m.TIES["dk_full"] == t313rec["file"]["sha256"]
    assert (m.OUT_DIR / m.OUT, m.RECORD, m.BLOCKS) == tuple(m.DATA / x for x in (DATA_FILE, DATA_REC, BLOCKS))
    # the record fixed at the start, the line, the stamp (made-up record; sparse file)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / DATA_FILE).parent.mkdir(parents=True)
        with open(td / DATA_FILE, "wb") as f:
            f.truncate(ROWS * 40)
        (td / BLOCKS).write_text(json.dumps(dict(format=m.pbs.FORMAT, sha256="a" * 64, size=ROWS * 40,
                                                 file=str((td / DATA_FILE).resolve()))))
        rec = dict(rule=dict(k=1.75, mate_cp=30000, mod=8, residues=list(range(8)), scale=600.0, clamp=30000),
                   ties=dict(m.TIES), residue_rows=list(m.TOTALS), code=m.own_code(),
                   file=dict(file=str(td / DATA_FILE), rows=ROWS, sha256="a" * 64, first_range_var=0.082),
                   blocks=dict(file=str(td / BLOCKS), sha256=sha256(td / BLOCKS)))
        expect(lambda: mark_data(td, create=True), "has not finished")
        (td / DATA_REC).write_text(json.dumps(rec))
        for fn in (lambda: rec_pin(td), lambda: mark_data(td), lambda: first_limit(td)):   # only `start` fixes it
            expect(fn, "data_rec_sha.json is missing")
        assert mark_data(td, create=True) == [(td / DATA_FILE, ROWS, "a" * 64)] == mark_data(td)
        assert abs(first_limit(td) - DIVERGED * REF_FIRST * 0.082 / REF_FIRST_VAR) < 1e-15
        os.utime(td / DATA_FILE, (1, 1))                                   # another mtime: not the start's file
        expect(lambda: mark_data(td), "is not the one of the start")
        (td / STAMP).unlink()
        expect(lambda: mark_data(td), "data_stamp.json is missing")
        (td / DATA_REC).write_text(json.dumps(dict(rec, ties=dict(m.TIES, av_r0="0" * 64))))
        expect(lambda: mark_data(td), "changed since it was fixed")
        (td / REC_PIN).unlink()
        expect(lambda: mark_data(td, create=True), "not as registered")
        # stage_gate, the stop file, the disk guard
        (td / "logs").mkdir()
        log = td / "logs" / "x.log"
        log.write_text("epoch=1 chunk=1/2 rows=1 train_loss=0.03\n", encoding="utf-8")
        stage_gate(td / "logs", td, "x")
        log.write_text("chunk_validation chunk=2 val_loss=nan\n", encoding="utf-8")
        expect(lambda: stage_gate(td / "logs", td, "x"), "NONFINITE")
        log.write_text("ok\n", encoding="utf-8")
        # the gate's record: made once from the logs; STOP and a clipped moment end the run for good
        (td / G32_REC).write_text(json.dumps(dict(losses=[0.03] * 24)))
        lg = td / "logs" / f"{NAME}.log"
        expect(lambda: gate(td, td / "logs"), "T334_GATE_NOT_READY")
        lines24 = "".join(f"epoch=1 chunk={k}/200 rows=1 train_loss=0.0301\n" for k in range(1, 25))
        lg.write_text(lines24, encoding="utf-8")
        assert gate(td, td / "logs") == "PASS" == gate(td, td / "logs")
        not_stopped_for_good(td, td / "logs")
        half_again = "".join(f"epoch=1 chunk={k}/200 rows=1 train_loss=0.05\n" for k in range(10, 15))
        lg.write_text(lines24 + half_again, encoding="utf-8")     # a resume in the middle of training them again
        assert gate(td, td / "logs") == "PASS"
        lg.write_text(lines24 + half_again + lines24[lines24.index("epoch=1 chunk=15/"):], encoding="utf-8")
        expect(lambda: gate(td, td / "logs"), "T334_GATE_CHANGED")   # ... and once range 24 is there again
        lg.write_text(lines24.replace("0.0301", "0.0302"), encoding="utf-8")
        expect(lambda: gate(td, td / "logs"), "T334_GATE_CHANGED")
        (td / GATE_REC).unlink()
        assert gate(td, td / "logs") == "STOP"
        expect(lambda: not_stopped_for_good(td, td / "logs"), "T334_GATE_STOPPED")
        (td / GATE_REC).unlink()
        lg.write_text(cl(1000).replace("m_at_max=0", "m_at_max=1") + "\n" + cl(1000) + "\n", encoding="utf-8")
        expect(lambda: not_stopped_for_good(td, td / "logs"), "T334_CLIPPED")
        (td / STOP_FILE).touch()
        expect(lambda: stage_gate(td / "logs", td, "x"), "STOP_PRESENT")
        expect(lambda: stop_present(td, "x"), "T334_STOP_PRESENT")
        real = shutil.disk_usage
        try:
            shutil.disk_usage = lambda p: real(p)._replace(free=int(11.9e9))
            expect(lambda: disk_check(td), "T334_DISK_LOW free=11.9")
            shutil.disk_usage = lambda p: real(p)._replace(free=int(12.1e9))
            assert disk_check(td) > 12
        finally:
            shutil.disk_usage = real
    cf = code_files(repo)
    for k in ("experiments/avg_teacher/t334_avg_full.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py",
              "trainer/sfnn_tail.py", "trainer/ft_fused.py", "trainer/psv_block_stamp.py",
              "experiments/net_shape/export_sfnn.py", "experiments/avg_teacher/t334_run.sh",
              "experiments/avg_teacher/make_t334.py"):
        assert k in cf, k


def main():
    a = sys.argv[1:]
    repo = Path(HERE).parents[1]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if a == ["selftest"]:
        selftest(repo, data)
    elif a == ["start"]:
        mark_code(repo, data)
        mark_data(data, create=True)
    elif a == ["gate32"]:
        sys.exit(gate32(repo, data, logs, py))
    elif a == ["gate"]:
        sys.exit(0 if gate(data, logs) == "PASS" else 9)
    elif a == ["train"]:
        train(repo, data, logs, py)
    elif a == ["trained"]:
        sys.exit(0 if exported_ok(data, NAME) else 1)
    elif a == ["name"]:
        print(NAME)
    elif a == ["limit"]:
        print(f"{first_limit(data):.9f}")
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
