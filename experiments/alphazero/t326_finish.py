#!/usr/bin/env python3
"""Task 326 (reports/task326_finish1536_retune.md): the finish of the adopted eval's base made once again, "plan A" of
docs/finishing_1536_plan_draft_2026-12-11.md: F204's rows, row order, row mask and 30% result premix kept, only the
VALUE of every row replaced by DL Suisho 15b's (relabelled here, the base's scale: score / 1.75, mates kept), and the
learning rate decayed linearly from 1e-5 to 1e-7 over every update (Task 213 FDd's form), from the adopted eval's base
(models/task313_base_dk15b-full-sfnn1536-e8/nnue_final.pt). Two finish seeds, commands fixed here (s1 = 20260625,
F204's own, s2 = 20261326): `train` trains s1 only; `train s2` only after the s1 verdict's `next` is GO_SEED2 (the judge,
t326_judge.py, plays s1 first and s2 only on that rule). TRAINING ONLY here.

Steps (each resumable; `train` runs them in order, a step already done is checked and skipped):
  inputs   F204's 17,515,124 rows (Task 204's self-play cache, then the public validation cache; F204.json's order) as
           40-byte PackedSfenValue rows (score 0): each cache row is decoded to its position (trainer/kp.py
           canonical_shared_row_to_sfen) and checked to encode back to the same 77 columns, and the packed sfen read
           back gives the same board. Blocks of BLOCK rows (block files with their sha256), then one file and its
           record (rows, sha256). CPU only (the caller pins 4 CPUs; Pool of 4).
  relabel  experiments/new_positions/relabel_s1d.py `run` (NOT changed; its sha256 is pinned below) on that file:
           home GPU, TensorRT fp16, its own agree check (the first 5,000,000 rows through the torch fp16 path too:
           mean |diff| <= 20, top-1 move the same >= 97%), check_mae 5..12 every part, bytes outside the score equal
           to the input; then its `verify`.
  labels   the relabelled scores in row order -> make_dk.scaled (rint(s / 1.75), |s| >= 30000 kept: the base's rule)
           -> the self-play part premixed with its game results exactly as Task 205 did (t172_build.premix, 30%),
           the public part as it is (as F204: no premix there) -> two .npy files and the manifest F326.json (F204.json
           with only the two label files and their stamps replaced), loaded once by the trainer's Manifest class.
  train    s1 (or `train s2`): Task 313's finish command (t313_sfnn_full.fin_args) with --manifest F326.json, --seed,
           the stop file replaced and + --lr-schedule wsd --lr-decay-frac 1 --lr-min-frac 0.01; checks after each
           (run_identity = Task 313's finish's but for the allowed keys; 33,226 planned = done updates; finite losses;
           no non-finite loss in the log); then export_sfnn.py export + gate (as Task 313's export, into this task's
           work directory and eval_dirs/<name>, stamp in work/task326/exports.json).

The stop file work/task326/STOP stops before the next block / step / arm (the trainer: at its next checkpoint, it
exits 75; the same command resumes). During the relabel, <work>/relabel/STOP stops it between parts (relabel_s1d's).

    python t326_finish.py start      once: the code stamp (needs everything committed)
    python t326_finish.py inputs | relabel | labels | train [s2]
    python t326_finish.py status     what is done (no values)
    python t326_finish.py names
    python t326_finish.py selftest   CPU, about a minute: commands, decode round trip on real cache rows, labels rule
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = Path(HERE).parents[1]
sys.path.insert(0, HERE)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import t172_build  # noqa: E402  (premix: Task 205's 30% result premix; never modified)
import t219_wide as w  # noqa: E402  (run_train)
import t247_factorial as t247  # noqa: E402  (trained)
import t258_data4x as t258  # noqa: E402  (history)
import t272_lr_half as t272  # noqa: E402  (check_finite)
import t313_sfnn_full as t313  # noqa: E402  (fin_args, ENGINE, FIN, IDENTITY; never modified)

TAG = "task326"
WORK = "work/task326"
BASE = t313.BASE                                            # task313_base_dk15b-full-sfnn1536-e8 (the adopted eval)
BASE_W_SHA = "364d82e4d9fecbf0922d9b7ff03840b32b3768dc5c644ea175f84beadefb9ecf"   # its nnue_final.pt (Task 323 §1)
REF_FIN = t313.FIN                                          # task313_fin_dk15b-full-sfnn1536-e8 (F204 on the base)
F204 = "work/task205/F204.json"
F204_SHA = "d3072607e19d99283443580fb2fa5e35bdad4ad7c0c9b854b9b1505f3e635f70"   # = REF_FIN's run_identity manifest_sha256
ROWS = 17_515_124                                           # F204's rows (10,274,451 self-play + 7,240,673 public)
B_ROWS = 10_274_451
UPDATES = 33_226                                            # 2 epochs x ceil(17,011,666 kept rows / 1024)
ARMS = {"s1": (f"{TAG}_fin_sp204dk-lrdecay", 20260625),     # F204's own seed
        "s2": (f"{TAG}_fin_sp204dk-lrdecay-seed2", 20261326)}
LR_ARGS = ["--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"]   # Task 213 FDd: 1e-5 -> 1e-7
ALLOWED = ("out", "manifest", "manifest_sha256", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "seed")
BLOCK = 250_000
WORKERS = 4
IN_DIR = f"{WORK}/relabel_in"
INPUT = f"{IN_DIR}/f326_in.bin"
INPUT_REC = f"{IN_DIR}/f326_in.json"
RELABEL_OUT = f"{WORK}/relabel"
RELABEL_TOOL = "experiments/new_positions/relabel_s1d.py"
RELABEL_SHA = "0ed97a5379e2d004e1398b8bca42ef48a5d9bb06136c85779df019b3884fe00e"   # relabel_s1d.py as reviewed (3x)
LABEL_B = f"{WORK}/labels/B326_dk_result30.npy"
LABEL_P = f"{WORK}/labels/P326_dk.npy"
MANIFEST = f"{WORK}/F326.json"
LABELS_REC = f"{WORK}/labels/labels.json"
EXPORTS = f"{WORK}/exports.json"
START = f"{WORK}/start_code.json"
STOP_FILE = f"{WORK}/STOP"
CODE = ("experiments/alphazero/t326_finish_run.sh", RELABEL_TOOL, "experiments/teacher_dl/dl15b/relabel_dl15b.py",
        "experiments/teacher_dl/dl15b/trt_speed.py", "experiments/teacher_dl/dl15b/dl15b_speed.py",
        "experiments/teacher_dl/make_dk.py", "experiments/net_shape/export_sfnn.py",
        "experiments/net_shape/export_shapes.py", "scripts/env.sh")
PSV = np.dtype([("sfen", "u1", (32,)), ("score", "<i2"), ("move", "<u2"), ("gamePly", "<u2"), ("game_result", "i1"),
                ("padding", "u1")])


def stop(msg):
    raise SystemExit(f"T326F: {msg}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def stop_requested(data, where):
    if (data / STOP_FILE).exists():
        print(f"T326F_STOPPED at {STOP_FILE}, {where} {time.strftime('%F %T')}", flush=True)
        return True
    return False


def write_once(path, obj):
    """A record written once: a temporary file, then os.link (fails if one appeared meanwhile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.link(tmp, path)
    os.unlink(tmp)


# ---------------------------------------------------------------- code stamp
def code_files(repo):
    """CODE, this script, every .py under trainer/, every .py of this repository loaded as a module now."""
    root = str(Path(repo).resolve()) + os.sep
    out = {str(Path(repo).resolve() / k) for k in CODE} | {str(p.resolve()) for p in (repo / "trainer").rglob("*.py")}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.isabs(f) and os.path.isfile(f) and os.path.realpath(f).startswith(root) and f.endswith(".py"):
            out.add(os.path.realpath(f))
    return sorted(f[len(root):] for f in out)


def mark_code(repo, data):
    f = data / START
    if not f.exists():
        files = code_files(repo)
        git = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout  # noqa: E731
        if git("status", "--porcelain", "--", *files).strip():
            stop("T326F_NOT_COMMITTED watched code is not committed")
        write_once(f, dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                           files={k: sha256(repo / k) for k in files}, engine={t313.ENGINE[0]: t313.ENGINE[1]}))
    check_code(repo, data)


def check_code(repo, data):
    p = data / START
    if not p.exists():
        stop(f"{p} is missing (run `start` first)")
    want = json.loads(p.read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T326F_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / t313.ENGINE[0]) != t313.ENGINE[1]:
        stop("T326F_ENGINE_CHANGED the gate's SFNN 1536 build is not 1a66797f")
    if sha256(repo / RELABEL_TOOL) != RELABEL_SHA:
        stop(f"T326F_RELABEL_TOOL_CHANGED {RELABEL_TOOL} is not the reviewed one")
    return want


# ---------------------------------------------------------------- inputs (CPU)
def f204(data):
    """F204.json (its sha256 = the one Task 313's finish trained on), loaded by the trainer's Manifest class (which
    checks every stamp: caches, compact codes, labels, WDL, mask)."""
    from trainer.multi_cache import Manifest
    p = data / F204
    if sha256(p) != F204_SHA:
        stop(f"T326F_F204_CHANGED {p} is not the manifest Task 313's finish trained on")
    m = Manifest(p)
    if m.rows != ROWS or [x["rows"] for x in m.parts] != [B_ROWS, ROWS - B_ROWS] or "mask" in m.parts[1]:
        stop("T326F_F204_CHANGED rows or parts")
    return m


def sources(m):
    """(cache train_indices path, global offset, rows) of each part, in the manifest's order."""
    return [(str(Path(p["cache"]) / "train_indices.npy"), p["offset"], p["rows"]) for p in m.parts]


def nblocks():
    return (ROWS + BLOCK - 1) // BLOCK


def block_rows(srcs, lo, hi):
    """Global rows [lo, hi) as (path, local lo, local hi) pieces."""
    out = []
    for path, off, n in srcs:
        a, b = max(lo, off), min(hi, off + n)
        if a < b:
            out.append((path, a - off, b - off))
    return out


def decode_rows(arr):
    """77-column canonical-shared rows -> PSV rows (score 0). Each row: the position from its own half
    (kp.canonical_shared_row_to_sfen), encoded back to the same 77 columns, packed, and the packed sfen read back to
    the same board, hands and side to move. Any difference raises (the row is not what the trainer sees)."""
    import cshogi
    from trainer import kp
    out = np.zeros(len(arr), dtype=PSV)
    b2 = cshogi.Board()
    for i in range(len(arr)):
        row = tuple(int(x) for x in arr[i])
        sfen = kp.canonical_shared_row_to_sfen(row)
        b = cshogi.Board(sfen)
        if tuple(kp.canonical_shared_row(b)) != row:
            raise ValueError(f"T326F_DECODE row {i}: the position does not encode back to its row")
        b.to_psfen(out["sfen"][i])
        b2.set_psfen(out["sfen"][i])
        if b2.sfen().split()[:3] != sfen.split()[:3]:
            raise ValueError(f"T326F_DECODE row {i}: the packed sfen reads back as another position")
    return out


def _block_job(args):
    pieces = args
    parts = [decode_rows(np.asarray(np.load(p, mmap_mode="r")[a:b])) for p, a, b in pieces]
    return np.concatenate(parts).tobytes()


def block_ok(d, k, lo, hi):
    j, b = d / f"blk_{k:04d}.json", d / f"blk_{k:04d}.bin"
    try:
        rec = json.loads(j.read_text(encoding="utf-8"))
        return (rec["lo"], rec["hi"]) == (lo, hi) and b.stat().st_size == (hi - lo) * PSV.itemsize and \
            sha256(b) == rec["sha256"]
    except (OSError, ValueError, KeyError):
        return False


def input_ok(data):
    p, r = data / INPUT, data / INPUT_REC
    if not (p.exists() and r.exists()):
        return False
    rec = json.loads(r.read_text(encoding="utf-8"))
    return rec["rows"] == ROWS and p.stat().st_size == ROWS * PSV.itemsize and rec.get("f204_sha256") == F204_SHA


def inputs(repo, data, workers=WORKERS):
    if input_ok(data):
        print(f"T326F_INPUTS_ALREADY rows={ROWS}", flush=True)
        return 0
    m = f204(data)
    srcs = sources(m)
    d = data / IN_DIR / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    for t in d.glob("*.tmp"):
        t.unlink()
    todo = [k for k in range(nblocks()) if not block_ok(d, k, k * BLOCK, min((k + 1) * BLOCK, ROWS))]
    print(f"T326F_INPUTS_START {nblocks() - len(todo)} of {nblocks()} blocks done {time.strftime('%F %T')}", flush=True)
    from multiprocessing import get_context
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        jobs = {}
        it = iter(todo)

        def submit():
            k = next(it, None)
            if k is not None:
                lo, hi = k * BLOCK, min((k + 1) * BLOCK, ROWS)
                jobs[k] = pool.apply_async(_block_job, (block_rows(srcs, lo, hi),))
        for _ in range(workers * 2):
            submit()
        for k in todo:
            if stop_requested(data, f"before block {k}"):
                pool.terminate()
                return 3
            buf = jobs.pop(k).get()
            lo, hi = k * BLOCK, min((k + 1) * BLOCK, ROWS)
            if len(buf) != (hi - lo) * PSV.itemsize:
                stop(f"T326F_DECODE block {k}: {len(buf)} bytes")
            tmp = d / f"blk_{k:04d}.bin.tmp"
            with open(tmp, "wb") as f:
                f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, d / f"blk_{k:04d}.bin")
            jt = d / f"blk_{k:04d}.json.tmp"
            jt.write_text(json.dumps(dict(lo=lo, hi=hi, sha256=hashlib.sha256(buf).hexdigest())), encoding="utf-8")
            os.replace(jt, d / f"blk_{k:04d}.json")
            submit()
            if k % 10 == 0:
                print(f"T326F_BLOCK {k}/{nblocks()} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
    bad = [k for k in range(nblocks()) if not block_ok(d, k, k * BLOCK, min((k + 1) * BLOCK, ROWS))]
    if bad:
        stop(f"T326F_BLOCKS_BAD {bad[:5]} ({len(bad)})")
    out, h = data / INPUT, hashlib.sha256()
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        for k in range(nblocks()):
            buf = (d / f"blk_{k:04d}.bin").read_bytes()
            h.update(buf)
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    if tmp.stat().st_size != ROWS * PSV.itemsize:
        stop("T326F_INPUT_SIZE")
    os.replace(tmp, out)
    r = data / INPUT_REC
    if r.exists():
        r.rename(r.with_name(r.name + f".old-{time.strftime('%Y%m%d-%H%M%S')}"))
    write_once(r, dict(rows=ROWS, sha256=h.hexdigest(), f204_sha256=F204_SHA, block=BLOCK,
                       parts=[dict(cache=p, offset=o, rows=n) for p, o, n in srcs], at=time.strftime("%F %T")))
    print(f"T326F_INPUTS_DONE rows={ROWS} sha256={h.hexdigest()[:12]} {time.strftime('%F %T')}", flush=True)
    return 0


# ---------------------------------------------------------------- relabel (GPU)
def relabel_cmd(data, py, sub):
    a = [py, "-I", str(REPO / RELABEL_TOOL), sub, "--out", str(data / RELABEL_OUT)]
    if sub == "run":
        a += ["--input", str(data / INPUT), "--input-record", str(data / INPUT_REC)]
    return a


def relabel_done(data):
    p = data / RELABEL_OUT / "s1d_done.json"
    run = data / RELABEL_OUT / "run.json"
    if not (p.exists() and run.exists()):
        return False
    r = json.loads(run.read_text(encoding="utf-8"))
    rec = json.loads((data / INPUT_REC).read_text(encoding="utf-8"))
    return r["input_sha256"] == rec["sha256"] and r["input_rows"] == ROWS and r["input"] == str(data / INPUT)


def relabel(repo, data, py):
    if not input_ok(data):
        stop("T326F_NO_INPUT run `inputs` first")
    if not relabel_done(data):
        if stop_requested(data, "before the relabel"):
            return 3
        r = subprocess.run(relabel_cmd(data, py, "run"), cwd=repo)
        if r.returncode != 0:
            print(f"T326F_RELABEL_RC {r.returncode} (3 = stopped at its STOP; the same command resumes)", flush=True)
            return r.returncode
    r = subprocess.run(relabel_cmd(data, py, "verify"), cwd=repo)
    if r.returncode != 0 or not relabel_done(data):
        done = data / RELABEL_OUT / "s1d_done.json"     # Codex r1 mid 2: the next start runs `run` again, which
        if done.exists():                               # rewrites only the parts not whole (relabel_s1d's resume)
            done.rename(done.with_name(f"s1d_done.json.void-{time.strftime('%Y%m%d-%H%M%S')}"))
        stop(f"T326F_RELABEL_VERIFY rc={r.returncode} (the done mark set aside; the same command runs the relabel "
             f"again for the parts that are not whole)")
    print(f"T326F_RELABEL_DONE {time.strftime('%F %T')}", flush=True)
    return 0


# ---------------------------------------------------------------- labels (CPU)
def scaled(s):
    """make_dk.scaled (the base's rule), imported so the bytes are the base's."""
    sys.path.insert(0, str(REPO / "experiments/teacher_dl"))
    import make_dk
    return make_dk.scaled(s)


def relabelled_scores(data):
    run = json.loads((data / RELABEL_OUT / "run.json").read_text(encoding="utf-8"))
    part = run["part"]
    out = np.empty(ROWS, dtype=np.int16)
    k = 0
    while k * part < ROWS:
        lo, hi = k * part, min((k + 1) * part, ROWS)
        pj = json.loads((data / RELABEL_OUT / f"part_{k:04d}.json").read_text(encoding="utf-8"))
        b = data / RELABEL_OUT / f"part_{k:04d}.bin"
        if (pj["src_lo"], pj["src_hi"]) != (lo, hi) or sha256(b) != pj["sha256"]:
            stop(f"T326F_RELABEL_PART part {k} is not its record")
        out[lo:hi] = np.fromfile(b, dtype=PSV)["score"]
        k += 1
    return out


def make_labels(raw, wdl_b):
    """(self-play labels, public labels) from the relabelled scores in F204's row order: the base's scale, then Task
    205's premix on the self-play part only (as F204: the public part is not premixed)."""
    dk = scaled(raw)
    return t172_build.premix(dk[:B_ROWS], wdl_b), dk[B_ROWS:].astype(np.int16)


def save_npy(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def manifest_spec(spec, b_path, p_path, data):
    from trainer.multi_cache import file_stamp
    out = json.loads(json.dumps(spec))
    for part, p in zip(out["parts"], (b_path, p_path)):
        part["labels"] = str(p)
        part["labels_stamp"] = file_stamp(p)
    out["arm"] = "F326"
    out["provenance"] = ("F204's rows, order, mask and 30% self-play result premix; every value DL Suisho 15b's "
                         "(relabel_s1d.py, TensorRT fp16) / 1.75, mates kept (Task 326)")
    out["t326"] = dict(f204_sha256=F204_SHA, input_record=str(data / INPUT_REC), relabel_out=str(data / RELABEL_OUT))
    return out


def labels_done(data):
    return (data / MANIFEST).exists() and (data / LABELS_REC).exists()


def labels(repo, data):
    if labels_done(data):
        from trainer.multi_cache import Manifest
        Manifest(data / MANIFEST)
        print("T326F_LABELS_ALREADY", flush=True)
        return 0
    if not relabel_done(data):
        stop("T326F_NO_RELABEL run `relabel` first")
    m = f204(data)
    raw = relabelled_scores(data)
    wdl_b = np.load(Path(m.parts[0]["cache"]) / "train_wdl.npy")
    lb, lp = make_labels(raw, wdl_b)
    old = np.concatenate([np.load(m.parts[0]["labels"]), np.load(m.parts[1]["labels"])]).astype(np.float64)
    new = np.concatenate([lb, lp]).astype(np.float64)
    keep = m.vector("mask")
    kb = np.zeros_like(keep)
    kb[:len(lb)] = keep[:len(lb)]                      # the self-play part only (report section 1; Codex r1 low 2)
    desc = dict(corr_with_f204=float(np.corrcoef(old[keep], new[keep])[0, 1]), mean_f204=float(old[keep].mean()),
                mean_new=float(new[keep].mean()), sd_f204=float(old[keep].std()), sd_new=float(new[keep].std()),
                selfplay_corr_with_f204=float(np.corrcoef(old[kb], new[kb])[0, 1]),
                selfplay_mean_diff=float(new[kb].mean() - old[kb].mean()),
                mates=int((np.abs(scaled(raw)) >= 30000).sum()), raw_abs_ge_32000=int((np.abs(raw) >= 32000).sum()))
    for p, a in ((data / LABEL_B, lb), (data / LABEL_P, lp)):
        save_npy(p, a)
    spec = manifest_spec(json.loads((data / F204).read_text(encoding="utf-8")), data / LABEL_B, data / LABEL_P, data)
    mp = data / MANIFEST
    if mp.exists():
        mp.rename(mp.with_name(mp.name + f".old-{time.strftime('%Y%m%d-%H%M%S')}"))
    write_once(mp, spec)
    from trainer.multi_cache import Manifest
    m2 = Manifest(mp)
    if m2.rows != ROWS or not np.array_equal(m2.vector("mask"), keep):
        stop("T326F_MANIFEST the new manifest is not F204's rows and mask")
    write_once(data / LABELS_REC, dict(manifest_sha256=sha256(mp), b=sha256(data / LABEL_B), p=sha256(data / LABEL_P),
                                       described=desc, at=time.strftime("%F %T")))
    print(f"T326F_LABELS_DONE manifest_sha256={sha256(mp)[:12]} described={json.dumps(desc)}", flush=True)
    return 0


# ---------------------------------------------------------------- train and export (GPU, then CPU)
def fin_args(data, arm):
    """Task 313's finish command with the manifest, the seed and the stop file replaced, + the LR decay."""
    a = list(t313.fin_args(data))
    a[a.index("--manifest") + 1] = data / MANIFEST
    a[a.index("--seed") + 1] = str(ARMS[arm][1])
    a[a.index("--stop-file") + 1] = data / STOP_FILE
    return [*a, *LR_ARGS]


def identity_problems(mine, ref, arm, data):
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ALLOWED and a.get(k) != b.get(k)]
    want = dict(manifest=str(data / MANIFEST), lr_schedule="wsd", lr_decay_frac=1.0, lr_warmup_updates=0,
                seed=ARMS[arm][1], init_weights=str(data / "models" / BASE / "nnue_final.pt"), lr=1e-05,
                lr_min_frac=0.01, epochs=2)
    bad += [f"{k}={a.get(k)}" for k, v in want.items() if a.get(k) != v]
    if not (data / MANIFEST).exists() or a.get("manifest_sha256") != sha256(data / MANIFEST):
        bad.append("manifest_sha256")
    for k in ("n_train", "updates", "epochs", "batch_size"):
        if mine.get(k) != ref.get(k):
            bad.append(f"top {k}")
    if not mine.get("planned_updates") == mine.get("updates") == UPDATES:
        bad.append(f"updates {mine.get('planned_updates')}/{mine.get('updates')} (want {UPDATES})")
    return bad


def stage_gate(logs, data, name):
    import re
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T326F_NONFINITE in {name}'s log")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T326F_STOP_PRESENT {data / STOP_FILE}")


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """t313_sfnn_full.export's steps, into this task's work directory and stamp file."""
    if exported_ok(data, name):
        return
    model, tmp = data / "models" / name, data / WORK / f"export_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tool = repo / "experiments/net_shape/export_sfnn.py"
    for cmd in (["export", "--model-dir", model, "--out", tmp],
                ["gate", "--model-dir", model, "--eval-dir", tmp, "--engine", data / t313.ENGINE[0], "--n", "300",
                 "--cpus", "12-15"]):
        log = logs / f"{name}_{cmd[0]}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        with open(log, "w") as f:
            r = subprocess.run([py, str(tool), *map(str, cmd)], cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8")
        if r.returncode != 0 or (cmd[0] == "gate" and not text.splitlines()[-1].startswith("SFNN_GATE_OK")):
            raise RuntimeError(f"T326F_EXPORT {name}: {cmd[0]} failed ({log})")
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
    print(f"T326F_EXPORTED {name} sha256={want}", flush=True)


def s2_allowed(data):
    """The second seed is trained only after the s1 verdict says GO_SEED2 (one seed first, to limit the GPU
    time). Its command is fixed here before any result; reading `next` only chooses whether."""
    p = Path(os.environ.get("LOGS_DIR", data / "logs")) / "task326_judge_s1_results.json"
    return p.exists() and json.loads(p.read_text(encoding="utf-8")).get("next") == "GO_SEED2"


def train(repo, data, logs, py, arms=("s1",)):
    check_code(repo, data)
    if "s2" in arms and not s2_allowed(data):
        stop("T326F_S2_NOT_ALLOWED s1's results file does not say GO_SEED2")
    if not labels_done(data):
        stop("T326F_NO_LABELS run `labels` first")
    from trainer.multi_cache import Manifest
    Manifest(data / MANIFEST)
    if sha256(data / "models" / BASE / "nnue_final.pt") != BASE_W_SHA:
        stop("T326F_BASE_CHANGED the base's nnue_final.pt is not Task 313's")
    env = dict(os.environ, PYTHONPATH=str(repo))
    ref = t258.history(data, REF_FIN)
    for arm, (name, _) in ARMS.items():
        if arm not in arms:
            continue
        if stop_requested(data, f"before {arm}"):
            return 3
        out = data / "models" / name
        if not t247.trained(out):
            secs = w.run_train(py, logs, repo, env, out, fin_args(data, arm), name)
            print(f"T326F_TRAINED {arm} {name} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        t272.check_finite(data, name)
        bad = identity_problems(t258.history(data, name), ref, arm, data)
        if bad:
            raise RuntimeError(f"T326F_IDENTITY {name}: {bad}")
        check_code(repo, data)
        if not exported_ok(data, name):
            stage_gate(logs, data, name)
        export(repo, data, logs, py, env, name)
        h = t258.history(data, name)
        print(f"T326F_DESCRIBED {arm} val_loss={[round(e['val_loss'], 6) for e in h['history']]} "
              f"train_loss={[round(e['train_loss'], 6) for e in h['history']]} (F204 on the base: "
              f"{[round(e['val_loss'], 6) for e in ref['history']]}; a description, no line)", flush=True)
    print(f"T326F_TRAIN_DONE {' '.join(arms)} {time.strftime('%F %T')}", flush=True)
    return 0


def status(data):
    d = data / IN_DIR / "blocks"
    nb = sum(block_ok(d, k, k * BLOCK, min((k + 1) * BLOCK, ROWS)) for k in range(nblocks())) if d.exists() else 0
    print(f"T326F_STATUS inputs={input_ok(data)} blocks={nb}/{nblocks()} relabel={relabel_done(data) if input_ok(data) else False} "
          f"labels={labels_done(data)} " + " ".join(f"{arm}_trained={t247.trained(data / 'models' / n)} "
                                                    f"{arm}_exported={exported_ok(data, n)}" for arm, (n, _) in ARMS.items()))


# ---------------------------------------------------------------- selftest
def selftest(data):
    import tempfile
    assert sha256(REPO / RELABEL_TOOL) == RELABEL_SHA, "relabel_s1d.py is not the pinned one"
    with tempfile.TemporaryDirectory() as d:                 # s2 is trained only after s1's GO_SEED2
        old = os.environ.get("LOGS_DIR")
        os.environ["LOGS_DIR"] = d
        try:
            assert not s2_allowed(data)
            (Path(d) / "task326_judge_s1_results.json").write_text(json.dumps(dict(next="STOP_SMALL")))
            assert not s2_allowed(data)
            (Path(d) / "task326_judge_s1_results.json").write_text(json.dumps(dict(next="GO_SEED2")))
            assert s2_allowed(data)
        finally:
            if old is None:
                os.environ.pop("LOGS_DIR")
            else:
                os.environ["LOGS_DIR"] = old
    # the training command: Task 313's finish but for the manifest, the seed, the stop file, + the LR decay
    ref = [str(x) for x in t313.fin_args(data)]
    for arm, (name, seed) in ARMS.items():
        a = [str(x) for x in fin_args(data, arm)]
        assert a[-len(LR_ARGS):] == LR_ARGS and len(a) == len(ref) + len(LR_ARGS)
        diff = [ref[i - 1] for i, (x, y) in enumerate(zip(a, ref)) if x != y]
        assert diff == (["--manifest", "--seed", "--stop-file"] if arm == "s2" else ["--manifest", "--stop-file"]), diff
        assert a[a.index("--init-weights") + 1] == str(data / "models" / BASE / "nnue_final.pt")
        assert a[a.index("--lr") + 1] == "1e-5" and a[a.index("--epochs") + 1] == "2" and a[a.index("--seed") + 1] == str(seed)
        assert name.startswith("task326_fin_") and BASE not in name
    from trainer.update_lr import learning_rate          # the trainer's schedule: 1e-5 at update 1 .. 1e-7 at the last
    lr = lambda u: learning_rate("wsd", u, UPDATES, 1e-5, 0, 1.0, 0.01)  # noqa: E731
    assert abs(lr(UPDATES) - 1e-7) < 1e-18 and abs(lr(1) - 1e-5) < 1e-9 and abs(lr(UPDATES // 2) - 5.05e-6) < 1e-9
    # the identity check on Task 313's finish record with the allowed keys changed
    reff = t258.history(data, REF_FIN)
    mine = json.loads(json.dumps(reff))
    mine["run_identity"].update(manifest=str(data / MANIFEST), lr_schedule="wsd", lr_decay_frac=1.0, lr_warmup_updates=0,
                                out="o", manifest_sha256="x")
    mine.update(planned_updates=UPDATES)
    bad = identity_problems(mine, reff, "s1", data)
    assert bad == ["manifest_sha256"], bad
    mine["run_identity"]["lr"] = 2e-5
    assert any(x.startswith("lr=") for x in identity_problems(mine, reff, "s1", data))
    mine["run_identity"]["lr"] = 1e-05
    mine["run_identity"]["qat"] = False
    assert "qat" in identity_problems(mine, reff, "s1", data)
    # the labels rule on made-up scores: the base's scale, Task 205's premix on the self-play part only
    raw = np.array([0, 175, -176, 29999, 30000, -32000, 3500, -3500] * 3, dtype=np.int16)
    sc = scaled(raw)
    assert sc.dtype == np.dtype("<i2") and sc[:6].tolist() == [0, 100, -101, 17142, 30000, -32000]
    global B_ROWS
    real_b = B_ROWS
    B_ROWS = 16
    try:
        wdl = np.array([1, -1, 0, 1] * 4, dtype=np.int8)
        lb, lp = make_labels(raw, wdl)
        assert lb.tolist() == t172_build.premix(sc[:16], wdl).tolist() and lp.tolist() == sc[16:].tolist()
        assert lb[2] == sc[2] and lb[0] != sc[0]                   # a draw row keeps the scaled value; a win moves
    finally:
        B_ROWS = real_b
    # decode round trip on real rows of both caches (read only), and the block layout across the part border
    m = f204(data)
    srcs = sources(m)
    assert [o for _, o, _ in srcs] == [0, B_ROWS] and sum(n for _, _, n in srcs) == ROWS
    pieces = block_rows(srcs, B_ROWS - 3, B_ROWS + 2)
    assert [(a, b) for _, a, b in pieces] == [(B_ROWS - 3, B_ROWS), (0, 2)]
    assert nblocks() == 71 and block_rows(srcs, 70 * BLOCK, ROWS)[0][2] == ROWS - B_ROWS
    rng = np.random.default_rng(326)
    for p, _, n in srcs:
        a = np.load(p, mmap_mode="r")
        idx = np.sort(rng.choice(n, 200, replace=False))
        psv = decode_rows(np.asarray(a[idx]))
        assert len(psv) == 200 and (psv["score"] == 0).all()
        bad = np.asarray(a[idx[:2]]).copy()
        bad[0, 5] += 1
        try:
            decode_rows(bad)
            raise AssertionError("a changed row passed")
        except (ValueError, AssertionError, IndexError, KeyError) as e:
            assert "passed" not in str(e)
    # a block written, checked, and a changed one caught; _block_job on a border piece
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        buf = _block_job(block_rows(srcs, B_ROWS - 3, B_ROWS + 2))
        assert len(buf) == 5 * PSV.itemsize
        (td / "blk_0000.bin").write_bytes(buf)
        (td / "blk_0000.json").write_text(json.dumps(dict(lo=0, hi=5, sha256=hashlib.sha256(buf).hexdigest())))
        assert block_ok(td, 0, 0, 5) and not block_ok(td, 0, 0, 6)
        (td / "blk_0000.bin").write_bytes(buf[:-1] + b"\x01")
        assert not block_ok(td, 0, 0, 5)
        # the manifest: F204's with only the two label files and their stamps changed (made-up label files)
        bp, pp = td / "b.npy", td / "p.npy"
        np.save(bp, np.zeros(B_ROWS, np.int16))
        np.save(pp, np.zeros(ROWS - B_ROWS, np.int16))
        spec = json.loads((data / F204).read_text(encoding="utf-8"))
        new = manifest_spec(spec, bp, pp, data)
        for k in ("format", "rows", "val", "result_lambda_cli", "result_mix"):
            assert new[k] == spec[k], k
        for x, y in zip(new["parts"], spec["parts"]):
            assert {k for k in set(x) | set(y) if x.get(k) != y.get(k)} == {"labels", "labels_stamp"}
        (td / "F326.json").write_text(json.dumps(new))
        from trainer.multi_cache import Manifest
        m2 = Manifest(td / "F326.json")
        assert m2.rows == ROWS and np.array_equal(m2.vector("mask"), m.vector("mask"))
        # the stop file
        (td / STOP_FILE).parent.mkdir(parents=True)
        assert not stop_requested(td, "x")
        (td / STOP_FILE).touch()
        assert stop_requested(td, "x")
    cf = code_files(REPO)
    for k in ("experiments/alphazero/t326_finish.py", "experiments/alphazero/t313_sfnn_full.py", RELABEL_TOOL,
              "trainer/train_nnue.py", "trainer/update_lr.py", "experiments/alphazero/t172_build.py"):
        assert k in cf, k
    print(f"T326F_SELFTEST ok rows={ROWS} blocks={nblocks()} updates={UPDATES}", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    a = sys.argv[1:]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if cmd == "start":
        mark_code(REPO, data)
        print(f"T326F_START ok {time.strftime('%F %T')}", flush=True)
    elif cmd == "inputs":
        check_code(REPO, data)
        sys.exit(inputs(REPO, data))
    elif cmd == "relabel":
        check_code(REPO, data)
        sys.exit(relabel(REPO, data, py))
    elif cmd == "labels":
        check_code(REPO, data)
        sys.exit(labels(REPO, data))
    elif cmd == "train" and len(a) in (1, 2) and (a[1:] or ["s1"])[0] in ARMS:
        sys.exit(train(REPO, data, logs, py, tuple(a[1:] or ["s1"])))
    elif cmd == "status":
        status(data)
    elif cmd == "names":
        for arm, (n, s) in ARMS.items():
            print(arm, n, s)
    elif cmd == "selftest":
        selftest(data)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
