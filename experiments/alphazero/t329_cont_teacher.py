#!/usr/bin/env python3
"""Task 329 (reports/task329_cont_avg.md): the adopted eval (Task 313's SFNN 1536 base, eight epochs on all
3,197,210,834 self-relabelled rows, no finish) CONTINUED for two epochs on Task 328's 399,648,336 rows (the rows of
full_thin.bin whose position hash is 0 mod 8: one eighth of the adopted rows, already relabelled with AobaZero), in two
arms that differ ONLY in the value of each row:

    dk  Task 328's dk.bin: DL Suisho 15b / 1.75 (the adopted base's own targets on these rows; the control)
    av  Task 328's av.bin: ((DL Suisho 15b + AobaZero) / 2) / 1.75 (the teacher of Task 328's AVG_BETTER)

Both arms: the same initial weights (Task 313's base nnue_final.pt, a fresh optimizer as Tasks 285, 287 and 322), the
same seed, the same 25 ranges in the same order, the same learning rate (2.04e-5 linearly down to 6e-7 = Task 322's
height and end), the same fast options. The verdict is a later step (t329_judge.py, report section 3).

A copy of t322_resume1536.py (Task 322: reviewed, run and checked; the continuation from the same weights) with the
export of t327_all_rows.py (no finish). What changed against t322_resume1536.py:

    rows    Task 328's dk.bin / av.bin (work/task328/data, read only; data.json's sha256 and both files' sha256 checked,
            the files' sha256 read back once from the medium in `start`, then their identity stamp before and after)
            in 25 ranges of 15,987,500 rows (file order; the last 15,948,336)
    arms    two (dk, av), one seed each; trained one after the other (dk first), no finish (the adopted eval has none)
    epochs  2: 780,574 updates (= 2 x 390,287)
    lr      --lr 2.04e-5 --lr-min-frac 0.029411764705882353 (wsd, no warm-up, decay over all updates): Task 322's
            height and end over this run's updates (not "the tail of a longer schedule" of this length)
    checks  each arm's run_identity is Task 313's base's but for the output, the rows (psv_chunks, chunks), the epochs,
            lr, lr_min_frac, init_weights and the two fast keys; the two arms' run_identity differ only in out,
            psv_chunks and chunks (the files), and their chunks differ only in the file path and sha256
    names   task329_*, work/task329, T329_

    python t329_cont_teacher.py start          the code stamp, the data's checks (sha256 read back once) and the init
    python t329_cont_teacher.py train ARM      ARM's continued base and export (GPU; resumes from the checkpoint)
    python t329_cont_teacher.py trained ARM    exit 0 when ARM's export is done
    python t329_cont_teacher.py done           both arms exported and the two records compared: T329_TRAIN_DONE
    python t329_cont_teacher.py name ARM       ARM's model name
    python t329_cont_teacher.py selftest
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
sys.path.insert(0, HERE)

import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t299_dl_full as t299  # noqa: E402  (the adopted eval's recipe; never modified)

TAG = "task329"
WORK = "work/task329"
ARMS = ("dk", "av")                                        # trained in this order
NAMES = {"dk": f"{TAG}_base_dk15b-r0-sfnn1536-e8p2-rs",
         "av": f"{TAG}_base_avg-dl15b-aoba25-r0-sfnn1536-e8p2-rs"}
KIND = {"dk": "DK", "av": "AV"}                            # the keys of Task 328's data.json "files"
REF_BASE = "task313_base_dk15b-full-sfnn1536-e8"           # the adopted eval (no finish)
INIT_SHA = "364d82e4d9fecbf0922d9b7ff03840b32b3768dc5c644ea175f84beadefb9ecf"   # REF_BASE's nnue_final.pt (Task 322)
T299_BASE = t299.BASE                                      # Task 299's base: the first-range divergence line (as 322)
SHAPE_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]       # Task 313's EXTRA_ARGS
FAST_ARGS = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]          # as Task 322's base
FAST = {"sfnn_fused_tail": True, "ft_warps": "4,4,16,4"}   # their run_identity keys (absent in Task 313's record)
EPOCHS = 2
REF_EPOCHS = 8
LR, MIN_FRAC = "2.04e-5", "0.029411764705882353"           # Task 322's: 2.04e-5 linearly down to 6e-7
DATA_REC = "work/task328/data.json"                        # Task 328's data record (read only)
DATA_REC_SHA = "e044358193a0f264d933d15243a848092636acfba9c24f99dd046500bf551722"   # = work/task328/data_stamp.json's
FILES = {"DK": ("work/task328/data/dk.bin", "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426"),
         "AV": ("work/task328/data/av.bin", "68daceb3d7b52194030848d9871b715ce38a769bc29ea364d24f83764e0bc576")}
ROWS = 399_648_336                                         # Task 311's / 328's rows (residue 0 of 8)
N_RANGES = 25
PER_EPOCH = 390_287                                        # 24 x 15,613 + 15,575 (the last range is 15,948,336 rows)
UPDATES = EPOCHS * PER_EPOCH                               # 780,574
REF_UPDATES = 24_978_544                                   # Task 313's base
STAMP = f"{WORK}/data_stamp.json"                          # written once, after both files' sha256 read back
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
TRAIN_DONE = f"{WORK}/train_done"                         # written by `done` (the judge's start needs it)
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"                                 # --stop-file: pause (checkpoint, exit 75); remove and rerun
REF_FIRST = 0.032096142    # Task 299's base: epoch 1, range 1's train_loss (its log); the watcher stops at 2x this
T313_LAST_FIRST = 0.009523498471789382   # Task 313's base: epoch 8, range 0's train_loss (a description)
T313_LAST_VAL = 0.01609029308974743      # Task 313's base: the last validation loss (its final weights)
INIT_VAL_TOL = 2e-5        # each arm's init_val_loss must be within this of T313_LAST_VAL (the weights were loaded)
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/alphazero/t329_run.sh", "experiments/alphazero/t282_all_data.py",
        "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
        "experiments/teacher_aoba/make_t328.py", "experiments/teacher_dl/make_t311.py", "scripts/env.sh")
# + every module of this repository loaded by this script (t299_dl_full and what it imports) and trainer/*.py


def stop(msg):
    raise SystemExit(msg)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def arm_of(a):
    if a not in ARMS:
        stop(f"T329: the arm is one of {ARMS}, not {a!r}")
    return a


def init_path(data):
    return data / "models" / REF_BASE / "nnue_final.pt"


def check_init(data):
    """The weights both arms continue from are Task 313's finished base: the file hashed for Task 322 (12/9)."""
    got = sha256(init_path(data))
    if got != INIT_SHA:
        raise RuntimeError(f"T329_INIT_CHANGED {init_path(data)} is {got[:12]}, not the registered {INIT_SHA[:12]}")
    print(f"T329_INIT_SAME {INIT_SHA[:12]}", flush=True)


# ---------------------------------------------------------------- data
def data_problems(rec, data):
    """Why Task 328's data record is not the one this task registered; [] if it is."""
    bad = []
    r = rec.get("rule", {})
    if (r.get("k"), r.get("mate_cp"), r.get("residue"), r.get("mod")) != (t299.K, t299.MATE_CP, 0, 8):
        bad.append("rule")
    if rec.get("dk_is_task311") is not True:
        bad.append("dk_is_task311")
    for kind, (rel, sha) in FILES.items():
        f = rec.get("files", {}).get(kind, {})
        if (f.get("file"), f.get("rows"), f.get("sha256")) != (rel, ROWS, sha):
            bad.append(f"files.{kind}")
        p = data / rel
        if not p.is_file() or p.stat().st_size != ROWS * 40:
            bad.append(f"{rel}: missing or not {ROWS} rows")
    return bad


def data_files(data, arm=None):
    """{arm: [(path, rows, sha256)]} (or the one arm's list) from Task 328's record, checked (its sha256, the rule,
    the rows, both files' sha256 and sizes)."""
    p = data / DATA_REC
    if not p.is_file() or sha256(p) != DATA_REC_SHA:
        stop(f"T329: {p} is not Task 328's data record (sha256 {DATA_REC_SHA[:12]})")
    bad = data_problems(json.loads(p.read_text(encoding="utf-8")), data)
    if bad:
        stop(f"T329: Task 328's data is not as registered: {bad}")
    out = {a: [(data / FILES[KIND[a]][0], ROWS, FILES[KIND[a]][1])] for a in ARMS}
    return out[arm] if arm else out


def all_files(files):
    return [x for a in ARMS for x in files[a]]


def ranges(rows=ROWS):
    full = t290.ranges(rows)
    assert len(full) == N_RANGES, "not 25 ranges"
    return full


def planned_updates(files, epochs=EPOCHS):
    """The trainer plans ceil(rows / 1024) updates per range and epoch (t290.planned_updates)."""
    return epochs * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in ranges(rows))


def mark_data(data):
    """Once: both files' sha256 read back from the medium against the registered values, then a stamp of their
    identity (size, mtime, inode, ctime and the directory's; t299.data_stamp), compared before and after each arm.
    The files are not changed (Task 328's; no chmod)."""
    files = data_files(data)
    flat = all_files(files)
    f = data / STAMP
    if not f.exists():
        now = t299.data_stamp(flat)
        for p, _, want in flat:
            got = t290.file_sha256(p, mbps=400.0)
            if got != want:
                stop(f"T329: {p.name} is not the registered file (sha256 {got[:12]})")
        if t299.data_stamp(flat) != now:
            stop("T329: a data file changed while it was being read")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(flat):
        stop(f"T329: the data files are not the ones whose sha256 was checked ({f})")
    print(f"T329_DATA rows={ROWS} ranges={N_RANGES} updates={planned_updates(files['dk'])} "
          f"dk={FILES['DK'][1][:12]} av={FILES['AV'][1][:12]}", flush=True)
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
                                       engine={ENGINE[0]: ENGINE[1]}, init={REF_BASE: INIT_SHA}), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    check_code(repo, data)


def check_code(repo, data):
    want = json.loads((data / START).read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T329_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T329_ENGINE_CHANGED")
    print(f"T329_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files, arm):
    """Task 299's base arguments with the arm's file in 25 ranges (t299.base_args_of) and the values of --epochs,
    --lr and --lr-min-frac replaced, then Task 313's shape, the initial weights, the fast options and the stop file
    (the selftest checks: Task 313's base command but for those; the two arms' commands differ only in the file)."""
    a = list(t299.base_args_of(data, repo, files))
    if "--init-weights" in [str(x) for x in a]:
        raise RuntimeError("T329: Task 299's base arguments already hold --init-weights")
    a = t272.replace_one(a, "--epochs", str(EPOCHS))
    a = t272.replace_one(a, "--lr", LR)
    a = t272.replace_one(a, "--lr-min-frac", MIN_FRAC)
    return [*a, *SHAPE_ARGS, "--init-weights", init_path(data), *FAST_ARGS, "--stop-file", data / STOP_FILE]


TOP_KEYS = ("batch_size", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv", "val_every_chunks",
            "chunk_order", "max_steps")                    # lr: checked by itself (it is changed)
CHANGED = ("out", "epochs", "lr", "lr_min_frac", "init_weights", "psv_chunks", "chunks")   # differ from Task 313's


def identity_problem(mine, ref, skip, extra=None):
    """mine's run_identity is ref's but for `skip` and the `extra` keys, which must have their values in mine and be
    absent in ref (a ref holding the key with any value fails)."""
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
    return [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in ranges(rows)]


def check_base_h(mine, ref, files, data):
    """mine against Task 313's base's record: run_identity and the top keys the same but for CHANGED and FAST; the
    changed keys have this task's values (the rows: the arm's file in 25 ranges with the registered sha256 the trainer
    read); the epochs, the updates and the per-epoch ranges as planned."""
    bad = identity_problem(mine, ref, CHANGED, FAST)
    a, b = mine["run_identity"], ref["run_identity"]
    if (a.get("epochs"), b.get("epochs")) != (EPOCHS, REF_EPOCHS):
        bad.append(f"epochs {a.get('epochs')} (ref {b.get('epochs')})")
    if (a.get("lr"), a.get("lr_min_frac"), mine.get("lr")) != (float(LR), float(MIN_FRAC), float(LR)) or \
            (b.get("lr"), b.get("lr_min_frac")) != (6e-5, 0.01):
        bad.append(f"lr/lr_min_frac {a.get('lr')}/{a.get('lr_min_frac')}")
    if a.get("init_weights") != str(init_path(data)) or b.get("init_weights") is not None:
        bad.append("init_weights")
    if a.get("psv_chunks") != t299.specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    if chunk_rows(a.get("chunks") or []) != want_chunks(files) or mine.get("chunks") != a.get("chunks"):
        bad.append("chunks (the trainer's record of what it read)")
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == planned_updates(files) == UPDATES) or \
            mine.get("n_train") != ROWS or ref.get("updates") != REF_UPDATES:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{UPDATES}/{ROWS}")
    per = [hi - lo for _, r, _ in files for lo, hi in ranges(r)]
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * PER_EPOCH:
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def arms_problem(hd, ha, files):
    """The two arms' records differ only in what they read: run_identity the same but for out, psv_chunks and chunks;
    the chunks the same but for the file's path and sha256 (the ranges, the sizes and the order equal)."""
    a, b = hd["run_identity"], ha["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "psv_chunks", "chunks") and a.get(k) != b.get(k)]
    ca = [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(a.get("chunks") or [])]
    cb = [(lo, hi, z) for _, lo, hi, _, z in chunk_rows(b.get("chunks") or [])]
    if ca != cb or not ca:
        bad.append("chunks (ranges or sizes)")
    if chunk_rows(a.get("chunks") or []) != want_chunks(files["dk"]) or \
            chunk_rows(b.get("chunks") or []) != want_chunks(files["av"]):
        bad.append("chunks (files)")
    bad += [f"top {k}" for k in (*TOP_KEYS, "lr", "epochs", "updates", "planned_updates", "n_train")
            if hd.get(k) != ha.get(k)]
    return bad


def init_loaded_problem(mine):
    """The validation loss before the first update is the adopted base's last one: the weights were loaded (a fresh
    model scores about 0.104 there, Task 313's init_val_loss)."""
    v = mine.get("init_val_loss")
    if not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v - T313_LAST_VAL) > INIT_VAL_TOL:
        return [f"init_val_loss {v} is not Task 313's last validation loss {T313_LAST_VAL} (+-{INIT_VAL_TOL})"]
    return []


def check_base(data, files, arm):
    """After an arm: the data stamp; the record against Task 313's base but for CHANGED and FAST; the weights were
    loaded (init_val_loss)."""
    flat = all_files(files)
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(flat):
        raise RuntimeError("after training: the data files are not the ones whose sha256 was checked")
    mine = t258.history(data, NAMES[arm])
    bad = check_base_h(mine, t258.history(data, REF_BASE), files[arm], data) + init_loaded_problem(mine)
    if bad:
        raise RuntimeError(f"{NAMES[arm]} is not {REF_BASE}'s recipe continued on the arm's rows with the epochs, the "
                           f"lr, the initial weights and the fast options changed: {bad}")
    print(f"T329_INIT_LOADED {arm} init_val_loss={mine['init_val_loss']:.8f} t313_last_val={T313_LAST_VAL:.8f}",
          flush=True)


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_losses(logs, data, arm):
    name = NAMES[arm]
    h, ref = t272.first_chunk_loss(logs, name), t272.first_chunk_loss(logs, T299_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 299's first range loss {ref} is not the recorded {REF_FIRST}")
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T329_DIVERGENCE_CHECK {arm} first={h:.6f} ref_first={ref:.6f} limit={t272.DIVERGED * ref:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = val_losses(data, name)[-1], val_losses(data, REF_BASE)[-1]
    print(f"T329_VAL_DESCRIBED {arm} val={vb:.6f} t313={vr:.6f} first={h:.6f} t313_last_first={T313_LAST_FIRST:.6f} "
          f"(a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T329_LOSS_STOP: stop before the export and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the export: no non-finite loss anywhere in the arm's log and no stop file."""
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T329_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T329_STOP_PRESENT {data / STOP_FILE}: not going on")
    print(f"T329_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """Task 313's export (as t322 / t327): export_sfnn.py export into a fresh directory and its gate (300 positions +
    the king-rank positions, the unmodified SFNN 1536 Linux build), then an atomic move to eval_dirs/<name> and the
    stamp in work/task329/exports.json."""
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
    print(f"T329_EXPORTED {name} sha256={want}", flush=True)


def stop_present(data, what):
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T329_STOP_PRESENT {data / STOP_FILE}: {what} not started")


def train(repo, data, logs, py, arm):
    name = NAMES[arm_of(arm)]
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    if arm == "av" and not exported_ok(data, NAMES["dk"]):
        raise RuntimeError("T329_ORDER the dk arm is not exported yet (dk first)")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not exported_ok(data, name):
        stop(f"T329_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / name
    if not t247.trained(out):
        check_code(repo, data)
        check_init(data)
        stop_present(data, name)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files[arm], arm), name)
        print(f"T329_BASE_TRAINED {name} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, name)
    check_base(data, files, arm)
    check_losses(logs, data, arm)
    check_code(repo, data)
    if not exported_ok(data, name):
        stage_gate(logs, data, name)
    export(repo, data, logs, py, env, name)
    mark_data(data)                                   # the data's identity once more after the arm
    check_init(data)                                  # the adopted base is untouched
    print(f"T329_ARM_DONE {arm} {name} {time.strftime('%F %T')}", flush=True)


def done(repo, data):
    """Both arms exported; their records differ only in the file they read."""
    check_code(repo, data)
    files = mark_data(data)
    for a in ARMS:
        if not exported_ok(data, NAMES[a]):
            raise RuntimeError(f"T329_NOT_EXPORTED {NAMES[a]}")
    bad = arms_problem(t258.history(data, NAMES["dk"]), t258.history(data, NAMES["av"]), files)
    if bad:
        raise RuntimeError(f"T329_ARMS_DIFFER the two arms differ in more than the file they read: {bad}")
    check_init(data)
    f = data / TRAIN_DONE
    if not f.exists():                                # the judge's start needs this mark (t329_judge.py)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({n: json.loads((data / EXPORTS).read_text(encoding="utf-8"))[n]
                                   for n in NAMES.values()}, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, f)
    print(f"T329_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    """Its inner calls' T329_ lines go to a buffer, so that the run log holds only the real run's lines."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        _selftest(repo, data)
    print(f"T329_SELFTEST ok (rows {ROWS} in {N_RANGES} ranges; updates {UPDATES} per arm; lr {LR} -> 6e-7)",
          flush=True)


def _selftest(repo, data):
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    fk = {a: [(Path(f"/x/{a}.bin"), ROWS, ("d" if a == "dk" else "a") * 64)] for a in ARMS}
    r = [str(x) for x in t299.base_args_of(data, repo, fk["dk"])]
    a = [str(x) for x in base_args(data, repo, fk["dk"], "dk")]
    tail = [*SHAPE_ARGS, "--init-weights", str(init_path(data)), *FAST_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert len(a) == len(r) + len(tail) and a[len(r):] == tail
    diff = [(r[i - 1], a[i], r[i]) for i in range(len(r)) if a[i] != r[i]]   # only the values of three flags
    assert diff == sorted([("--epochs", "2", "8"), ("--lr", LR, "6e-5"), ("--lr-min-frac", MIN_FRAC, "0.01")],
                          key=lambda x: r.index(x[0])), diff
    for k in ("--epochs", "--lr", "--lr-min-frac", "--psv-chunks", "--init-weights", "--seed", "--lr-schedule",
              "--lr-decay-frac"):
        assert a.count(k) == 1, k
    assert "--lr-warmup-updates" not in a and "--max-steps" not in a
    assert (a[a.index("--lr-schedule") + 1], a[a.index("--lr-decay-frac") + 1], a[a.index("--seed") + 1]) == \
        ("wsd", "1", "20260625")
    fd = [a[i + 1] for i, x in enumerate(a) if x == "--feature-dim"]
    assert fd[-1] == "1536", fd
    for k in ("--fused-ft", "--lazy-ft-adam", "--checkpoint-on-timer", "--chunk-ahead", "--resume"):
        assert k in a, k
    for k in ("--wdl-weight", "--row-weight", "--ft-state-half"):
        assert k not in a, k
    assert a[a.index("--psv-chunks") + 1] == t299.specs(fk["dk"]) == \
        ",".join(f"/x/dk.bin:{lo}:{hi}" for lo, hi in t290.ranges(ROWS))
    # the two arms' commands differ only in the file
    b = [str(x) for x in base_args(data, repo, fk["av"], "av")]
    dd = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(a) == len(b) and dd == [a.index("--psv-chunks") + 1] and b[dd[0]] == a[dd[0]].replace("/x/dk.bin",
                                                                                                    "/x/av.bin")
    # the command is Task 313's base command but for --epochs, --lr, --lr-min-frac, the rows, the initial weights, the
    # fast options and the stop file
    import t313_sfnn_full as t313                     # read only, for this comparison (not loaded by train)
    b13 = [str(x).replace("work/task313/STOP", "work/task329/STOP") for x in t313.base_args(data, repo, fk["dk"])]
    cut = len(r) + len(SHAPE_ARGS)
    a_wo = a[:cut] + a[cut + 2 + len(FAST_ARGS):]
    assert a[cut:cut + 2 + len(FAST_ARGS)] == ["--init-weights", str(init_path(data)), *FAST_ARGS]
    d13 = [b13[i - 1] for i in range(len(b13)) if a_wo[i] != b13[i]]
    assert len(a_wo) == len(b13) and sorted(d13) == sorted(["--epochs", "--lr", "--lr-min-frac"]), d13
    del sys.modules["t313_sfnn_full"]
    # the learning rate: 2.04e-5 at the first update, linear, 6e-7 at the last
    assert planned_updates(fk["dk"]) == UPDATES == 780_574 and PER_EPOCH * EPOCHS == UPDATES
    assert t290.planned_updates(ROWS, EPOCHS) == UPDATES
    assert abs(learning_rate("wsd", UPDATES, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 6e-7) < 1e-15
    assert abs(learning_rate("wsd", 1, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 2.04e-5) < 1e-10
    half = learning_rate("wsd", UPDATES // 2, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC))
    assert abs(half - (2.04e-5 + 6e-7) / 2) < 1e-10, half
    rr = ranges(ROWS)
    assert len(rr) == 25 and rr[0][0] == 0 and rr[-1][1] == ROWS and rr[-1][1] - rr[-1][0] == 15_948_336
    assert all(rr[i][1] == rr[i + 1][0] for i in range(24))
    assert sum(-(-(hi - lo) // 1024) for lo, hi in rr) == PER_EPOCH
    cf = code_files(repo)
    for k in ("experiments/alphazero/t329_cont_teacher.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py",
              "trainer/sfnn_tail.py", "trainer/ft_fused.py", "trainer/update_lr.py",
              "experiments/net_shape/export_sfnn.py", "experiments/alphazero/t329_run.sh"):
        assert k in cf, k
    assert "experiments/alphazero/t313_sfnn_full.py" not in cf
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), T299_BASE) - REF_FIRST) < 1e-9
    ref = t258.history(data, REF_BASE)
    assert ref["updates"] == REF_UPDATES
    assert abs(ref["history"][-1]["chunks"][0]["train_loss"] - T313_LAST_FIRST) < 1e-15
    assert abs(ref["history"][-1]["val_loss"] - T313_LAST_VAL) < 1e-15 and ref["init_val_loss"] > 0.1
    assert ref["run_identity"]["init_weights"] is None and ref["run_identity"]["epochs"] == 8
    # the real data record: Task 328's record names the registered files (no file content is read here)
    real = data_files(data)
    assert [x[2] for x in real["dk"]] == [FILES["DK"][1]] and [x[2] for x in real["av"]] == [FILES["AV"][1]]
    rec = json.loads((data / DATA_REC).read_text(encoding="utf-8"))
    assert data_problems(rec, data) == []
    for mutate in (lambda x: x["files"]["AV"].update(sha256="0" * 64), lambda x: x["rule"].update(k=2.0),
                   lambda x: x.update(dk_is_task311=False), lambda x: x["files"]["DK"].update(rows=1)):
        bad = json.loads(json.dumps(rec))
        mutate(bad)
        assert data_problems(bad, data), "a wrong data record passed"
    # identity: Task 313's base record with the changed keys at this task's values passes; any other key fails
    per = [hi - lo for lo, hi in rr]

    def record(arm):
        g = json.loads(json.dumps(ref))
        ch = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_chunks(real[arm])]
        g["run_identity"].update(FAST, out=f"o_{arm}", epochs=EPOCHS, lr=float(LR), lr_min_frac=float(MIN_FRAC),
                                 init_weights=str(init_path(data)), psv_chunks=t299.specs(real[arm]), chunks=ch)
        g.update(epochs=EPOCHS, updates=UPDATES, planned_updates=UPDATES, lr=float(LR), init_val_loss=0.0160904,
                 n_train=ROWS, chunks=ch,
                 history=[dict(epoch=k + 1, partial_epoch=False, updates=(k + 1) * PER_EPOCH,
                               chunks=[dict(chunk=i, rows=x) for i, x in enumerate(per)]) for k in range(EPOCHS)])
        return g
    good, gav = record("dk"), record("av")
    assert check_base_h(good, ref, real["dk"], data) == [], check_base_h(good, ref, real["dk"], data)
    assert check_base_h(gav, ref, real["av"], data) == []
    assert check_base_h(gav, ref, real["dk"], data) != []           # the av record is not the dk arm's
    assert init_loaded_problem(good) == []
    assert arms_problem(good, gav, real) == [], arms_problem(good, gav, real)
    for key, val, want in (("lr", 1.0, "lr"), ("ft_warps", "4,4,4,4", "ft_warps"), ("sfnn", False, "sfnn"),
                           ("seed", 1, "seed"), ("lr_min_frac", 0.01, "lr/lr_min_frac"),
                           ("init_weights", "/x.pt", "init_weights"), ("epochs", 8, "epochs")):
        bad = json.loads(json.dumps(good))
        bad["run_identity"][key] = val
        assert any(x.startswith(want) for x in check_base_h(bad, ref, real["dk"], data)), key
        assert arms_problem(bad, gav, real), key                     # an arm with another setting differs
    bad = json.loads(json.dumps(good))
    del bad["run_identity"]["sfnn_fused_tail"]
    assert "sfnn_fused_tail=None (ref None)" in check_base_h(bad, ref, real["dk"], data)
    bad = json.loads(json.dumps(good))
    bad["batch_size"] = 2048
    assert "top batch_size" in check_base_h(bad, ref, real["dk"], data)
    bad = json.loads(json.dumps(good))
    bad["history"][1]["chunks"][24]["rows"] = 1
    assert check_base_h(bad, ref, real["dk"], data) == ["epoch 2: ranges, order or updates"]
    bad = json.loads(json.dumps(good))
    bad["history"] = bad["history"][:1]
    assert any("epochs/updates/n_train" in x for x in check_base_h(bad, ref, real["dk"], data))
    bad = json.loads(json.dumps(good))
    bad["run_identity"]["chunks"] = bad["run_identity"]["chunks"][:10]
    assert any(x.startswith("chunks") for x in check_base_h(bad, ref, real["dk"], data))
    bad = json.loads(json.dumps(gav))
    bad["run_identity"]["chunks"][3]["hi"] += 1
    assert any(x.startswith("chunks") for x in arms_problem(good, bad, real))
    for v in (None, float("nan"), 0.104, T313_LAST_VAL + 3e-5):
        assert init_loaded_problem(dict(good, init_val_loss=v)) != [], v
    with tempfile.TemporaryDirectory() as td:          # stage_gate: a non-finite loss or a stop file stops
        td = Path(td)
        (td / "logs").mkdir()
        (td / STOP_FILE).parent.mkdir(parents=True)
        (td / "logs" / "x.log").write_text("epoch=1 chunk=1/2 rows=1 train_loss=0.03\n", encoding="utf-8")
        stage_gate(td / "logs", td, "x")
        for badl, why in (("chunk_validation chunk=2 val_loss=nan\n", "NONFINITE"), ("", "STOP_PRESENT")):
            if why == "STOP_PRESENT":
                (td / STOP_FILE).touch()
            else:
                with open(td / "logs" / "x.log", "a", encoding="utf-8") as fh:
                    fh.write(badl)
            try:
                stage_gate(td / "logs", td, "x")
                raise AssertionError(f"stage_gate passed: {why}")
            except RuntimeError as e:
                assert why in str(e), e
            (td / "logs" / "x.log").write_text("ok\n", encoding="utf-8")
        try:
            stop_present(td, "x")
            raise AssertionError("stop_present passed")
        except RuntimeError as e:
            assert "T329_STOP_PRESENT" in str(e)
    with tempfile.TemporaryDirectory() as td:          # check_init: the registered file passes, another fails
        td = Path(td)
        (td / "models" / REF_BASE).mkdir(parents=True)
        (td / "models" / REF_BASE / "nnue_final.pt").write_bytes(b"x")
        try:
            check_init(td)
            raise AssertionError("check_init passed")
        except RuntimeError as e:
            assert "T329_INIT_CHANGED" in str(e)
    for x in ("dk", "av"):
        assert arm_of(x) == x
    try:
        arm_of("az")
        raise AssertionError("arm_of passed")
    except SystemExit:
        pass
    assert set(NAMES) == set(ARMS) and len(set(NAMES.values())) == 2 and all(n.startswith("task329_base_")
                                                                             for n in NAMES.values())


def main():
    a = sys.argv[1:]
    repo = Path(HERE).parents[1]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if a == ["start"]:
        mark_code(repo, data)
        mark_data(data)
        check_init(data)
    elif len(a) == 2 and a[0] == "train":
        train(repo, data, logs, py, a[1])
    elif len(a) == 2 and a[0] == "trained":
        sys.exit(0 if exported_ok(data, NAMES[arm_of(a[1])]) else 1)
    elif a == ["done"]:
        done(repo, data)
    elif len(a) == 2 and a[0] == "name":
        print(NAMES[arm_of(a[1])])
    elif a == ["selftest"]:
        selftest(repo, data)
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
