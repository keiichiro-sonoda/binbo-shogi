#!/usr/bin/env python3
"""Task 322 (評価関数の形, reports/task322_resume1536.md): the adopted eval's base (Task 313's SFNN 1536 base, eight
epochs on all 3,197,210,834 self-relabelled rows) CONTINUED for four more epochs on the same rows, then Task 313's
finish and export. The question: is the continued eval stronger than the adopted eval (task313_fin_...-e8)? The verdict
is a later step (report section 3), on the twelve sets the adopted eval's games were played for (cf872 .. cf883).

A copy of t321_epochs1536.py (Task 321: reviewed three times, started, stopped before its first update) with the
continuation of t287_resume_x4p4.py (Task 287: Task 283's base continued; run and checked). What changed against
t321_epochs1536.py:

    rows    all 200 of Task 313's ranges (t299.base_args_of's own --psv-chunks: the value is not replaced)
    arms    one: the continued base and its finish (no E3 / E6)
    lr      --lr 2.04e-5 --lr-min-frac 0.029411764705882353 (wsd, no warm-up): update k is update 24,978,544 + k of a
            twelve-epoch schedule (6e-5 linearly down to 1% over 37,467,816 updates); the last is 6e-7 (Task 287's
            "the second part of a longer schedule", here the last third of twelve epochs)
    init    + --init-weights <Task 313's base nnue_final.pt> (sha256 checked; a fresh optimizer: no Adam history, as
            Tasks 285 and 287); after the base, its loss on the validation rows before training must be Task 313's
            base's last validation loss (the weights were loaded)
    epochs  4: 12,489,272 updates (= 4 x 3,122,318, half of Task 313's 24,978,544)
    checks  the base's run_identity is Task 313's base's but for the output, the epochs, lr, lr_min_frac, init_weights
            and the two fast keys; the chunks (all 200, with the sha256 the trainer read) are Task 313's record
    names   task322_*, work/task322, T322_

TRAINING ONLY: the games and the verdict are a later step (report section 3), reviewed before any game.

    python t322_resume1536.py start          the code stamp, the data's checks and the initial weights' sha256
    python t322_resume1536.py train          base (continued), finish, export (GPU; resumes from checkpoints)
    python t322_resume1536.py checkstate     the base's first checkpoint read the planned ranges with the fast options,
                                             the lr and the initial weights (0 same, 5 not, 2 none yet, 3 a failed read)
    python t322_resume1536.py trained        exit 0 when the export is done
    python t322_resume1536.py names          the two names (base, finish)
    python t322_resume1536.py selftest
"""

from __future__ import annotations

import hashlib
import json
import math
import os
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

TAG = "task322"
WORK = "work/task322"
DATA_WORK = "work/task313"                                 # Task 313's data (read only)
BASE, FIN = f"{TAG}_base_dk15b-full-sfnn1536-e8p4-rs", f"{TAG}_fin_dk15b-full-sfnn1536-e8p4-rs"
REF_BASE, REF_FIN = "task313_base_dk15b-full-sfnn1536-e8", "task313_fin_dk15b-full-sfnn1536-e8"   # the adopted eval's
INIT_SHA = "364d82e4d9fecbf0922d9b7ff03840b32b3768dc5c644ea175f84beadefb9ecf"   # REF_BASE's nnue_final.pt (12/9)
T299_BASE = t299.BASE                                      # Task 299's base: the first-range divergence line (as 313)
SHAPE_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]       # Task 313's EXTRA_ARGS
FAST_ARGS = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]          # the base only
FAST = {"sfnn_fused_tail": True, "ft_warps": "4,4,16,4"}   # their run_identity keys (absent in Task 313's record)
EPOCHS = 4
REF_EPOCHS = 8
LR, MIN_FRAC = "2.04e-5", "0.029411764705882353"           # 6e-5 x 0.34 down to 6e-7 (updates 24,978,545 .. of 12)
DATA_FILE = f"{DATA_WORK}/data/dk_full.bin"                # a link to the medium where make_full_dk.py wrote it
DATA_REC = f"{DATA_WORK}/data/dk_full.json"
ROWS = 3_197_210_834                                       # the file's rows (full_thin.bin's, Task 294's full.json)
N_RANGES = 200
PER_EPOCH = 3_122_318                                      # 199 x 15,613 + 15,331 (the last range is 15,698,334 rows)
UPDATES = EPOCHS * PER_EPOCH                               # 12,489,272
REF_UPDATES = REF_EPOCHS * PER_EPOCH                       # 24,978,544 (Task 313's base)
STAMP = f"{DATA_WORK}/data_stamp.json"                    # Task 313's: written after its sha256 read back
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"                                 # --stop-file: pause (checkpoint, exit 75); remove and rerun
REF_FIRST = 0.032096142    # Task 299's base: epoch 1, range 1's train_loss (its log); the watcher stops at 2x this
T313_LAST_FIRST = 0.009523498471789382   # Task 313's base: epoch 8, range 0's train_loss (a description)
T313_LAST_VAL = 0.01609029308974743      # Task 313's base: the last validation loss (its final weights)
INIT_VAL_TOL = 2e-5        # the continued base's init_val_loss must be within this of T313_LAST_VAL (report §2)
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/alphazero/t322_run.sh", "experiments/alphazero/t282_all_data.py",
        "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
        "experiments/teacher_dl/make_full_dk.py", "experiments/teacher_dl/make_t311.py", "scripts/env.sh")
# + every module of this repository loaded by this script (t299_dl_full and what it imports) and trainer/*.py


def stop(msg):
    raise SystemExit(msg)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def names():
    return [BASE, FIN]


def init_path(data):
    return data / "models" / REF_BASE / "nnue_final.pt"


def check_init(data):
    """The weights the run continues from are Task 313's finished base: the file hashed when this task was written."""
    got = sha256(init_path(data))
    if got != INIT_SHA:
        raise RuntimeError(f"T322_INIT_CHANGED {init_path(data)} is {got[:12]}, not the registered {INIT_SHA[:12]}")
    print(f"T322_INIT_SAME {INIT_SHA[:12]}", flush=True)


# ---------------------------------------------------------------- data
def data_file(data):
    """(path, rows, sha256) of dk_full.bin from its record, checked: the rule (k 1.75, mates kept), the rows, the
    source (Task 294's full_thin.bin), the size on disk."""
    rec = json.loads((data / DATA_REC).read_text(encoding="utf-8"))
    full = json.loads((data / "work/task294/thin-both/full.json").read_text(encoding="utf-8"))
    p = data / DATA_FILE
    f = rec["file"]
    bad = []
    if rec["rule"].get("k") != t299.K or rec["rule"].get("mate_cp") != t299.MATE_CP:
        bad.append("rule")
    if f["rows"] != ROWS or full["rows"] != ROWS or rec["source"]["full_sha256"] != full["sha256"] or \
            rec["source"]["full_rows"] != ROWS or rec["source"]["parts"] != 640:
        bad.append("rows or source")
    if Path(f["file"]).resolve() != p.resolve() or not p.exists() or p.stat().st_size != ROWS * 40 or len(f["sha256"]) != 64:
        bad.append(f"{p}: missing, moved or not {ROWS} rows")
    if bad:
        stop(f"T322: {p} is not this task's data: {bad}")
    return [(p, ROWS, f["sha256"])]


def ranges(rows=ROWS):
    """Task 313's 200 ranges (t290.ranges of the whole file), in file order."""
    full = t290.ranges(rows)
    assert len(full) == N_RANGES, "not Task 313's 200 ranges"
    return full


def planned_updates(files, epochs=EPOCHS):
    """The trainer plans ceil(rows / 1024) updates per range and epoch (t290.planned_updates)."""
    return epochs * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in ranges(rows))


def mark_data(data):
    """The file's identity (size, mtime, inode, ctime and its directory's) against the stamp Task 313 wrote after it
    read the file's sha256 back from the medium (12/2 23:54); compared before and after the training."""
    files = data_file(data)
    f = data / STAMP
    if not f.exists():
        stop(f"T322: Task 313's stamp {f} is missing (it is written only by Task 313's run after its sha256 read back)")
    rec = json.loads(f.read_text(encoding="utf-8"))["stamp"]
    if rec != t299.data_stamp(files) or rec[0]["sha256"] != files[0][2]:
        stop(f"T322: the data file is not the one whose sha256 Task 313 checked ({f})")
    print(f"T322_DATA rows={ROWS} ranges={N_RANGES} updates={planned_updates(files)} "
          f"(Task 313's base: {t258.history(data, REF_BASE)['updates']}) sha256={files[0][2][:12]}", flush=True)
    return files


# ---------------------------------------------------------------- code stamp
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


def code_files(repo):
    """CODE, every .py under trainer/, and every .py of this repository loaded as a module now (this script and the
    borrowed recipe: t299_dl_full, its private core t282_all_data and what they import)."""
    root = str(Path(repo).resolve()) + os.sep
    out = {str(Path(repo).resolve() / k) for k in CODE} | {str(p.resolve()) for p in (repo / "trainer").rglob("*.py")}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(root) and f.endswith(".py"):
            out.add(os.path.realpath(f))
    return sorted(f[len(root):] for f in out)


def check_code(repo, data):
    want = json.loads((data / START).read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T322_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T322_ENGINE_CHANGED")
    print(f"T322_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files):
    """Task 299's base arguments (t299.base_args_of: Task 313's 200 ranges of the file) with the values of --epochs,
    --lr and --lr-min-frac replaced, then Task 313's shape, the initial weights and the fast options (the selftest
    checks that this is Task 313's base command but for those)."""
    a = list(t299.base_args_of(data, repo, files))
    if "--init-weights" in [str(x) for x in a]:
        raise RuntimeError("T322: Task 299's base arguments already hold --init-weights")
    a = t272.replace_one(a, "--epochs", str(EPOCHS))
    a = t272.replace_one(a, "--lr", LR)
    a = t272.replace_one(a, "--lr-min-frac", MIN_FRAC)
    return [*a, *SHAPE_ARGS, "--init-weights", init_path(data), *FAST_ARGS, "--stop-file", data / STOP_FILE]


def fin_args(data):
    a = t272.replace_one(t299.core.fin_args(data), "--init-weights", data / "models" / BASE / "nnue_final.pt")
    return [*a, *SHAPE_ARGS, "--stop-file", data / STOP_FILE]


TOP_KEYS = ("batch_size", "lr_schedule", "lr_decay_frac", "lr_warmup_updates", "val_psv", "val_every_chunks",
            "chunk_order", "max_steps")                    # lr: checked by itself (it is changed)
CHANGED = ("out", "epochs", "lr", "lr_min_frac", "init_weights")   # the base's run_identity keys that differ (checked)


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
    """mine against Task 313's base's record: run_identity and the top keys the same but for CHANGED and FAST (the
    chunks and --psv-chunks are compared as they are: all 200 ranges, the sha256 the trainer read); the changed keys
    have this task's values; the epochs, the updates and the per-epoch ranges as planned."""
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
    if chunk_rows(a["chunks"]) != want_chunks(files) or mine.get("chunks") != a["chunks"]:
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


def init_loaded_problem(mine):
    """The validation loss before the first update is the adopted base's last one: the weights were loaded (a fresh
    model scores about 0.104 there, Task 313's init_val_loss)."""
    v = mine.get("init_val_loss")
    if not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v - T313_LAST_VAL) > INIT_VAL_TOL:
        return [f"init_val_loss {v} is not Task 313's last validation loss {T313_LAST_VAL} (+-{INIT_VAL_TOL})"]
    return []


def check_state(data, p=None):
    """Early (as Task 321): the base's first checkpoint (train_state.pt, written ten minutes in) holds the trainer's
    run_identity: its ranges (with the sha256 the trainer read at its start) must be the planned ranges of the data
    record and of Task 313's base's record, the fast options on, the epochs, lr, lr_min_frac and initial weights this
    task's. 0 = same, 5 = different (the run script stops the run), 2 = no checkpoint yet; a failed read exits 3."""
    import torch
    p = p or data / "models" / BASE / "train_state.pt"
    if not p.exists():
        return 2
    ri = torch.load(p, map_location="cpu", weights_only=False)["run_identity"]
    got = chunk_rows(ri["chunks"])
    ok_c = got == want_chunks(data_file(data)) == chunk_rows(t258.history(data, REF_BASE)["run_identity"]["chunks"])
    ok_f = all(ri.get(k) == v for k, v in FAST.items())
    ok_r = (ri.get("epochs"), ri.get("lr"), ri.get("lr_min_frac"), ri.get("init_weights")) == \
        (EPOCHS, float(LR), float(MIN_FRAC), str(init_path(data)))
    ok = ok_c and ok_f and ok_r
    print(f"T322_STATE_CHUNKS {'same' if ok else 'DIFFERENT'} ranges={len(got)} chunks={ok_c} fast={ok_f} "
          f"recipe={ok_r} {time.strftime('%F %T')}", flush=True)
    return 0 if ok else 5


def state_rc(data, p=None):
    """check_state's code, a failed read (an exception) as 3."""
    try:
        return check_state(data, p)
    except Exception as e:                           # noqa: BLE001 (any failed read: try again, do not stop)
        print(f"T322_STATE_READ_FAILED {type(e).__name__}: {e}", flush=True)
        return 3


def check_base(data, files):
    """After the base: the data stamp; the record against Task 313's base but for CHANGED and FAST; the weights were
    loaded (init_val_loss)."""
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        raise RuntimeError("after training: the data file is not the one whose sha256 was checked")
    mine = t258.history(data, BASE)
    bad = check_base_h(mine, t258.history(data, REF_BASE), files, data) + init_loaded_problem(mine)
    if bad:
        raise RuntimeError(f"{BASE} is not {REF_BASE}'s recipe continued with the epochs, the lr, the initial weights "
                           f"and the fast options changed: {bad}")
    print(f"T322_INIT_LOADED init_val_loss={mine['init_val_loss']:.8f} t313_last_val={T313_LAST_VAL:.8f}", flush=True)


def check_finish(data):
    mine, ref = t258.history(data, FIN), t258.history(data, REF_FIN)
    bad = identity_problem(mine, ref, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("n_train", "updates", "planned_updates", "epochs", "lr") if mine.get(k) != ref.get(k)]
    if mine["run_identity"].get("init_weights") != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    if bad:
        raise RuntimeError(f"{FIN} is not {REF_FIN}'s finish on {BASE}: {bad}")


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_losses(logs, data):
    h, ref = t272.first_chunk_loss(logs, BASE), t272.first_chunk_loss(logs, T299_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 299's first range loss {ref} is not the recorded {REF_FIRST}")
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T322_DIVERGENCE_CHECK first={h:.6f} ref_first={ref:.6f} limit={t272.DIVERGED * ref:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = val_losses(data, BASE)[-1], val_losses(data, REF_BASE)[-1]
    print(f"T322_VAL_DESCRIBED base={vb:.6f} t313={vr:.6f} first={h:.6f} t313_last_first={T313_LAST_FIRST:.6f} "
          f"(a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T322_LOSS_STOP: stop before the finish and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the next stage (the finish, the export): no non-finite loss anywhere in the stage's log (the watcher scans
    once a minute, so a last line may not have been seen yet) and no stop file (put by the watcher or by hand)."""
    import re
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T322_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T322_STOP_PRESENT {data / STOP_FILE}: not going on to the next stage")
    print(f"T322_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """Task 313's export (t313_sfnn_full.export): export_sfnn.py export into a fresh directory and its gate (300
    positions + the king-rank positions, the unmodified SFNN 1536 Linux build), then an atomic move to eval_dirs/<name>
    and the stamp in work/task322/exports.json."""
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
    print(f"T322_EXPORTED {name} sha256={want}", flush=True)


def stop_present(data, what):
    """Before the base or the finish starts (a STOP put by hand must keep the next stage from starting)."""
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T322_STOP_PRESENT {data / STOP_FILE}: {what} not started")


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not exported_ok(data, FIN):
        stop(f"T322_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        check_code(repo, data)
        check_init(data)
        stop_present(data, BASE)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files), BASE)
        print(f"T322_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, files)
    check_losses(logs, data)
    stage_gate(logs, data, BASE)
    print(f"T322_BASE_VAL {['%.6f' % v for v in val_losses(data, BASE)]}", flush=True)
    fout = data / "models" / FIN
    if not t247.trained(fout):
        check_code(repo, data)
        stop_present(data, FIN)
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data), FIN)
        print(f"T322_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    check_code(repo, data)
    if not exported_ok(data, FIN):
        stage_gate(logs, data, FIN)
    export(repo, data, logs, py, env, FIN)
    mark_data(data)                                   # the data's identity once more after the training
    check_init(data)                                  # the adopted base is untouched
    print(f"T322_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    """Its inner calls' T322_ lines (check_state, stage_gate) go to a buffer, so that the run log holds only the real
    run's T322_STATE_CHUNKS / T322_STAGE_GATE lines."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        _selftest(repo, data)
    print(f"T322_SELFTEST ok (rows {ROWS} in {N_RANGES} ranges; updates {UPDATES}; lr {LR} -> 6e-7)", flush=True)


def _selftest(repo, data):
    sys.path.insert(0, str(repo))
    from trainer.update_lr import learning_rate
    files = [(Path("/x/dk_full.bin"), ROWS, "f" * 64)]
    r = [str(x) for x in t299.base_args_of(data, repo, files)]
    a = [str(x) for x in base_args(data, repo, files)]
    tail = [*SHAPE_ARGS, "--init-weights", str(init_path(data)), *FAST_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert len(a) == len(r) + len(tail) and a[len(r):] == tail
    diff = [(r[i - 1], a[i], r[i]) for i in range(len(r)) if a[i] != r[i]]   # only the values of three flags
    assert diff == sorted([("--epochs", "4", "8"), ("--lr", LR, "6e-5"), ("--lr-min-frac", MIN_FRAC, "0.01")],
                          key=lambda x: r.index(x[0])), diff
    for k in ("--epochs", "--lr", "--lr-min-frac", "--psv-chunks", "--init-weights", "--seed", "--lr-schedule",
              "--lr-decay-frac"):
        assert a.count(k) == 1, k
    assert "--lr-warmup-updates" not in a
    assert (a[a.index("--lr-schedule") + 1], a[a.index("--lr-decay-frac") + 1], a[a.index("--seed") + 1]) == \
        ("wsd", "1", "20260625")
    fd = [a[i + 1] for i, x in enumerate(a) if x == "--feature-dim"]
    assert fd[-1] == "1536", fd                                  # the last wins (as Task 313)
    for k in ("--fused-ft", "--lazy-ft-adam", "--checkpoint-on-timer", "--chunk-ahead", "--resume"):
        assert k in a, k
    for k in ("--wdl-weight", "--row-weight"):                   # --sfnn-fused-tail needs the plain wdl MSE
        assert k not in a, k
    assert a[a.index("--psv-chunks") + 1] == t299.specs(files) == \
        ",".join(f"/x/dk_full.bin:{lo}:{hi}" for lo, hi in t290.ranges(ROWS))
    f = [str(x) for x in fin_args(data)]
    rf = [str(x) for x in t299.core.fin_args(data)]
    assert f[len(rf):] == [*SHAPE_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert f[f.index("--init-weights") + 1] == str(data / "models" / BASE / "nnue_final.pt")
    assert [x for x in f[:len(rf)] if "nnue_final.pt" not in x] == [x for x in rf if "nnue_final.pt" not in x]
    for k in FAST_ARGS[:2]:
        assert k not in f, k
    # the base command is Task 313's base command but for --epochs, --lr, --lr-min-frac, --init-weights and the fast
    # options; the finish is Task 313's finish but for its initial weights and the stop file
    import t313_sfnn_full as t313                     # read only, for this comparison (not loaded by train)
    b13 = [str(x).replace("work/task313/STOP", "work/task322/STOP") for x in t313.base_args(data, repo, files)]
    cut = len(r) + len(SHAPE_ARGS)
    a_wo = a[:cut] + a[cut + 2 + len(FAST_ARGS):]
    assert a[cut:cut + 2 + len(FAST_ARGS)] == ["--init-weights", str(init_path(data)), *FAST_ARGS]
    d13 = [b13[i - 1] for i in range(len(b13)) if a_wo[i] != b13[i]]
    assert len(a_wo) == len(b13) and sorted(d13) == sorted(["--epochs", "--lr", "--lr-min-frac"]), d13
    f13 = [str(x) for x in t313.fin_args(data)]
    assert [x for x in f if "nnue_final.pt" not in x and "STOP" not in x] == \
        [x for x in f13 if "nnue_final.pt" not in x and "STOP" not in x]
    del sys.modules["t313_sfnn_full"]
    # the learning rate: update k here is update 24,978,544 + k of a twelve-epoch schedule (6e-5 down to 1%)
    assert planned_updates(files) == UPDATES == 12_489_272 and REF_UPDATES == 24_978_544 == 2 * UPDATES
    assert planned_updates(files, REF_EPOCHS) == REF_UPDATES == t258.history(data, REF_BASE)["updates"]
    for k in (1, 2, 1000, UPDATES // 3, UPDATES // 2, UPDATES - 1, UPDATES):
        mine = learning_rate("wsd", k, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC))
        twelve = learning_rate("wsd", REF_UPDATES + k, 3 * UPDATES, 6e-5, 0, 1.0, 0.01)
        assert abs(mine - twelve) <= 1e-9 * twelve, (k, mine, twelve)
    assert abs(learning_rate("wsd", UPDATES, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 6e-7) < 1e-15
    assert abs(learning_rate("wsd", 1, UPDATES, float(LR), 0, 1.0, float(MIN_FRAC)) - 2.04e-5) < 1e-11
    assert abs(learning_rate("wsd", REF_UPDATES, REF_UPDATES, 6e-5, 0, 1.0, 0.01) - 6e-7) < 1e-15
    # ranges: 200, whole file, the last one shorter
    rr = ranges(ROWS)
    assert len(rr) == 200 and rr[0][0] == 0 and rr[-1][1] == ROWS and all(rr[i][1] == rr[i + 1][0] for i in range(199))
    assert sum(-(-(hi - lo) // 1024) for lo, hi in rr) == PER_EPOCH
    cf = code_files(repo)
    for k in ("experiments/alphazero/t322_resume1536.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py",
              "trainer/sfnn_tail.py", "trainer/ft_fused.py", "trainer/update_lr.py",
              "experiments/net_shape/export_sfnn.py", "experiments/alphazero/t322_run.sh"):
        assert k in cf, k
    assert "experiments/alphazero/t313_sfnn_full.py" not in cf   # removed from sys.modules above
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), T299_BASE) - REF_FIRST) < 1e-9
    ref = t258.history(data, REF_BASE)
    assert abs(ref["history"][-1]["chunks"][0]["train_loss"] - T313_LAST_FIRST) < 1e-15
    assert abs(ref["history"][-1]["val_loss"] - T313_LAST_VAL) < 1e-15 and ref["init_val_loss"] > 0.1
    assert ref["run_identity"]["init_weights"] is None and ref["run_identity"]["epochs"] == 8
    # identity: Task 313's base record with the changed keys at this task's values passes; any other key fails
    real = data_file(data)
    good = json.loads(json.dumps(ref))
    good["run_identity"].update(FAST, out="o", epochs=EPOCHS, lr=float(LR), lr_min_frac=float(MIN_FRAC),
                                init_weights=str(init_path(data)))
    per = [hi - lo for lo, hi in rr]
    good.update(epochs=EPOCHS, updates=UPDATES, planned_updates=UPDATES, lr=float(LR), init_val_loss=0.0160904,
                history=[dict(epoch=k + 1, partial_epoch=False, updates=(k + 1) * PER_EPOCH,
                              chunks=[dict(chunk=i, rows=x) for i, x in enumerate(per)]) for k in range(EPOCHS)])
    assert check_base_h(good, ref, real, data) == [], check_base_h(good, ref, real, data)
    assert init_loaded_problem(good) == []
    for key, val, want in (("lr", 1.0, "lr"), ("ft_warps", "4,4,4,4", "ft_warps"), ("sfnn", False, "sfnn"),
                           ("seed", 1, "seed"), ("lr_min_frac", 0.01, "lr/lr_min_frac"),
                           ("init_weights", "/x.pt", "init_weights"), ("epochs", 8, "epochs")):
        bad = json.loads(json.dumps(good))
        bad["run_identity"][key] = val
        assert any(x.startswith(want) for x in check_base_h(bad, ref, real, data)), (key, check_base_h(bad, ref, real, data))
    bad = json.loads(json.dumps(good))
    del bad["run_identity"]["sfnn_fused_tail"]
    assert "sfnn_fused_tail=None (ref None)" in check_base_h(bad, ref, real, data)
    bad = json.loads(json.dumps(good))
    bad["batch_size"] = 2048
    assert "top batch_size" in check_base_h(bad, ref, real, data)
    bad = json.loads(json.dumps(good))
    bad["lr"] = 6e-5
    assert any(x.startswith("lr/") for x in check_base_h(bad, ref, real, data))
    bad = json.loads(json.dumps(good))
    bad["history"][1]["chunks"][199]["rows"] = 1
    assert check_base_h(bad, ref, real, data) == ["epoch 2: ranges, order or updates"]
    bad = json.loads(json.dumps(good))
    bad["history"] = bad["history"][:2]
    assert any("epochs/updates/n_train" in x for x in check_base_h(bad, ref, real, data))
    bad = json.loads(json.dumps(good))
    bad["run_identity"]["chunks"] = bad["run_identity"]["chunks"][:60]
    assert any(x.startswith("chunks") for x in check_base_h(bad, ref, real, data))
    odd = json.loads(json.dumps(ref))
    odd["run_identity"]["ft_warps"] = "4,4,4,4"
    assert "ft_warps=4,4,16,4 (ref 4,4,4,4)" in check_base_h(good, odd, real, data)
    for v in (None, float("nan"), 0.104, T313_LAST_VAL + 3e-5):
        bad = dict(good, init_val_loss=v)
        assert init_loaded_problem(bad) != [], v
    # the data: Task 313's stamp is this file's, and the planned ranges are Task 313's base's record
    assert json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"][0]["sha256"] == \
        json.loads((data / DATA_REC).read_text(encoding="utf-8"))["file"]["sha256"]
    want_real = want_chunks(real)
    assert want_real == chunk_rows(ref["run_identity"]["chunks"]), "the planned ranges are not Task 313's record"
    assert ref["run_identity"]["psv_chunks"] == t299.specs(real)
    with tempfile.TemporaryDirectory() as td:          # check_state: none -> 2, planned -> 0, one sha off -> 5,
        import torch                                    # fast off -> 5, other lr / init / epochs -> 5, bad file -> 3
        td = Path(td)
        assert check_state(data, td / "none.pt") == 2
        chunks = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_real]
        rec = dict(chunks=chunks, epochs=EPOCHS, lr=float(LR), lr_min_frac=float(MIN_FRAC),
                   init_weights=str(init_path(data)), **FAST)
        torch.save(dict(run_identity=rec), td / "s.pt")
        assert check_state(data, td / "s.pt") == 0
        for key, val in (("epochs", 8), ("lr", 6e-5), ("lr_min_frac", 0.01), ("init_weights", None),
                         ("sfnn_fused_tail", None), ("ft_warps", "4,4,4,4")):
            torch.save(dict(run_identity=dict(rec, **{key: val})), td / "s.pt")
            assert check_state(data, td / "s.pt") == 5, key
        c2 = json.loads(json.dumps(chunks))
        c2[7]["source"]["sha256"] = "0" * 64
        torch.save(dict(run_identity=dict(rec, chunks=c2)), td / "s.pt")
        assert check_state(data, td / "s.pt") == 5
        torch.save(dict(run_identity=dict(rec, chunks=chunks[:60])), td / "s.pt")
        assert check_state(data, td / "s.pt") == 5
        (td / "bad.pt").write_bytes(b"not a checkpoint")
        assert state_rc(data, td / "bad.pt") == 3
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
    assert names() == [BASE, FIN]
    with tempfile.TemporaryDirectory() as td:          # stop_present
        td = Path(td)
        stop_present(td, "x")
        (td / STOP_FILE).parent.mkdir(parents=True)
        (td / STOP_FILE).touch()
        try:
            stop_present(td, "x")
            raise AssertionError("stop_present passed")
        except RuntimeError as e:
            assert "T322_STOP_PRESENT" in str(e)
    with tempfile.TemporaryDirectory() as td:          # check_init: the registered file passes, another fails
        td = Path(td)
        (td / "models" / REF_BASE).mkdir(parents=True)
        (td / "models" / REF_BASE / "nnue_final.pt").write_bytes(b"x")
        try:
            check_init(td)
            raise AssertionError("check_init passed")
        except RuntimeError as e:
            assert "T322_INIT_CHANGED" in str(e)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    repo = Path(HERE).parents[1]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if cmd == "start":
        mark_code(repo, data)
        mark_data(data)
        check_init(data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "checkstate":
        sys.exit(state_rc(data))
    elif cmd == "trained":
        sys.exit(0 if exported_ok(data, FIN) else 1)
    elif cmd == "names":
        print("\n".join(names()))
    elif cmd == "selftest":
        selftest(repo, data)
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
