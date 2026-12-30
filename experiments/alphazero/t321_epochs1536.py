#!/usr/bin/env python3
"""Task 321 (評価関数の形, reports/task321_epochs1536.md): the adopted shape (SFNN 1536) and recipe on a small frame of
Task 313's self-relabelled data, trained twice with only the number of epochs changed (3 and 6), to see whether more
epochs (updates) pay for the big shape before the production run's epochs are doubled. A copy of t316_half512.py
(Task 316: a subset of the same file's ranges, more epochs, the same data stamp) with Task 313's shape and export
(t313_sfnn_full.py); what changed against t316_half512.py:

    rows    60 of Task 313's 200 ranges: those with index % 10 in (0, 3, 6) (0, 3, 6, 10, 13, 16, ..., 196), whole,
            in file order: 959,250,000 rows, every one also in Task 313's base
    arms    two bases + finishes, E3 then E6, the same command but --epochs 3 / 6 (2,810,340 / 5,620,680 updates; the
            wsd schedule, lr 6e-5 linear to 1% over all the arm's updates, so the arms differ in the schedule too)
    shape   + --halfka-hm --sfnn --feature-dim 1536 (Task 313's EXTRA_ARGS) on the base and the finish
    fast    + --sfnn-fused-tail --ft-warps 4,4,16,4 on the bases only (trainer_speed_1536.md section 4: the same bits as
            the default path; the finish has no CHUNK_TIMING and takes minutes, so it stays Task 313's finish exactly)
    checks  each base's run_identity is Task 313's base's but for the output, the rows, the epochs and the two fast keys
            (which must have their values and be absent in Task 313's); E6's is E3's but for the output and the epochs;
            the trainer's record of the ranges is Task 313's base's record of the 60 ranges; the checkpoint check
            (checkstate) also asks for the two fast keys
    export  Task 313's (export_sfnn.py export + gate on the unmodified SFNN 1536 build), stamps in work/task321
    names   task321_*, work/task321, T321_

TRAINING ONLY: the games and the verdict are a later step of the report (section 3), reviewed before any game.
The data file's sha256 is not read again (as Tasks 315 and 316): its identity is compared with the stamp Task 313 wrote
after reading it back. The stop file (work/task321/STOP) pauses the trainer on purpose: it writes its checkpoint and
exits; the same command after removing the file resumes (the trainer refuses a resume with other fast options).

    python t321_epochs1536.py start          the code stamp and the data's checks
    python t321_epochs1536.py train          E3 then E6: base, finish, export each (GPU; resumes from checkpoints)
    python t321_epochs1536.py checkstate E   arm E's base's first checkpoint read the planned ranges with the fast
                                             options (0 same, 5 not, 2 none yet, 3 a failed read)
    python t321_epochs1536.py trained        exit 0 when both exports are done
    python t321_epochs1536.py names          the four names (base and finish of E3, then of E6)
    python t321_epochs1536.py selftest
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

TAG = "task321"
WORK = "work/task321"
DATA_WORK = "work/task313"                                 # Task 313's data (read only)
ARMS = (3, 6)                                              # epochs; trained in this order
NAMES = {e: (f"{TAG}_base_dk15b-r60-sfnn1536-e{e}", f"{TAG}_fin_dk15b-r60-sfnn1536-e{e}") for e in ARMS}
REF_BASE, REF_FIN = "task313_base_dk15b-full-sfnn1536-e8", "task313_fin_dk15b-full-sfnn1536-e8"   # the adopted eval's
T299_BASE = t299.BASE                                      # Task 299's base: the first-range divergence line (as 313)
SHAPE_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]       # Task 313's EXTRA_ARGS
FAST_ARGS = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]          # the bases only
FAST = {"sfnn_fused_tail": True, "ft_warps": "4,4,16,4"}   # their run_identity keys (absent in Task 313's record)
DATA_FILE = f"{DATA_WORK}/data/dk_full.bin"                # a link to the medium where make_full_dk.py wrote it
DATA_REC = f"{DATA_WORK}/data/dk_full.json"
ROWS = 3_197_210_834                                       # the file's rows (full_thin.bin's, Task 294's full.json)
PICK = (0, 3, 6)                                           # range index % 10
N_RANGES = 60
SUB_ROWS = N_RANGES * t290.RANGE                           # 959,250,000 rows trained on
PER_EPOCH = N_RANGES * 15_613                              # ceil(15,987,500 / 1024) updates a range
STAMP = f"{DATA_WORK}/data_stamp.json"                    # Task 313's: written after its sha256 read back
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"                                 # --stop-file: pause (checkpoint, exit 75); remove and rerun
REF_FIRST = 0.032096142    # Task 299's base: epoch 1, range 1's train_loss (its log); the watcher stops at 2x this
T313_FIRST = 0.03460590065940504   # Task 313's base: the same first range (range 0), seed and lr start (a description)
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/alphazero/t321_run.sh", "experiments/alphazero/t282_all_data.py",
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
    return [n for e in ARMS for n in NAMES[e]]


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
        stop(f"T321: {p} is not this task's data: {bad}")
    return [(p, ROWS, f["sha256"])]


def pick_index():
    return [k for k in range(200) if k % 10 in PICK]


def sub_ranges(rows=ROWS):
    """Task 313's ranges (t290.ranges of the whole file) whose index % 10 is in PICK, in file order, all whole."""
    full = t290.ranges(rows)
    assert len(full) == 200, "not Task 313's 200 ranges"
    out = [full[k] for k in pick_index()]
    assert len(out) == N_RANGES and all(hi - lo == t290.RANGE for lo, hi in out)
    return out


def specs(files):
    """--psv-chunks: the picked ranges of the (one) file, in file order (t299.specs's form path:lo:hi)."""
    return ",".join(f"{p}:{lo}:{hi}" for p, rows, _ in files for lo, hi in sub_ranges(rows))


def planned_updates(files, epochs):
    """The trainer plans ceil(rows / 1024) updates per range and epoch (t290.planned_updates)."""
    return epochs * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in sub_ranges(rows))


def mark_data(data):
    """The file's identity (size, mtime, inode, ctime and its directory's) against the stamp Task 313 wrote after it
    read the file's sha256 back from the medium (12/2 23:54); compared before and after the training."""
    files = data_file(data)
    f = data / STAMP
    if not f.exists():
        stop(f"T321: Task 313's stamp {f} is missing (it is written only by Task 313's run after its sha256 read back)")
    rec = json.loads(f.read_text(encoding="utf-8"))["stamp"]
    if rec != t299.data_stamp(files) or rec[0]["sha256"] != files[0][2]:
        stop(f"T321: the data file is not the one whose sha256 Task 313 checked ({f})")
    u = {e: planned_updates(files, e) for e in ARMS}
    print(f"T321_DATA rows={SUB_ROWS} of {ROWS} ranges={N_RANGES} updates E3={u[3]} E6={u[6]} "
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
                                       engine={ENGINE[0]: ENGINE[1]}), indent=1), encoding="utf-8")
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
        stop(f"T321_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T321_ENGINE_CHANGED")
    print(f"T321_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files, epochs):
    """Task 299's base arguments (t299.base_args_of) with the picked ranges and the arm's epochs (only the values of
    --psv-chunks and --epochs are replaced), then Task 313's shape and the fast options (the selftest checks it)."""
    a = list(t299.base_args_of(data, repo, files))
    a[a.index("--psv-chunks") + 1] = specs(files)
    a[a.index("--epochs") + 1] = str(epochs)
    return [*a, *SHAPE_ARGS, *FAST_ARGS, "--stop-file", data / STOP_FILE]


def fin_args(data, epochs):
    a = t272.replace_one(t299.core.fin_args(data), "--init-weights", data / "models" / NAMES[epochs][0] / "nnue_final.pt")
    return [*a, *SHAPE_ARGS, "--stop-file", data / STOP_FILE]


TOP_KEYS = ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_min_frac", "lr_warmup_updates", "val_psv",
            "val_every_chunks", "chunk_order", "max_steps")


def identity_problem(mine, ref, skip, extra=None):
    """mine's run_identity is ref's but for `skip` and the `extra` keys, which must have their values in mine and be
    absent in ref (code r1 mid 5: a ref holding the key with any value fails)."""
    extra = extra or {}
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in (*skip, *extra) and a.get(k) != b.get(k)]
    for key, value in extra.items():
        if a.get(key) != value or key in b:
            bad.append(f"{key}={a.get(key)} (ref {b.get(key)})")
    bad += [f"top {k}" for k in TOP_KEYS if mine.get(k) != ref.get(k)]
    return bad


SKIP_BASE = ("out", "psv_chunks", "chunks", "epochs")   # checked below


def want_chunks(files):
    return [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in sub_ranges(rows)]


def chunk_rows(chunks):
    return [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in chunks]


def ref_sub_chunks(data):
    """Task 313's base's record of its 200 ranges, the picked 60 (the same file, sha256, size and bounds)."""
    allc = chunk_rows(t258.history(data, REF_BASE)["run_identity"]["chunks"])
    assert len(allc) == 200
    return [allc[k] for k in pick_index()]


def check_base_h(mine, ref, files, epochs):
    """mine (arm `epochs`) against Task 313's base's record: run_identity and the top keys the same but for SKIP_BASE
    and FAST; the rows, the trainer's record of the ranges, the epochs, the updates and the per-epoch ranges as planned."""
    bad = identity_problem(mine, ref, SKIP_BASE, FAST)
    a = mine["run_identity"]
    if a.get("psv_chunks") != specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    got = chunk_rows(a["chunks"])
    if got != want_chunks(files) or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    want = planned_updates(files, epochs)
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (epochs, epochs, epochs) or \
            not (mine.get("planned_updates") == mine.get("updates") == want == epochs * PER_EPOCH) or \
            mine.get("n_train") != SUB_ROWS:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{epochs}/{want}/{SUB_ROWS}")
    per = [hi - lo for _, r, _ in files for lo, hi in sub_ranges(r)]
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * PER_EPOCH:
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def arms_problem(m6, m3):
    """E6's base record is E3's but for the output and the epochs (and the counts that follow from the epochs)."""
    bad = identity_problem(m6, m3, ("out", "epochs"))
    if m6["run_identity"].get("chunks") != m3["run_identity"].get("chunks"):
        bad.append("chunks differ between the arms")
    return bad


def check_state(data, epochs, p=None):
    """Early (Task 315's code r1 mid 1, as Task 316): the arm's base's first checkpoint (train_state.pt, written ten
    minutes in) holds the trainer's run_identity: its ranges (with the sha256 the trainer read at its start) must be the
    planned ranges of the data record and of Task 313's base's record, and the fast options must be on (else the run
    is not the one the time estimate and the review saw). 0 = same, 5 = different (the run script stops the run),
    2 = no checkpoint yet; a failed read exits 3 from main (the watcher tries again the next minute)."""
    import torch
    p = p or data / "models" / NAMES[epochs][0] / "train_state.pt"
    if not p.exists():
        return 2
    ri = torch.load(p, map_location="cpu", weights_only=False)["run_identity"]
    got = chunk_rows(ri["chunks"])
    ok_c = got == want_chunks(data_file(data)) == ref_sub_chunks(data)
    ok_f = all(ri.get(k) == v for k, v in FAST.items()) and ri.get("epochs") == epochs
    ok = ok_c and ok_f
    print(f"T321_STATE_CHUNKS E{epochs} {'same' if ok else 'DIFFERENT'} ranges={len(got)} chunks={ok_c} fast={ok_f} "
          f"{time.strftime('%F %T')}", flush=True)
    return 0 if ok else 5


def state_rc(data, epochs, p=None):
    """check_state's code, a failed read (an exception) as 3."""
    try:
        return check_state(data, epochs, p)
    except Exception as e:                           # noqa: BLE001 (any failed read: try again, do not stop)
        print(f"T321_STATE_READ_FAILED {type(e).__name__}: {e}", flush=True)
        return 3


def check_base(data, files, epochs):
    """After a base: the data stamp; the record against Task 313's base but for SKIP_BASE and FAST; the ranges against
    Task 313's base's record of the picked ranges; for E6 also against E3's record."""
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        raise RuntimeError("after training: the data file is not the one whose sha256 was checked")
    name = NAMES[epochs][0]
    mine = t258.history(data, name)
    bad = check_base_h(mine, t258.history(data, REF_BASE), files, epochs)
    if chunk_rows(mine["run_identity"]["chunks"]) != ref_sub_chunks(data):
        bad.append(f"chunks are not {REF_BASE}'s picked ranges")
    if epochs != ARMS[0]:
        bad += [f"vs E{ARMS[0]}: {x}" for x in arms_problem(mine, t258.history(data, NAMES[ARMS[0]][0]))]
    if bad:
        raise RuntimeError(f"{name} is not {REF_BASE}'s recipe with the rows, the epochs and the fast options changed: "
                           f"{bad}")


def check_finish(data, epochs):
    fin, base = NAMES[epochs][1], NAMES[epochs][0]
    mine, ref = t258.history(data, fin), t258.history(data, REF_FIN)
    bad = identity_problem(mine, ref, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("n_train", "updates", "planned_updates", "epochs") if mine.get(k) != ref.get(k)]
    if mine["run_identity"].get("init_weights") != str(data / "models" / base / "nnue_final.pt"):
        bad.append("init_weights")
    if bad:
        raise RuntimeError(f"{fin} is not {REF_FIN}'s finish on {base}: {bad}")


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_losses(logs, data, epochs):
    name = NAMES[epochs][0]
    h, ref = t272.first_chunk_loss(logs, name), t272.first_chunk_loss(logs, T299_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 299's first range loss {ref} is not the recorded {REF_FIRST}")
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T321_DIVERGENCE_CHECK E{epochs} first={h:.6f} ref_first={ref:.6f} limit={t272.DIVERGED * ref:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = val_losses(data, name)[-1], val_losses(data, REF_BASE)[-1]
    print(f"T321_VAL_DESCRIBED E{epochs} base={vb:.6f} t313={vr:.6f} first={h:.6f} t313_first={T313_FIRST:.6f} "
          f"(a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T321_LOSS_STOP: stop before the finish and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the next stage (the finish, the export): no non-finite loss anywhere in the stage's log (the watcher scans
    once a minute, so a last line may not have been seen yet) and no stop file (put by the watcher or by hand)."""
    import re
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T321_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T321_STOP_PRESENT {data / STOP_FILE}: not going on to the next stage")
    print(f"T321_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """Task 313's export (t313_sfnn_full.export): export_sfnn.py export into a fresh directory and its gate (300
    positions + the king-rank positions, the unmodified SFNN 1536 Linux build), then an atomic move to eval_dirs/<name>
    and the stamp in work/task321/exports.json."""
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
    print(f"T321_EXPORTED {name} sha256={want}", flush=True)


def stop_present(data, what):
    """Before each base or finish starts (code r1 mid 4: a STOP put while E3 exported must keep E6 from starting its
    fifty-minute read of the data)."""
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T321_STOP_PRESENT {data / STOP_FILE}: {what} not started")


def train_arm(repo, data, logs, py, env, files, epochs):
    base, fin = NAMES[epochs]
    out = data / "models" / base
    if not t247.trained(out):
        check_code(repo, data)
        stop_present(data, base)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files, epochs), base)
        print(f"T321_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, files, epochs)
    check_losses(logs, data, epochs)
    stage_gate(logs, data, base)
    print(f"T321_BASE_VAL E{epochs} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    fout = data / "models" / fin
    if not t247.trained(fout):
        check_code(repo, data)
        stop_present(data, fin)
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, epochs), fin)
        print(f"T321_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, epochs)
    check_code(repo, data)
    if not exported_ok(data, fin):
        stage_gate(logs, data, fin)
    export(repo, data, logs, py, env, fin)


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not all(exported_ok(data, NAMES[e][1]) for e in ARMS):
        stop(f"T321_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    for e in ARMS:
        train_arm(repo, data, logs, py, env, files, e)
    mark_data(data)                                   # the data's identity once more after both arms
    print(f"T321_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    """Its inner calls' T321_ lines (check_state, stage_gate) go to a buffer, so that the run log holds only the real
    run's T321_STATE_CHUNKS / T321_STAGE_GATE lines (code r1 mid 1)."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        u3, u6 = _selftest(repo, data)
    print(f"T321_SELFTEST ok (rows {SUB_ROWS} in {N_RANGES} ranges; updates E3 {u3}, E6 {u6})", flush=True)


def _selftest(repo, data):
    files = [(Path("/x/dk_full.bin"), ROWS, "f" * 64)]
    r = [str(x) for x in t299.base_args_of(data, repo, files)]
    for e in ARMS:
        a = [str(x) for x in base_args(data, repo, files, e)]
        tail = [*SHAPE_ARGS, *FAST_ARGS, "--stop-file", str(data / STOP_FILE)]
        assert len(a) == len(r) + len(tail) and a[len(r):] == tail
        diff = [i for i in range(len(r)) if a[i] != r[i]]           # only the values of --psv-chunks and --epochs
        assert diff == sorted([r.index("--psv-chunks") + 1, r.index("--epochs") + 1]), diff
        assert a[a.index("--epochs") + 1] == str(e) and r[r.index("--epochs") + 1] == "8"
        assert a.count("--psv-chunks") == 1 and a.count("--epochs") == 1
        assert a[a.index("--seed") + 1] == "20260625"
        fd = [a[i + 1] for i, x in enumerate(a) if x == "--feature-dim"]
        assert fd[-1] == "1536", fd                                  # the last wins (as Task 313)
        for k in ("--fused-ft", "--lazy-ft-adam", "--checkpoint-on-timer", "--chunk-ahead", "--resume"):
            assert k in a, k
        for k in ("--wdl-weight", "--row-weight"):                   # --sfnn-fused-tail needs the plain wdl MSE
            assert k not in a, k
        f = [str(x) for x in fin_args(data, e)]
        rf = [str(x) for x in t299.core.fin_args(data)]
        assert f[len(rf):] == [*SHAPE_ARGS, "--stop-file", str(data / STOP_FILE)]
        assert f[f.index("--init-weights") + 1] == str(data / "models" / NAMES[e][0] / "nnue_final.pt")
        assert [x for x in f[:len(rf)] if "nnue_final.pt" not in x] == [x for x in rf if "nnue_final.pt" not in x]
        for k in FAST_ARGS[:2]:
            assert k not in f, k
    # the base command is Task 313's base command but for --psv-chunks, --epochs and the fast options
    import t313_sfnn_full as t313                     # read only, for this comparison (not loaded by train)
    a3 = [str(x) for x in base_args(data, repo, files, 3)]
    b13 = [str(x) for x in t313.base_args(data, repo, files)]
    b13 = [x.replace("work/task313/STOP", "work/task321/STOP") for x in b13]
    a3_wo = a3[:len(r) + len(SHAPE_ARGS)] + a3[len(r) + len(SHAPE_ARGS) + len(FAST_ARGS):]
    d13 = [i for i in range(len(b13)) if a3_wo[i] != b13[i]]
    assert len(a3_wo) == len(b13) and d13 == sorted([r.index("--psv-chunks") + 1, r.index("--epochs") + 1]), d13
    f13 = [str(x) for x in t313.fin_args(data)]
    f3 = [str(x) for x in fin_args(data, 3)]
    assert [x for x in f3 if "nnue_final.pt" not in x and "STOP" not in x] == \
        [x for x in f13 if "nnue_final.pt" not in x and "STOP" not in x]
    del sys.modules["t313_sfnn_full"]
    # the picked ranges: 60, index % 10 in (0, 3, 6), whole, in file order
    sr, full = sub_ranges(ROWS), t290.ranges(ROWS)
    assert len(sr) == 60 and sr == [full[k] for k in range(200) if k % 10 in (0, 3, 6)]
    assert sr[0] == full[0] and sr[-1] == full[196] and sum(hi - lo for lo, hi in sr) == SUB_ROWS == 959_250_000
    assert all(sr[i][0] < sr[i + 1][0] for i in range(59))
    assert a3[a3.index("--psv-chunks") + 1] == ",".join(f"/x/dk_full.bin:{lo}:{hi}" for lo, hi in sr)
    u3, u6 = planned_updates(files, 3), planned_updates(files, 6)
    assert (u3, u6) == (2_810_340, 5_620_680) == (3 * PER_EPOCH, 6 * PER_EPOCH)
    assert u3 == t290.planned_updates(SUB_ROWS, 3) and u6 == 2 * u3
    assert t258.history(data, REF_BASE)["updates"] == 24_978_544
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), T299_BASE) - REF_FIRST) < 1e-9
    assert abs(t258.history(data, REF_BASE)["history"][0]["chunks"][0]["train_loss"] - T313_FIRST) < 1e-15
    cf = code_files(repo)
    for k in ("experiments/alphazero/t321_epochs1536.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py",
              "trainer/sfnn_tail.py", "trainer/ft_fused.py", "experiments/net_shape/export_sfnn.py"):
        assert k in cf, k
    assert "experiments/alphazero/t313_sfnn_full.py" not in cf   # removed from sys.modules above
    # identity: Task 313's base record with the rows, epochs and fast keys changed passes; any other key fails
    ref = t258.history(data, REF_BASE)
    for e in ARMS:
        mine = json.loads(json.dumps(ref))
        mine["run_identity"].update(FAST, out="o", epochs=e)
        assert identity_problem(mine, ref, SKIP_BASE, FAST) == []
        bad = json.loads(json.dumps(mine))
        bad["run_identity"]["lr"] = 1.0
        assert identity_problem(bad, ref, SKIP_BASE, FAST) == ["lr"]
        bad = json.loads(json.dumps(mine))
        bad["run_identity"]["ft_warps"] = "4,4,4,4"
        assert identity_problem(bad, ref, SKIP_BASE, FAST) == ["ft_warps=4,4,4,4 (ref None)"]
        bad = json.loads(json.dumps(mine))
        del bad["run_identity"]["sfnn_fused_tail"]
        assert identity_problem(bad, ref, SKIP_BASE, FAST) == ["sfnn_fused_tail=None (ref None)"]
        bad = json.loads(json.dumps(mine))
        bad["run_identity"]["sfnn"] = False
        assert identity_problem(bad, ref, SKIP_BASE, FAST) == ["sfnn"]
        bad = json.loads(json.dumps(mine))
        bad["batch_size"] = 2048
        assert identity_problem(bad, ref, SKIP_BASE, FAST) == ["top batch_size"]
        assert "epochs/updates/n_train" in " ".join(check_base_h(mine, ref, files, e))
        odd = json.loads(json.dumps(ref))
        odd["run_identity"]["ft_warps"] = "4,4,4,4"
        assert identity_problem(mine, odd, SKIP_BASE, FAST) == ["ft_warps=4,4,16,4 (ref 4,4,4,4)"]
    # check_base_h on a made record of the planned run passes; a wrong per-epoch range or epoch count fails
    want_c = want_chunks(files)
    rec_chunks = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_c]
    per = [hi - lo for lo, hi in sub_ranges(ROWS)]
    made = {}
    for e in ARMS:
        good = json.loads(json.dumps(ref))
        good["run_identity"].update(FAST, out=f"o{e}", epochs=e, psv_chunks=specs(files), chunks=rec_chunks)
        good.update(chunks=rec_chunks, epochs=e, updates=e * PER_EPOCH, planned_updates=e * PER_EPOCH, n_train=SUB_ROWS,
                    history=[dict(epoch=k + 1, partial_epoch=False, updates=(k + 1) * PER_EPOCH,
                                  chunks=[dict(chunk=i, rows=x) for i, x in enumerate(per)]) for k in range(e)])
        assert check_base_h(good, ref, files, e) == [], check_base_h(good, ref, files, e)
        made[e] = good
        bad = json.loads(json.dumps(good))
        bad["history"][1]["chunks"][59]["rows"] = 1
        assert check_base_h(bad, ref, files, e) == ["epoch 2: ranges, order or updates"]
        bad = json.loads(json.dumps(good))
        bad["history"] = bad["history"][:2]
        assert any("epochs/updates/n_train" in x for x in check_base_h(bad, ref, files, e))
    assert check_base_h(made[6], ref, files, 3) != []      # an arm's record is not the other arm's
    assert arms_problem(made[6], made[3]) == []
    bad = json.loads(json.dumps(made[6]))
    bad["run_identity"]["seed"] = 1
    assert arms_problem(bad, made[3]) == ["seed"]
    # the data: Task 313's stamp is this file's, and the planned ranges are Task 313's base's picked ones
    assert json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"][0]["sha256"] == \
        json.loads((data / DATA_REC).read_text(encoding="utf-8"))["file"]["sha256"]
    want_real = want_chunks(data_file(data))
    assert want_real == ref_sub_chunks(data), "the planned ranges are not Task 313's base's picked ranges"
    with tempfile.TemporaryDirectory() as td:          # check_state: none -> 2, planned -> 0, one sha off -> 5,
        import torch                                    # fast off -> 5, other epochs -> 5, 200 ranges -> 5, bad file -> 3
        td = Path(td)
        assert check_state(data, 3, td / "none.pt") == 2
        chunks = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_real]
        torch.save(dict(run_identity=dict(chunks=chunks, epochs=3, **FAST)), td / "s.pt")
        assert check_state(data, 3, td / "s.pt") == 0
        assert check_state(data, 6, td / "s.pt") == 5
        torch.save(dict(run_identity=dict(chunks=chunks, epochs=6, sfnn_fused_tail=True)), td / "s.pt")
        assert check_state(data, 6, td / "s.pt") == 5
        c2 = json.loads(json.dumps(chunks))
        c2[7]["source"]["sha256"] = "0" * 64
        torch.save(dict(run_identity=dict(chunks=c2, epochs=6, **FAST)), td / "s.pt")
        assert check_state(data, 6, td / "s.pt") == 5
        torch.save(dict(run_identity=dict(chunks=ref["run_identity"]["chunks"], epochs=6, **FAST)), td / "s.pt")
        assert check_state(data, 6, td / "s.pt") == 5
        (td / "bad.pt").write_bytes(b"not a checkpoint")
        assert state_rc(data, 3, td / "bad.pt") == 3
    with tempfile.TemporaryDirectory() as td:          # stage_gate: a non-finite loss or a stop file stops
        td = Path(td)
        (td / "logs").mkdir()
        (td / STOP_FILE).parent.mkdir(parents=True)
        (td / "logs" / "x.log").write_text("epoch=1 chunk=1/2 rows=1 train_loss=0.03\n", encoding="utf-8")
        stage_gate(td / "logs", td, "x")
        for bad, why in (("chunk_validation chunk=2 val_loss=nan\n", "NONFINITE"), ("", "STOP_PRESENT")):
            if why == "STOP_PRESENT":
                (td / STOP_FILE).touch()
            else:
                with open(td / "logs" / "x.log", "a", encoding="utf-8") as f:
                    f.write(bad)
            try:
                stage_gate(td / "logs", td, "x")
                raise AssertionError(f"stage_gate passed: {why}")
            except RuntimeError as e:
                assert why in str(e), e
            (td / "logs" / "x.log").write_text("ok\n", encoding="utf-8")
    assert names() == [NAMES[3][0], NAMES[3][1], NAMES[6][0], NAMES[6][1]]
    with tempfile.TemporaryDirectory() as td:          # stop_present (code r1 mid 4)
        td = Path(td)
        stop_present(td, "x")
        (td / STOP_FILE).parent.mkdir(parents=True)
        (td / STOP_FILE).touch()
        try:
            stop_present(td, "x")
            raise AssertionError("stop_present passed")
        except RuntimeError as e:
            assert "T321_STOP_PRESENT" in str(e)
    return u3, u6


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    repo = Path(HERE).parents[1]
    data = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    py = os.environ.get("VENV_PY", sys.executable)
    if cmd == "start":
        mark_code(repo, data)
        mark_data(data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "checkstate":
        e = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] in ("3", "6") else stop("checkstate 3|6")
        sys.exit(state_rc(data, e))
    elif cmd == "trained":
        sys.exit(0 if all(exported_ok(data, NAMES[e][1]) for e in ARMS) else 1)
    elif cmd == "names":
        print("\n".join(names()))
    elif cmd == "selftest":
        selftest(repo, data)
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
