#!/usr/bin/env python3
"""Task 316 (評価関数の形, reports/task316_half512.md): Task 315's run (the adopted shape HalfKP 512, the adopted
recipe, Task 313's self-relabelled data) on HALF of its rows for twice its epochs, so that the updates are Task 315's
exactly (this project's rule: bases with other amounts of data are compared at the same number of updates; whole
epochs; the larger side's rows are cut to make them equal). This file is a copy of t315_full512.py; what changed:

    rows   the even ranges of Task 315's 200 (ranges 0, 2, ..., 198 of 15,987,500 rows, in file order), the last of
           them cut to 15,843,116 rows (HALF_LAST): 1,598,605,616 rows, every one also in Task 315's base
    epochs 16 (Task 315: 8): 16 x (99 x 15,613 + 15,472) = 24,978,544 updates = Task 315's base's updates, so the wsd
           schedule (lr 6e-5 linear to 1% over all updates) is the same update by update
    names  task316_*, work/task316, T316_
    checks the run_identity is Task 315's base's but for the output, the rows and the epochs; the trainer's record of
           the ranges is Task 313's (= Task 315's) base's record of the even ranges with the last one's end cut

TRAINING ONLY: the games and the verdict are a later step of the report (section 3), reviewed before any game.

    base  Task 299's base command (t299_dl_full.base_args_of; batch 1024, seed 20260625, the same validation rows, the
          fast path --fused-ft, --checkpoint-on-timer --chunk-ahead) with the rows above and sixteen epochs
    fin   the adopted finish (Task 299's: F204, two epochs, lr 1e-5, seed 20260625) on this base
    then the adopted eval's export and 0cp gate (t247_factorial.export: BNNQ -> nn.bin on the wide engine)

A non-finite loss or a first range at or above twice Task 299's first range stops (the run script's watcher; the checks
here repeat it after the base). The validation loss is described only. The stop file (work/task316/STOP) also pauses
the trainer on purpose: it writes its checkpoint and exits; the same command after removing the file resumes.

The data file's sha256 is not read back again (as Task 315): its identity is compared with the stamp Task 313 wrote
after reading it back, at the start, after the base and before the finish, and the trainer's own record of each range's
source sha256 is compared with the data record.

    python t316_half512.py start       the code stamp and the data's checks
    python t316_half512.py train       base, finish, export (GPU; resumes from the trainer's checkpoint)
    python t316_half512.py checkstate  the base's first checkpoint read the planned ranges (0 same, 5 not, 2 none yet, 3 a failed read)
    python t316_half512.py trained     exit 0 when the export is done
    python t316_half512.py names       the base's and the finish's names
    python t316_half512.py selftest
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

TAG = "task316"
WORK = "work/task316"
DATA_WORK = "work/task313"                                 # Task 313's data (read only)
EPOCHS = 16
BASE = f"{TAG}_base_dk15b-half-hkp512-e{EPOCHS}"
FIN = f"{TAG}_fin_dk15b-half-hkp512-e{EPOCHS}"
REF_BASE, REF_FIN = t299.BASE, t299.FIN                    # task299_base_dl15b-k175-x8-e8-fx, task299_fin_...
EXTRA_ARGS = []                                            # the adopted shape: Task 299's arguments as they are
IDENTITY = {}                                              # no run_identity key differs from Task 299's but the rows
T313_BASE = "task313_base_dk15b-full-sfnn1536-e8"           # Task 313's base: Task 315's rows, chunks and counts
T315_BASE = "task315_base_dk15b-full-hkp512-e8"             # the run this one is compared with (report section 3)
T315_UPDATES = 24_978_544                                  # Task 315's base's history.json updates (8 epochs)
DATA_FILE = f"{DATA_WORK}/data/dk_full.bin"                # a link to the medium where make_full_dk.py wrote it
DATA_REC = f"{DATA_WORK}/data/dk_full.json"
ROWS = 3_197_210_834                                       # the file's rows (full_thin.bin's, Task 294's full.json)
HALF_LAST = 15_843_116                                     # the last half range's rows: 15,613 - 141 updates an epoch
HALF_ROWS = 99 * 15_987_500 + HALF_LAST                    # 1,598,605,616 rows trained on
STAMP = f"{DATA_WORK}/data_stamp.json"                    # Task 313's: written after its sha256 read back
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"                                 # --stop-file: pause (checkpoint, exit 75); remove and rerun
REF_FIRST = 0.032096142    # Task 299's base: epoch 1, range 1's train_loss (its log); the watcher stops at 2x this
REF_UPDATES = 30_560_768   # Task 299's base: its history.json's updates (for the log line only)
ENGINE = (w.ENGINE_LOCAL, "eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c")   # the 0cp gate's engine
CODE = ("experiments/alphazero/t316_run.sh", "experiments/alphazero/t282_all_data.py",
        "scripts/nnue_gate.sh",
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
        stop(f"T316: {p} is not this task's data: {bad}")
    return [(p, ROWS, f["sha256"])]


def half_ranges(rows=ROWS):
    """The even ranges of Task 315's (t290.ranges of the whole file: 0, 2, ..., 198), in file order, the last one's end
    cut so that one epoch is 1,561,159 updates (Task 315's 24,978,544 / 16)."""
    full = t290.ranges(rows)
    assert len(full) == 200 and full[198][1] - full[198][0] == t290.RANGE, "not Task 315's 200 ranges"
    out = full[0::2]
    lo, _ = out[-1]
    out[-1] = (lo, lo + HALF_LAST)
    return out


def specs(files):
    """--psv-chunks: the half ranges of the (one) file, in file order (t299.specs's form path:lo:hi)."""
    return ",".join(f"{p}:{lo}:{hi}" for p, rows, _ in files for lo, hi in half_ranges(rows))


def mark_data(data):
    """The file's identity (size, mtime, inode, ctime and its directory's) against the stamp Task 313 wrote after it
    read the file's sha256 back from the medium (12/2 23:54); compared before and after the training."""
    files = data_file(data)
    f = data / STAMP
    if not f.exists():
        stop(f"T316: Task 313's stamp {f} is missing (it is written only by Task 313's run after its sha256 read back)")
    rec = json.loads(f.read_text(encoding="utf-8"))["stamp"]
    if rec != t299.data_stamp(files) or rec[0]["sha256"] != files[0][2]:
        stop(f"T316: the data file is not the one whose sha256 Task 313 checked ({f})")
    u = planned_updates(files)
    if u != T315_UPDATES or t258.history(data, T315_BASE)["updates"] != T315_UPDATES:
        stop(f"T316: the planned updates {u} are not Task 315's base's {T315_UPDATES}")
    print(f"T316_DATA rows={HALF_ROWS} of {ROWS} ranges={len(half_ranges())} epochs={EPOCHS} updates={u} (Task 315's "
          f"base: {T315_UPDATES}) sha256={files[0][2][:12]}", flush=True)
    return files


def planned_updates(files):
    """The trainer plans ceil(rows / 1024) updates per range and epoch (t290.planned_updates)."""
    return EPOCHS * sum(-(-(hi - lo) // 1024) for _, rows, _ in files for lo, hi in half_ranges(rows))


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
    borrowed recipe: t299_dl_full, its private core t282_all_data, t247_factorial's export and what they import)."""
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
        stop(f"T316_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T316_ENGINE_CHANGED")
    print(f"T316_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files):
    """Task 299's base arguments (t299.base_args_of) with the half ranges and EPOCHS: only --psv-chunks and --epochs
    are replaced (the selftest checks that nothing else differs)."""
    a = list(t299.base_args_of(data, repo, files))
    a[a.index("--psv-chunks") + 1] = specs(files)
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return [*a, *EXTRA_ARGS, "--stop-file", data / STOP_FILE]


def fin_args(data):
    a = t272.replace_one(t299.core.fin_args(data), "--init-weights", data / "models" / BASE / "nnue_final.pt")
    return [*a, *EXTRA_ARGS, "--stop-file", data / STOP_FILE]


TOP_KEYS = ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "lr_min_frac", "lr_warmup_updates", "val_psv",
            "val_every_chunks", "chunk_order", "max_steps")


def identity_problem(mine, ref, skip):
    """mine's run_identity is ref's (Task 299's record) but for `skip` and the shape keys (IDENTITY), which must have
    their values and be absent or other in ref."""
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in (*skip, *IDENTITY) and a.get(k) != b.get(k)]
    for key, value in IDENTITY.items():
        if a.get(key) != value or b.get(key) == value:
            bad.append(f"{key}={a.get(key)} (ref {b.get(key)})")
    bad += [f"top {k}" for k in TOP_KEYS if mine.get(k) != ref.get(k)]
    return bad


SKIP_BASE = ("out", "psv_chunks", "chunks", "epochs")   # the epochs are checked below (16 here, 8 in the references)


def check_base_h(mine, ref, files):
    """mine against a reference base's record (Task 299's or Task 315's): run_identity and the top keys the same but for
    SKIP_BASE; the rows, the trainer's record of the ranges, the epochs, the updates and the per-epoch ranges as planned."""
    bad = identity_problem(mine, ref, SKIP_BASE)
    a = mine["run_identity"]
    if a.get("psv_chunks") != specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    want_c = want_chunks(files)
    got = chunk_rows(a["chunks"])
    if got != want_c or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    want = planned_updates(files)
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == want == T315_UPDATES) or \
            mine.get("n_train") != HALF_ROWS:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{want}/{HALF_ROWS}")
    per = [hi - lo for _, r, _ in files for lo, hi in half_ranges(r)]
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * (want // EPOCHS):
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def want_chunks(files):
    return [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in half_ranges(rows)]


def chunk_rows(chunks):
    return [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in chunks]


def ref_half_chunks(data):
    """Task 313's base's record of its 200 ranges (Task 315's base read the same; checked after its base) cut to this
    run's: the even ones, the last one's end at lo + HALF_LAST (the same file, sha256 and size, the same starts)."""
    out = chunk_rows(t258.history(data, T313_BASE)["run_identity"]["chunks"])[0::2]
    p, lo, _, sha, size = out[-1]
    out[-1] = (p, lo, lo + HALF_LAST, sha, size)
    return out


def check_state(data, p=None):
    """Early (Task 315's code r1 mid 1): the base's first checkpoint (train_state.pt, written ten minutes in) holds the
    trainer's run_identity, whose ranges carry the sha256 the trainer read at its start; they must be the planned half
    ranges of the data record and of Task 313's base's record. 0 = same, 5 = different (the run script stops the run),
    2 = no checkpoint yet; a failed read exits 3 from main (the watcher tries again the next minute)."""
    import torch
    p = p or data / "models" / BASE / "train_state.pt"
    if not p.exists():
        return 2
    got = chunk_rows(torch.load(p, map_location="cpu", weights_only=False)["run_identity"]["chunks"])
    ok = got == want_chunks(data_file(data)) == ref_half_chunks(data)
    print(f"T316_STATE_CHUNKS {'same' if ok else 'DIFFERENT'} ranges={len(got)} {time.strftime('%F %T')}", flush=True)
    return 0 if ok else 5


def state_rc(data, p=None):
    """check_state's code, a failed read (an exception) as 3."""
    try:
        return check_state(data, p)
    except Exception as e:                           # noqa: BLE001 (any failed read: try again, do not stop)
        print(f"T316_STATE_READ_FAILED {type(e).__name__}: {e}", flush=True)
        return 3


def check_base(data, files):
    """After the base: the data stamp; the record against Task 299's base (the recipe) and Task 315's base (the run
    compared with) but for SKIP_BASE; the ranges against Task 313's base's record cut to the half."""
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        raise RuntimeError("after training: the data file is not the one whose sha256 was checked")
    mine = t258.history(data, BASE)
    bad = check_base_h(mine, t258.history(data, REF_BASE), files)
    bad += [f"vs {T315_BASE}: {x}" for x in check_base_h(mine, t258.history(data, T315_BASE), files)]
    if chunk_rows(mine["run_identity"]["chunks"]) != ref_half_chunks(data):
        bad.append(f"chunks are not {T313_BASE}'s even ranges (the same rows in the same order, the last cut)")
    if bad:
        raise RuntimeError(f"{BASE} is not {T315_BASE}'s recipe with the rows and the epochs changed: {bad}")


def check_finish(data):
    mine, ref = t258.history(data, FIN), t258.history(data, REF_FIN)
    bad = identity_problem(mine, ref, ("out", "init_weights"))
    bad += [f"top {k}" for k in ("n_train", "updates", "planned_updates", "epochs") if mine.get(k) != ref.get(k)]
    if mine["run_identity"].get("init_weights") != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    if bad:
        raise RuntimeError(f"{FIN} is not {REF_FIN}'s finish on {BASE} + {EXTRA_ARGS}: {bad}")


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_losses(logs, data):
    h, ref = t272.first_chunk_loss(logs, BASE), t272.first_chunk_loss(logs, REF_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 299's first range loss {ref} is not the recorded {REF_FIRST}")
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T316_DIVERGENCE_CHECK first={h:.6f} ref_first={ref:.6f} limit={t272.DIVERGED * ref:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = val_losses(data, BASE)[-1], val_losses(data, REF_BASE)[-1]
    print(f"T316_VAL_DESCRIBED base={vb:.6f} ref={vr:.6f} ratio={vb / vr:.4f} (a description, no line)", flush=True)
    h5 = t258.history(data, T315_BASE)          # its record, not its log (code r1 mid: a moved log must not stop the finish)
    f5, v5 = h5["history"][0]["chunks"][0]["train_loss"], h5["history"][-1]["val_loss"]
    print(f"T316_VS_T315_DESCRIBED first={h:.6f} t315_first={f5:.6f} val={vb:.6f} t315_val={v5:.6f} "
          f"(the same first range, seed and schedule; a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T316_LOSS_STOP: stop before the finish and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the next stage (the finish, the export): no non-finite loss anywhere in the stage's log (the watcher scans
    once a minute, so a last line may not have been seen yet; code r4 mid 3) and no stop file (put by the watcher or by
    hand)."""
    import re
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T316_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T316_STOP_PRESENT {data / STOP_FILE}: not going on to the next stage")
    print(f"T316_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """The adopted eval's export (t247_factorial.export: trainer.export_nnue -> BNNQ, scripts/nnue_gate.sh's 0cp gate
    on the wide engine, a verified atomic copy to eval_dirs/<name>) with this task's stamp file (work/task316/
    exports.json) and gate directory, as Task 282's / Task 299's export."""
    if exported_ok(data, name):
        return
    old = t247.WORK
    t247.WORK = WORK
    try:
        t247.export(name, data / "models" / name, data, logs, py, repo, env)
    finally:
        t247.WORK = old
    if not exported_ok(data, name):
        raise RuntimeError(f"{name}: the export did not stamp eval_dirs/{name}/nn.bin")
    print(f"T316_EXPORTED {name} sha256={sha256(data / 'eval_dirs' / name / 'nn.bin')}", flush=True)


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / FIN):
        stop(f"T316_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files), BASE)
        print(f"T316_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, files)
    check_losses(logs, data)
    stage_gate(logs, data, BASE)
    print(f"T316_BASE_VAL {['%.6f' % v for v in val_losses(data, BASE)]} (Task 299's base: "
          f"{['%.6f' % v for v in val_losses(data, REF_BASE)]})", flush=True)
    fout = data / "models" / FIN
    if not t247.trained(fout):
        check_code(repo, data)
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data), FIN)
        print(f"T316_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    check_code(repo, data)
    if not exported_ok(data, FIN):
        stage_gate(logs, data, FIN)
    export(repo, data, logs, py, env, FIN)
    print(f"T316_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    files = [(Path("/x/dk_full.bin"), ROWS, "f" * 64)]
    a = [str(x) for x in base_args(data, repo, files)]
    r = [str(x) for x in t299.base_args_of(data, repo, files)]
    assert len(a) == len(r) + 2 and a[len(r):] == [*EXTRA_ARGS, "--stop-file", str(data / STOP_FILE)]
    diff = [i for i in range(len(r)) if a[i] != r[i]]           # only the values of --psv-chunks and --epochs
    assert diff == sorted([r.index("--psv-chunks") + 1, r.index("--epochs") + 1]), diff
    assert a[a.index("--epochs") + 1] == "16" and r[r.index("--epochs") + 1] == "8"
    assert a.count("--psv-chunks") == 1 and a.count("--epochs") == 1
    assert a[a.index("--seed") + 1] == "20260625"
    # the half ranges: 100, the even ones of Task 315's 200 in file order, all full but the last, cut to HALF_LAST
    hr, full = half_ranges(ROWS), t290.ranges(ROWS)
    assert len(full) == 200 and len(hr) == 100 and hr[:-1] == full[0:198:2] and hr[-1] == (full[198][0], full[198][0] + HALF_LAST)
    assert all(hi - lo == 15_987_500 for lo, hi in hr[:-1]) and sum(hi - lo for lo, hi in hr) == HALF_ROWS == 1_598_605_616
    assert a[a.index("--psv-chunks") + 1] == ",".join(f"/x/dk_full.bin:{lo}:{hi}" for lo, hi in hr)
    assert -(-HALF_LAST // 1024) == 15_613 - 141 == 15_472 and HALF_LAST == 15_987_500 - 141 * 1024
    assert hr[-1][1] < full[198][1] <= full[199][0]  # inside range 198 of Task 315: every half row is also Task 315's
    for k in ("--halfka-hm", "--sfnn"):
        assert k not in a, k
    fd = [a[i + 1] for i, x in enumerate(a) if x == "--feature-dim"]
    assert fd[-1] == str(t258.history(data, REF_BASE)["run_identity"]["feature_dim"]) == "512", fd   # the last wins
    for k in ("--fused-ft", "--checkpoint-on-timer", "--chunk-ahead", "--resume"):
        assert k in a, k
    f = [str(x) for x in fin_args(data)]
    rf = [str(x) for x in t299.core.fin_args(data)]
    assert f[len(rf):] == [*EXTRA_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert f[f.index("--init-weights") + 1] == str(data / "models" / BASE / "nnue_final.pt")
    assert [x for x in f[:len(rf)] if "nnue_final.pt" not in x] == [x for x in rf if "nnue_final.pt" not in x]
    u = planned_updates(files)
    assert u == 24_978_544 == T315_UPDATES == t258.history(data, T315_BASE)["updates"] == \
        t258.history(data, T315_BASE)["planned_updates"] == t290.planned_updates(ROWS, 8)    # Task 315's base: 8 epochs, all rows
    assert u // EPOCHS * EPOCHS == u and u // EPOCHS == 99 * 15_613 + 15_472
    assert t258.history(data, REF_BASE)["updates"] == REF_UPDATES
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), REF_BASE) - REF_FIRST) < 1e-9
    cf = code_files(repo)
    for k in ("experiments/alphazero/t316_half512.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "experiments/alphazero/t247_factorial.py",
              "trainer/train_nnue.py", "trainer/export_nnue.py"):
        assert k in cf, k
    # identity: Task 299's (and Task 315's) base record with the rows and epochs changed passes; any other key fails
    for ref in (t258.history(data, REF_BASE), t258.history(data, T315_BASE)):
        mine = json.loads(json.dumps(ref))
        mine["run_identity"].update(IDENTITY, out="o", epochs=EPOCHS)
        assert identity_problem(mine, ref, SKIP_BASE) == []
        bad = json.loads(json.dumps(mine))
        bad["run_identity"]["lr"] = 1.0
        assert identity_problem(bad, ref, SKIP_BASE) == ["lr"]
        bad = json.loads(json.dumps(mine))
        bad["run_identity"]["sfnn"] = True
        assert identity_problem(bad, ref, SKIP_BASE) == ["sfnn"]
        bad = json.loads(json.dumps(mine))
        bad["batch_size"] = 2048
        assert identity_problem(bad, ref, SKIP_BASE) == ["top batch_size"]
        assert "epochs/updates/n_train" in " ".join(check_base_h(mine, ref, files))
    # Task 315's base and Task 299's base differ only in the skipped keys (so checking against both is consistent)
    assert identity_problem(t258.history(data, T315_BASE), t258.history(data, REF_BASE), SKIP_BASE) == []
    # check_base_h on a made record of the planned run passes, and a wrong per-epoch range or epoch count fails
    t5 = t258.history(data, T315_BASE)
    want_c = want_chunks(files)
    rec_chunks = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_c]
    per = [hi - lo for lo, hi in half_ranges(ROWS)]
    good = json.loads(json.dumps(t5))
    good["run_identity"].update(out="o", epochs=EPOCHS, psv_chunks=specs(files), chunks=rec_chunks)
    good.update(chunks=rec_chunks, epochs=EPOCHS, updates=u, planned_updates=u, n_train=HALF_ROWS,
                history=[dict(epoch=k + 1, partial_epoch=False, updates=(k + 1) * (u // EPOCHS),
                              chunks=[dict(chunk=i, rows=r) for i, r in enumerate(per)]) for k in range(EPOCHS)])
    assert check_base_h(good, t5, files) == [] and check_base_h(good, t258.history(data, REF_BASE), files) == []
    bad = json.loads(json.dumps(good))
    bad["history"][3]["chunks"][99]["rows"] = 15_987_500
    assert check_base_h(bad, t5, files) == ["epoch 4: ranges, order or updates"]
    bad = json.loads(json.dumps(good))
    bad["history"] = bad["history"][:8]
    assert any("epochs/updates/n_train" in x for x in check_base_h(bad, t5, files))
    # the data: Task 313's stamp is this file's, and the planned ranges are Task 313's (= Task 315's) base's even ones
    assert json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"][0]["sha256"] == \
        json.loads((data / DATA_REC).read_text(encoding="utf-8"))["file"]["sha256"]
    want_c = want_chunks(data_file(data))
    assert want_c == ref_half_chunks(data), "the planned ranges are not Task 313's base's even ranges, the last cut"
    assert t5["run_identity"]["chunks"] == t258.history(data, T313_BASE)["run_identity"]["chunks"]
    with tempfile.TemporaryDirectory() as td:          # check_state: none -> 2, the half ranges -> 0, one sha off -> 5,
        import torch                                    # Task 315's 200 ranges -> 5, a bad file -> 3
        td = Path(td)
        assert check_state(data, td / "none.pt") == 2
        chunks = [dict(source=dict(path=p, sha256=s, size=z), lo=lo, hi=hi) for p, lo, hi, s, z in want_c]
        torch.save(dict(run_identity=dict(chunks=chunks)), td / "s.pt")
        assert check_state(data, td / "s.pt") == 0
        chunks[7]["source"]["sha256"] = "0" * 64
        torch.save(dict(run_identity=dict(chunks=chunks)), td / "s.pt")
        assert check_state(data, td / "s.pt") == 5
        torch.save(dict(run_identity=dict(chunks=t5["run_identity"]["chunks"])), td / "s.pt")
        assert check_state(data, td / "s.pt") == 5
        (td / "bad.pt").write_bytes(b"not a checkpoint")
        assert state_rc(data, td / "bad.pt") == 3
    # stage_gate: a non-finite loss or a stop file stops (code r5 low)
    with tempfile.TemporaryDirectory() as td:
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
    print(f"T316_SELFTEST ok (updates {u} = Task 315's base's; rows {HALF_ROWS} in {len(half_ranges())} ranges, "
          f"{EPOCHS} epochs; {100 * (u / REF_UPDATES - 1):+.2f}% of Task 299's base)")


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
        sys.exit(state_rc(data))
    elif cmd == "trained":
        sys.exit(0 if exported_ok(data, FIN) else 1)
    elif cmd == "names":
        print(BASE)
        print(FIN)
    elif cmd == "selftest":
        selftest(repo, data)
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
