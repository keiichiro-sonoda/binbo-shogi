#!/usr/bin/env python3
"""Task 327 (reports/task327_all_rows.md): the adopted base's recipe (Task 313's base: SFNN 1536, lr 6e-5 wsd to 1%
over all updates, batch 1024, seed 20260625, no finish) on the adopted rows PLUS every row the 3000 line took out,
relabelled with DL Suisho 15b (work/task327/data/dk_all.bin, make_all_dk.py: 4,484,205,291 rows), with THE SAME
NUMBER OF UPDATES as the adopted base (24,978,544): --epochs 6 --max-steps 24978544, i.e. five whole passes and the
first 3,082,719 updates of the sixth (the learning rate decays over the 24,978,544 updates exactly as the adopted
base's did). TRAINING ONLY: the games are t327_judge.py (queued by hand afterwards).

    base  t313_sfnn_full.base_args with the rows replaced by dk_all.bin's 281 ranges of 15,987,500 rows (file order),
          --epochs 6 and + --max-steps 24978544, the stop file work/task327/STOP
    then export_sfnn.py's export and gate of the base (the engine = the Python integer forward = the trainer's)

The checks after training compare the record with Task 313's base record (run_identity equal but for the output, the
rows, the epochs and max_steps; the counts as planned: epochs 1-5 whole, epoch 6 cut at the cap). A non-finite loss or
a first range at or above twice Task 313's first range, scaled by the two first ranges' target variances, stops (the run
script's watcher puts the stop file as soon as the first range is logged; the checks here repeat it after the base).
The validation loss is described only. The stop file also pauses on purpose; the same command after removing it resumes.

    python t327_all_rows.py start       the code stamp and the data's checks (its record; once, its sha256 read back)
    python t327_all_rows.py train       base and export (GPU; resumes from the trainer's checkpoint)
    python t327_all_rows.py trained     exit 0 when the export is done
    python t327_all_rows.py names       the base's name
    python t327_all_rows.py limit       the first range's stop line (for the watcher)
    python t327_all_rows.py selftest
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
import time
from pathlib import Path

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t299_dl_full as t299  # noqa: E402  (data_stamp, specs, base_args_of; never modified)
import t313_sfnn_full as t313  # noqa: E402  (the adopted base's recipe; never modified)

TAG = "task327"
WORK = "work/task327"
EPOCHS = 6
MAX_STEPS = 24_978_544                                     # Task 313's base: its history.json's updates (checked)
BASE = f"{TAG}_base_dk15b-allrows-sfnn1536-u25m"
REF_BASE = t313.BASE                                       # task313_base_dk15b-full-sfnn1536-e8 (the adopted eval)
EXTRA_ARGS = t313.EXTRA_ARGS                               # --halfka-hm --sfnn --feature-dim 1536
DATA_FILE = f"{WORK}/data/dk_all.bin"                      # a link to the medium where make_all_dk.py wrote it
DATA_REC = f"{WORK}/data/dk_all.json"
ROWS = 4_484_205_291
WITHIN, OUT = 3_197_210_834, 1_286_994_457
WITHIN_SHA = "72017a94873f103a66baeff68fa211b5ee21a6c2aea558a9b119173465136352"   # Task 313's dk_full.bin
STAMP = f"{WORK}/data_stamp.json"
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"
REF_FIRST = 0.034605901       # Task 313's base: epoch 1, range 1's train_loss (its log)
REF_FIRST_VAR = 0.07637622299941355   # Task 313's dk_full.json first_range_var (the same first 15,987,500 rows' targets)
DIVERGED = t272.DIVERGED      # 2.0
ENGINE = t313.ENGINE          # 820940e unmodified SFNN 1536 (the export's gate), 1a66797f...
CODE = ("experiments/alphazero/t327_run.sh", "experiments/alphazero/t282_all_data.py",
        "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
        "experiments/teacher_dl/make_all_dk.py", "experiments/teacher_dl/make_t311.py", "scripts/env.sh")
TOP_KEYS = tuple(k for k in t313.TOP_KEYS if k != "max_steps")
ALLOWED = ("out", "psv_chunks", "chunks", "epochs", "max_steps")   # run_identity keys that differ from Task 313's base


def stop(msg):
    raise SystemExit(msg)


def sha256(p):
    return t313.sha256(p)


# ---------------------------------------------------------------- data
def data_record(data):
    return json.loads((data / DATA_REC).read_text(encoding="utf-8"))


def data_file(data):
    """(path, rows, sha256) of dk_all.bin from its record, checked: the rule (k 1.75, mates kept), the rows, the
    within side (Task 313's dk_full.bin), the out rows, the size on disk."""
    rec = data_record(data)
    p = data / DATA_FILE
    f = rec["file"]
    bad = []
    if rec["rule"].get("k") != t299.K or rec["rule"].get("mate_cp") != t299.MATE_CP:
        bad.append("rule")
    if f["rows"] != ROWS or rec["within"]["rows"] != WITHIN or rec["within"]["sha256"] != WITHIN_SHA or \
            rec["out"]["rows"] != OUT:
        bad.append("rows or sources")
    if Path(f["file"]).resolve() != p.resolve() or not p.exists() or p.stat().st_size != ROWS * 40 or len(f["sha256"]) != 64:
        bad.append(f"{p}: missing, moved or not {ROWS} rows")
    if code_problem(rec):
        bad.append(code_problem(rec))
    if bad:
        stop(f"T327: {p} is not this task's data: {bad}")
    return [(p, ROWS, f["sha256"])]


def code_problem(rec, here=None):
    """The data must have been made by today's make_all_dk.py and make_t311.py (code r1 mid 4: a file made by an older
    version of the tool, left after a fix, would otherwise pass)."""
    here = Path(here or Path(HERE).parents[1] / "experiments/teacher_dl")
    now = {n: sha256(here / n) for n in ("make_all_dk.py", "make_t311.py")}
    return None if rec.get("code") == now else f"made by other code ({rec.get('code')} != {now})"


def first_limit(data):
    """The first range's stop line: 2 x Task 313's first range loss x (this file's first range target variance /
    Task 313's). The loss is a win-rate MSE; a model that has learnt nothing is near the target variance, so the
    line follows the two first ranges' variances (the out rows raise it)."""
    return DIVERGED * REF_FIRST * data_record(data)["file"]["first_range_var"] / REF_FIRST_VAR


def mark_data(data):
    """Once: the file's sha256 read back from the medium against its record, then a stamp of its identity (size,
    mtime, inode, ctime and its directory's), compared before and after the training (as Task 313's)."""
    files = data_file(data)
    f = data / STAMP
    if not f.exists():
        p = files[0][0]
        if os.stat(p).st_mode & 0o222:
            os.chmod(p, 0o444)
        now = t299.data_stamp(files)
        got = t290.file_sha256(p, mbps=400.0)
        if got != files[0][2]:
            stop(f"T327: {p.name} is not the file its record names (sha256 {got[:12]})")
        if t299.data_stamp(files) != now:
            stop("T327: the data file changed while it was being read")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        stop(f"T327: the data file is not the one whose sha256 was checked ({f})")
    print(f"T327_DATA rows={ROWS} epochs={EPOCHS} max_steps={MAX_STEPS} per_epoch={per_epoch(files)} "
          f"sha256={files[0][2][:12]} first_limit={first_limit(data):.6f}", flush=True)
    return files


def per_epoch(files):
    return sum(t290.planned_updates(rows, 1) for _, rows, _ in files)


def planned_chunks(files):
    """[(epoch, [rows trained per range])] as the trainer will train them under the cap: whole epochs, then the last
    epoch's ranges up to the cap (its last range cut at cursor + left x batch)."""
    sizes = [hi - lo for _, r, _ in files for lo, hi in t290.ranges(r)]
    out, u = [], 0
    for e in range(1, EPOCHS + 1):
        rows = []
        for s in sizes:
            if u >= MAX_STEPS:
                break
            need = -(-s // 1024)
            if u + need <= MAX_STEPS:
                rows.append(s)
                u += need
            else:
                rows.append((MAX_STEPS - u) * 1024)
                u = MAX_STEPS
        if rows:
            out.append((e, rows))
    return out


# ---------------------------------------------------------------- code stamp
def code_files(repo):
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
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"),
                                       files={k: sha256(repo / k) for k in code_files(repo)},
                                       engine={ENGINE[0]: ENGINE[1]},
                                       decoder=t247.DECODER_SHA), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    check_code(repo, data)


def check_code(repo, data):
    want = json.loads((data / START).read_text(encoding="utf-8"))
    bad = sorted(k for k, v in want["files"].items() if not (repo / k).exists() or sha256(repo / k) != v)
    if bad:
        stop(f"T327_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T327_ENGINE_CHANGED")
    print(f"T327_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files):
    a = [str(x) for x in t299.base_args_of(data, repo, files)]
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return [*a, *EXTRA_ARGS, "--max-steps", str(MAX_STEPS), "--stop-file", str(data / STOP_FILE)]


def identity_problem(mine, ref):
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ALLOWED and a.get(k) != b.get(k)]
    if (a.get("epochs"), a.get("max_steps"), b.get("epochs"), b.get("max_steps")) != (EPOCHS, MAX_STEPS, 8, None):
        bad.append(f"epochs/max_steps {a.get('epochs')}/{a.get('max_steps')} (ref {b.get('epochs')}/{b.get('max_steps')})")
    bad += [f"top {k}" for k in TOP_KEYS if mine.get(k) != ref.get(k)]
    if mine.get("max_steps") != MAX_STEPS or ref.get("max_steps") is not None:
        bad.append("top max_steps")
    return bad


def check_base_h(mine, ref, files):
    bad = identity_problem(mine, ref)
    a = mine["run_identity"]
    if a.get("psv_chunks") != t299.specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    want_c = [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in t290.ranges(rows)]
    got = [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    if got != want_c or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    if (mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == MAX_STEPS == ref.get("updates")) or \
            mine.get("n_train") != ROWS:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{MAX_STEPS}/{ROWS}")
    plan = planned_chunks(files)
    u = 0
    for (e, rows), h in zip(plan, mine["history"]):
        c = h.get("chunks") or []
        u += sum(-(-r // 1024) for r in rows)
        last = e == EPOCHS
        if [x.get("rows") for x in c] != rows or [x.get("chunk") for x in c] != list(range(len(rows))) or \
                h.get("partial_epoch") is not last or h.get("epoch") != e or h.get("updates") != u:
            bad.append(f"epoch {h.get('epoch')}: ranges, order, rows, partial or updates")
            break
    return bad


def check_base(data, files):
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        raise RuntimeError("after training: the data file is not the one whose sha256 was checked")
    bad = check_base_h(t258.history(data, BASE), t258.history(data, REF_BASE), files)
    if bad:
        raise RuntimeError(f"{BASE} is not {REF_BASE}'s recipe with the rows and the epochs/cap changed: {bad}")


def check_losses(logs, data):
    h, ref = t272.first_chunk_loss(logs, BASE), t272.first_chunk_loss(logs, REF_BASE)
    if abs(ref - REF_FIRST) > 1e-9:
        raise RuntimeError(f"Task 313's first range loss {ref} is not the recorded {REF_FIRST}")
    lim = first_limit(data)
    ok = math.isfinite(h) and h < lim
    print(f"T327_DIVERGENCE_CHECK first={h:.6f} ref_first={ref:.6f} limit={lim:.6f} -> {'ok' if ok else 'STOP'}",
          flush=True)
    vb, vr = [e["val_loss"] for e in t258.history(data, BASE)["history"]][-1], \
        [e["val_loss"] for e in t258.history(data, REF_BASE)["history"]][-1]
    print(f"T327_VAL_DESCRIBED base={vb:.6f} ref={vr:.6f} ratio={vb / vr:.4f} (a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T327_LOSS_STOP: stop before the export and report (report section 4)")


def stage_gate(logs, data, name):
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T327_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T327_STOP_PRESENT {data / STOP_FILE}: not going on to the export")
    print(f"T327_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """export_sfnn.py export into a fresh directory and its gate (as Task 313's), then eval_dirs/<name> and the stamp."""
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
    print(f"T327_EXPORTED {name} sha256={want}", flush=True)


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / BASE):
        stop(f"T327_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files), BASE)
        print(f"T327_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, files)
    check_losses(logs, data)
    check_code(repo, data)
    if not exported_ok(data, BASE):
        stage_gate(logs, data, BASE)
    export(repo, data, logs, py, env, BASE)
    print(f"T327_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    files = [(Path("/x/dk_all.bin"), ROWS, "f" * 64)]
    a = base_args(data, repo, files)
    r = [str(x) for x in t313.base_args(data, repo, files)]
    # Task 313's base command with the epochs 8 -> 6, the cap added and the stop file moved; nothing else
    i = r.index("--epochs")
    assert r[i + 1] == "8" and a[a.index("--epochs") + 1] == "6"
    r2 = list(r)
    r2[i + 1] = "6"
    j = r2.index("--stop-file")
    assert r2[:j] == a[:j] and a[j:] == ["--max-steps", str(MAX_STEPS), "--stop-file", str(data / STOP_FILE)]
    assert r2[j:] == ["--stop-file", str(data / t313.STOP_FILE)] and t313.STOP_FILE != STOP_FILE
    assert a[len(a) - 1 - a[::-1].index("--feature-dim") + 1] == "1536" and a[a.index("--seed") + 1] == "20260625"
    for k in ("--fused-ft", "--checkpoint-on-timer", "--chunk-ahead", "--resume", "--halfka-hm", "--sfnn"):
        assert k in a, k
    assert "--psv-max-abs-cp" not in a
    assert len(t290.ranges(ROWS)) == 281 and t299.specs(files).count(",") + 1 == 281
    ref = t258.history(data, REF_BASE)
    assert ref["updates"] == MAX_STEPS and ref["planned_updates"] == MAX_STEPS and ref.get("max_steps") is None
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), REF_BASE) - REF_FIRST) < 1e-9
    t313rec = json.loads((data / t313.DATA_REC).read_text(encoding="utf-8"))
    assert t313rec["file"]["first_range_var"] == REF_FIRST_VAR and t313rec["file"]["sha256"] == WITHIN_SHA
    pe = per_epoch(files)
    assert pe == 4_379_165 and 5 * pe < MAX_STEPS < 6 * pe
    plan = planned_chunks(files)
    assert [e for e, _ in plan] == [1, 2, 3, 4, 5, 6]
    assert sum(-(-x // 1024) for _, rows in plan for x in rows) == MAX_STEPS
    assert all(len(rows) == 281 for _, rows in plan[:5]) and plan[5][1][:-1] == [15_987_500] * (len(plan[5][1]) - 1)
    left = MAX_STEPS - 5 * pe - 15_613 * (len(plan[5][1]) - 1)
    assert 0 < left <= 15_613 and plan[5][1][-1] == left * 1024
    cf = code_files(repo)
    for k in ("experiments/alphazero/t327_all_rows.py", "experiments/alphazero/t313_sfnn_full.py",
              "experiments/alphazero/t299_dl_full.py", "experiments/alphazero/t282_all_data.py",
              "experiments/teacher_dl/make_all_dk.py", "trainer/train_nnue.py", "trainer/chunked_cache.py",
              "trainer/sfnn.py", "experiments/alphazero/t327_run.sh"):
        assert k in cf, k
    # identity: Task 313's base record with the rows, the epochs and the cap changed passes; anything else fails
    mine = json.loads(json.dumps(ref))
    mine["run_identity"].update(out="o", epochs=EPOCHS, max_steps=MAX_STEPS)
    mine["max_steps"] = MAX_STEPS
    assert identity_problem(mine, ref) == []
    bad = json.loads(json.dumps(mine))
    bad["run_identity"]["lr"] = 1.0
    assert identity_problem(bad, ref) == ["lr"]
    bad = json.loads(json.dumps(mine))
    bad["run_identity"]["max_steps"] = MAX_STEPS + 1
    assert identity_problem(bad, ref)[0].startswith("epochs/max_steps")
    bad = json.loads(json.dumps(mine))
    bad["batch_size"] = 2048
    assert identity_problem(bad, ref) == ["top batch_size"]
    # the history check: a record made as planned passes; a whole sixth epoch, a wrong count or a missing range fail
    hist, u = [], 0
    for e, rows in plan:
        u += sum(-(-x // 1024) for x in rows)
        hist.append(dict(epoch=e, chunks=[dict(chunk=k, rows=x) for k, x in enumerate(rows)], updates=u,
                         partial_epoch=e == EPOCHS, val_loss=0.016))
    specs = t299.specs(files)
    chunks = [dict(source=dict(path=str(Path("/x/dk_all.bin").resolve()), sha256="f" * 64, size=ROWS * 40), lo=lo,
                   hi=hi) for lo, hi in t290.ranges(ROWS)]
    good = json.loads(json.dumps(mine))
    good["run_identity"].update(psv_chunks=specs, chunks=chunks)
    good.update(chunks=chunks, epochs=EPOCHS, history=hist, planned_updates=MAX_STEPS, updates=MAX_STEPS, n_train=ROWS)
    assert check_base_h(good, ref, files) == [], check_base_h(good, ref, files)
    for mutate in (lambda g: g["history"][5].update(partial_epoch=False),
                   lambda g: g["history"][2]["chunks"].pop(),
                   lambda g: g.update(updates=MAX_STEPS - 1),
                   lambda g: g["history"][5]["chunks"][-1].update(rows=15_987_500)):
        g = json.loads(json.dumps(good))
        mutate(g)
        assert check_base_h(g, ref, files), "a wrong record passed"
    import tempfile                                    # stage_gate: a non-finite loss or a stop file stops
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "logs").mkdir()
        (td / STOP_FILE).parent.mkdir(parents=True)
        (td / "logs" / "x.log").write_text("epoch=1 chunk=1/2 rows=1 train_loss=0.03\n", encoding="utf-8")
        stage_gate(td / "logs", td, "x")
        for line, why in (("chunk_validation chunk=2 val_loss=nan\n", "NONFINITE"), ("", "STOP_PRESENT")):
            if why == "STOP_PRESENT":
                (td / STOP_FILE).touch()
            else:
                with open(td / "logs" / "x.log", "a", encoding="utf-8") as f:
                    f.write(line)
            try:
                stage_gate(td / "logs", td, "x")
                raise AssertionError(f"stage_gate passed: {why}")
            except RuntimeError as e:
                assert why in str(e), e
            (td / "logs" / "x.log").write_text("ok\n", encoding="utf-8")
        # the first range's line follows the variance: Task 313's own variance gives 2 x its first range
        (td / DATA_REC).parent.mkdir(parents=True)
        (td / DATA_REC).write_text(json.dumps(dict(file=dict(first_range_var=REF_FIRST_VAR))), encoding="utf-8")
        assert abs(first_limit(td) - 2 * REF_FIRST) < 1e-12
        (td / DATA_REC).write_text(json.dumps(dict(file=dict(first_range_var=2 * REF_FIRST_VAR))), encoding="utf-8")
        assert abs(first_limit(td) - 4 * REF_FIRST) < 1e-12
    rec_now = dict(code={n: sha256(repo / "experiments/teacher_dl" / n) for n in ("make_all_dk.py", "make_t311.py")})
    assert code_problem(rec_now) is None
    assert code_problem(dict(code=dict(rec_now["code"], **{"make_all_dk.py": "0" * 64}))).startswith("made by other")
    assert code_problem({}).startswith("made by other")
    print(f"T327_SELFTEST ok (per epoch {pe}, cap {MAX_STEPS} = {MAX_STEPS / pe:.4f} epochs, the sixth's ranges "
          f"{len(plan[5][1])} of 281)")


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
    elif cmd == "trained":
        sys.exit(0 if exported_ok(data, BASE) else 1)
    elif cmd == "names":
        print(BASE)
    elif cmd == "limit":
        print(f"{first_limit(data):.9f}")
    elif cmd == "selftest":
        selftest(repo, data)
    else:
        stop(__doc__)


if __name__ == "__main__":
    main()
