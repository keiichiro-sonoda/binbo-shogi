#!/usr/bin/env python3
"""Task 313 (評価関数の形 段 5, reports/task313_sfnn_full.md): the destination shape (SFNN 1536: HalfKA_hm2, width 1536,
the later layers in 9 stacks by the kings' ranks; trainer/sfnn.py) trained with the adopted eval's recipe on the whole
self-relabelled data. TRAINING ONLY: the games and the verdict are a later step of the report (section 3), reviewed
before any game.

    base  the adopted base's command (Task 299's: t299_dl_full.base_args_of; lr 6e-5 wsd to 1% over all updates, batch
          1024, seed 20260625, eight epochs, ranges of 15,987,500 rows in file order, the same validation rows, the
          fast path --fused-ft, --checkpoint-on-timer --chunk-ahead) with the rows replaced by work/task313/data/
          dk_full.bin (every row of full_thin.bin with the DL Suisho 15b relabel's score / 1.75; make_full_dk.py)
          and + --halfka-hm --sfnn --feature-dim 1536 at the end (the last --feature-dim wins)
    fin   the adopted finish (Task 299's: F204, two epochs, lr 1e-5, seed 20260625) on this base, + the same flags
    then export_sfnn.py's export and gate (the engine = the Python integer forward = the trainer's fake-quant forward)

The checks after training compare the records with Task 299's (run_identity equal but for the output, the rows, the
init weights and the three shape keys; the counts as planned). A non-finite loss or a first range at or above twice
Task 299's first range stops (the run script's watcher puts the stop file as soon as the first range is logged; the
checks here repeat it after the base). The validation loss is described only (code r1 high 1: the validation rows carry
Suisho 5's values, which the self-relabelled teacher is far from; Task 311's stronger arm had the higher loss).
The stop file (work/task313/STOP) also pauses the trainer on purpose (when the GPU is needed for something else): it writes its checkpoint
and exits; the same command after removing the file resumes.

    python t313_sfnn_full.py start       the code stamp and the data's checks (its record; once, its sha256 read back)
    python t313_sfnn_full.py train       base, finish, export (GPU; resumes from the trainer's checkpoint)
    python t313_sfnn_full.py trained     exit 0 when the export is done
    python t313_sfnn_full.py names       the base's and the finish's names
    python t313_sfnn_full.py selftest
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
sys.path.insert(0, HERE)

import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t299_dl_full as t299  # noqa: E402  (the adopted eval's recipe; never modified)

TAG = "task313"
WORK = "work/task313"
EPOCHS = 8
BASE = f"{TAG}_base_dk15b-full-sfnn1536-e{EPOCHS}"
FIN = f"{TAG}_fin_dk15b-full-sfnn1536-e{EPOCHS}"
REF_BASE, REF_FIN = t299.BASE, t299.FIN                    # task299_base_dl15b-k175-x8-e8-fx, task299_fin_...
EXTRA_ARGS = ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]
IDENTITY = {"halfka_hm": True, "sfnn": True, "feature_dim": 1536}   # the run_identity keys that differ from Task 299's
DATA_FILE = f"{WORK}/data/dk_full.bin"                     # a link to the medium where make_full_dk.py wrote it
DATA_REC = f"{WORK}/data/dk_full.json"
ROWS = 3_197_210_834                                       # full_thin.bin's rows (Task 294's full.json)
STAMP = f"{WORK}/data_stamp.json"
START = f"{WORK}/start_code.json"
EXPORTS = f"{WORK}/exports.json"
FREE_GIB = 10.0
STOP_FILE = f"{WORK}/STOP"                                 # --stop-file: pause (checkpoint, exit 75); remove and rerun
REF_FIRST = 0.032096142    # Task 299's base: epoch 1, range 1's train_loss (its log); the watcher stops at 2x this
REF_UPDATES = 30_560_768   # Task 299's base: its history.json's updates (for the log line only)
ENGINE = ("work/net_shape/build/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2",
          "1a66797f4d11541b7fe5ebd7a0d7f7e96d8555bcdb93c81fb014351a0ef9f2c5")   # 820940e unmodified (the export's gate)
CODE = ("experiments/alphazero/t313_run.sh", "experiments/alphazero/t282_all_data.py",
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
        stop(f"T313: {p} is not this task's data: {bad}")
    return [(p, ROWS, f["sha256"])]


def mark_data(data):
    """Once: the file's sha256 read back from the medium against its record, then a stamp of its identity (size,
    mtime, inode, ctime and its directory's), compared before and after the training (as Task 299's mark_data)."""
    files = data_file(data)
    f = data / STAMP
    if not f.exists():
        p = files[0][0]
        if os.stat(p).st_mode & 0o222:
            os.chmod(p, 0o444)
        now = t299.data_stamp(files)
        got = t290.file_sha256(p, mbps=400.0)
        if got != files[0][2]:
            stop(f"T313: {p.name} is not the file its record names (sha256 {got[:12]})")
        if t299.data_stamp(files) != now:
            stop("T313: the data file changed while it was being read")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stamp=now, checked_at=time.strftime("%F %T")), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    if json.loads(f.read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        stop(f"T313: the data file is not the one whose sha256 was checked ({f})")
    u = planned_updates(files)
    print(f"T313_DATA rows={ROWS} epochs={EPOCHS} updates={u} (Task 299's base: {REF_UPDATES}; "
          f"{100 * (u / REF_UPDATES - 1):+.2f}%) sha256={files[0][2][:12]}", flush=True)
    return files


def planned_updates(files):
    return sum(t290.planned_updates(rows, EPOCHS) for _, rows, _ in files)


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
        stop(f"T313_CODE_CHANGED since the start ({want['head'][:7]}): {bad[:5]} ({len(bad)})")
    if sha256(data / ENGINE[0]) != ENGINE[1]:
        stop("T313_ENGINE_CHANGED")
    print(f"T313_CODE_SAME {len(want['files'])} files as at the start ({want['head'][:7]}, {want['at']})", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, repo, files):
    return [*t299.base_args_of(data, repo, files), *EXTRA_ARGS, "--stop-file", data / STOP_FILE]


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


def check_base_h(mine, ref, files):
    bad = identity_problem(mine, ref, ("out", "psv_chunks", "chunks"))
    a = mine["run_identity"]
    if a.get("psv_chunks") != t299.specs(files):
        bad.append("psv_chunks (file, ranges or order)")
    want_c = [(str(p.resolve()), lo, hi, sha, rows * 40) for p, rows, sha in files for lo, hi in t290.ranges(rows)]
    got = [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    if got != want_c or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    want = planned_updates(files)
    if (a.get("epochs"), mine.get("epochs"), len(mine["history"])) != (EPOCHS, EPOCHS, EPOCHS) or \
            not (mine.get("planned_updates") == mine.get("updates") == want) or mine.get("n_train") != ROWS:
        bad.append(f"epochs/updates/n_train {mine.get('epochs')}/{mine.get('updates')}/{mine.get('n_train')} want "
                   f"{EPOCHS}/{want}/{ROWS}")
    per = [hi - lo for _, r, _ in files for lo, hi in t290.ranges(r)]
    for k, e in enumerate(mine["history"]):
        c = e.get("chunks") or []
        if [x.get("rows") for x in c] != per or [x.get("chunk") for x in c] != list(range(len(per))) or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                e.get("updates") != (k + 1) * (want // EPOCHS):
            bad.append(f"epoch {e.get('epoch')}: ranges, order or updates")
            break
    return bad


def check_base(data, files):
    if json.loads((data / STAMP).read_text(encoding="utf-8"))["stamp"] != t299.data_stamp(files):
        raise RuntimeError("after training: the data file is not the one whose sha256 was checked")
    bad = check_base_h(t258.history(data, BASE), t258.history(data, REF_BASE), files)
    if bad:
        raise RuntimeError(f"{BASE} is not {REF_BASE}'s recipe with the rows and the shape changed: {bad}")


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
    print(f"T313_DIVERGENCE_CHECK first={h:.6f} ref_first={ref:.6f} limit={t272.DIVERGED * ref:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    vb, vr = val_losses(data, BASE)[-1], val_losses(data, REF_BASE)[-1]
    print(f"T313_VAL_DESCRIBED base={vb:.6f} ref={vr:.6f} ratio={vb / vr:.4f} (a description, no line)", flush=True)
    if not ok:
        raise RuntimeError("T313_LOSS_STOP: stop before the finish and report (report section 4)")


def stage_gate(logs, data, name):
    """Before the next stage (the finish, the export): no non-finite loss anywhere in the stage's log (the watcher scans
    once a minute, so a last line may not have been seen yet; code r4 mid 3) and no stop file (put by the watcher or by
    hand)."""
    import re
    text = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"loss=(-?inf|nan)", text, re.IGNORECASE):
        raise RuntimeError(f"T313_NONFINITE in {name}'s log; stop and report (report section 4)")
    if (data / STOP_FILE).exists():
        raise RuntimeError(f"T313_STOP_PRESENT {data / STOP_FILE}: not going on to the next stage")
    print(f"T313_STAGE_GATE {name} ok", flush=True)


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, name):
    """export_sfnn.py export into a fresh directory and its gate (300 positions + the king-rank positions, the
    unmodified SFNN 1536 Linux build), then an atomic move to eval_dirs/<name> and the stamp (as Task 309's)."""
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
    print(f"T313_EXPORTED {name} sha256={want}", flush=True)


def train(repo, data, logs, py):
    check_code(repo, data)
    files = mark_data(data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / FIN):
        stop(f"T313_DISK free {free:.1f} GiB < {FREE_GIB}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo, files), BASE)
        print(f"T313_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, files)
    check_losses(logs, data)
    stage_gate(logs, data, BASE)
    print(f"T313_BASE_VAL {['%.6f' % v for v in val_losses(data, BASE)]} (Task 299's base: "
          f"{['%.6f' % v for v in val_losses(data, REF_BASE)]})", flush=True)
    fout = data / "models" / FIN
    if not t247.trained(fout):
        check_code(repo, data)
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data), FIN)
        print(f"T313_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    check_code(repo, data)
    if not exported_ok(data, FIN):
        stage_gate(logs, data, FIN)
    export(repo, data, logs, py, env, FIN)
    print(f"T313_TRAIN_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- selftest
def selftest(repo, data):
    files = [(Path("/x/dk_full.bin"), ROWS, "f" * 64)]
    a = [str(x) for x in base_args(data, repo, files)]
    r = [str(x) for x in t299.base_args_of(data, repo, files)]
    assert a[:len(r)] == r and a[len(r):] == [*EXTRA_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert a[a.index("--epochs") + 1] == "8"
    assert a[len(a) - 1 - a[::-1].index("--feature-dim") + 1] == "1536" and a[a.index("--seed") + 1] == "20260625"
    for k in ("--fused-ft", "--checkpoint-on-timer", "--chunk-ahead", "--resume"):
        assert k in a, k
    f = [str(x) for x in fin_args(data)]
    rf = [str(x) for x in t299.core.fin_args(data)]
    assert f[len(rf):] == [*EXTRA_ARGS, "--stop-file", str(data / STOP_FILE)]
    assert f[f.index("--init-weights") + 1] == str(data / "models" / BASE / "nnue_final.pt")
    assert [x for x in f[:len(rf)] if "nnue_final.pt" not in x] == [x for x in rf if "nnue_final.pt" not in x]
    assert t299.specs(files).count(",") + 1 == len(t290.ranges(ROWS)) == 200
    u = planned_updates(files)
    assert u == t290.planned_updates(ROWS, EPOCHS) and u == 24_978_544
    assert t258.history(data, REF_BASE)["updates"] == REF_UPDATES
    assert abs(t272.first_chunk_loss(Path(os.environ.get("LOGS_DIR", data / "logs")), REF_BASE) - REF_FIRST) < 1e-9
    cf = code_files(repo)
    for k in ("experiments/alphazero/t313_sfnn_full.py", "experiments/alphazero/t299_dl_full.py",
              "experiments/alphazero/t282_all_data.py", "trainer/train_nnue.py", "trainer/sfnn.py"):
        assert k in cf, k
    # identity: Task 299's base record with the shape keys and rows changed passes; any other key fails
    ref = t258.history(data, REF_BASE)
    mine = json.loads(json.dumps(ref))
    mine["run_identity"].update(IDENTITY, out="o")
    assert identity_problem(mine, ref, ("out", "psv_chunks", "chunks")) == []
    bad = json.loads(json.dumps(mine))
    bad["run_identity"]["lr"] = 1.0
    assert identity_problem(bad, ref, ("out", "psv_chunks", "chunks")) == ["lr"]
    bad = json.loads(json.dumps(mine))
    bad["run_identity"]["sfnn"] = False
    assert identity_problem(bad, ref, ("out", "psv_chunks", "chunks")) == ["sfnn=False (ref None)"]
    bad = json.loads(json.dumps(mine))
    bad["batch_size"] = 2048
    assert identity_problem(bad, ref, ("out", "psv_chunks", "chunks")) == ["top batch_size"]
    assert "epochs/updates/n_train" in " ".join(check_base_h(mine, ref, files))
    import tempfile                                    # stage_gate: a non-finite loss or a stop file stops (code r5 low)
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
    print(f"T313_SELFTEST ok (updates {u}, {100 * (u / REF_UPDATES - 1):+.2f}% of Task 299's base)")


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
