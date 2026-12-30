#!/usr/bin/env python3
"""Task 311: the same rows, the same order, the same updates and finish, the teacher's values only changed: Suisho 5's
depth-9 values (S5) against our own DL Suisho 15b relabel divided by 1.75 (DK), two seeds each
(reports/task311_teacher_value.md).

    S5_s1, S5_s2   work/task311/data/s5.bin (experiments/teacher_dl/make_t311.py), 7 epochs
    DK_s1, DK_s2   work/task311/data/dk.bin (the same rows, the relabelled score / 1.75), 7 epochs

Each arm is Task 295's DK arm of the same seed (its base and finish commands: Task 277's recipe, the fast path) with
--psv-chunks (this task's file in ranges of 15,987,500 rows) and --epochs (7) replaced; the checks compare each arm's
trainer records with that twin's. The frame of the games is Task 295's (48 chunks = 2,400 opening pairs, the
anchors and nodes of Task 203b's yardstick, the Xeon); Task 295's and Task 293's arms are not played again.

The verdict (report section 1.5), on the four arms' common pairs: g = mean(DK_s1, DK_s2) - mean(S5_s1, S5_s2) (Elo
against the anchors, the games' bootstrap over the opening pairs): >= +10 VALUE_BETTER, <= -10 VALUE_WORSE, between
VALUE_EVEN (a value within EPS_ELO of a line is on it). Descriptions only, on the common pairs of these four and
Task 293's BT_s1, BT_s2 and Task 295's DK_s1, DK_s2: S5 - BT and DK - DK(295), per seed.

    python t311_teacher_value.py start           record the commit and the data files (the run script, once)
    python t311_teacher_value.py train <arm>     the base, its finish and the exports (GPU)
    python t311_teacher_value.py enqueue <arm>   one Xeon queue job: that arm's games (or `decide`)
    python t311_teacher_value.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t311_teacher_value.py decide          (queue job) logs/task311_results.json, written once
    python t311_teacher_value.py selftest [--quick]

This file is a copy of t295_teacher_dl.py with the kinds, the data record, the names, the queue jobs, the epochs, the
loss guard's factors, the code check (no check against Task 290's start: the trainer has changed since, with the
HalfKP path shown unchanged by Task 305's checks; the twins' records are compared instead) and the reading changed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t293_thin_both as t293  # noqa: E402
import t295_teacher_dl as t295  # noqa: E402

TAG = "task311"
WORK = "work/task311"
PREFIX = "t311_"
SEEDS = {"s1": 20260622, "s2": 20272002}                    # Task 295's (each arm's twin is DK_<seed>)
KINDS = {"S5": "s5-r0", "DK": "dl15b-own-k175-r0"}          # data.json key, name
EPOCHS = 7
NEW = {f"{k}_{s}": dict(seed=s, kind=k, twin=f"DK_{s}", base=f"{TAG}_base_{n}-e{EPOCHS}-{s}",
                        fin=f"{TAG}_fin_{n}-e{EPOCHS}-{s}") for k, n in KINDS.items() for s in SEEDS}
ORDER = ["S5_s1", "DK_s1", "S5_s2", "DK_s2"]                # the training order (run script): the kinds alternate
DESC = {"BT_s1": t293, "BT_s2": t293, "DK295_s1": t295, "DK295_s2": t295}   # played already; descriptions only
DESC_ARM = {"BT_s1": "BT_s1", "BT_s2": "BT_s2", "DK295_s1": "DK_s1", "DK295_s2": "DK_s2"}
DATAREC = f"{WORK}/data.json"     # make_t311.py's record of the two files
RANGE = t295.RANGE                # 15,987,500 rows per range (a quarter of a public chunk), as the twins'

INSIDE = 16.0                     # report section 4: S5 - BT strictly inside +-16 (= 2 x 7.8); on the line is outside
LINE = 10.0                       # g >= +10 VALUE_BETTER, <= -10 VALUE_WORSE, between VALUE_EVEN
EPS_ELO = 1e-9
BOOT, BOOT_SEED = 10000, 20901122
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"
STAMPS = f"{WORK}/data_stamp.json"
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")
RESULT = "task311_results.json"
GAME_ORDER = ORDER
JOBS = {**{arm: (f"{4990 + i}_t311_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(GAME_ORDER)},
        "decide": ("4994_t311_decide.sh", ("decide",))}   # sorted between Task 305's 490-498 and Task 307's 500-504
PIN = "taskset -c 12-15 nice -n 19"


# ---------------------------------------------------------------- the code stays what it was at the start
def watched(repo):
    """The trainer (trainer/*.py), the engine source (src/*.rs), this runner and the modules it imports, the run
    script and the export's gate script and environment (t295.watched with this runner)."""
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t295.imported_files(here, "t311_teacher_value.py")]
    files.append("experiments/alphazero/t311_run.sh")
    files += list(EXTRA)
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def check_code(repo, data):
    f = data / START
    if not f.exists():
        raise SystemExit(f"T311: {f} is missing (t311_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    now = snapshot(repo)
    changed = sorted(x for x in set(now) | set(start["files"]) if now.get(x) != start["files"].get(x))
    if changed:
        raise SystemExit(f"T311_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
                         f"nothing more is made or read")
    return start["head"]


def mark_start(repo, data):
    """The run's first commit and the watched files' sha256, once; the watched files must be HEAD's content."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit(f"T311: watched code is not committed:\n{dirty}")
    odd = t295.not_head(repo, files)
    if odd:
        raise SystemExit(f"T311: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
    head = git("rev-parse", "HEAD").strip()
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), files=snapshot(repo)), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    start = check_code(repo, data)
    sealed_ok(data)                     # early: the games would refuse later anyway
    print(f"T311_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)


# ---------------------------------------------------------------- data and arguments
def data_info(data):
    """make_t311.py's record: two files of the same rows (count) with different sha256, made by its rule."""
    rec = json.loads((data / DATAREC).read_text(encoding="utf-8"))
    return check_info(rec)


def check_info(rec):
    f = rec.get("files", {})
    r = rec.get("rule", {})
    if (sorted(f) != sorted(KINDS) or f["S5"]["rows"] != f["DK"]["rows"] or f["S5"]["sha256"] == f["DK"]["sha256"]
            or (r.get("residue"), r.get("mod"), r.get("k"), r.get("mate_cp")) != (0, 8, 1.75, 30000)
            or any(not (0 < f[k].get("target_var", 0) < 0.25) for k in KINDS)
            or any(not (0 < f[k].get("first_range_var", 0) < 0.25) or f[k].get("first_range_rows") != min(RANGE, f[k]["rows"])
                   for k in KINDS)):
        raise SystemExit(f"T311: {DATAREC} is not make_t311.py's record of the two files")
    return rec


def files_of(info, kind):
    f = info["files"][kind]
    return [(f["file"], f["rows"], f["sha256"])]


def rows_of(info, kind):
    return info["files"][kind]["rows"]


def ranges(rows):
    return [(lo, min(lo + RANGE, rows)) for lo in range(0, rows, RANGE)]


def specs(data, info, kind):
    return ",".join(f"{data / f}:{lo}:{hi}" for f, rows, _ in files_of(info, kind) for lo, hi in ranges(rows))


def planned_updates(rows, epochs=EPOCHS, batch=1024):
    return epochs * sum(-(-(hi - lo) // batch) for lo, hi in ranges(rows))


def base_args(data, arm):
    """The twin's (Task 295's DK of this seed) base command with this arm's rows and 7 epochs."""
    spec = NEW[arm]
    a = t272.replace_one(t295.base_args(data, spec["twin"]), "--epochs", str(EPOCHS))
    return t272.replace_one(a, "--psv-chunks", specs(data, data_info(data), spec["kind"]))


def fin_args(data, arm):
    """The twin's finish command with this arm's base."""
    spec = NEW[arm]
    return t272.replace_one(t295.fin_args(data, spec["twin"]), "--init-weights",
                            data / "models" / spec["base"] / "nnue_final.pt")


def stamp_now(data, info):
    """The two data files' size and mtime, and data.json's sha256 (its first-range variance sets the loss guard;
    code r3 mid 2)."""
    out = {DATAREC: dict(sha256=hashlib.sha256((data / DATAREC).read_bytes()).hexdigest())}
    for kind in KINDS:
        for f, _, _ in files_of(info, kind):
            st = (data / f).stat()
            out[f] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def mark_data(data):
    """Once: both files are the recorded ones (size, sha256; about four minutes), their stamps written down."""
    info = data_info(data)
    now = stamp_now(data, info)
    for kind in KINDS:
        for f, rows, _ in files_of(info, kind):
            if now[f]["size"] != rows * 40:
                raise SystemExit(f"T311: {f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        for kind in KINDS:
            for f, _, sha in files_of(info, kind):
                got = t295.file_sha256(data / f)
                if got != sha:
                    raise SystemExit(f"T311: {f} is not the recorded file (sha256 {got[:12]})")
                print(f"T311_DATA_SHA {f} ok", flush=True)
        if stamp_now(data, info) != now:
            raise SystemExit("T311: a data file changed while it was being read")
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T311: data files are not the start's: {bad}")
    print(f"T311_DATA rows {rows_of(info, 'S5')} updates {planned_updates(rows_of(info, 'S5'))} per arm", flush=True)


def data_changed(data):
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data, data_info(data))
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


# ---------------------------------------------------------------- checks after training
def check_base_h(mine, twin, arm, data, info):
    """mine is its twin's base (Task 295's DK of the same seed) but for the output, the rows and the epochs."""
    spec = NEW[arm]
    rows = rows_of(info, spec["kind"])
    a, b = mine["run_identity"], twin["run_identity"]
    bad = t295.identity_diff(mine, twin, ("out", "psv_chunks", "chunks", "epochs"))
    if a.get("seed") != SEEDS[spec["seed"]]:
        bad.append("seed")
    if a.get("epochs") != EPOCHS or mine.get("epochs") != EPOCHS:
        bad.append(f"epochs {a.get('epochs')} / {mine.get('epochs')} != {EPOCHS}")
    if a.get("fused_ft") is not True or a.get("ft_state_half") is not None:
        bad.append(f"path keys fused_ft={a.get('fused_ft')} ft_state_half={a.get('ft_state_half')}")
    if a["psv_chunks"] != specs(data, info, spec["kind"]):
        bad.append("psv_chunks (file, ranges or order)")
    got = [(c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    want = [(lo, hi, sha, n * 40) for _, n, sha in files_of(info, spec["kind"]) for lo, hi in ranges(n)]
    if got != want or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "val_every_chunks")
            if mine.get(k) != twin.get(k)]
    if mine.get("n_train") != rows:
        bad.append(f"n_train {mine.get('n_train')} != {rows}")
    if not (mine.get("planned_updates") == mine.get("updates") == planned_updates(rows)) or len(mine["history"]) != EPOCHS:
        bad.append("updates / epochs recorded")
    return bad


def twin_names(arm):
    return t295.NEW[NEW[arm]["twin"]]


def check_base(data, arm):
    bad = check_base_h(t258.history(data, NEW[arm]["base"]), t258.history(data, twin_names(arm)["base"]), arm, data,
                       data_info(data))
    if bad:
        raise RuntimeError(f"{NEW[arm]['base']} is not its twin's recipe on {arm}'s rows: {bad}")


def check_finish(data, arm):
    spec = NEW[arm]
    mine, ref = t258.history(data, spec["fin"]), t258.history(data, twin_names(arm)["fin"])
    a = mine["run_identity"]
    bad = t295.identity_diff(mine, ref, ("out", "init_weights"))
    if a["init_weights"] != str(data / "models" / spec["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{spec['fin']} is not its twin's finish on {spec['base']}: {bad}")


@contextlib.contextmanager
def as_t311():
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


LIMIT_FRAC = 0.8   # the first range's loss must be below 0.8 x the kind's target variance (stats r2 mid 1)


def diverged_limit(var):
    """A broken-run guard: a constant output's loss is about the target variance itself, so the first range's train
    loss must stay below LIMIT_FRAC x that variance. A working run is far below it: Task 293's BT (nearly these S5 rows,
    7 epochs) had 0.0381 against S5's variance of about 0.085 (limit about 0.068). Code r1 mid 2 (a rows factor let a
    constant output through) and stats r2 mid 1 (twice the twin's loss x the variance ratio, 0.047, was too close to
    a working S5 run) led here."""
    return LIMIT_FRAC * var


def check_not_diverged(logs, data, arm):
    info = data_info(data)
    spec = NEW[arm]
    h = t272.first_chunk_loss(logs, spec["base"])
    try:                                   # the twin's loss is shown only (code r3 mid 3): a missing old log does not stop
        ref = t272.first_chunk_loss(logs, twin_names(arm)["base"])
    except Exception:                      # noqa: BLE001
        ref = float("nan")
    var = info["files"][spec["kind"]]["first_range_var"]     # the first range alone (code r2 mid 2)
    limit = diverged_limit(var)
    ok = math.isfinite(h) and h < limit
    print(f"T311_DIVERGENCE_CHECK {arm} first={h:.6f} twin_first={ref:.6f} limit={limit:.6f} -> {'ok' if ok else 'STOP'}",
          flush=True)
    if not ok:
        raise RuntimeError(f"T311: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T311_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training")
    check_code(repo, data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    base, fin = spec["base"], spec["fin"]
    out = data / "models" / base
    if not t247.trained(out):
        changed = data_changed(data)
        if changed:
            raise RuntimeError(f"data files are not the start's: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T311_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T311_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t311():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T311_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t311():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T311_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games and the reading
def chunks_of(role):
    with as_t311():
        return t272.check_pairs(NEW[role]["fin"])[0]


def xeon(fin):
    """t295.xeon's steps for this task's prefix (t272.xeon with Task 250's lock and remote-run code, the leftover-job
    check of t295.job_left_sh). Call inside as_t311()."""
    import signal
    import t106_filter as t106
    import t242_wide_c32 as t242
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    mine, theirs = t272.check_pairs(fin)
    tag = f"task272_{fin}_answer"
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T311: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T311: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T311_ARM_ALREADY_DONE {tag}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        raise SystemExit(f"T311_OPTION_FILES on the Xeon: {left}")
    print(f"T311_NO_OPTION_FILES {tag}", flush=True)
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T311: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T311_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, tag)
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T311_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T311_ARM_DONE {tag}", flush=True)


SEALED_PREFIXES = "work/monitor/sealed_prefixes.txt"   # the monitor page hides TSVs with these prefixes (code r1 high)


def sealed_ok(data):
    """The monitor page must hide t311_ TSVs while they are written (it would show their score as they arrive)."""
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        raise SystemExit(f"T311_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before any game")


NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_",
              "task294_", "task299_", "task302_", "task305_", "task306_", "task307_", "task309_", "task310_",
              "task311_")   # Task 305's list and the later tasks' (code r1 mid 1: Task 295's list stops at task294_)


def job_left_sh(root):
    """t295.job_left_sh with NONCE_JOBS: job directories under <root>/jobs that are not finished."""
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    check_code(repo, data)
    sealed_ok(data)
    fin = NEW[arm]["fin"]
    with as_t311():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T311_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)
    print(f"T311_GAMES_DONE {arm}", flush=True)


def reading_from(p, b):
    """The verdict on the four arms: g = mean(DK) - mean(S5) (exact sums), the range from the same bootstrap draws."""
    import numpy as np

    def mean(names):
        return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)
    s5, dk = mean(["S5_s1", "S5_s2"]), mean(["DK_s1", "DK_s2"])
    v, vb = dk[0] - s5[0], dk[1] - s5[1]
    lo, hi = (round(float(np.percentile(vb, c)), 2) for c in (2.5, 97.5))
    verdict = "VALUE_BETTER" if v >= LINE - EPS_ELO else "VALUE_WORSE" if v <= -LINE + EPS_ELO else "VALUE_EVEN"
    return dict(verdict=verdict, g=dict(v=round(v, 2), lo=lo, hi=hi), means=dict(S5=round(s5[0], 2), DK=round(dk[0], 2)),
                per_seed={s: round(float(p[f"DK_{s}"]) - float(p[f"S5_{s}"]), 2) for s in SEEDS},
                elo={k: round(float(p[k]), 2) for k in sorted(p)})


def description_from(p, b):
    """Descriptions on the eight arms' common pairs: S5 - BT (Task 293) and DK - DK295 (Task 295), with ranges."""
    import numpy as np

    def mean(names):
        return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)

    def diff(x, y):
        v, vb = x[0] - y[0], x[1] - y[1]
        lo, hi = (round(float(np.percentile(vb, c)), 2) for c in (2.5, 97.5))
        return dict(v=round(v, 2), lo=lo, hi=hi)
    m = {k: mean([f"{k}_s1", f"{k}_s2"]) for k in ("S5", "DK", "BT", "DK295")}
    raw = m["S5"][0] - m["BT"][0]                    # unrounded (code r2 high): the report's +-16 condition on S5 - BT
    return dict(s5_vs_bt=diff(m["S5"], m["BT"]), s5_vs_bt_raw=raw,
                s5_vs_bt_inside16=bool(abs(raw) < INSIDE - EPS_ELO), dk_vs_dk295=diff(m["DK"], m["DK295"]),
                means={k: round(v[0], 2) for k, v in m.items()}, elo={k: round(float(p[k]), 2) for k in sorted(p)})


def announce(res):
    return f"T311_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"


def desc_chunks(role):
    mod, arm = DESC[role], DESC_ARM[role]
    return mod.chunks_of(arm)


def load_scores(roles, desc):
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    arms.update({r: desc_chunks(r) for r in desc})
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        raise SystemExit(f"T311: the arms' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T311_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T311: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T311: data files are not the start's: {changed}")
        roles = sorted(NEW)
        for arm in roles:
            check_base(data, arm)
            check_finish(data, arm)
        sc, m = load_scores(roles, [])                           # the verdict: the four arms' common pairs
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        p, b = t257.g.t244.arm_boot(sc, idx)
        try:                                                     # the descriptions: eight arms, their own pairs
            sc_d, m_d = load_scores(roles, sorted(DESC))         # (missing records of the old arms do not stop the
        except (SystemExit, Exception) as e:                     # verdict; stats r1 mid 1, code r2 mid 1)
            sc_d, m_d, desc = None, 0, dict(missing=f"{type(e).__name__}: {e}")
        if sc_d is not None:
            idx_d = np.random.default_rng(BOOT_SEED).integers(0, m_d, size=(BOOT, m_d))
            pd, bd = t257.g.t244.arm_boot(sc_d, idx_d)
            pd = {("BT" if k.startswith("BT") else "DK295") + k[-3:] if k in DESC else k: v for k, v in pd.items()}
            bd = {("BT" if k.startswith("BT") else "DK295") + k[-3:] if k in DESC else k: v for k, v in bd.items()}
            desc = description_from(pd, bd)
        info = data_info(data)
        res = dict(task=TAG, arms_played={r: NEW[r]["fin"] for r in roles}, pairs=m, dropped=t272.N_PAIRS - m,
                   desc_pairs=m_d, boot=BOOT, boot_seed=BOOT_SEED, line=LINE, eps_elo=EPS_ELO, start_head=start,
                   seeds=SEEDS, rows=rows_of(info, "S5"), epochs=EPOCHS, updates=planned_updates(rows_of(info, "S5")),
                   data={k: info["files"][k] for k in KINDS}, read=reading_from(p, b), desc=desc,
                   val={a: val_losses(data, NEW[a]["base"]) for a in roles}, at=time.strftime("%F %T"),
                   note="g = mean(DK) - mean(S5) on the four arms' common pairs (the games' range only; with the "
                        "training noise SD about 7.8). VALUE_BETTER >= +10, VALUE_WORSE <= -10. desc: S5 - BT (Task 293) "
                        "and DK - DK295 (Task 295's DK), on the eight arms' common pairs; other rows and trainer code, "
                        "description only.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T311_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T311_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T311_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T311: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t311_teacher_value.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T311_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- self-tests
def selftest_quick():
    import inspect
    import numpy as np

    def flat(p):
        return reading_from(p, {k: np.full(200, v) for k, v in p.items()})
    p = {"S5_s1": 220.0, "S5_s2": 224.0, "DK_s1": 250.0, "DK_s2": 254.0}
    r = flat(p)
    assert r["verdict"] == "VALUE_BETTER" and r["g"] == dict(v=30.0, lo=30.0, hi=30.0) and r["per_seed"] == dict(s1=30.0, s2=30.0)
    assert r["means"] == dict(S5=222.0, DK=252.0)
    assert flat({**p, "DK_s1": 230.0, "DK_s2": 234.0})["verdict"] == "VALUE_BETTER"          # +10 exactly: on the line
    assert flat({**p, "DK_s1": 230.0, "DK_s2": 234.0 - 0.0003})["verdict"] == "VALUE_EVEN"   # 9.99985
    assert flat({**p, "DK_s1": 230.0, "DK_s2": 234.0 - 2e-12})["verdict"] == "VALUE_BETTER"  # within EPS
    assert flat({**p, "DK_s1": 210.0, "DK_s2": 214.0})["verdict"] == "VALUE_WORSE"           # -10 exactly
    assert flat({**p, "DK_s1": 210.0, "DK_s2": 214.0 + 0.0003})["verdict"] == "VALUE_EVEN"
    assert flat({**p, "DK_s1": 222.0, "DK_s2": 222.0})["verdict"] == "VALUE_EVEN"
    assert flat({**p, "DK_s1": 300.0, "DK_s2": 144.0})["g"]["v"] == 0.0                     # both seeds averaged
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 3, 500) for k, v in p.items()}
    r = reading_from(p, b)
    want = np.percentile((b["DK_s1"] + b["DK_s2"]) / 2 - (b["S5_s1"] + b["S5_s2"]) / 2, [2.5, 97.5])
    assert abs(r["g"]["lo"] - want[0]) < 0.006 and abs(r["g"]["hi"] - want[1]) < 0.006
    d = description_from({**p, "BT_s1": 210.0, "BT_s2": 214.0, "DK295_s1": 260.0, "DK295_s2": 262.0},
                         {k: np.full(9, v) for k, v in {**p, "BT_s1": 210.0, "BT_s2": 214.0, "DK295_s1": 260.0,
                                                        "DK295_s2": 262.0}.items()})
    assert d["s5_vs_bt"]["v"] == 10.0 and d["dk_vs_dk295"]["v"] == -9.0 and d["s5_vs_bt_inside16"] is True
    for bt, inside in ((222.0 - 15.99922, True), (222.0 - 16.00063, False), (222.0 - 16.0, False), (222.0 + 15.9, True)):
        q = {**p, "BT_s1": bt, "BT_s2": bt, "DK295_s1": 1.0, "DK295_s2": 1.0}
        dd = description_from(q, {k: np.full(9, v) for k, v in q.items()})
        assert dd["s5_vs_bt_inside16"] is inside and dd["s5_vs_bt"]["v"] in (16.0, -15.9), (bt, dd)
    assert announce(dict(pairs=2400, dropped=0, read=r)) == "T311_RESULT written to task311_results.json pairs=2400 dropped=0"
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and body.index("load_scores(roles, [])") < body.index("reading_from(p, b)") \
        and body.index("arm_boot(sc, idx)") < body.index("load_scores(roles, sorted(DESC))") < body.index("except (SystemExit, Exception)")
    # names, jobs, ranges, updates
    assert sorted(NEW) == sorted(ORDER) == ["DK_s1", "DK_s2", "S5_s1", "S5_s2"]
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 8 and all(n.startswith("task311_") for n in names)
    assert NEW["DK_s2"] == dict(seed="s2", kind="DK", twin="DK_s2", base="task311_base_dl15b-own-k175-r0-e7-s2",
                                fin="task311_fin_dl15b-own-k175-r0-e7-s2")
    assert [JOBS[a][0] for a in ORDER] == ["4990_t311_S5_s1.sh", "4991_t311_DK_s1.sh", "4992_t311_S5_s2.sh",
                                           "4993_t311_DK_s2.sh"] and JOBS["decide"][0] == "4994_t311_decide.sh"
    assert sorted(["498_t305_decide.sh", "500_t307_x.sh", *[n for n, _ in JOBS.values()]])[1:-1] == sorted(n for n, _ in JOBS.values())
    assert RANGE == 15_987_500 and ranges(2 * RANGE + 5) == [(0, RANGE), (RANGE, 2 * RANGE), (2 * RANGE, 2 * RANGE + 5)]
    assert planned_updates(2 * RANGE + 5) == 7 * (2 * 15613 + 1)
    assert abs(diverged_limit(0.1) - 0.08) < 1e-12
    assert diverged_limit(0.0846) > 0.0381 * 1.7         # a working S5 run (Task 293's BT first range) passes
    for var in (0.0846, 0.1149, 0.13):                   # a constant output (loss = the variance) is stopped
        assert not var < diverged_limit(var)
    assert NONCE_JOBS[:len(t295.NONCE_JOBS)] == t295.NONCE_JOBS and "task305_" in NONCE_JOBS and "task311_" in NONCE_JOBS
    with __import__("tempfile").TemporaryDirectory() as d:     # the sealed-prefix check
        (Path(d) / "work/monitor").mkdir(parents=True)
        f = Path(d) / SEALED_PREFIXES
        for text, ok in (("t305_\n", False), ("# t311_\n", False), ("t305_\nt311_\n", True), (" t311_ \n", True)):
            f.write_text(text, encoding="utf-8")
            try:
                sealed_ok(Path(d))
                assert ok, text
            except SystemExit as e:
                assert not ok and "T311_NOT_SEALED" in str(e), text
        f.unlink()
        try:
            sealed_ok(Path(d))
            raise AssertionError("sealed_ok passed without the file")
        except SystemExit:
            pass
    # the data record
    good = dict(files={"S5": dict(file="work/task311/data/s5.bin", rows=400, sha256="a" * 64, target_var=0.11,
                                  first_range_var=0.1, first_range_rows=400),
                       "DK": dict(file="work/task311/data/dk.bin", rows=400, sha256="b" * 64, target_var=0.1,
                                  first_range_var=0.1, first_range_rows=400)},
                rule=dict(residue=0, mod=8, k=1.75, mate_cp=30000))
    assert check_info(good) is good
    for wrong in ({**good, "rule": {**good["rule"], "k": 1.5}}, {**good, "rule": {**good["rule"], "residue": 1}},
                  {**good, "files": {**good["files"], "DK": {**good["files"]["DK"], "rows": 401}}},
                  {**good, "files": {**good["files"], "DK": {**good["files"]["DK"], "sha256": "a" * 64}}},
                  {**good, "files": {"S5": good["files"]["S5"]}},
                  {**good, "files": {**good["files"], "DK": {**good["files"]["DK"], "first_range_rows": 399}}},
                  {**good, "files": {**good["files"], "DK": {k: v for k, v in good["files"]["DK"].items() if k != "first_range_var"}}}):
        try:
            check_info(wrong)
            raise AssertionError("check_info passed a wrong record")
        except SystemExit as e:
            assert "T311" in str(e)
    # the recipe check on made-up records: the twin's identity but for the output, rows and epochs
    data = Path("/nonexistent/data")
    info = dict(files={"S5": dict(file="w/s5.bin", rows=2 * RANGE + 3, sha256="1" * 64, target_var=0.1),
                       "DK": dict(file="w/dk.bin", rows=2 * RANGE + 3, sha256="2" * 64, target_var=0.1)})
    val = dict(source=dict(sha256="v" * 64), lo=0, hi=200000)
    twin = dict(run_identity=dict(seed=20260622, out="c", psv_chunks="x", chunks=[], fused_ft=True, lr=6e-5,
                                  decoder_stamp=dict(sha256="d"), val_psv_stamp=val, epochs=3),
                batch_size=1024, lr=6e-5, epochs=3, lr_schedule="wsd", lr_decay_frac=1.0, val_every_chunks=32,
                n_train=977_929_962, updates=2865072, planned_updates=2865072, history=[1, 2, 3], chunks=[])
    for arm, spec in NEW.items():
        kind, rows = spec["kind"], 2 * RANGE + 3
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, kind)
                  for lo, hi in ranges(n)]
        ri = {**twin["run_identity"], "seed": SEEDS[spec["seed"]], "out": "m", "chunks": chunks,
              "psv_chunks": specs(data, info, kind), "epochs": EPOCHS}
        tw = {**twin, "run_identity": {**twin["run_identity"], "seed": SEEDS[spec["seed"]]}}
        mine = {**twin, "run_identity": ri, "chunks": chunks, "n_train": rows, "updates": planned_updates(rows),
                "planned_updates": planned_updates(rows), "epochs": EPOCHS, "history": list(range(EPOCHS))}
        assert check_base_h(mine, tw, arm, data, info) == [], check_base_h(mine, tw, arm, data, info)

        def bad(**kw):
            return check_base_h({**mine, **kw}, tw, arm, data, info)
        assert bad(run_identity={**ri, "lr": 1.0}) == ["lr"]
        assert "seed" in bad(run_identity={**ri, "seed": 1})
        other = "DK" if kind == "S5" else "S5"
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": specs(data, info, other)}))
        oc = [dict(c, source=dict(c["source"], sha256="0" * 64)) for c in chunks]
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": oc}, chunks=oc))
        assert any("n_train" in x for x in bad(n_train=rows - 1))
        assert any("updates" in x for x in bad(history=list(range(EPOCHS - 1))))
        assert any("epochs" in x for x in bad(run_identity={**ri, "epochs": 3}))
        assert any("halfka" in x for x in bad(run_identity={**ri, "halfka_hm": True}))
    # the code watch: this runner and what it imports, not another task's runner
    with __import__("tempfile").TemporaryDirectory() as d:
        root = Path(d)
        src = {"experiments/alphazero/t311_teacher_value.py": "import t295_x\n", "experiments/alphazero/t295_x.py": "x=1\n",
               "experiments/alphazero/t999.py": "x\n", "experiments/alphazero/t311_run.sh": "true\n",
               "trainer/a.py": "1\n", "src/m.rs": "1\n", **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        wl = watched(root)
        assert "experiments/alphazero/t295_x.py" in wl and "experiments/alphazero/t999.py" not in wl and "trainer/a.py" in wl
    print("T311_SELFTEST_QUICK ok")


def selftest(data, repo):
    selftest_quick()
    info = data_info(data)
    rows = rows_of(info, "S5")
    for kind in KINDS:
        for f, n, _ in files_of(info, kind):
            assert (data / f).stat().st_size == n * 40
    print(f"T311_ROWS {rows} updates {planned_updates(rows)} (Task 295's DK {t295.kind_updates(t295.slice_info(data), 'DK')})")
    for arm, spec in NEW.items():
        twin = spec["twin"]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        ta, tf = [str(x) for x in t295.base_args(data, twin)], [str(x) for x in t295.fin_args(data, twin)]
        diff = {ta[i - 1] for i, (x, y) in enumerate(zip(ta, a)) if x != y}
        assert len(a) == len(ta) and diff == {"--psv-chunks", "--epochs"}, (arm, diff)
        assert a[a.index("--epochs") + 1] == str(EPOCHS) and a.count("--epochs") == 1
        sp = a[a.index("--psv-chunks") + 1].split(",")
        assert [(x.rsplit(":", 2)[0], *(int(y) for y in x.rsplit(":", 2)[1:])) for x in sp] == \
            [(str(data / fl), lo, hi) for fl, n, _ in files_of(info, spec["kind"]) for lo, hi in ranges(n)]
        fdiff = {tf[i - 1] for i, (x, y) in enumerate(zip(tf, f)) if x != y}
        assert len(f) == len(tf) and fdiff == {"--init-weights"}, (arm, fdiff)
        h = t258.history(data, twin_names(arm)["base"])
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, spec["kind"])
                  for lo, hi in ranges(n)]
        ri = {**h["run_identity"], "out": "x", "chunks": chunks, "epochs": EPOCHS, "psv_chunks": specs(data, info, spec["kind"])}
        mine = {**h, "run_identity": ri, "chunks": chunks, "n_train": rows, "updates": planned_updates(rows),
                "planned_updates": planned_updates(rows), "epochs": EPOCHS, "history": [h["history"][0]] * EPOCHS}
        assert check_base_h(mine, h, arm, data, info) == [], check_base_h(mine, h, arm, data, info)
    lists = {r: chunks_of(r) for r in NEW}
    every = {**lists, **{r: desc_chunks(r) for r in DESC}}
    assert len({t.name for cl in every.values() for _, t in cl}) == 8 * t272.N_CHUNKS
    assert all(t.name.startswith(PREFIX) and NEW[r]["fin"] in t.name for r in lists for _, t in lists[r])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    print("T311_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd in ("train", "games") and arg not in NEW) or (cmd == "enqueue" and arg not in JOBS):
        raise SystemExit(__doc__)
    if cmd == "start":
        mark_start(repo, data)
        mark_data(data)
    elif cmd == "train":
        train(repo, data, logs, py, arg)
    elif cmd == "enqueue":
        enqueue(data, arg)
    elif cmd == "games":
        games(arg)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest_quick() if arg == "--quick" else selftest(data, repo)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
