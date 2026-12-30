#!/usr/bin/env python3
"""Task 325: the swap gate of the new positions (reports/task325_swap_gate.md). The same number of rows, the same
updates and finish: C (the current positions, Task 311's DK rows) against M (C with about half of its rows replaced in
place by the new positions' rows, stage 1d's DL Suisho 15b values / 1.75), two seeds each.

    C_s1, C_s2   work/task325/data/c.bin (experiments/new_positions/make_t325.py; sha256 = Task 311's DK file), 7 epochs
    M_s1, M_s2   work/task325/data/m.bin (the same number of rows), 7 epochs

Each arm is Task 311's DK arm of the same seed (its base and finish commands) with --psv-chunks (this task's file in
ranges of 15,987,500 rows) replaced and --stop-file added; the checks compare each arm's trainer records with that
twin's (only the output, the rows' files and the chunk records may differ).

C may be Task 311's DK arms themselves (report section 1.4): `repro` trains C_s1's recipe on c.bin to the end of epoch
1's second range, pauses it (the stop file) and compares the two ranges' train_loss lines with Task 311's DK_s1 log,
character for character. The same -> REUSE (C_s1, C_s2 are task311_fin_dl15b-own-k175-r0-e7-s1, -s2 and their games
already played; only M is trained and played). Different -> RETRAIN (C is trained here too, and played). The answer is
written once to work/task325/repro.json; nothing else decides it.

The frame of the games is Task 311's (= Task 295's: 48 chunks = 2,400 opening pairs on f247fresh / cf570 / cf571, the
anchors and nodes of Task 203b's yardstick, the Xeon). The verdict (report section 2), on the arms' common pairs:
g = mean(M_s1, M_s2) - mean(C_s1, C_s2), its 95% range from the opening pairs' bootstrap (10,000 draws):
upper end < 0 -> SWAP_WORSE (stop), otherwise SWAP_NOT_WORSE (stage 2 may go on, decided separately).

TRAINING ONLY in this task's first step: the run script trains and exports; the games are queued later (enqueue) by
hand, after the Xeon is free.

    python t325_swap_gate.py start           record the commit and the data files (the run script, once)
    python t325_swap_gate.py repro           REUSE or RETRAIN (GPU, about two minutes; once)
    python t325_swap_gate.py train <arm>     the base, its finish and the exports (GPU)
    python t325_swap_gate.py arms            the arms to train and play (after repro)
    python t325_swap_gate.py enqueue <arm>   one Xeon queue job: that arm's games (or `decide`)
    python t325_swap_gate.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t325_swap_gate.py decide          (queue job) logs/task325_results.json, written once
    python t325_swap_gate.py selftest [--quick]

This file is a copy of t311_teacher_value.py with the kinds, the twins (Task 311's DK instead of Task 295's), the data
record, the names, the queue jobs, the stop file, the repro step and the reading changed.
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
import t295_teacher_dl as t295  # noqa: E402
import t311_teacher_value as t311  # noqa: E402

TAG = "task325"
WORK = "work/task325"
PREFIX = "t325_"
SEEDS = t311.SEEDS                                          # s1 20260622, s2 20272002 (Task 311's)
KINDS = {"C": "dk15b-cur-r0", "M": "dk15b-swap50-r0"}      # data.json key, name
EPOCHS = t311.EPOCHS                                        # 7
NEW = {f"{k}_{s}": dict(seed=s, kind=k, twin=f"DK_{s}", base=f"{TAG}_base_{n}-e{EPOCHS}-{s}",
                        fin=f"{TAG}_fin_{n}-e{EPOCHS}-{s}") for k, n in KINDS.items() for s in SEEDS}
ORDER = ["C_s1", "M_s1", "C_s2", "M_s2"]                    # the training order when C is retrained
DATAREC = f"{WORK}/data.json"     # make_t325.py's record of the two files
RANGE = t311.RANGE                # 15,987,500 rows per range
STOP_FILE = f"{WORK}/STOP"        # --stop-file: the trainer saves its state and exits 75; remove it and rerun
REPRO = f"{WORK}/repro.json"
REPRO_OUT = f"{WORK}/repro_C_s1"
REPRO_STOP = f"{WORK}/repro_STOP"
REPRO_LINES = ("epoch=1 chunk=1/", "epoch=1 chunk=2/")

EPS_ELO = 1e-9
BOOT, BOOT_SEED = 10000, 20901122
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"
STAMPS = f"{WORK}/data_stamp.json"
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")
RESULT = "task325_results.json"
JOBS = {**{arm: (f"{580 + i}_t325_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(ORDER)},
        "decide": ("584_t325_decide.sh", ("decide",))}     # after Task 323's 570-571 in the queue's order
PIN = "taskset -c 12-15 nice -n 19"


# ---------------------------------------------------------------- the code stays what it was at the start
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t295.imported_files(here, "t325_swap_gate.py")]
    files += ["experiments/alphazero/t325_run.sh", "experiments/new_positions/make_t325.py", *EXTRA]
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def check_code(repo, data):
    f = data / START
    if not f.exists():
        raise SystemExit(f"T325: {f} is missing (t325_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    now = snapshot(repo)
    changed = sorted(x for x in set(now) | set(start["files"]) if now.get(x) != start["files"].get(x))
    if changed:
        raise SystemExit(f"T325_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
                         f"nothing more is made or read")
    return start["head"]


def mark_start(repo, data):
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit(f"T325: watched code is not committed:\n{dirty}")
    odd = t295.not_head(repo, files)
    if odd:
        raise SystemExit(f"T325: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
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
    sealed_ok(data)
    print(f"T325_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)


# ---------------------------------------------------------------- data and arguments
T311_DK_SHA = "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426"


def data_info(data):
    return check_info(json.loads((data / DATAREC).read_text(encoding="utf-8")))


def check_info(rec):
    f = rec.get("files", {})
    r = rec.get("rule", {})
    if (sorted(f) != sorted(KINDS) or f["C"]["rows"] != f["M"]["rows"] or f["C"]["sha256"] == f["M"]["sha256"]
            or f["C"]["sha256"] != T311_DK_SHA
            or (r.get("residue"), r.get("mod"), r.get("k"), r.get("mate_cp")) != (0, 8, 1.75, 30000)
            or any(not (0 < f[k].get("target_var", 0) < 0.25) for k in KINDS)
            or any(not (0 < f[k].get("first_range_var", 0) < 0.25) or f[k].get("first_range_rows") != min(RANGE, f[k]["rows"])
                   for k in KINDS)):
        raise SystemExit(f"T325: {DATAREC} is not make_t325.py's record of the two files")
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


def base_args(data, arm, info=None):
    """The twin's (Task 311's DK of this seed) base command with this arm's rows and the stop file."""
    spec = NEW[arm]
    a = t272.replace_one(t311.base_args(data, spec["twin"]), "--psv-chunks", specs(data, info or data_info(data),
                                                                                    spec["kind"]))
    return [*a, "--stop-file", data / STOP_FILE]


def fin_args(data, arm):
    spec = NEW[arm]
    a = t272.replace_one(t311.fin_args(data, spec["twin"]), "--init-weights",
                         data / "models" / spec["base"] / "nnue_final.pt")
    return [*a, "--stop-file", data / STOP_FILE]


def stamp_now(data, info):
    out = {DATAREC: dict(sha256=hashlib.sha256((data / DATAREC).read_bytes()).hexdigest())}
    for kind in KINDS:
        for f, _, _ in files_of(info, kind):
            st = (data / f).stat()
            out[f] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def mark_data(data):
    info = data_info(data)
    now = stamp_now(data, info)
    for kind in KINDS:
        for f, rows, _ in files_of(info, kind):
            if now[f]["size"] != rows * 40:
                raise SystemExit(f"T325: {f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        for kind in KINDS:
            for f, _, sha in files_of(info, kind):
                got = t295.file_sha256(data / f)
                if got != sha:
                    raise SystemExit(f"T325: {f} is not the recorded file (sha256 {got[:12]})")
                print(f"T325_DATA_SHA {f} ok", flush=True)
        if stamp_now(data, info) != now:
            raise SystemExit("T325: a data file changed while it was being read")
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T325: data files are not the start's: {bad}")
    print(f"T325_DATA rows {rows_of(info, 'C')} updates {planned_updates(rows_of(info, 'C'))} per arm", flush=True)


def data_changed(data):
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data, data_info(data))
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


# ---------------------------------------------------------------- REUSE or RETRAIN
def loss_lines(text):
    """The train_loss lines of epoch 1's first two ranges (the last of each: resumes append), as written."""
    found = {}
    for line in text.splitlines():
        for p in REPRO_LINES:
            if line.startswith(p) and "train_loss=" in line:
                found[p] = line.strip()
    return [found.get(p) for p in REPRO_LINES]


def repro_verdict(ours, theirs):
    return "REUSE" if None not in ours and None not in theirs and ours == theirs else "RETRAIN"


def repro(repo, data, logs, py):
    """C_s1's recipe on c.bin to the end of epoch 1's second range, paused by its own stop file; its two train_loss
    lines against Task 311's DK_s1 log, character for character. Written once."""
    f = data / REPRO
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        print(f"T325_REPRO already {r['verdict']}", flush=True)
        return r
    check_code(repo, data)
    if data_changed(data):
        raise SystemExit("T325: data files are not the start's")
    twin_log = logs / f"{t311.NEW['DK_s1']['base']}.log"
    theirs = loss_lines(twin_log.read_text(encoding="utf-8", errors="replace")) if twin_log.exists() else [None, None]
    out, stopf = data / REPRO_OUT, data / REPRO_STOP
    if out.exists():
        shutil.rmtree(out)                     # a stopped earlier repro: started again from nothing
    stopf.unlink(missing_ok=True)
    out.mkdir(parents=True)
    a = [x for x in base_args(data, "C_s1")]
    a[a.index("--stop-file") + 1] = stopf
    log_path = logs / "task325_repro_C_s1.log"
    env = dict(os.environ, PYTHONPATH=str(repo))
    cmd = [str(c) for c in [py, "-m", "trainer.train_nnue", "--out", out, *a]]
    t0 = time.time()
    forced = None                              # why the stop was asked other than the second range's line
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=repo, env=env, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(0.5)
            if loss_lines(log_path.read_text(encoding="utf-8", errors="replace"))[1] is not None:
                stopf.touch()
            elif forced is None and time.time() - t0 > 900:
                forced = "time"
                stopf.touch()
            elif forced is None and (data / STOP_FILE).exists():
                forced = "STOP"
                stopf.touch()
            if time.time() - t0 > 1500:        # the trainer did not stop on its stop file: ended by its handle
                forced = forced or "kill"
                p.kill()
                p.wait()
        rc = p.returncode
    ours = loss_lines(log_path.read_text(encoding="utf-8", errors="replace"))
    if not repro_decidable(forced, rc, ours):
        # not the planned pause after the second range (a crash, the time limit or the main STOP): nothing is decided;
        # the same command tries again from nothing (code r1 mid 2, 3)
        stopf.unlink(missing_ok=True)
        raise SystemExit(f"T325_REPRO_NOT_DECIDED rc={rc} forced={forced} lines={ours} (nothing written; the same "
                         f"command tries again)")
    verdict = repro_verdict(ours, theirs)
    rec = dict(verdict=verdict, ours=ours, theirs=theirs, rc=rc, seconds=round(time.time() - t0, 1),
               log=str(log_path), twin_log=f"{t311.NEW['DK_s1']['base']}.log", at=time.strftime("%F %T"))
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, f)
    os.unlink(tmp)
    shutil.rmtree(out)                         # scratch: its state is not used
    stopf.unlink(missing_ok=True)
    print(f"T325_REPRO {verdict} ours={ours} theirs={theirs} rc={rc}", flush=True)
    return rec


def repro_decidable(forced, rc, ours):
    """Only the planned pause (exit 75 on the stop file asked after the second range's line) with both lines decides
    (code r1 mid 2, r2 mid 1): a time limit, the main STOP, a kill or a crash decides nothing."""
    return forced is None and rc == t311_paused() and None not in ours


def t311_paused():
    import t106_filter as t106
    return t106.PAUSED            # 75: the trainer saved its state and exited on the stop file


def mode(data):
    f = data / REPRO
    if not f.exists():
        raise SystemExit("T325: repro.json is missing (run `repro` first)")
    return json.loads(f.read_text(encoding="utf-8"))["verdict"]


def arms_to_train(data):
    return ORDER if mode(data) == "RETRAIN" else [a for a in ORDER if a.startswith("M_")]


def played_fin(data, arm):
    """The model an arm's games are played with: Task 311's DK of the seed for C under REUSE."""
    if arm.startswith("C_") and mode(data) == "REUSE":
        return t311.NEW[NEW[arm]["twin"]]["fin"]
    return NEW[arm]["fin"]


# ---------------------------------------------------------------- checks after training
def twin_names(arm):
    return t311.NEW[NEW[arm]["twin"]]


def check_base_h(mine, twin, arm, data, info):
    """mine is its twin's base (Task 311's DK of the same seed) but for the output and the rows' files."""
    spec = NEW[arm]
    rows = rows_of(info, spec["kind"])
    a = mine["run_identity"]
    bad = t295.identity_diff(mine, twin, ("out", "psv_chunks", "chunks"))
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
    tw = [(c["lo"], c["hi"], c["source"]["size"]) for c in twin["run_identity"]["chunks"]]
    if [(lo, hi, size) for lo, hi, _, size in got] != tw:
        bad.append("ranges differ from the twin's")
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "val_every_chunks", "n_train",
                                 "planned_updates", "updates") if mine.get(k) != twin.get(k)]
    if mine.get("n_train") != rows:
        bad.append(f"n_train {mine.get('n_train')} != {rows}")
    if not (mine.get("planned_updates") == mine.get("updates") == planned_updates(rows)) or len(mine["history"]) != EPOCHS:
        bad.append("updates / epochs recorded")
    return bad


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
def as_t325():
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


LIMIT_FRAC = t311.LIMIT_FRAC      # 0.8: the first range's loss must stay below 0.8 x that range's target variance


def check_not_diverged(logs, data, arm):
    info = data_info(data)
    spec = NEW[arm]
    h = t272.first_chunk_loss(logs, spec["base"])
    try:
        ref = t272.first_chunk_loss(logs, twin_names(arm)["base"])
    except Exception:                      # noqa: BLE001
        ref = float("nan")
    limit = LIMIT_FRAC * info["files"][spec["kind"]]["first_range_var"]
    ok = math.isfinite(h) and h < limit
    print(f"T325_DIVERGENCE_CHECK {arm} first={h:.6f} twin_first={ref:.6f} limit={limit:.6f} -> {'ok' if ok else 'STOP'}",
          flush=True)
    if not ok:
        raise RuntimeError(f"T325: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    if arm not in arms_to_train(data):
        raise SystemExit(f"T325: {arm} is not trained here ({mode(data)})")
    spec = NEW[arm]
    if (data / STOP_FILE).exists():
        raise SystemExit(f"T325_STOP_PRESENT {data / STOP_FILE} (remove it to go on)")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T325_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training")
    check_code(repo, data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    base, fin = spec["base"], spec["fin"]
    out = data / "models" / base
    if not t247.trained(out):
        changed = data_changed(data)
        if changed:
            raise RuntimeError(f"data files are not the start's: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T325_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T325_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t325():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T325_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t325():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T325_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games and the reading
def chunks_of(role):
    """An arm's 48 chunks: Task 311's DK chunks for C under REUSE, else this task's."""
    _repo, data, *_ = std_frame.paths()
    if role.startswith("C_") and mode(data) == "REUSE":
        return t311.chunks_of(NEW[role]["twin"])
    with as_t325():
        return t272.check_pairs(NEW[role]["fin"])[0]


SEALED_PREFIXES = t311.SEALED_PREFIXES


def sealed_ok(data):
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        raise SystemExit(f"T325_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before any game")


NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_",
              "task294_", "task299_", "task302_", "task305_", "task306_", "task307_", "task309_", "task310_", "task311_",
              "task313_", "task314_", "task315_", "task316_", "task318_", "task322_", "task323_", "task324_",
              "task325_")   # t322_judge's and t323_judge's lists (their jobs end with DONE_<nonce>; code r1 mid 1), copied
                            # here so that their files are not watched


def job_left_sh(root):
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(fin):
    """t311.xeon's steps for this task's prefix and job check. Call inside as_t325()."""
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
        raise SystemExit("T325: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T325: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T325_ARM_ALREADY_DONE {tag}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        raise SystemExit(f"T325_OPTION_FILES on the Xeon: {left}")
    print(f"T325_NO_OPTION_FILES {tag}", flush=True)
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T325: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T325_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, tag)
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T325_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T325_ARM_DONE {tag}", flush=True)


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    check_code(repo, data)
    sealed_ok(data)
    if arm.startswith("C_") and mode(data) == "REUSE":
        raise SystemExit(f"T325: {arm} is Task 311's DK under REUSE; its games are played already")
    fin = NEW[arm]["fin"]
    with as_t325():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T325_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)
    print(f"T325_GAMES_DONE {arm}", flush=True)


def reading_from(p, b):
    """The verdict: g = mean(M) - mean(C) (exact sums), the 95% range from the same bootstrap draws; the upper end
    below 0 (beyond EPS_ELO) -> SWAP_WORSE."""
    import numpy as np

    def mean(names):
        return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)
    c, m = mean(["C_s1", "C_s2"]), mean(["M_s1", "M_s2"])
    v, vb = m[0] - c[0], m[1] - c[1]
    lo, hi = (float(np.percentile(vb, q)) for q in (2.5, 97.5))
    verdict = "SWAP_WORSE" if hi < -EPS_ELO else "SWAP_NOT_WORSE"
    return dict(verdict=verdict, g=dict(v=round(v, 2), lo=round(lo, 2), hi=round(hi, 2)), g_hi_raw=hi,
                means=dict(C=round(c[0], 2), M=round(m[0], 2)),
                per_seed={s: round(float(p[f"M_{s}"]) - float(p[f"C_{s}"]), 2) for s in SEEDS},
                elo={k: round(float(p[k]), 2) for k in sorted(p)})


def announce(res):
    return f"T325_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"


def load_scores(roles):
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        raise SystemExit(f"T325: the arms' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T325_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T325: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


T311_TSV_LIST = "work/task311/t311_tsv_sha256_local.txt"   # Task 311's check of its records (report section 9)


def reused_records_ok(data, roles):
    """Under REUSE, C's records (Task 311's DK) must be the files Task 311's check listed (code r1 mid 6, stats r1
    mid 3): sha256 only, nothing in them is shown."""
    if mode(data) != "REUSE":
        return 0
    table = {}
    for line in (data / T311_TSV_LIST).read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split()
            table[name] = sha
    n = 0
    for r in roles:
        if r.startswith("C_"):
            for _, t in chunks_of(r):
                if table.get(t.name) != hashlib.sha256(t.read_bytes()).hexdigest():
                    raise SystemExit(f"T325_REUSED_CHANGED {t.name} is not Task 311's checked record")
                n += 1
    return n


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T325: data files are not the start's: {changed}")
        for arm in arms_to_train(data):
            check_base(data, arm)
            check_finish(data, arm)
        roles = sorted(NEW)
        reused = reused_records_ok(data, roles)
        sc, m = load_scores(roles)
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        p, b = t257.g.t244.arm_boot(sc, idx)
        info = data_info(data)
        res = dict(task=TAG, mode=mode(data), reused_records_checked=reused, arms_played={r: played_fin(data, r) for r in roles}, pairs=m,
                   dropped=t272.N_PAIRS - m, boot=BOOT, boot_seed=BOOT_SEED, eps_elo=EPS_ELO, start_head=start,
                   seeds=SEEDS, rows=rows_of(info, "C"), epochs=EPOCHS, updates=planned_updates(rows_of(info, "C")),
                   data={k: info["files"][k] for k in KINDS}, read=reading_from(p, b),
                   val={a: val_losses(data, NEW[a]["base"]) for a in arms_to_train(data)}, at=time.strftime("%F %T"),
                   note="g = mean(M) - mean(C) on the four arms' common pairs (the games' range only). SWAP_WORSE "
                        "when the range's upper end is below 0, else SWAP_NOT_WORSE.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    if key != "decide" and key not in arms_to_train(data):
        raise SystemExit(f"T325: {key}'s games are not played here ({mode(data)})")
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T325_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T325_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T325_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T325: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t325_swap_gate.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T325_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- self-tests
def selftest_quick():
    import inspect
    import numpy as np

    def flat(p):
        return reading_from(p, {k: np.full(200, v) for k, v in p.items()})
    p = {"C_s1": 270.0, "C_s2": 274.0, "M_s1": 262.0, "M_s2": 266.0}
    r = flat(p)
    assert r["verdict"] == "SWAP_WORSE" and r["g"] == dict(v=-8.0, lo=-8.0, hi=-8.0) and r["per_seed"] == dict(s1=-8.0, s2=-8.0)
    assert flat({**p, "M_s1": 270.0, "M_s2": 274.0})["verdict"] == "SWAP_NOT_WORSE"            # 0 exactly
    assert flat({**p, "M_s1": 270.0, "M_s2": 274.0 - 2e-12})["verdict"] == "SWAP_NOT_WORSE"    # within EPS of 0
    assert flat({**p, "M_s1": 270.0, "M_s2": 274.0 - 0.0003})["verdict"] == "SWAP_WORSE"
    assert flat({**p, "M_s1": 300.0, "M_s2": 300.0})["verdict"] == "SWAP_NOT_WORSE"
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 6, 500) for k, v in p.items()}
    r = reading_from(p, b)
    want = np.percentile((b["M_s1"] + b["M_s2"]) / 2 - (b["C_s1"] + b["C_s2"]) / 2, [2.5, 97.5])
    assert abs(r["g"]["lo"] - want[0]) < 0.006 and abs(r["g"]["hi"] - want[1]) < 0.006
    assert r["verdict"] == ("SWAP_WORSE" if want[1] < 0 else "SWAP_NOT_WORSE")
    assert announce(dict(pairs=2400, dropped=0)) == "T325_RESULT written to task325_results.json pairs=2400 dropped=0"
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and body.index("load_scores(roles)") < body.index("reading_from(p, b)")
    # names, jobs, ranges
    assert sorted(NEW) == sorted(ORDER) == ["C_s1", "C_s2", "M_s1", "M_s2"]
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 8 and all(n.startswith("task325_") for n in names)
    assert all(t311.NEW[v["twin"]]["base"].startswith("task311_base_dl15b-own-k175") for v in NEW.values())
    assert [JOBS[a][0] for a in ORDER] == ["580_t325_C_s1.sh", "581_t325_M_s1.sh", "582_t325_C_s2.sh",
                                           "583_t325_M_s2.sh"] and JOBS["decide"][0] == "584_t325_decide.sh"
    assert sorted(["571_t323_judge_decide.sh", *[n for n, _ in JOBS.values()]])[0] == "571_t323_judge_decide.sh"
    assert RANGE == 15_987_500 and planned_updates(399_648_336) == 2_732_009
    assert all(f"task{n}_" in NONCE_JOBS for n in (311, 318, 322, 323, 324, 325))      # code r1 mid 1
    # under REUSE, C's records must be the ones Task 311's check listed (code r1 mid 6)
    g = globals()
    saved = (g["mode"], g["chunks_of"])
    with __import__("tempfile").TemporaryDirectory() as d:
        dd = Path(d)
        (dd / "work/task311").mkdir(parents=True)
        files = []
        for i in range(3):
            f = dd / f"t311_x_{i}.tsv"
            f.write_text(f"row {i}\n", encoding="utf-8")
            files.append(f)
        (dd / T311_TSV_LIST).write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
                                                for f in files), encoding="utf-8")
        try:
            g["chunks_of"] = lambda r: [(None, f) for f in files]
            g["mode"] = lambda data: "REUSE"
            assert reused_records_ok(dd, ["C_s1", "M_s1"]) == 3
            files[1].write_text("row 1 changed\n", encoding="utf-8")
            try:
                reused_records_ok(dd, ["C_s1"])
                raise AssertionError("a changed record passed")
            except SystemExit as e:
                assert "T325_REUSED_CHANGED" in str(e)
            g["mode"] = lambda data: "RETRAIN"
            assert reused_records_ok(dd, ["C_s1"]) == 0
        finally:
            g["mode"], g["chunks_of"] = saved
    # the repro reading: the two lines must be there and the same, character for character
    t = "x\nepoch=1 chunk=1/25 rows=15987500 train_loss=0.037563389\nepoch=1 chunk=2/25 rows=15987500 train_loss=0.030380023\n"
    lines = loss_lines(t)
    assert lines == ["epoch=1 chunk=1/25 rows=15987500 train_loss=0.037563389",
                     "epoch=1 chunk=2/25 rows=15987500 train_loss=0.030380023"]
    assert repro_verdict(lines, lines) == "REUSE"
    assert repro_verdict(loss_lines(t.replace("0.030380023", "0.030380024")), lines) == "RETRAIN"
    assert repro_verdict(loss_lines(t.split("epoch=1 chunk=2")[0]), lines) == "RETRAIN"
    assert repro_verdict([None, None], [None, None]) == "RETRAIN"
    assert repro_decidable(None, 75, lines) and not repro_decidable("time", 75, lines)
    assert not repro_decidable("STOP", 75, lines) and not repro_decidable("kill", -9, lines)
    assert not repro_decidable(None, 1, lines) and not repro_decidable(None, 75, [lines[0], None])
    assert loss_lines(t + "epoch=1 chunk=1/25 rows=15987500 train_loss=0.1\n")[0].endswith("0.1")   # the last one
    # the data record
    good = dict(files={"C": dict(file="work/task325/data/c.bin", rows=400, sha256=T311_DK_SHA, target_var=0.08,
                                 first_range_var=0.08, first_range_rows=400),
                       "M": dict(file="work/task325/data/m.bin", rows=400, sha256="b" * 64, target_var=0.09,
                                 first_range_var=0.09, first_range_rows=400)},
                rule=dict(residue=0, mod=8, k=1.75, mate_cp=30000))
    assert check_info(good) is good
    for wrong in ({**good, "rule": {**good["rule"], "k": 1.5}},
                  {**good, "files": {**good["files"], "M": {**good["files"]["M"], "rows": 401}}},
                  {**good, "files": {**good["files"], "C": {**good["files"]["C"], "sha256": "c" * 64}}},
                  {**good, "files": {**good["files"], "M": {**good["files"]["M"], "sha256": T311_DK_SHA}}},
                  {**good, "files": {"C": good["files"]["C"]}}):
        try:
            check_info(wrong)
            raise AssertionError("check_info passed a wrong record")
        except SystemExit as e:
            assert "T325" in str(e)
    # the recipe check on made-up records: the twin's identity but for the output and the rows' files
    data = Path("/nonexistent/data")
    rows = 2 * RANGE + 3
    info = dict(files={"C": dict(file="w/c.bin", rows=rows, sha256="1" * 64), "M": dict(file="w/m.bin", rows=rows,
                                                                                        sha256="2" * 64)})
    for arm, spec in NEW.items():
        kind = spec["kind"]
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, kind)
                  for lo, hi in ranges(n)]
        tchunks = [dict(c, source=dict(c["source"], sha256="t" * 64)) for c in chunks]
        ri_t = dict(seed=SEEDS[spec["seed"]], out="c", psv_chunks="x", chunks=tchunks, fused_ft=True, lr=6e-5,
                    epochs=EPOCHS)
        top = dict(batch_size=1024, lr=6e-5, epochs=EPOCHS, lr_schedule="wsd", lr_decay_frac=1.0, val_every_chunks=32,
                   n_train=rows, updates=planned_updates(rows), planned_updates=planned_updates(rows),
                   history=list(range(EPOCHS)))
        tw = {**top, "run_identity": ri_t, "chunks": tchunks}
        ri = {**ri_t, "out": "m", "chunks": chunks, "psv_chunks": specs(data, info, kind)}
        mine = {**top, "run_identity": ri, "chunks": chunks}
        assert check_base_h(mine, tw, arm, data, info) == [], check_base_h(mine, tw, arm, data, info)

        def bad(**kw):
            return check_base_h({**mine, **kw}, tw, arm, data, info)
        assert bad(run_identity={**ri, "lr": 1.0}) == ["lr"]
        assert "seed" in bad(run_identity={**ri, "seed": 1})
        other = "M" if kind == "C" else "C"
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": specs(data, info, other)}))
        assert any("n_train" in x for x in bad(n_train=rows - 1))
        assert any("updates" in x for x in bad(history=list(range(EPOCHS - 1))))
        assert any("epochs" in x for x in bad(run_identity={**ri, "epochs": 3}))
        assert any("halfka" in x for x in bad(run_identity={**ri, "halfka_hm": True}))
        assert any("stop_file" in x for x in bad(run_identity={**ri, "stop_file": "s"}))   # (the trainer pops it)
    # the code watch
    with __import__("tempfile").TemporaryDirectory() as d:
        root = Path(d)
        src = {"experiments/alphazero/t325_swap_gate.py": "import t311_x\n", "experiments/alphazero/t311_x.py": "x=1\n",
               "experiments/alphazero/t999.py": "x\n", "experiments/alphazero/t325_run.sh": "true\n",
               "experiments/new_positions/make_t325.py": "1\n", "trainer/a.py": "1\n", "src/m.rs": "1\n",
               **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        wl = watched(root)
        assert "experiments/alphazero/t311_x.py" in wl and "experiments/alphazero/t999.py" not in wl
        assert "experiments/new_positions/make_t325.py" in wl and "trainer/a.py" in wl
    print("T325_SELFTEST_QUICK ok")


def selftest(data, repo):
    selftest_quick()
    info = data_info(data)
    rows = rows_of(info, "C")
    for kind in KINDS:
        for f, n, _ in files_of(info, kind):
            assert (data / f).stat().st_size == n * 40
    print(f"T325_ROWS {rows} updates {planned_updates(rows)}")
    for arm, spec in NEW.items():
        twin = spec["twin"]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        ta, tf = [str(x) for x in t311.base_args(data, twin)], [str(x) for x in t311.fin_args(data, twin)]
        assert a[-2:] == ["--stop-file", str(data / STOP_FILE)] and f[-2:] == a[-2:]
        diff = {ta[i - 1] for i, (x, y) in enumerate(zip(ta, a[:-2])) if x != y}
        assert len(a) == len(ta) + 2 and diff == {"--psv-chunks"}, (arm, diff)
        sp = a[a.index("--psv-chunks") + 1].split(",")
        assert [(x.rsplit(":", 2)[0], *(int(y) for y in x.rsplit(":", 2)[1:])) for x in sp] == \
            [(str(data / fl), lo, hi) for fl, n, _ in files_of(info, spec["kind"]) for lo, hi in ranges(n)]
        fdiff = {tf[i - 1] for i, (x, y) in enumerate(zip(tf, f[:-2])) if x != y}
        assert len(f) == len(tf) + 2 and fdiff == {"--init-weights"}, (arm, fdiff)
        h = t258.history(data, twin_names(arm)["base"])
        assert h["n_train"] == rows and h["planned_updates"] == planned_updates(rows), "Task 311's rows differ"
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, spec["kind"])
                  for lo, hi in ranges(n)]
        ri = {**h["run_identity"], "out": "x", "chunks": chunks, "psv_chunks": specs(data, info, spec["kind"])}
        mine = {**h, "run_identity": ri, "chunks": chunks}
        assert check_base_h(mine, h, arm, data, info) == [], check_base_h(mine, h, arm, data, info)
    with as_t325():
        lists = {r: t272.check_pairs(NEW[r]["fin"])[0] for r in NEW}
    every = {**lists, **{f"DK311_{s}": t311.chunks_of(f"DK_{s}") for s in SEEDS}}
    assert len({t.name for cl in every.values() for _, t in cl}) == 6 * t272.N_CHUNKS
    assert all(t.name.startswith(PREFIX) and NEW[r]["fin"] in t.name for r in lists for _, t in lists[r])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    print("T325_SELFTEST ok")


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
    elif cmd == "repro":
        repro(repo, data, logs, py)
    elif cmd == "arms":
        print(" ".join(a for a in ORDER if a in arms_to_train(data)))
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
