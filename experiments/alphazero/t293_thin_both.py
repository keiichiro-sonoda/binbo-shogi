#!/usr/bin/env python3
"""Task 293: both thinnings of Task 290 at once (one row per position AND |score| <= 3000), two seeds, read
against the twelve arms of Tasks 290 and 292 (reports/task293_thin_both.md).

Tasks 290 and 292 (t290_thin_data.py, t292_thin_seeds.py) trained AL / DD / CT with the seeds s1..s4 on the slice of
the public data cut by position. This task trains one more kind, from a file made of DD's file
(experiments/dedup/make_both.py), with the same recipe and about AL's number of updates, and plays the same games:

    BT_s1, BT_s2   slice_both.bin   DD's rows whose (mean) score is within 3000, 7 epochs

The reading is of the fourteen arms on the same openings: d = mean of BT's two seeds - mean of AL's four seeds, and
e = mean of BT's two seeds - mean of a single kind's (DD's, CT's) four seeds. This file is a copy of
t292_thin_seeds.py with the kind, the names, the queue jobs and the reading changed (the recipe checks, the code
watch, the Xeon step and the queue step are that file's).

    python t293_thin_both.py start           record the commit and the data files' stamps (the run script, once)
    python t293_thin_both.py train <arm>     the base, its finish and the exports (GPU)
    python t293_thin_both.py enqueue <arm>   one Xeon queue job: that arm's games
    python t293_thin_both.py enqueue decide  the queue job of the reading
    python t293_thin_both.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t293_thin_both.py decide          (queue job) logs/task293_results.json, written once
    python t293_thin_both.py selftest        names, arguments, the reading on made-up numbers (no GPU, no network)
    python t293_thin_both.py selftest --quick   the parts that need no data directory (the push-time regression list)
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
import t277_fused_check as t277  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t292_thin_seeds as t292  # noqa: E402

TAG = "task293"
WORK = "work/task293"
PREFIX = "t293_"
SEEDS = {"s1": 20260622, "s2": 20272002}                                    # Task 290's s1, s2 (another kind, so no arm name is shared)
KINDS = {"AL": ("all", "slice-all"), "BT": ("both", "slice-both")}   # finish.json / both.json key, name. AL is here for
                                                                      # the update count and the loss guard; it is not trained
EPOCHS = {"AL": 3, "BT": 7}                                                  # about the same updates for every kind
UPDATES_TOL_PCT = 3                                                          # ... within 3% of AL's, the edge included
THIN = ("BT",)                                                               # the kind trained here, read against AL
SINGLES = ("DD", "CT")                                                       # the single thinnings (Tasks 290, 292)
NEW = {f"{k}_{s}": dict(seed=s, kind=k, base=f"{TAG}_base_{n}-e{EPOCHS[k]}-{s}", fin=f"{TAG}_fin_{n}-e{EPOCHS[k]}-{s}")
       for k, (_, n) in KINDS.items() if k in THIN for s in SEEDS}
ORDER = ["BT_s1", "BT_s2"]                                                   # the training order (run script)
CTRL_BASE, CTRL_FIN = t277.NEW["FU_s1"]["base"], t277.NEW["FU_s1"]["fin"]    # the recipe every arm is checked against
FIRST = {**t290.NEW, **t292.NEW}   # the twelve arms of Tasks 290 (s1, s2) and 292 (s3, s4), read with this task's
FIRST_MOD = {**{a: t290 for a in t290.NEW}, **{a: t292 for a in t292.NEW}}   # whose names and checks each arm uses
OLD_SEEDS = (*t290.SEEDS, *t292.SEEDS)   # s1..s4: the seeds of AL / DD / CT
LATE_SEEDS = tuple(t292.SEEDS)           # s3, s4: their games were not read when this task was registered
SLICE = t290.SLICE           # Task 290's data files (work/task290/slice), make_slice.py's output: finish.json, slice_all.bin, slice_dedup.bin, slice_cut.bin
BOTH = f"{WORK}/both.json"   # make_both.py's record of work/task293/slice_both.bin (made from slice_dedup.bin)
SOURCE = (125, 7_992_906_415)  # the public data the slice is cut from: files, rows (reports/dedup_count_2026-11-22.md)
RANGE = 15_987_500           # rows per range, as the control's (a quarter of a public chunk); the last one is shorter
GAME_LINE = -8.0             # report section 3: d = mean(BT, 2 seeds) - mean(AL, 4 seeds) below this -> BOTH_NO
NEXT_LINE = 5.0              # BOTH_FIRST: d at or above this,
BEST_LINE = 0.0              # ... e against the better single kind at or above this,
NEW_LINE = 0.0               # ... and d_late (against AL's seeds s3, s4 alone) at or above this
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"       # the commit the run started at and its watched files' sha256 (written once)
STAMPS = f"{WORK}/data_stamp.json"      # the three data files' size and mtime at the start (written once)
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")   # the export's gate script and the environment it reads again
EPS_ELO = 1e-9                          # a value this close to the line is the line itself (as Task 289)
BOOT, BOOT_SEED = 10000, 20901122
RESULT = "task293_results.json"
JOBS = {**{arm: (f"{443 + i}_t293_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(ORDER)},
        "decide": ("445_t293_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"   # the queue's local side (rsync, import, bootstrap), as Task 292's


# ---------------------------------------------------------------- the code stays what it was at the start
def imported_files(here, entry):
    """entry and every module of its own directory that it imports, directly or through another such module, at the
    top or inside a function (read from the source, nothing is imported)."""
    import ast
    seen, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse((here / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
            todo += [f"{m.split('.')[0]}.py" for m in mods if (here / f"{m.split('.')[0]}.py").is_file()]
    return sorted(seen)


def watched(repo):
    """What the arms' weights, games and reading depend on: the trainer (every .py under trainer/), the engine
    source (src/), this runner with the modules it imports, and the run script. Another task's runner in
    experiments/alphazero is not here (reviewer-stats, 2nd round: watching the whole directory would stop this run
    on an unrelated commit; gpt-6.2-sol, 2nd round: so would a file merely added to the index)."""
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in imported_files(here, "t293_thin_both.py")]
    files.append("experiments/alphazero/t293_run.sh")
    files += list(EXTRA)
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def not_head(repo, files):
    """Watched files whose content in the working tree is not HEAD's blob. `git status` alone can miss this (a file
    marked assume-unchanged; gpt-6.2-sol, 3rd round), and the start record must be a commit's content."""
    bad = []
    for f in files:
        r = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=repo, capture_output=True)
        if r.returncode != 0 or r.stdout != (repo / f).read_bytes():
            bad.append(f)
    return bad


def code_changed(repo, start):
    """Watched files whose content is not the start's: changed, gone, or new (a new trainer module or import)."""
    now = snapshot(repo)
    return sorted(f for f in set(now) | set(start) if now.get(f) != start.get(f))


def first_diff(mine, first):
    """Files watched by both this run and Task 290's whose content differs (the trainer, the engine source, the
    gate script, the environment, the shared runner modules): the seeds s3, s4 must be made by the code that made
    s1, s2 (reviewer-stats, 1st round)."""
    return sorted(f for f in set(mine) & set(first) if mine[f] != first[f])


def check_first(data, files):
    f = data / t290.START
    first = json.loads(f.read_text(encoding="utf-8"))
    common = set(files) & set(first["files"])
    if len(common) < 50 or not any(x.startswith("trainer/") for x in common) or not any(x.startswith("src/") for x in common):
        raise SystemExit(f"T293: {f} does not look like Task 290's start record ({len(common)} common files)")
    bad = first_diff(files, first["files"])
    if bad:
        raise SystemExit(f"T293_CODE_NOT_FIRST the code is not what Task 290 started with ({first['head'][:7]}): "
                         f"{bad[:5]} ({len(bad)})")
    return first["head"], len(common)


def check_code(repo, data):
    """Every arm is trained by a new Python process over about eight hours and the games and the reading run
    hours later from the queue: stop if the code they depend on is not, byte for byte, what the run started with
    (reviewer-stats, 1st round: a change in between would reach only the later arms, and the comparison side is
    trained last). Restoring the start's content lets the run go on (report section 6)."""
    f = data / START
    if not f.exists():
        raise SystemExit(f"T293: {f} is missing (t293_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    changed = code_changed(repo, start["files"])
    if changed:
        raise SystemExit(f"T293_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
                         f"nothing more is made or read")
    return start["head"]


def mark_start(repo, data):
    """Write the run's first commit and the watched files' sha256 once (the run script, before the first arm). The
    watched files must be committed, so that the record is that commit's content. A second start keeps the first
    record, and check_code compares against it."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit(f"T293: watched code is not committed:\n{dirty}")
    odd = not_head(repo, files)
    if odd:
        raise SystemExit(f"T293: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
    head = git("rev-parse", "HEAD").strip()
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    now = snapshot(repo)
    # before the start record is written: a mismatch must not become this run's own start (gpt-6.2-sol, 2nd round)
    first_head, n = check_first(data, now)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), files=now), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    start = check_code(repo, data)
    check_first(data, json.loads(f.read_text(encoding="utf-8"))["files"])
    print(f"T293_SAME_AS_FIRST {n} files as at Task 290's start ({first_head[:7]})", flush=True)
    print(f"T293_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)


# ---------------------------------------------------------------- data and arguments
def both_info(fin, rec):
    """make_both.py's record of slice_both.bin, if it was made from the dedup file finish.json describes, on
    finish.json's cut line."""
    src = {k: fin["dedup"][k] for k in ("file", "rows", "sha256")}
    if rec.get("from") != src or rec.get("cut_line") != fin["cut_line"] or sorted(rec["both"]) != ["file", "rows", "sha256"]:
        raise SystemExit(f"T293: {BOTH} is not of finish.json's dedup file and cut line")
    return rec["both"]


def slice_info(data):
    """finish.json (Task 290's three files) with the entry of this task's file under "both"."""
    fin = json.loads((data / SLICE / "finish.json").read_text(encoding="utf-8"))
    return {**fin, "both": both_info(fin, json.loads((data / BOTH).read_text(encoding="utf-8")))}


def data_path(data, info, kind):
    return data / (WORK if kind == "BT" else SLICE) / info[KINDS[kind][0]]["file"]


def ranges(rows):
    return [(lo, min(lo + RANGE, rows)) for lo in range(0, rows, RANGE)]


def specs(data, info, kind):
    """The arm's --psv-chunks: its file in ranges of RANGE rows, in file order."""
    path = data_path(data, info, kind)
    return ",".join(f"{path}:{lo}:{hi}" for lo, hi in ranges(info[KINDS[kind][0]]["rows"]))


def planned_updates(rows, epochs, batch=1024):
    """The trainer plans ceil(rows / batch) updates per range and epoch (the control: 64 ranges x 3 -> 2,997,696)."""
    return epochs * sum(-(-(hi - lo) // batch) for lo, hi in ranges(rows))


def updates_of(info):
    return {k: planned_updates(info[v[0]]["rows"], EPOCHS[k]) for k, v in KINDS.items()}


def updates_problem(info):
    """Report section 1: the thinned kinds make AL's number of updates within UPDATES_TOL_PCT percent (whole
    numbers of updates are compared, so a kind exactly on the edge passes)."""
    u = updates_of(info)
    off = {k: round(u[k] / u["AL"] - 1, 4) for k in THIN if 100 * abs(u[k] - u["AL"]) > UPDATES_TOL_PCT * u["AL"]}
    return f"updates {u} are not within {UPDATES_TOL_PCT}% of AL's: {off}" if off else None


def base_args(data, arm):
    """Task 277's FU_s1 command with the seed, this arm's rows and its kind's epochs."""
    spec = NEW[arm]
    a = t272.replace_one(t277.base_args(data, "FU_s1"), "--seed", str(SEEDS[spec["seed"]]))
    a = t272.replace_one(a, "--epochs", str(EPOCHS[spec["kind"]]))
    return t272.replace_one(a, "--psv-chunks", specs(data, slice_info(data), spec["kind"]))


def fin_args(data, arm):
    """Task 277's FU_s1 finish with the seed and this arm's base."""
    spec = NEW[arm]
    a = t272.replace_one(t277.fin_args(data, "FU_s1"), "--seed", str(SEEDS[spec["seed"]]))
    return t272.replace_one(a, "--init-weights", data / "models" / spec["base"] / "nnue_final.pt")


def stamp_now(data, info):
    out = {}
    for kind in KINDS:
        p = data_path(data, info, kind)
        st = p.stat()
        out[p.name] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def source_problem(info):
    """The slice must have been cut from the whole public data (a missing chunk would only make it smaller)."""
    got = (info.get("source_chunks"), info.get("source_rows"))
    if got != SOURCE or info.get("keys_match_file") is not True:
        return f"finish.json says {got} source files / rows, keys_match_file={info.get('keys_match_file')}; expected {SOURCE}"
    return None


def file_sha256(path, mbps=150.0, block=1 << 28):
    """sha256 of a data file, read at a limited rate and dropped from the page cache behind the read."""
    h, fd, pos = hashlib.sha256(), os.open(path, os.O_RDONLY), 0
    try:
        while True:
            t0 = time.monotonic()
            buf = os.pread(fd, block, pos)
            if not buf:
                break
            h.update(buf)
            os.posix_fadvise(fd, pos, len(buf), os.POSIX_FADV_DONTNEED)
            pos += len(buf)
            if mbps > 0:
                spare = len(buf) / (mbps * 1e6) - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        os.close(fd)
    return h.hexdigest()


def mark_data(data):
    """Once, before the first arm: the slice is of the whole public data, the three files are the ones make_slice.py
    wrote (row counts and sha256 against finish.json; reading them takes about ten minutes), and their size and
    mtime are written down for the later checks."""
    info = slice_info(data)
    why = source_problem(info) or updates_problem(info)
    if why:
        raise SystemExit(f"T293: {why}")
    now = stamp_now(data, info)
    for kind, (key, _) in KINDS.items():
        if now[info[key]["file"]]["size"] != info[key]["rows"] * 40:
            raise SystemExit(f"T293: {info[key]['file']} is not {info[key]['rows']} rows")
    f = data / STAMPS
    if not f.exists():
        for kind, (key, _) in KINDS.items():
            got = file_sha256(data_path(data, info, kind))
            if got != info[key]["sha256"]:
                raise SystemExit(f"T293: {info[key]['file']} is not the file make_slice.py wrote (sha256 {got[:12]})")
            print(f"T293_DATA_SHA {info[key]['file']} ok", flush=True)
        if stamp_now(data, info) != now:
            raise SystemExit("T293: a data file changed while it was being read")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T293: data files are not the start's: {bad}")
    print(f"T293_DATA rows {dict((k, info[v[0]]['rows']) for k, v in KINDS.items())}", flush=True)


def data_changed(data):
    """The three files against the start's stamp (size, mtime); their sha256 is checked from the trainer's record."""
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data, slice_info(data))
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


# ---------------------------------------------------------------- checks after training
def identity_diff(mine, control, skip):
    a, b = mine["run_identity"], control["run_identity"]
    return [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]


def check_base_h(mine, control, arm, data, info):
    """mine is the control's recipe (Task 277's FU_s1 base) but for the seed, the output, the rows and the epochs:
    the rows are this arm's file, whole, in ranges of RANGE, the file is the one make_slice.py wrote (its sha256),
    and the epochs are its kind's."""
    spec = NEW[arm]
    key = KINDS[spec["kind"]][0]
    rows, sha, epochs = info[key]["rows"], info[key]["sha256"], EPOCHS[spec["kind"]]
    a, b = mine["run_identity"], control["run_identity"]
    bad = identity_diff(mine, control, ("out", "seed", "psv_chunks", "chunks", "decoder_stamp", "val_psv_stamp", "epochs"))
    if a.get("seed") != SEEDS[spec["seed"]]:
        bad.append("seed")
    if a.get("epochs") != epochs or mine.get("epochs") != epochs:
        bad.append(f"epochs {a.get('epochs')} / {mine.get('epochs')} != {epochs}")
    if a.get("fused_ft") is not True or a.get("ft_state_half") is not None:
        bad.append(f"path keys fused_ft={a.get('fused_ft')} ft_state_half={a.get('ft_state_half')}")
    if a["psv_chunks"] != specs(data, info, spec["kind"]):
        bad.append("psv_chunks (file, ranges or order)")
    got = [(c["lo"], c["hi"], c["source"]["sha256"], c["source"]["size"]) for c in a["chunks"]]
    if got != [(lo, hi, sha, rows * 40) for lo, hi in ranges(rows)] or mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    va, vb = a["val_psv_stamp"], b["val_psv_stamp"]
    if (va["source"]["sha256"], va["lo"], va["hi"]) != (vb["source"]["sha256"], vb["lo"], vb["hi"]):
        bad.append("val_psv_stamp")
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "val_every_chunks")
            if mine.get(k) != control.get(k)]
    if mine.get("n_train") != rows:
        bad.append(f"n_train {mine.get('n_train')} != {rows}")
    if not (mine.get("planned_updates") == mine.get("updates") == planned_updates(rows, epochs)) or \
            len(mine["history"]) != epochs:
        bad.append("updates / epochs recorded")
    return bad


def check_base(data, arm):
    bad = check_base_h(t258.history(data, NEW[arm]["base"]), t258.history(data, CTRL_BASE), arm, data, slice_info(data))
    if bad:
        raise RuntimeError(f"{NEW[arm]['base']} is not {CTRL_BASE}'s recipe on {arm}'s rows: {bad}")


def check_finish(data, arm):
    spec = NEW[arm]
    mine, ref = t258.history(data, spec["fin"]), t258.history(data, CTRL_FIN)
    a = mine["run_identity"]
    bad = identity_diff(mine, ref, ("out", "init_weights", "seed"))
    if a["init_weights"] != str(data / "models" / spec["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    if a.get("seed") != SEEDS[spec["seed"]] or "ft_state_half" in a:
        bad.append("seed / ft_state_half")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{spec['fin']} is not {CTRL_FIN}'s finish on {spec['base']}: {bad}")


@contextlib.contextmanager
def as_t293():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def diverged_limit(ref, rows_all, rows_arm):
    """A broken-run guard on the first range's train loss. A thinned arm's mean loss per row can be higher than the
    control's without anything being wrong (the rows taken out can be the easy ones): at most by rows_all / rows_arm,
    if the rows taken out had no loss at all. So the limit is DIVERGED x the control's x that ratio."""
    return t272.DIVERGED * ref * rows_all / rows_arm


def check_not_diverged(logs, data, arm):
    info = slice_info(data)
    rows_arm = info[KINDS[NEW[arm]["kind"]][0]]["rows"]
    h, ref = t272.first_chunk_loss(logs, NEW[arm]["base"]), t272.first_chunk_loss(logs, CTRL_BASE)
    limit = diverged_limit(ref, info["all"]["rows"], rows_arm)
    ok = math.isfinite(h) and h < limit
    print(f"T293_DIVERGENCE_CHECK {arm} first={h:.6f} ctrl_first={ref:.6f} limit={limit:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T293: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T293_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 4)")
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
        print(f"T293_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T293_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t293():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T293_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t293():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T293_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games and the reading (report section 3)
def chunks_of(role):
    with as_t293():
        return t272.check_pairs(NEW[role]["fin"])[0]


NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_")


def job_left_sh(root):
    """Shell text listing the job directories under <root>/jobs that are not finished. Jobs of NONCE_JOBS end with
    DONE_<nonce> for every START_<nonce>.d (t250.RUNNING_SH); older ones with a DONE file. t272.xeon's own list
    stops at task275_, so a finished job of Tasks 279-287 (which run on the Xeon just before this task's) looked
    unfinished to it (gpt-6.2-sol, 1st round)."""
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(fin):
    """t272.xeon (one finished arm's 48 chunks on the Xeon with Task 250's lock and remote-run code) with
    job_left_sh as the leftover-job check. Call inside as_t293()."""
    import signal
    import t106_filter as t106
    import t242_wide_c32 as t242
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    mine, theirs = t272.check_pairs(fin)
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T293: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T293: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T293_ARM_ALREADY_DONE {fin}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T293: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T293_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, f"task272_{fin}_answer")
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, f"task272_{fin}_answer")
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T293_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T293_ARM_DONE {fin}", flush=True)



def games(arm):
    repo, data, *_ = std_frame.paths()
    check_code(repo, data)
    fin = NEW[arm]["fin"]
    with as_t293():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T293_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)                     # its remote job is named task272_<fin>_answer; <fin> starts with task293_
    print(f"T293_GAMES_DONE {arm}", flush=True)


def reading_from(p, b, val):
    """p: each arm's Elo against the anchors, the fourteen arms (Tasks 290 and 292's twelve and this task's two); b:
    its bootstrap draws (the same opening pairs for every arm); val: {arm: the base's per-epoch validation losses}
    (description only). Report section 3: d = mean of BT's two seeds - mean of AL's four seeds; BOTH_OK if d >= -8.
    e[kind] = mean of BT's two seeds - mean of that single kind's four seeds; best_single is the single kind with
    the larger four-seed mean (values within EPS_ELO of each other are equal and SINGLES' order, DD first, is
    kept). BOTH_FIRST if d >= +5, e[best_single] >= 0 and d_late >= 0 (d_late: against AL's seeds s3, s4 alone,
    whose games had not been read when this task was registered)."""
    import numpy as np
    mine = [f"BT_{x}" for x in SEEDS]

    def mean(names):
        # exact sums: the same values in another seed order give the same mean (as Task 292)
        return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)

    def ends(x):
        return round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)

    bt, bt_b = mean(mine)
    side = {k: mean([f"{k}_{x}" for x in OLD_SEEDS]) for k in ("AL", *SINGLES)}
    d, d_b = bt - side["AL"][0], bt_b - side["AL"][1]
    d_late = bt - mean([f"AL_{x}" for x in LATE_SEEDS])[0]
    e = {k: (bt - side[k][0], bt_b - side[k][1]) for k in SINGLES}
    assert len(SINGLES) == 2
    first, second = SINGLES
    best = second if side[second][0] > side[first][0] + EPS_ELO else first
    # the lines are compared on the unrounded values, and a value on a line passes (as Tasks 290, 292)
    ok = bool(d >= GAME_LINE - EPS_ELO)
    go = bool(d >= NEXT_LINE - EPS_ELO and e[best][0] >= BEST_LINE - EPS_ELO and d_late >= NEW_LINE - EPS_ELO)
    lo, hi = ends(d_b)
    both = dict(d=round(d, 2), d_lo=lo, d_hi=hi, d_late=round(d_late, 2), best_single=best,
                e={k: dict(zip(("e", "e_lo", "e_hi"), (round(e[k][0], 2), *ends(e[k][1])))) for k in SINGLES},
                means={**{k: round(side[k][0], 2) for k in side}, "BT": round(bt, 2)},
                per_seed={x: round(float(p[f"BT_{x}"]) - side["AL"][0], 2) for x in SEEDS},
                verdict="BOTH_OK" if ok else "BOTH_NO", first="BOTH_FIRST" if go else "BOTH_NOT_FIRST")
    return dict(elo={k: round(float(v), 2) for k, v in p.items()}, val={k: list(v) for k, v in val.items()}, both=both)


def announce(res):
    """The queue log's line: that the reading was written, nothing of what it says (the verdicts and d are in the
    results file only, which is opened after the post-run check)."""
    return f"T293_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"


def load_scores(roles, first):
    """The pair scores of this task's arms (roles) and Tasks 290 and 292's (first), on the pairs every arm has."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    arms.update({r: FIRST_MOD[r].chunks_of(r) for r in first})
    if len(arms) != len(roles) + len(first):
        raise SystemExit("T293: an arm name is in both tasks")
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        raise SystemExit(f"T293: the arms' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T293_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T293: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        for name in (t290.RESULT, t292.RESULT):   # this reading comes after theirs (existence only; nothing is read)
            if not (logs / name).exists():
                raise SystemExit(f"T293_FIRST_NOT_READ {name} is not there yet; queue the reading again later")
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T293: data files are not the start's: {changed}")
        roles = sorted(NEW)
        for arm in roles:                       # every arm is still the recipe on its own rows
            check_base(data, arm)
            check_finish(data, arm)
        first = sorted(FIRST)
        for arm in first:                       # ... and so are Tasks 290 and 292's arms (their files, by sha256)
            FIRST_MOD[arm].check_base(data, arm)
            FIRST_MOD[arm].check_finish(data, arm)
        sc, m = load_scores(roles, first)
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        val = {a: val_losses(data, NEW[a]["base"]) for a in roles}
        val.update({a: val_losses(data, FIRST[a]["base"]) for a in first})
        info = slice_info(data)
        res = dict(task=TAG, arms_played={**{r: FIRST[r]["fin"] for r in first}, **{r: NEW[r]["fin"] for r in roles}},
                   pairs=m, dropped=t272.N_PAIRS - m, boot=BOOT, boot_seed=BOOT_SEED, game_line=GAME_LINE,
                   next_line=NEXT_LINE, best_line=BEST_LINE, late_line=NEW_LINE, start_head=start, eps_elo=EPS_ELO,
                   seeds=dict(BT=SEEDS, others={**t290.SEEDS, **t292.SEEDS}),
                   rows={k: info[v[0]]["rows"] for k, v in KINDS.items()}, epochs=EPOCHS, updates=updates_of(info),
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), val), at=time.strftime("%F %T"),
                   note="Fourteen arms on the same openings: Tasks 290 and 292's (AL / DD / CT, seeds s1..s4) and this "
                        "task's BT (DD's rows with |mean score| <= 3000, 7 epochs, about AL's number of updates; "
                        "seeds s1, s2). d = mean of BT's two seeds - mean of AL's four seeds; the ranges are the "
                        "games' only (with the training noise d has SD about 6.8). BOTH_OK: d >= -8 (not a proof "
                        "of equal strength). e[kind] = mean of BT's two - mean of that single kind's four; "
                        "best_single is the single kind with the larger four-seed mean. BOTH_FIRST: d >= +5, "
                        "e[best_single] >= 0 and d_late >= 0 (d_late: against AL's seeds s3, s4 alone). Rates with "
                        "DD and CT both 20 above AL (independent normal arms, SD 7.8 each): BT equal to them "
                        "BOTH_FIRST about 36% of the time, 10 above them about 89%, 10 below them about 3%; with DD "
                        "20 above AL, CT equal to AL and BT equal to DD about 50%; with nothing different from AL "
                        "about 17%.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    """The queue job of one arm's games, or of the reading. Left alone if pending, running or done with rc 0; a
    failed record is moved aside and the job is queued again (as t277.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T293_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T293_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T293_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T293: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t293_thin_both.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T293_ENQUEUED {job}", flush=True)


def selftest_quick():
    import inspect
    import tempfile
    import numpy as np
    # the reading on made-up numbers (report section 3): BT's two seeds against AL's four and the single kinds' four
    def flat(p):
        return reading_from(p, {k: np.full(200, v) for k, v in p.items()}, {k: [0.02, 0.016, 0.0155] for k in p})
    p = {"AL_s1": 196.0, "AL_s2": 198.0, "AL_s3": 197.0, "AL_s4": 197.0,
         "DD_s1": 200.0, "DD_s2": 196.0, "DD_s3": 204.0, "DD_s4": 200.0,
         "CT_s1": 190.0, "CT_s2": 188.0, "CT_s3": 189.0, "CT_s4": 189.0,
         "BT_s1": 203.0, "BT_s2": 201.0}
    r = flat(p)
    assert sorted(r) == ["both", "elo", "val"] and sorted(r["elo"]) == sorted(set(NEW) | set(FIRST)) and len(r["elo"]) == 14
    assert r["both"] == dict(d=5.0, d_lo=5.0, d_hi=5.0, d_late=5.0, best_single="DD",
                             e=dict(DD=dict(e=2.0, e_lo=2.0, e_hi=2.0), CT=dict(e=13.0, e_lo=13.0, e_hi=13.0)),
                             means=dict(AL=197.0, DD=200.0, CT=189.0, BT=202.0), per_seed=dict(s1=6.0, s2=4.0),
                             verdict="BOTH_OK", first="BOTH_FIRST"), r
    r = flat({**p, "BT_s2": 201.0 - 0.0003})                       # d = 4.99985: prints 5.0, is below the +5 line
    assert (r["both"]["d"], r["both"]["first"], r["both"]["verdict"]) == (5.0, "BOTH_NOT_FIRST", "BOTH_OK")
    r = flat({**p, "BT_s1": 190.0, "BT_s2": 188.0})                # d = -8 exactly: on the line
    assert (r["both"]["d"], r["both"]["verdict"], r["both"]["first"]) == (-8.0, "BOTH_OK", "BOTH_NOT_FIRST")
    r = flat({**p, "BT_s1": 190.0, "BT_s2": 188.0 - 0.0003})       # d = -8.00015: prints -8.0, is below the line
    assert (r["both"]["d"], r["both"]["verdict"]) == (-8.0, "BOTH_NO")
    r = flat({**p, "AL_s1": 196.0 + 1e-13, "BT_s1": 190.0, "BT_s2": 188.0})   # a hair beyond the line by rounding: the line
    assert r["both"]["verdict"] == "BOTH_OK"
    # e against the better single kind: BT must not be below it
    up = {**p, "DD_s1": 202.0, "DD_s2": 202.0, "DD_s3": 202.0, "DD_s4": 202.0}   # DD's mean 202 = BT's: e = 0, on the line
    r = flat(up)
    assert (r["both"]["e"]["DD"]["e"], r["both"]["best_single"], r["both"]["first"]) == (0.0, "DD", "BOTH_FIRST"), r
    r = flat({**up, "DD_s4": 202.0 + 0.0008})                      # e = -0.0002: prints -0.0, is below the line
    assert (abs(r["both"]["e"]["DD"]["e"]), r["both"]["first"], r["both"]["verdict"]) == (0.0, "BOTH_NOT_FIRST", "BOTH_OK"), r
    ct = {**p, "CT_s1": 210.0, "CT_s2": 210.0, "CT_s3": 210.0, "CT_s4": 210.0}   # CT is the better single kind, above BT
    r = flat(ct)
    assert (r["both"]["best_single"], r["both"]["e"]["CT"]["e"], r["both"]["e"]["DD"]["e"], r["both"]["first"]) == \
        ("CT", -8.0, 2.0, "BOTH_NOT_FIRST"), r
    r = flat({**ct, "BT_s1": 211.0, "BT_s2": 209.0})               # ... and BT at CT's mean: first
    assert (r["both"]["best_single"], r["both"]["e"]["CT"]["e"], r["both"]["first"]) == ("CT", 0.0, "BOTH_FIRST"), r
    # equal single kinds: DD is taken, also when the four values come in another seed order or differ by less than EPS
    eq = {**p, "DD_s1": 190.1, "DD_s2": 188.3, "DD_s3": 215.7, "DD_s4": 214.9}
    for c in ((188.3, 190.1, 214.9, 215.7), (215.7, 190.1, 214.9, 188.3), (188.3, 214.9, 190.1, 215.7)):
        r = flat({**eq, **{f"CT_s{n + 1}": v for n, v in enumerate(c)}})
        assert r["both"]["best_single"] == "DD" and r["both"]["e"]["DD"] == r["both"]["e"]["CT"], (c, r)
    r = flat({**eq, "CT_s1": 188.3, "CT_s2": 190.1, "CT_s3": 214.9, "CT_s4": 215.7 + 2e-12})
    assert r["both"]["best_single"] == "DD", r
    r = flat({**eq, "CT_s1": 188.3, "CT_s2": 190.1, "CT_s3": 214.9, "CT_s4": 215.7 + 0.001})
    assert r["both"]["best_single"] == "CT", r
    # d_late: BT against AL's seeds s3, s4 alone must not be negative (d from the first two AL seeds only is not enough)
    late = {**p, "AL_s1": 180.0, "AL_s2": 180.0, "AL_s3": 203.0, "AL_s4": 203.0}   # d = 202 - 191.5 = +10.5, d_late = -1
    r = flat(late)
    assert (r["both"]["d"], r["both"]["d_late"], r["both"]["first"], r["both"]["verdict"]) == (10.5, -1.0, "BOTH_NOT_FIRST", "BOTH_OK"), r
    r = flat({**late, "AL_s3": 202.0, "AL_s4": 202.0})             # d_late = 0 exactly: on the line
    assert (r["both"]["d_late"], r["both"]["first"]) == (0.0, "BOTH_FIRST"), r
    r = flat({**late, "AL_s3": 202.0, "AL_s4": 202.0 + 0.0003})    # d_late = -0.00015: prints -0.0, below the line
    assert (abs(r["both"]["d_late"]), r["both"]["first"]) == (0.0, "BOTH_NOT_FIRST"), r
    # every arm of a side is averaged: one seed alone does not make the reading
    r = flat({**p, "BT_s1": 300.0})
    assert r["both"]["means"]["BT"] == 250.5 and r["both"]["d"] == 53.5 and r["both"]["per_seed"] == dict(s1=103.0, s2=4.0)
    # the ranges come from the draws, both sides on the same draws
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 3, 500) for k, v in p.items()}
    r = reading_from(p, b, {k: [0.0] * 3 for k in p})
    bt_b = (b["BT_s1"] + b["BT_s2"]) / 2
    want = np.percentile(bt_b - sum(b[f"AL_s{n}"] for n in (1, 2, 3, 4)) / 4, [2.5, 97.5])
    assert abs(r["both"]["d_lo"] - float(want[0])) < 0.006 and abs(r["both"]["d_hi"] - float(want[1])) < 0.006
    want = np.percentile(bt_b - sum(b[f"CT_s{n}"] for n in (1, 2, 3, 4)) / 4, [2.5, 97.5])
    assert abs(r["both"]["e"]["CT"]["e_lo"] - float(want[0])) < 0.006 and abs(r["both"]["e"]["CT"]["e_hi"] - float(want[1])) < 0.006
    assert (GAME_LINE, NEXT_LINE, BEST_LINE, NEW_LINE) == (-8.0, 5.0, 0.0, 0.0) and SLICE == "work/task290/slice"
    assert sorted(FIRST) == sorted(f"{k}_s{n}" for k in ("AL", "DD", "CT") for n in (1, 2, 3, 4)) and not set(FIRST) & set(NEW)
    assert all(FIRST_MOD[a].NEW[a] is FIRST[a] for a in FIRST) and sorted(FIRST_MOD) == sorted(FIRST)
    assert OLD_SEEDS == ("s1", "s2", "s3", "s4") and LATE_SEEDS == ("s3", "s4") and SINGLES == ("DD", "CT") == t292.THIN
    assert sorted(NEW) == ["BT_s1", "BT_s2"] and all(v["kind"] == "BT" for v in NEW.values())
    # make_both.py's record must be of finish.json's dedup file and cut line
    fin = dict(dedup=dict(file="slice_dedup.bin", rows=10, sha256="d" * 64), cut_line=3000)
    rec = {"both": dict(file="slice_both.bin", rows=7, sha256="b" * 64), "from": dict(fin["dedup"]), "cut_line": 3000}
    assert both_info(fin, rec) == rec["both"]
    for wrong in ({**rec, "cut_line": 2000}, {**rec, "from": {**fin["dedup"], "sha256": "0" * 64}},
                  {**rec, "from": {**fin["dedup"], "rows": 9}}, {k: v for k, v in rec.items() if k != "from"}):
        try:
            both_info(fin, wrong)
            raise AssertionError("both_info passed a record of another file or line")
        except SystemExit as e:
            assert "T293" in str(e)
    # the code of the seeds s3, s4 is the code of s1, s2: a trainer file changed since Task 290's start stops the start
    mine = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t293_thin_both.py": "3", "scripts/env.sh": "4"}
    first = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t290_run.sh": "5", "scripts/env.sh": "4"}
    assert first_diff(mine, first) == [] and first_diff({**mine, "trainer/a.py": "9"}, first) == ["trainer/a.py"]
    assert first_diff({**mine, "scripts/env.sh": "0", "src/m.rs": "0"}, first) == ["scripts/env.sh", "src/m.rs"]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / t290.START).parent.mkdir(parents=True)
        files = {**{f"trainer/t{i}.py": "x" for i in range(40)}, **{f"src/s{i}.rs": "y" for i in range(20)}}
        (Path(d) / t290.START).write_text(json.dumps(dict(head="abcdef0123", files=files)), encoding="utf-8")
        assert check_first(Path(d), {**files, "experiments/alphazero/t293_run.sh": "z"}) == ("abcdef0123", 60)
        for wrong in ({**files, "trainer/t3.py": "changed"}, {"trainer/t1.py": "x"}):
            try:
                check_first(Path(d), wrong)
                raise AssertionError("check_first passed a different or unrelated set of files")
            except SystemExit as e:
                assert "T293" in str(e)
    body = inspect.getsource(mark_start)                           # the first-run check comes before the record is written
    assert 0 < body.index("check_first(data, now)") < body.index("os.link(tmp, f)")
    # the queue log's line carries nothing of the reading
    line = announce(dict(pairs=2400, dropped=0, both=r["both"]))
    assert line == "T293_RESULT written to task293_results.json pairs=2400 dropped=0", line
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and "print(announce(res), flush=True)" in body
    # rows -> ranges -> the trainer's planned updates (the control: 64 ranges of RANGE rows, 2,997,696 updates)
    assert ranges(2 * RANGE + 5) == [(0, RANGE), (RANGE, 2 * RANGE), (2 * RANGE, 2 * RANGE + 5)]
    assert len(ranges(64 * RANGE)) == 64 and planned_updates(64 * RANGE, 3) == 2997696
    assert planned_updates(2 * RANGE + 5, 3) == 3 * (2 * 15613 + 1) and planned_updates(1024, 5) == 5
    assert EPOCHS == dict(AL=3, BT=7)
    mk = lambda al, bt: {"all": dict(rows=al), "both": dict(rows=bt)}   # noqa: E731
    assert updates_problem(mk(7000 * 1024 * 100, 3000 * 1024 * 100)) is None                       # 3 x 7 : 7 x 3
    edge = mk(7000 * 1024, 3090 * 1024)                                                            # one range each
    assert updates_of(edge) == dict(AL=21000, BT=21630) and updates_problem(edge) is None          # exactly +3%
    assert updates_of(mk(7000 * 1024, 2910 * 1024))["BT"] == 20370                                 # exactly -3%
    assert updates_problem(mk(7000 * 1024, 2910 * 1024)) is None
    assert "BT" in updates_problem(mk(7000 * 1024, 3090 * 1024 + 1))                               # one batch more
    assert "BT" in updates_problem(mk(7000 * 1024, 2909 * 1024))                                   # one batch fewer
    assert "BT" in updates_problem(mk(7000 * 1024 * 100, 3200 * 1024 * 100))                       # +6.7%
    good = dict(source_chunks=SOURCE[0], source_rows=SOURCE[1], keys_match_file=True)
    assert source_problem(good) is None and source_problem({**good, "source_chunks": 124}) is not None
    assert source_problem({**good, "source_rows": SOURCE[1] - 63950000}) is not None
    assert source_problem({k: v for k, v in good.items() if k != "keys_match_file"}) is not None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.bin"
        f.write_bytes(b"abc" * 100000)
        assert file_sha256(f, 0, 7919) == hashlib.sha256(b"abc" * 100000).hexdigest()
    assert diverged_limit(0.03, 1000, 1000) == t272.DIVERGED * 0.03 and diverged_limit(0.03, 1000, 500) == t272.DIVERGED * 0.06
    # the recipe check on a made-up record: this arm's file, whole, in order, with make_slice.py's sha256
    data = Path("/nonexistent/data")
    info = {"all": dict(file="slice_all.bin", rows=3 * RANGE + 7, sha256="a" * 64),
            "dedup": dict(file="slice_dedup.bin", rows=2 * RANGE - 1, sha256="d" * 64),
            "cut": dict(file="slice_cut.bin", rows=2 * RANGE, sha256="c" * 64),
            "both": dict(file="slice_both.bin", rows=RANGE + 11, sha256="b" * 64)}
    val = dict(source=dict(sha256="v" * 64), lo=0, hi=200000)
    ctrl = dict(run_identity=dict(seed=20260622, out="c", psv_chunks="x", chunks=[], fused_ft=True, lr=6e-5,
                                  decoder_stamp=dict(sha256=t247.DECODER_SHA), val_psv_stamp=val, epochs=3),
                batch_size=1024, lr=6e-5, epochs=3, lr_schedule="wsd", lr_decay_frac=1.0, val_every_chunks=32,
                n_train=64 * RANGE, updates=2997696, planned_updates=2997696, history=[1, 2, 3], chunks=[])
    for arm, spec in NEW.items():
        key = KINDS[spec["kind"]][0]
        rows = info[key]["rows"]
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=info[key]["sha256"], size=rows * 40)) for lo, hi in ranges(rows)]
        ri = {**ctrl["run_identity"], "seed": SEEDS[spec["seed"]], "out": "m", "chunks": chunks,
              "psv_chunks": specs(data, info, spec["kind"])}
        ep = EPOCHS[spec["kind"]]
        ri["epochs"] = ep
        mine = {**ctrl, "run_identity": ri, "chunks": chunks, "n_train": rows, "updates": planned_updates(rows, ep),
                "planned_updates": planned_updates(rows, ep), "epochs": ep, "history": list(range(ep))}
        assert check_base_h(mine, ctrl, arm, data, info) == [], (arm, check_base_h(mine, ctrl, arm, data, info))
        assert ri["psv_chunks"].split(",")[0] == f"/nonexistent/data/{WORK}/slice_both.bin:0:{RANGE}" and key == "both"
        def bad(**kw):
            return check_base_h({**mine, **kw}, ctrl, arm, data, info)
        assert bad(run_identity={**ri, "lr": 1.0}) == ["lr"]
        assert bad(run_identity={**ri, "seed": 1}) == ["seed"]
        assert any("path keys" in x for x in bad(run_identity={**ri, "ft_state_half": True}))
        other = [dict(c, source=dict(c["source"], sha256="0" * 64)) if k == 1 else c for k, c in enumerate(chunks)]
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": other}, chunks=other))
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": chunks[:-1]}, chunks=chunks[:-1]))
        wrong_file = specs(data, info, "AL")
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": wrong_file}))
        assert any("n_train" in x for x in bad(n_train=rows - 1))
        assert any("updates" in x for x in bad(updates=planned_updates(rows, ep) - 1))
        assert any("updates" in x for x in bad(history=list(range(ep - 1))))
        assert any("epochs" in x for x in bad(epochs=ep + 1))
        assert any("epochs" in x for x in bad(run_identity={**ri, "epochs": 3 if ep != 3 else 4}))
    # the leftover-job check: finished jobs of Tasks 272 and 287 (DONE_<nonce>) and an old finished job (DONE) are
    # not listed; a job with an open START_<nonce>.d and an old job without DONE are (r1 mid)
    with tempfile.TemporaryDirectory() as d:
        jobs = Path(d) / "jobs"
        for name, files, dirs in (("task287_fin_done", ["chunks.sh", "DONE_abc"], ["START_abc.d"]),
                                  ("task272_task293_fin_slice-dedup-e3-s1_answer", ["chunks.sh", "DONE_x1"], ["START_x1.d"]),
                                  ("task283_open", ["chunks.sh", "DONE_a"], ["START_a.d", "START_b.d"]),
                                  ("task199_old_done", ["chunks.sh", "DONE"], []),
                                  ("task199_old_open", ["chunks.sh"], [])):
            (jobs / name).mkdir(parents=True)
            for f in files:
                (jobs / name / f).write_text("", encoding="utf-8")
            for x in dirs:
                (jobs / name / x).mkdir()
        got = subprocess.run(["bash", "-c", job_left_sh(d)], capture_output=True, text=True, check=True).stdout.split()
        assert sorted(Path(x).name for x in got) == ["task199_old_open", "task283_open"], got
    # the code must not change during the run (stats r1 mid 2, r2 mid 1; code r2 mid): a scratch repository
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        def git(*a):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", *a], cwd=d,
                                  capture_output=True, text=True, check=True).stdout.strip()
        src = {"experiments/alphazero/t293_thin_both.py": "import os\nimport b_top\n",
               "experiments/alphazero/b_top.py": "def f():\n    import c_lazy\n    from d_from import x\n",
               "experiments/alphazero/c_lazy.py": "import json\n", "experiments/alphazero/d_from.py": "x = 1\n",
               "experiments/alphazero/t999_other.py": "import b_top\n", "experiments/alphazero/t293_run.sh": "true\n",
               "trainer/a.py": "1\n", "trainer/sub/k.py": "1\n", "src/main.rs": "1\n", "docs/c.md": "1\n",
               **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        assert imported_files(root / "experiments/alphazero", "t293_thin_both.py") == [
            "b_top.py", "c_lazy.py", "d_from.py", "t293_thin_both.py"]
        assert "experiments/alphazero/t999_other.py" not in watched(root) and len(watched(root)) == 8 + len(EXTRA)
        assert all(f in watched(root) for f in EXTRA)
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "start")
        start = snapshot(root)
        assert code_changed(root, start) == []
        (root / "docs/c.md").write_text("2\n", encoding="utf-8")                          # a document
        (root / "experiments/alphazero/t999_other.py").write_text("2\n", encoding="utf-8")  # another task's runner, changed
        (root / "experiments/alphazero/t998_new.py").write_text("1\n", encoding="utf-8")   # ... and a new one, staged
        git("add", "-A")
        assert code_changed(root, start) == []
        git("commit", "-q", "-m", "unrelated")
        assert code_changed(root, start) == []
        (root / "experiments/alphazero/c_lazy.py").write_text("import json  # x\n", encoding="utf-8")   # uncommitted
        assert code_changed(root, start) == ["experiments/alphazero/c_lazy.py"]
        git("commit", "-q", "-am", "an imported module changed")
        assert code_changed(root, start) == ["experiments/alphazero/c_lazy.py"]
        (root / "experiments/alphazero/c_lazy.py").write_text("import json\n", encoding="utf-8")        # restored
        assert code_changed(root, start) == []
        assert not_head(root, watched(root)) == ["experiments/alphazero/c_lazy.py"]     # restored, not committed yet
        git("commit", "-q", "-am", "restored")
        assert not_head(root, watched(root)) == []
        (root / "scripts/nnue_gate.sh").write_text("2\n", encoding="utf-8")              # the export's gate script (code r3)
        assert code_changed(root, start) == ["scripts/nnue_gate.sh"]
        git("update-index", "--assume-unchanged", "scripts/nnue_gate.sh")               # git status no longer shows it
        assert git("status", "--porcelain", "--", *watched(root)) == ""
        assert not_head(root, watched(root)) == ["scripts/nnue_gate.sh"]
        git("update-index", "--no-assume-unchanged", "scripts/nnue_gate.sh")
        (root / "scripts/nnue_gate.sh").write_text("1\n", encoding="utf-8")
        (root / "trainer/sub/new.py").write_text("1\n", encoding="utf-8")                # a new trainer module
        (root / "trainer/a.py").write_text("2\n", encoding="utf-8")
        assert code_changed(root, start) == ["trainer/a.py", "trainer/sub/new.py"]
    print("T293_SELFTEST_QUICK ok")


def selftest(data, repo):
    selftest_quick()
    assert sorted(NEW) == sorted(ORDER) == ["BT_s1", "BT_s2"]
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 4 and all(n.startswith("task293_") for n in names)
    assert NEW["BT_s2"] == dict(seed="s2", kind="BT", base="task293_base_slice-both-e7-s2",
                                fin="task293_fin_slice-both-e7-s2")
    assert NEW["BT_s1"]["base"] == "task293_base_slice-both-e7-s1"
    assert SEEDS == t290.SEEDS == dict(s1=20260622, s2=20272002) and t292.SEEDS == dict(s3=20289003, s4=20289004)
    assert (CTRL_BASE, CTRL_FIN) == ("task277_base_e3-fx-s1", "task277_fin_e3-fx-s1") == (t290.CTRL_BASE, t290.CTRL_FIN) \
        == (t292.CTRL_BASE, t292.CTRL_FIN)
    first_names = [v[k] for v in FIRST.values() for k in ("base", "fin")]
    assert len(set(names) | set(first_names)) == 28 and all(n.startswith(("task290_", "task292_")) for n in first_names)
    info, old = slice_info(data), t290.slice_info(data)
    assert {k: v for k, v in info.items() if k != "both"} == old == t292.slice_info(data)
    assert (RANGE, SOURCE) == (t290.RANGE, t290.SOURCE) == (t292.RANGE, t292.SOURCE)
    rows = {k: info[v[0]]["rows"] for k, v in KINDS.items()}
    assert sorted(rows) == ["AL", "BT"] and rows["BT"] < old["cut"]["rows"] and rows["BT"] < old["dedup"]["rows"] < rows["AL"]
    assert info["cut_line"] == 3000 and info["scale"] == 600.0
    assert source_problem(info) is None, source_problem(info)
    assert updates_problem(info) is None, updates_problem(info)
    assert updates_of(info)["AL"] == t290.updates_of(old)["AL"] == t292.updates_of(old)["AL"]
    assert len({info["both"]["sha256"], *(old[k]["sha256"] for k in ("all", "dedup", "cut"))}) == 4
    assert data_path(data, info, "BT") == data / WORK / "slice_both.bin" != t290.data_path(data, old, "DD")
    assert data_path(data, info, "AL") == t290.data_path(data, old, "AL")
    ctrl_b = [str(x) for x in t277.base_args(data, "FU_s1")]
    ctrl_f = [str(x) for x in t277.fin_args(data, "FU_s1")]
    h = t258.history(data, CTRL_BASE)
    assert h["updates"] == 2997696 == planned_updates(h["n_train"], 3) and h["epochs"] == 3 and len(h["history"]) == 3
    assert [(c["lo"], c["hi"]) for c in h["run_identity"]["chunks"]][:4] == ranges(4 * RANGE)
    for arm, spec in NEW.items():
        key = KINDS[spec["kind"]][0]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        assert len(a) == len(ctrl_b) and a[-3:] == t277.FLAGS and f[-3:] == t277.FLAGS, arm
        assert "--ft-state-half" not in a + f and "--psv-max-abs-cp" not in a + f
        diff = {ctrl_b[i - 1] for i, (x, y) in enumerate(zip(ctrl_b, a)) if x != y}
        assert diff == {"--psv-chunks", "--epochs"} | ({"--seed"} if spec["seed"] != "s1" else set()), (arm, diff)
        assert a[a.index("--seed") + 1] == str(SEEDS[spec["seed"]])
        assert a[a.index("--epochs") + 1] == str(EPOCHS[spec["kind"]]) == "7" and a.count("--epochs") == 1
        sp = a[a.index("--psv-chunks") + 1].split(",")
        path = data_path(data, info, spec["kind"])
        assert [x.rsplit(":", 2)[0] for x in sp] == [str(path)] * len(sp) and path.name == "slice_both.bin" == info[key]["file"]
        assert [tuple(int(x) for x in y.rsplit(":", 2)[1:]) for y in sp] == ranges(rows[spec["kind"]])
        assert sp[-1].endswith(f":{rows[spec['kind']]}") and path.stat().st_size == rows[spec["kind"]] * 40
        fdiff = {ctrl_f[i - 1] for i, (x, y) in enumerate(zip(ctrl_f, f)) if x != y}
        assert len(f) == len(ctrl_f) and fdiff == {"--init-weights"} | ({"--seed"} if spec["seed"] != "s1" else set()), (arm, fdiff)
        # the same command as Task 290's DD arm of this seed but for the rows, the epochs and the output names
        twin = "DD_" + spec["seed"]
        ta, tf = [str(x) for x in t290.base_args(data, twin)], [str(x) for x in t290.fin_args(data, twin)]
        assert {ta[k - 1] for k, (x, y) in enumerate(zip(ta, a)) if x != y} == {"--psv-chunks", "--epochs"} and len(ta) == len(a), arm
        assert {tf[k - 1] for k, (x, y) in enumerate(zip(tf, f)) if x != y} == {"--init-weights"}, arm
        assert f[f.index("--init-weights") + 1] == str(data / "models" / spec["base"] / "nnue_final.pt")
        # the check on a made-up history: the control's own record with this arm's rows
        n, ep = rows[spec["kind"]], EPOCHS[spec["kind"]]
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=info[key]["sha256"], size=n * 40)) for lo, hi in ranges(n)]
        ri = {**h["run_identity"], "seed": SEEDS[spec["seed"]], "out": "x", "chunks": chunks, "epochs": ep,
              "psv_chunks": specs(data, info, spec["kind"])}
        mine = {**h, "run_identity": ri, "chunks": chunks, "n_train": n, "updates": planned_updates(n, ep),
                "planned_updates": planned_updates(n, ep), "epochs": ep, "history": [h["history"][0]] * ep}
        assert check_base_h(mine, h, arm, data, info) == [], check_base_h(mine, h, arm, data, info)
        assert check_base_h({**mine, "run_identity": {**ri, "lr": 1.0}}, h, arm, data, info) == ["lr"]
        assert any("n_train" in x for x in check_base_h({**mine, "n_train": h["n_train"]}, h, arm, data, info))
    # games: the arms' names are this task's, 48 files each; the other twelve arms' are their own tasks'
    lists = {r_: chunks_of(r_) for r_ in NEW}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 2 * t272.N_CHUNKS
    every = {**lists, **{r_: FIRST_MOD[r_].chunks_of(r_) for r_ in FIRST}}
    assert len(every) == 14 and len({t.name for cl in every.values() for _, t in cl}) == 14 * t272.N_CHUNKS
    assert all(t.name.startswith(FIRST_MOD[r_].PREFIX) and FIRST[r_]["fin"] in t.name for r_ in FIRST for _, t in every[r_])
    assert {FIRST_MOD[r_].PREFIX for r_ in FIRST} == {"t290_", "t292_"}
    assert all(t.name.startswith(PREFIX) and NEW[r_]["fin"] in t.name for r_ in NEW for _, t in lists[r_])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    assert sorted(n for n, _ in JOBS.values()) == ["443_t293_BT_s1.sh", "444_t293_BT_s2.sh", "445_t293_decide.sh"]
    assert all(c == (f"games {a}",) for a, (_, c) in JOBS.items() if a != "decide") and JOBS["decide"][1] == ("decide",)
    print("T293_SELFTEST ok")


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
