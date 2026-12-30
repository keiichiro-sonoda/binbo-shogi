#!/usr/bin/env python3
"""Task 297: bases on half and half of the current data de-duplicated and cut at 3000 (Task 293's BT rows) and Task
295's DK rows (the DL Suisho 15b data, the scores divided by 1.75, nothing cut), two seeds, read on the same openings
against BT's two (Task 293) and DK's two (Task 295) (reports/task297_mix.md).

    MX_s1, MX_s2   work/task297/mx/mix_bt_dk175_00{1,2}.bin (735,425,000 rows: 367,712,500 of BT's, as many of DK's,
                   interleaved row by row; experiments/teacher_dl/make_mix.py), 4 epochs (BT's and DK's updates
                   within 3%)

The arms are trained with the recipe of Tasks 290 / 293 / 295 / 296 (Task 277's FU_s1 base and finish); only the rows
and the epochs differ. The verdict (report section 3) is e = mean(MX) - max(mean(BT), mean(DK)) on the six arms'
common pairs; the description, on its own common pairs, adds AL's and DD's four. This file is a copy of t296_dl_cut.py
with the kinds, the data record, the names, the queue jobs, the loss guard's factor, the reading and a latest start
time changed (the recipe checks, the code watch, the Xeon step and the queue step are that file's).

    python t297_mix.py start           record the commit and the data files' stamps (the run script, once)
    python t297_mix.py train <arm>     the base, its finish and the exports (GPU)
    python t297_mix.py enqueue <arm>   one Xeon queue job: that arm's games
    python t297_mix.py enqueue decide  the queue job of the reading
    python t297_mix.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t297_mix.py decide          (queue job) logs/task297_results.json, written once
    python t297_mix.py selftest        names, arguments, the reading on made-up numbers (no GPU, no network)
    python t297_mix.py selftest --quick   the parts that need no data directory (the push-time regression list)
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
import t293_thin_both as t293  # noqa: E402
import t295_teacher_dl as t295  # noqa: E402

TAG = "task297"
WORK = "work/task297"
PREFIX = "t297_"
SEEDS = {"s1": 20260622, "s2": 20272002}                    # Task 290's s1, s2 (other kinds, so no arm name is shared)
KINDS = {"AL": ("all", "slice-all"), "MX": ("mx", "mix-bt-dk175")}   # info key, name. AL is here for the loss guard
                                                            # and the description; it is not trained
EPOCHS = {"AL": 3, "MX": 4}                                 # MX: BT's and DK's updates within 3% (report section 2)
THIN = ("MX",)                                              # the kind trained here
NEW = {f"{k}_{s}": dict(seed=s, kind=k, base=f"{TAG}_base_{n}-e{EPOCHS[k]}-{s}", fin=f"{TAG}_fin_{n}-e{EPOCHS[k]}-{s}")
       for k, (_, n) in KINDS.items() if k in THIN for s in SEEDS}
ORDER = ["MX_s1", "MX_s2"]                                  # the training order (run script)
CTRL_BASE, CTRL_FIN = t277.NEW["FU_s1"]["base"], t277.NEW["FU_s1"]["fin"]    # the recipe every arm is checked against
FIRST = {**{a: t290.NEW[a] for a in ("AL_s1", "AL_s2", "DD_s1", "DD_s2")},
         **{a: t292.NEW[a] for a in ("AL_s3", "AL_s4", "DD_s3", "DD_s4")},
         **{a: t293.NEW[a] for a in ("BT_s1", "BT_s2")},
         **{a: t295.NEW[a] for a in ("DK_s1", "DK_s2", "DL_s1", "DL_s2")}}   # the fourteen arms read with these, all
                                                                            # played before them
FIRST_MOD = {**{a: t290 for a in ("AL_s1", "AL_s2", "DD_s1", "DD_s2")}, **{a: t292 for a in ("AL_s3", "AL_s4", "DD_s3", "DD_s4")},
             "BT_s1": t293, "BT_s2": t293, "DK_s1": t295, "DK_s2": t295,
             "DL_s1": t295, "DL_s2": t295}   # BT, DK: the verdict's; AL, DD, DL: the description's (DL: stats b1 high 1 (b))
SLICE = t290.SLICE           # Task 290's data files (work/task290/slice): finish.json, slice_all.bin (AL's rows)
MIXREC = f"{WORK}/mix.json"  # make_mix.py's record of the MX files
MIX_SEED, MIX_HALF = 20261125, 367_712_500   # make_mix.py's SEED and HALF (report section 1; 23 ranges of RANGE)
MIX_FILES = ("work/task297/mx/mix_bt_dk175_001.bin", "work/task297/mx/mix_bt_dk175_002.bin")
UPDATES_TOL_PCT = 3          # MX's updates within 3% of BT's and of DK's
SOURCE = (125, 7_992_906_415)  # the public data the slice is cut from: files, rows (reports/dedup_count_2026-11-22.md)
RANGE = 15_987_500           # rows per range, as the control's (a quarter of a public chunk); the last one of a file is shorter
VAR_RATIO = {"AL": 1.0, "MX": 0.891}   # the loss guard's extra factor: the variance of the target win rate over AL's (report section 1, 4)
MIX_LINE = 10.0              # report section 3: e = mean(MX, 2 seeds) - max(mean(BT, 2 seeds), mean(DK, 2 seeds)):
                             # >= +10 -> MIX_BETTER, <= -10 -> MIX_WORSE, between -> MIX_EVEN
LATEST_START = "15:50:00"    # a base is not started after this time of day (report section 4: a fixed limit for the day of the run)
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"       # the commit the run started at and its watched files' sha256 (written once)
STAMPS = f"{WORK}/data_stamp.json"      # the data files' size and mtime at the start (written once)
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")   # the export's gate script and the environment it reads again
EPS_ELO = 1e-9                          # a value this close to the line is the line itself (as Task 289)
BOOT, BOOT_SEED = 10000, 20901122
RESULT = "task297_results.json"
AFTER = "task296_results.json"   # Task 296's reading (queue job 460): this task's games wait for it (existence only;
                                 # nothing is read), so that they run after Task 296's on the Xeon
GAME_ORDER = ["MX_s1", "MX_s2"]   # the queue jobs, in the order they are queued
JOBS = {**{arm: (f"{461 + i}_t297_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(GAME_ORDER)},
        "decide": ("463_t297_decide.sh", ("decide",))}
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
    files = [f"experiments/alphazero/{n}" for n in imported_files(here, "t297_mix.py")]
    files.append("experiments/alphazero/t297_run.sh")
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
        raise SystemExit(f"T297: {f} does not look like Task 290's start record ({len(common)} common files)")
    bad = first_diff(files, first["files"])
    if bad:
        raise SystemExit(f"T297_CODE_NOT_FIRST the code is not what Task 290 started with ({first['head'][:7]}): "
                         f"{bad[:5]} ({len(bad)})")
    return first["head"], len(common)


def check_code(repo, data):
    """Every arm is trained by a new Python process over about eight hours and the games and the reading run
    hours later from the queue: stop if the code they depend on is not, byte for byte, what the run started with
    (reviewer-stats, 1st round: a change in between would reach only the later arms, and the comparison side is
    trained last). Restoring the start's content lets the run go on (report section 6)."""
    f = data / START
    if not f.exists():
        raise SystemExit(f"T297: {f} is missing (t297_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    changed = code_changed(repo, start["files"])
    if changed:
        raise SystemExit(f"T297_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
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
        raise SystemExit(f"T297: watched code is not committed:\n{dirty}")
    odd = not_head(repo, files)
    if odd:
        raise SystemExit(f"T297: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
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
    print(f"T297_SAME_AS_FIRST {n} files as at Task 290's start ({first_head[:7]})", flush=True)
    print(f"T297_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)




# ---------------------------------------------------------------- data and arguments
def mix_info(rec, fin, both_rec, dk_rec):
    """make_mix.py's record: the MX files were made from Task 293's BT file (both_rec: Task 293's both.json, itself
    checked against the slice's finish.json by t293.both_info) and Task 295's DK files (dk_rec: Task 295's dl.json,
    itself checked by t295.dl_info) with MIX_SEED and MIX_HALF; two files of MIX_HALF rows under MIX_FILES; every
    sha256 is distinct."""
    dk = t295.dl_info(dk_rec)["dk"]["files"]
    b = t293.both_info(fin, both_rec)
    bt = dict(file=f"{t293.WORK}/{b['file']}", rows=b["rows"], sha256=b["sha256"])
    mx = rec.get("mx") or []
    ok = (rec.get("seed") == MIX_SEED and rec.get("half") == MIX_HALF and rec.get("from_bt") == bt
          and rec.get("from_dk") == dk and rec.get("k") == t295.DL_K and rec.get("mate_cp") == t295.DL_MATE
          and all(sorted(f) == ["file", "rows", "sha256"] for f in mx)
          and [(f["file"], f["rows"]) for f in mx] == [(n, MIX_HALF) for n in MIX_FILES]
          and MIX_HALF <= bt["rows"] and MIX_HALF <= sum(f["rows"] for f in dk)
          and len({f["sha256"] for f in mx + dk} | {bt["sha256"]}) == len(mx) + len(dk) + 1)
    if not ok:
        raise SystemExit(f"T297: {MIXREC} is not make_mix.py's record of Task 293's BT and Task 295's DK files "
                         f"(seed={MIX_SEED}, half={MIX_HALF})")
    return dict(mx=dict(files=[dict(f) for f in mx]), dk=dict(files=[dict(f) for f in dk]), both=dict(b))


def slice_info(data):
    """finish.json (Task 290's slice; AL's file under "all") with this task's files under "mx", Task 293's BT file
    under "both" and Task 295's DK files under "dk" (for the update counts)."""
    fin = json.loads((data / SLICE / "finish.json").read_text(encoding="utf-8"))
    rec = json.loads((data / MIXREC).read_text(encoding="utf-8"))
    return {**fin, **mix_info(rec, fin, json.loads((data / t293.BOTH).read_text(encoding="utf-8")),
                              json.loads((data / t295.DLREC).read_text(encoding="utf-8")))}


def files_of(info, kind):
    """The kind's files as (path relative to the data root, rows, sha256), in reading order."""
    key = KINDS[kind][0]
    if kind == "AL":
        return [(f"{SLICE}/{info[key]['file']}", info[key]["rows"], info[key]["sha256"])]
    return [(f["file"], f["rows"], f["sha256"]) for f in info[key]["files"]]


def rows_of(info, kind):
    return sum(r for _, r, _ in files_of(info, kind))


def data_paths(data, info, kind):
    return [data / f for f, _, _ in files_of(info, kind)]


def ranges(rows):
    return [(lo, min(lo + RANGE, rows)) for lo in range(0, rows, RANGE)]


def specs(data, info, kind):
    """The arm's --psv-chunks: each of its files in ranges of RANGE rows, the files in order, each file in order."""
    return ",".join(f"{data / f}:{lo}:{hi}" for f, rows, _ in files_of(info, kind) for lo, hi in ranges(rows))


def planned_updates(rows, epochs, batch=1024):
    """The trainer plans ceil(rows / batch) updates per range and epoch (the control: 64 ranges x 3 -> 2,997,696)."""
    return epochs * sum(-(-(hi - lo) // batch) for lo, hi in ranges(rows))


def kind_updates(info, kind):
    return sum(planned_updates(r, EPOCHS[kind]) for _, r, _ in files_of(info, kind))


def updates_of(info):
    return {k: kind_updates(info, k) for k in KINDS}


def ref_updates(info):
    """BT's updates (Task 293: its one file, 7 epochs) and DK's (Task 295: its two files, 3 epochs)."""
    return dict(BT=planned_updates(info["both"]["rows"], t293.EPOCHS["BT"]),
                DK=sum(planned_updates(f["rows"], t295.EPOCHS["DK"]) for f in info["dk"]["files"]))


def updates_problem(info):
    """Report section 2: MX's two files are MIX_HALF rows each and its updates are within UPDATES_TOL_PCT percent of
    BT's and of DK's (whole numbers compared, the edge passes)."""
    u, r = updates_of(info)["MX"], ref_updates(info)
    if [n for _, n, _ in files_of(info, "MX")] != [MIX_HALF, MIX_HALF]:
        return f"MX's files are not two of {MIX_HALF} rows: {files_of(info, 'MX')}"
    off = {k: round(u / v - 1, 4) for k, v in r.items() if 100 * abs(u - v) > UPDATES_TOL_PCT * v}
    return f"MX's updates {u} are not within {UPDATES_TOL_PCT}% of {r}: {off}" if off else None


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
        for p in data_paths(data, info, kind):
            st = p.stat()
            out[str(p.relative_to(data))] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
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
    """Once, before the first arm: the slice is of the whole public data, every data file (AL's and the two of this
    task) is the recorded one (row counts and sha256; reading them takes about ten minutes), and their size and
    mtime are written down for the later checks. (BT's and DK's files are checked through their arms' trainer
    records by check_base, as in Task 296.)"""
    info = slice_info(data)
    why = source_problem(info) or updates_problem(info)
    if why:
        raise SystemExit(f"T297: {why}")
    now = stamp_now(data, info)
    for kind in KINDS:
        for f, rows, _ in files_of(info, kind):
            if now[f]["size"] != rows * 40:
                raise SystemExit(f"T297: {f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        for kind in KINDS:
            for f, _, sha in files_of(info, kind):
                got = file_sha256(data / f)
                if got != sha:
                    raise SystemExit(f"T297: {f} is not the recorded file (sha256 {got[:12]})")
                print(f"T297_DATA_SHA {f} ok", flush=True)
        if stamp_now(data, info) != now:
            raise SystemExit("T297: a data file changed while it was being read")
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T297: data files are not the start's: {bad}")
    print(f"T297_DATA rows {dict((k, rows_of(info, k)) for k in KINDS)}", flush=True)


def data_changed(data):
    """The data files against the start's stamp (size, mtime); their sha256 is checked from the trainer's record."""
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data, slice_info(data))
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


# ---------------------------------------------------------------- checks after training
def identity_diff(mine, control, skip):
    a, b = mine["run_identity"], control["run_identity"]
    return [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]


def check_base_h(mine, control, arm, data, info):
    """mine is the control's recipe (Task 277's FU_s1 base) but for the seed, the output, the rows and the epochs:
    the rows are this arm's files, each whole, in ranges of RANGE, in order, the files are the recorded ones (their
    sha256), and the epochs are its kind's."""
    spec = NEW[arm]
    files = files_of(info, spec["kind"])
    rows, epochs = rows_of(info, spec["kind"]), EPOCHS[spec["kind"]]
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
    want = [(lo, hi, sha, n * 40) for _, n, sha in files for lo, hi in ranges(n)]
    if got != want or mine.get("chunks") != a["chunks"]:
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
    if not (mine.get("planned_updates") == mine.get("updates") == kind_updates(info, spec["kind"])) or \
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
def as_t297():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def diverged_limit(ref, rows_all, rows_arm, var_ratio=1.0):
    """A broken-run guard on the first range's train loss: DIVERGED x the control's x rows_all / rows_arm (Task 293's
    limit) x var_ratio. Another teacher's targets can be harder to fit without anything being wrong; var_ratio is the
    variance of the kind's target win rate over AL's (report section 4). A broken run's loss is about that variance
    (a constant output), well above the limit."""
    return t272.DIVERGED * ref * rows_all / rows_arm * var_ratio


def check_not_diverged(logs, data, arm):
    info = slice_info(data)
    kind = NEW[arm]["kind"]
    h, ref = t272.first_chunk_loss(logs, NEW[arm]["base"]), t272.first_chunk_loss(logs, CTRL_BASE)
    limit = diverged_limit(ref, rows_of(info, "AL"), rows_of(info, kind), VAR_RATIO[kind])
    ok = math.isfinite(h) and h < limit
    print(f"T297_DIVERGENCE_CHECK {arm} first={h:.6f} ctrl_first={ref:.6f} limit={limit:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T297: {arm} looks broken; stop and report")


def too_late(now_hms, overridden):
    """Report section 4: a base takes about 1.45 hours with its finish and exports; none is started after
    LATEST_START (a fixed limit for the day of the run); T297_NO_LATEST=1 overrides it. Returns why not, or None."""
    if overridden or now_hms <= LATEST_START:
        return None
    return f"it is {now_hms}, after {LATEST_START}: not started (T297_NO_LATEST=1 overrides the limit)"


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T297_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 4)")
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
        why = too_late(time.strftime("%H:%M:%S"), os.environ.get("T297_NO_LATEST") == "1")
        if why:
            print(f"T297_DEFER {arm} {why}", flush=True)
            raise SystemExit(4)
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T297_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T297_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t297():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T297_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t297():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T297_TRAIN_DONE {arm}", flush=True)



# ---------------------------------------------------------------- games and the reading (report section 3)
NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_",
              "task294_")   # Task 294's jobs also end with DONE_<nonce> (Task 295, gpt-6.2-sol, r1 mid 1); Task 295's
                            # remote jobs are task272_task295_..._answer (task272_ above)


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
    job_left_sh as the leftover-job check. Call inside as_t297()."""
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
        raise SystemExit("T297: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T297: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T297_ARM_ALREADY_DONE {tag}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)   # they would override the engine's options at isready (Task 295 r3 mid)
    if left:
        raise SystemExit(f"T297_OPTION_FILES on the Xeon: {left}")
    print(f"T297_NO_OPTION_FILES {tag}", flush=True)
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T297: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T297_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, tag)
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T297_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T297_ARM_DONE {tag}", flush=True)





def chunks_of(role):
    with as_t297():
        return t272.check_pairs(NEW[role]["fin"])[0]


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    check_code(repo, data)
    if not (logs / AFTER).exists():
        raise SystemExit(f"T297_WAIT_T296 {AFTER} is not there yet: queue this arm's games again after Task 296's reading")
    fin = NEW[arm]["fin"]
    with as_t297():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T297_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)  # remote job task272_<fin>_answer; <fin> starts with task297_
    print(f"T297_GAMES_DONE {arm}", flush=True)


def _side(p, b, names):
    """The mean of the arms' Elo (exact sums: the same values in another seed order give the same mean, as Task
    292) and the mean of their bootstrap draws."""
    import numpy as np
    return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)


def _diff(x, y):
    import numpy as np
    v, vb = x[0] - y[0], x[1] - y[1]
    lo, hi = (round(float(np.percentile(vb, c)), 2) for c in (2.5, 97.5))
    return dict(v=round(v, 2), lo=lo, hi=hi), v


VERDICT_FIRST = sorted(f"{k}_s{n}" for k in ("BT", "DK") for n in (1, 2))


def best_of(side):
    """The reference of the verdict: BT or DK, whichever mean is larger (BT within EPS_ELO). Fixed by this rule
    before any of the six arms' results is seen (report section 3)."""
    return "DK" if side["DK"][0] > side["BT"][0] + EPS_ELO else "BT"


def reading_from(p, b, val):
    """The verdict (report section 3). p: each arm's Elo against the anchors, the six arms MX_s1, MX_s2, BT_s1,
    BT_s2, DK_s1, DK_s2 only, on their own common pairs; b: its bootstrap draws (the same opening pairs for every arm);
    val: {arm: the base's per-epoch validation losses} (description only). e = mean(MX) - mean(best), best =
    best_of(): MIX_BETTER if e >= +10, MIX_WORSE if e <= -10, MIX_EVEN between. A value within EPS_ELO of a line is on
    it (and passes it). Also (not the verdict): MX against each of BT and DK, against their average, per seed."""
    if sorted(p) != sorted(set(NEW) | set(VERDICT_FIRST)):
        raise SystemExit(f"T297: the verdict is read on MX's, BT's and DK's six arms only, not {sorted(p)}")
    side = {"MX": _side(p, b, [f"MX_{x}" for x in SEEDS]), "BT": _side(p, b, ["BT_s1", "BT_s2"]),
            "DK": _side(p, b, ["DK_s1", "DK_s2"])}
    best = best_of(side)
    e, ev = _diff(side["MX"], side[best])
    mix = ("MIX_BETTER" if ev >= MIX_LINE - EPS_ELO else "MIX_WORSE" if ev <= -MIX_LINE + EPS_ELO else "MIX_EVEN")
    avg = ((side["BT"][0] + side["DK"][0]) / 2, (side["BT"][1] + side["DK"][1]) / 2)
    read = dict(mix=mix, best=best, e=e, mx_vs_bt=_diff(side["MX"], side["BT"])[0], mx_vs_dk=_diff(side["MX"], side["DK"])[0],
                mx_vs_avg=_diff(side["MX"], avg)[0], dk_vs_bt=_diff(side["DK"], side["BT"])[0],
                means={k: round(v[0], 2) for k, v in side.items()},
                per_seed={s: dict(bt=round(float(p[f"MX_{s}"]) - float(p[f"BT_{s}"]), 2),
                                  dk=round(float(p[f"MX_{s}"]) - float(p[f"DK_{s}"]), 2)) for s in SEEDS})
    return dict(elo={k: round(float(v), 2) for k, v in p.items()}, val={k: list(v) for k, v in val.items()}, read=read)


def desc_reading(p, b):
    """The description (report section 3), apart from the verdict: the sixteen arms (MX's two, AL's and DD's four,
    BT's two, DK's two, DL's two = Task 295's DL rows not divided) on their own common pairs: MX against AL, DD, BT,
    DK, DL and the BT-DK average, and e again on these pairs. Nothing here is a verdict."""
    if sorted(p) != sorted(set(NEW) | set(FIRST)):
        raise SystemExit(f"T297: the description is of the sixteen arms, not {sorted(p)}")
    side = {"AL": _side(p, b, [f"AL_s{n}" for n in (1, 2, 3, 4)]), "DD": _side(p, b, [f"DD_s{n}" for n in (1, 2, 3, 4)]),
            "BT": _side(p, b, ["BT_s1", "BT_s2"]), "DK": _side(p, b, ["DK_s1", "DK_s2"]),
            "DL": _side(p, b, ["DL_s1", "DL_s2"]), "MX": _side(p, b, [f"MX_{x}" for x in SEEDS])}
    avg = ((side["BT"][0] + side["DK"][0]) / 2, (side["BT"][1] + side["DK"][1]) / 2)
    best = best_of(side)
    return dict(**{f"MX_vs_{o}": _diff(side["MX"], side[o])[0] for o in ("AL", "DD", "BT", "DK", "DL")},
                MX_vs_avg=_diff(side["MX"], avg)[0], best=best, e=_diff(side["MX"], side[best])[0],
                means={k: round(v[0], 2) for k, v in side.items()},
                per_seed={s: dict(bt=round(float(p[f"MX_{s}"]) - float(p[f"BT_{s}"]), 2),
                                  dk=round(float(p[f"MX_{s}"]) - float(p[f"DK_{s}"]), 2)) for s in SEEDS},
                elo={k: round(float(v), 2) for k, v in p.items()})


def announce(res):
    """The queue log's line: that the reading was written, nothing of what it says (the verdict and the description
    are in the results file only, which is opened after the post-run check)."""
    return f"T297_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"

def load_scores(roles, first):
    """The pair scores of this task's arms (roles) and the other tasks' arms (first: the verdict's four or the
    description's fourteen), on the pairs every arm has."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    arms.update({r: FIRST_MOD[r].chunks_of(r) for r in first})
    if len(arms) != len(roles) + len(first):
        raise SystemExit("T297: an arm name is in both tasks")
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        raise SystemExit(f"T297: the arms' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T297_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T297: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())




def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        for name in (t290.RESULT, t292.RESULT, t293.RESULT, t295.RESULT, AFTER):   # their readings exist (existence only; nothing is read)
            if not (logs / name).exists():
                raise SystemExit(f"T297_FIRST_NOT_READ {name} is not there yet; queue the reading again later")
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T297: data files are not the start's: {changed}")
        roles = sorted(NEW)
        for arm in roles:                       # every arm is still the recipe on its own rows
            check_base(data, arm)
            check_finish(data, arm)
        first = sorted(FIRST)
        for arm in first:                       # ... and so are the other tasks' fourteen (their files, by sha256)
            FIRST_MOD[arm].check_base(data, arm)
            FIRST_MOD[arm].check_finish(data, arm)
        sc, m = load_scores(roles, VERDICT_FIRST)                # the verdict: the six arms on their common pairs
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        sc_d, m_d = load_scores(roles, first)                    # the description: sixteen, on their own common pairs
        idx_d = np.random.default_rng(BOOT_SEED).integers(0, m_d, size=(BOOT, m_d))
        val = {a: val_losses(data, NEW[a]["base"]) for a in roles}
        val.update({a: val_losses(data, FIRST[a]["base"]) for a in first})
        info = slice_info(data)
        res = dict(task=TAG, arms_played={**{r: FIRST[r]["fin"] for r in first}, **{r: NEW[r]["fin"] for r in roles}},
                   pairs=m, dropped=t272.N_PAIRS - m, desc_pairs=m_d, desc_dropped=t272.N_PAIRS - m_d, boot=BOOT,
                   boot_seed=BOOT_SEED, mix_line=MIX_LINE, start_head=start, eps_elo=EPS_ELO,
                   seeds=dict(new=SEEDS, others={**t290.SEEDS, **t292.SEEDS, **t293.SEEDS}),
                   rows={k: rows_of(info, k) for k in KINDS}, epochs=EPOCHS, updates=updates_of(info),
                   ref_updates=ref_updates(info), mix=dict(seed=MIX_SEED, half=MIX_HALF, k=t295.DL_K),
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), val), desc=desc_reading(*t257.g.t244.arm_boot(sc_d, idx_d)),
                   at=time.strftime("%F %T"),
                   note="The verdict: MX (367,712,500 rows of BT = Task 293's current data de-duplicated and cut at "
                        "3000 and as many of Task 295's DK = the DL Suisho 15b rows with the scores divided by 1.75, "
                        "nothing cut; interleaved; 4 epochs, BT's and DK's updates within 3%), seeds s1, s2, against "
                        "the better of BT (2 seeds) and DK (2 seeds) by mean, on the six arms' common pairs. e = "
                        "mean(MX) - mean(best); MIX_BETTER: e >= +10; MIX_WORSE: e <= -10. The range is the games' only "
                        "(the training noise is not in it). desc: the sixteen arms (AL, DD and Task 295's DL added) on their own pairs.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)

def enqueue(data, key):
    """The queue job of one arm's games, or of the reading. Left alone if pending, running or done with rc 0; a
    failed record is moved aside and the job is queued again (as t277.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T297_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T297_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T297_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T297: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t297_mix.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T297_ENQUEUED {job}", flush=True)




def selftest_quick():
    import inspect
    import tempfile
    import numpy as np
    # the verdict on made-up numbers (report section 3): MX's two seeds against the better of BT's two and DK's two
    def flat(p):
        return reading_from(p, {k: np.full(200, v) for k, v in p.items()}, {k: [0.02, 0.016, 0.015] for k in p})["read"]
    p = {"MX_s1": 224.0, "MX_s2": 222.0, "BT_s1": 212.0, "BT_s2": 214.0, "DK_s1": 212.0, "DK_s2": 214.0}
    r = flat(p)
    assert r == dict(mix="MIX_BETTER", best="BT", e=dict(v=10.0, lo=10.0, hi=10.0), mx_vs_bt=dict(v=10.0, lo=10.0, hi=10.0),
                     mx_vs_dk=dict(v=10.0, lo=10.0, hi=10.0), mx_vs_avg=dict(v=10.0, lo=10.0, hi=10.0),
                     dk_vs_bt=dict(v=0.0, lo=0.0, hi=0.0), means=dict(MX=223.0, BT=213.0, DK=213.0),
                     per_seed=dict(s1=dict(bt=12.0, dk=12.0), s2=dict(bt=8.0, dk=8.0))), r     # a tie goes to BT
    r = flat({**p, "DK_s1": 222.0, "DK_s2": 222.0})                     # DK better: e against DK
    assert (r["best"], r["e"]["v"], r["mix"], r["mx_vs_bt"]["v"]) == ("DK", 1.0, "MIX_EVEN", 10.0), r
    r = flat({**p, "DK_s1": 202.0, "DK_s2": 204.0})                     # BT better: e against BT
    assert (r["best"], r["e"]["v"], r["mix"], r["mx_vs_avg"]["v"]) == ("BT", 10.0, "MIX_BETTER", 15.0), r
    assert flat({**p, "MX_s2": 222.0 - 0.0003})["mix"] == "MIX_EVEN"            # 9.99985: below the line
    assert flat({**p, "BT_s1": 212.0 - 4e-13, "DK_s1": 212.0})["mix"] == "MIX_BETTER"   # a hair off: on the line
    assert flat({**p, "MX_s1": 204.0, "MX_s2": 202.0})["mix"] == "MIX_WORSE"     # -10 exactly
    assert flat({**p, "MX_s1": 204.0, "MX_s2": 202.0 + 0.0003})["mix"] == "MIX_EVEN"
    assert flat({**p, "MX_s1": 244.0, "MX_s2": 182.0})["mix"] == "MIX_EVEN"      # the mean decides, not one seed
    assert flat(dict(reversed(list(p.items()))))["e"]["v"] == 10.0                # another order: the same
    for wrong in ({**p, "AL_s1": 1.0}, {**p, "DD_s1": 1.0}, {k: v for k, v in p.items() if k != "DK_s2"},
                  {k: v for k, v in p.items() if k != "MX_s1"}):
        try:                                                    # the verdict is of the six arms, nothing else
            reading_from(wrong, {k: np.full(5, v) for k, v in wrong.items()}, {})
            raise AssertionError("reading_from read other arms")
        except SystemExit as e:
            assert "T297" in str(e)
    # the description: sixteen arms, against AL, DD, BT, DK, DL and the average
    q = {**p, "AL_s1": 190.0, "AL_s2": 192.0, "AL_s3": 194.0, "AL_s4": 196.0, "DD_s1": 210.0, "DD_s2": 212.0,
         "DD_s3": 214.0, "DD_s4": 216.0, "BT_s1": 230.0, "BT_s2": 220.0, "DK_s1": 218.0, "DK_s2": 216.0,
         "DL_s1": 200.0, "DL_s2": 204.0}
    dsc = desc_reading(q, {k: np.full(100, v) for k, v in q.items()})
    assert dsc["means"] == dict(AL=193.0, DD=213.0, BT=225.0, DK=217.0, DL=202.0, MX=223.0), dsc["means"]
    assert dsc["MX_vs_BT"]["v"] == -2.0 and dsc["MX_vs_DL"]["v"] == 21.0 and dsc["means"]["DL"] == 202.0
    assert (dsc["MX_vs_AL"]["v"], dsc["MX_vs_DD"]["v"], dsc["MX_vs_DK"]["v"], dsc["MX_vs_avg"]["v"], dsc["best"], dsc["e"]["v"]) == \
        (30.0, 10.0, 6.0, 2.0, "BT", -2.0)
    assert dsc["per_seed"] == dict(s1=dict(bt=-6.0, dk=6.0), s2=dict(bt=2.0, dk=6.0))
    try:
        desc_reading(p, {k: np.full(5, v) for k, v in p.items()})
        raise AssertionError("desc_reading read six arms")
    except SystemExit as e:
        assert "T297" in str(e)
    # the ranges come from the draws, every side on the same draws; best is chosen by the point values
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 3, 500) for k, v in q.items()}
    pv = {k: q[k] for k in p}
    r = reading_from(pv, {k: b[k] for k in pv}, {})
    assert r["read"]["best"] == "BT"
    want = np.percentile((b["MX_s1"] + b["MX_s2"]) / 2 - (b["BT_s1"] + b["BT_s2"]) / 2, [2.5, 97.5])
    assert abs(r["read"]["e"]["lo"] - float(want[0])) < 0.006 and abs(r["read"]["e"]["hi"] - float(want[1])) < 0.006
    want = np.percentile((b["MX_s1"] + b["MX_s2"]) / 2 - ((b["DK_s1"] + b["DK_s2"]) / 2 + (b["BT_s1"] + b["BT_s2"]) / 2) / 2, [2.5, 97.5])
    assert abs(r["read"]["mx_vs_avg"]["lo"] - float(want[0])) < 0.006 and abs(r["read"]["mx_vs_avg"]["hi"] - float(want[1])) < 0.006
    assert MIX_LINE == 10.0 and (MIX_SEED, MIX_HALF) == (20261125, 367_712_500) and SLICE == "work/task290/slice"
    assert sorted(FIRST) == sorted([f"{k}_s{n}" for k in ("AL", "DD") for n in (1, 2, 3, 4)] + ["BT_s1", "BT_s2", "DK_s1", "DK_s2", "DL_s1", "DL_s2"])
    assert set(VERDICT_FIRST) < set(FIRST) and VERDICT_FIRST == ["BT_s1", "BT_s2", "DK_s1", "DK_s2"]
    assert not set(FIRST) & set(NEW) and all(FIRST_MOD[a].NEW[a] is FIRST[a] for a in FIRST) and sorted(FIRST_MOD) == sorted(FIRST)
    assert [FIRST_MOD[a] for a in sorted(FIRST)] == [t290, t290, t292, t292, t293, t293, t290, t290, t292, t292, t295, t295, t295, t295]
    assert FIRST["DL_s1"]["base"] == "task295_base_dl15b-e3-s1" and "DL_s1" not in VERDICT_FIRST
    assert sorted(NEW) == sorted(ORDER) == sorted(GAME_ORDER) == ["MX_s1", "MX_s2"] and THIN == ("MX",)
    assert EPOCHS == dict(AL=3, MX=4) and EPOCHS["AL"] == t290.EPOCHS["AL"]
    # the latest start (report section 4)
    assert too_late("15:50:00", False) is None and too_late("09:05:00", False) is None and too_late("15:50:01", False)
    assert too_late("17:00:00", True) is None and "T297_NO_LATEST=1" in too_late("16:00:00", False)   # (gpt-6.2-sol r1 mid 3)
    body = inspect.getsource(train)                    # checked before the base is trained, not before the finish
    assert 0 < body.index("too_late(") < body.index("w.run_train(py, logs, repo, env, out, base_args")
    # make_mix.py's record must be of Task 293's BT and Task 295's DK files, with this seed and half
    dl = [dict(file=f, rows=r_, sha256=h) for f, (r_, h) in t295.DL_SOURCES.items()]
    dk = [dict(file=t295.dk_name(x["file"]), rows=x["rows"], sha256=str(i) * 64) for i, x in enumerate(dl, 1)]
    dkrec = dict(dl=dict(files=dl), dk=dict(files=dk, k=1.75, mate_cp=30000, rule="r", from_sha256=[x["sha256"] for x in dl]), at="t")
    fin = dict(dedup=dict(file="slice_dedup.bin", rows=596_680_219, sha256="d" * 64), cut_line=3000)
    brec = dict(both=dict(file="slice_both.bin", rows=425_445_554, sha256="b" * 64),
                **{"from": dict(file="slice_dedup.bin", rows=596_680_219, sha256="d" * 64)}, cut_line=3000)
    bt = dict(file="work/task293/slice_both.bin", rows=425_445_554, sha256="b" * 64)
    mx = [dict(file=n, rows=MIX_HALF, sha256=c * 64) for n, c in zip(MIX_FILES, "ac")]
    rec = dict(mx=mx, half=MIX_HALF, seed=MIX_SEED, from_bt=bt, from_dk=dk, k=1.75, mate_cp=30000, rule="r", at="t")
    assert mix_info(rec, fin, brec, dkrec) == dict(mx=dict(files=mx), dk=dict(files=dk), both=brec["both"])
    for wrong in ({**rec, "seed": 1}, {**rec, "half": 5}, {**rec, "k": 1.5}, {**rec, "mx": mx[::-1]}, {**rec, "mx": mx[:1]},
                  {**rec, "mx": [mx[0], {**mx[1], "rows": 5}]}, {**rec, "from_bt": {**bt, "sha256": "e" * 64}},
                  {**rec, "from_bt": {**bt, "file": "slice_both.bin"}}, {**rec, "from_dd": bt, "from_bt": None},
                  {**rec, "from_dk": dk[::-1]}, {**rec, "mx": [mx[0], {**mx[1], "sha256": "b" * 64}]},
                  {**rec, "mx": [{**mx[0], "extra": 1}, mx[1]]}):
        try:
            mix_info(wrong, fin, brec, dkrec)
            raise AssertionError("mix_info passed a record of other files or another rule")
        except SystemExit as e:
            assert "T297" in str(e)
    for other, tag in (({**dkrec, "dk": {**dkrec["dk"], "k": 1.5}}, "T295"),):   # Task 295's own record is checked too
        try:
            mix_info(rec, fin, brec, other)
            raise AssertionError("mix_info passed another DK record")
        except SystemExit as e:
            assert tag in str(e)
    try:                                                         # ... and Task 293's against the slice
        mix_info(rec, fin, {**brec, "cut_line": 2000}, dkrec)
        raise AssertionError("mix_info passed another BT record")
    except SystemExit as e:
        assert "T293" in str(e)
    # the code of this task's arms is the code of Task 290's: a trainer file changed since then stops the start
    mine = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t297_mix.py": "3", "scripts/env.sh": "4"}
    first = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t290_run.sh": "5", "scripts/env.sh": "4"}
    assert first_diff(mine, first) == [] and first_diff({**mine, "trainer/a.py": "9"}, first) == ["trainer/a.py"]
    assert first_diff({**mine, "scripts/env.sh": "0", "src/m.rs": "0"}, first) == ["scripts/env.sh", "src/m.rs"]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / t290.START).parent.mkdir(parents=True)
        files = {**{f"trainer/t{i}.py": "x" for i in range(40)}, **{f"src/s{i}.rs": "y" for i in range(20)}}
        (Path(d) / t290.START).write_text(json.dumps(dict(head="abcdef0123", files=files)), encoding="utf-8")
        assert check_first(Path(d), {**files, "experiments/alphazero/t297_run.sh": "z"}) == ("abcdef0123", 60)
        for wrong in ({**files, "trainer/t3.py": "changed"}, {"trainer/t1.py": "x"}):
            try:
                check_first(Path(d), wrong)
                raise AssertionError("check_first passed a different or unrelated set of files")
            except SystemExit as e:
                assert "T297" in str(e)
    body = inspect.getsource(mark_start)                           # the first-run check comes before the record is written
    assert 0 < body.index("check_first(data, now)") < body.index("os.link(tmp, f)")
    # the queue log's line carries nothing of the reading
    line = announce(dict(pairs=2400, dropped=0, read=r["read"]))
    assert line == "T297_RESULT written to task297_results.json pairs=2400 dropped=0", line
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and "print(announce(res), flush=True)" in body
    body = inspect.getsource(decide)                               # the verdict's pairs come from the eight arms only
    assert "load_scores(roles, VERDICT_FIRST)" in body and "reading_from(*t257.g.t244.arm_boot(sc, idx), val)" in body
    assert "desc_reading(*t257.g.t244.arm_boot(sc_d, idx_d))" in body and body.index("load_scores(roles, VERDICT_FIRST)") < body.index("sc_d")
    assert "t295.RESULT" in body and "t293.RESULT" in body
    body = inspect.getsource(games)                                # Task 296's reading first, before any Xeon work
    assert AFTER == "task296_results.json" and 0 < body.index("(logs / AFTER).exists()") < body.index("xeon(fin")
    assert "read_text" not in body and "open(" not in body
    # rows -> ranges -> the trainer's planned updates (the control: 64 ranges of RANGE rows, 2,997,696 updates)
    assert ranges(2 * RANGE + 5) == [(0, RANGE), (RANGE, 2 * RANGE), (2 * RANGE, 2 * RANGE + 5)]
    assert len(ranges(64 * RANGE)) == 64 and planned_updates(64 * RANGE, 3) == 2997696
    assert planned_updates(2 * RANGE + 5, 3) == 3 * (2 * 15613 + 1) and planned_updates(1024, 5) == 5
    # MX: two files of MIX_HALF rows (23 ranges each), 4 epochs; BT's and DK's updates within 3%
    dkf = [dict(file="d/k1.bin", rows=488_964_981, sha256="1" * 64), dict(file="d/k2.bin", rows=488_964_981, sha256="2" * 64)]
    info = {"all": dict(file="slice_all.bin", rows=1_002_028_204, sha256="a" * 64),
            "both": dict(file="slice_both.bin", rows=425_445_554, sha256="b" * 64), "dk": dict(files=dkf),
            "mx": dict(files=[dict(file=n, rows=MIX_HALF, sha256=c * 64) for n, c in zip(MIX_FILES, "ac")])}
    assert updates_of(info) == dict(AL=2935671, MX=2872792), updates_of(info)
    assert ref_updates(info) == dict(BT=2908360, DK=2865072)
    assert updates_problem(info) is None and rows_of(info, "MX") == 735_425_000 and len(specs(Path("/x"), info, "MX").split(",")) == 46
    one = {**info, "mx": dict(files=[dict(file="m/one.bin", rows=2 * MIX_HALF, sha256="c" * 64)])}   # one file: not the record's
    assert rows_of(one, "MX") == rows_of(info, "MX") and updates_problem(one) is not None
    far = {**info, "both": dict(info["both"], rows=380_000_000)}                                     # BT 11% fewer updates
    assert updates_problem(far) is not None and "3%" in updates_problem(far)
    assert files_of(info, "AL") == [(f"{SLICE}/slice_all.bin", 1_002_028_204, "a" * 64)]
    good = dict(source_chunks=SOURCE[0], source_rows=SOURCE[1], keys_match_file=True)
    assert source_problem(good) is None and source_problem({**good, "source_chunks": 124}) is not None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.bin"
        f.write_bytes(b"abc" * 100000)
        assert file_sha256(f, 0, 7919) == hashlib.sha256(b"abc" * 100000).hexdigest()
    assert diverged_limit(0.03, 1000, 1000) == t272.DIVERGED * 0.03 and diverged_limit(0.03, 1000, 500) == t272.DIVERGED * 0.06
    assert diverged_limit(0.03, 1000, 1000) == t272.DIVERGED * 0.03 and diverged_limit(0.03, 1000, 500) == t272.DIVERGED * 0.06
    assert VAR_RATIO == dict(AL=1.0, MX=0.891)
    assert 0.0741 < diverged_limit(0.030585253, 1_002_028_204, 735_425_000, VAR_RATIO["MX"]) < 0.0744 < 0.0996   # broken: 0.0996
    # the recipe check on a made-up record: this arm's files, each whole, in order, with the recorded sha256
    data = Path("/nonexistent/data")
    info = {"all": dict(file="slice_all.bin", rows=3 * RANGE + 7, sha256="a" * 64),
            "mx": dict(files=[dict(file="t/a.bin", rows=2 * RANGE + 3, sha256="1" * 64), dict(file="t/b.bin", rows=RANGE - 1, sha256="2" * 64)]),
            "dk": dict(files=[dict(file="w/c.bin", rows=2 * RANGE + 3, sha256="3" * 64), dict(file="w/e.bin", rows=RANGE - 1, sha256="4" * 64)])}
    val = dict(source=dict(sha256="v" * 64), lo=0, hi=200000)
    ctrl = dict(run_identity=dict(seed=20260622, out="c", psv_chunks="x", chunks=[], fused_ft=True, lr=6e-5,
                                  decoder_stamp=dict(sha256=t247.DECODER_SHA), val_psv_stamp=val, epochs=3),
                batch_size=1024, lr=6e-5, epochs=3, lr_schedule="wsd", lr_decay_frac=1.0, val_every_chunks=32,
                n_train=64 * RANGE, updates=2997696, planned_updates=2997696, history=[1, 2, 3], chunks=[])
    for arm, spec in NEW.items():
        kind = spec["kind"]
        rows = rows_of(info, kind)
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, kind) for lo, hi in ranges(n)]
        assert len(chunks) == 4
        ri = {**ctrl["run_identity"], "seed": SEEDS[spec["seed"]], "out": "m", "chunks": chunks,
              "psv_chunks": specs(data, info, kind)}
        ep = EPOCHS[kind]
        ri["epochs"] = ep
        mine = {**ctrl, "run_identity": ri, "chunks": chunks, "n_train": rows, "updates": kind_updates(info, kind),
                "planned_updates": kind_updates(info, kind), "epochs": ep, "history": list(range(ep))}
        assert check_base_h(mine, ctrl, arm, data, info) == [], (arm, check_base_h(mine, ctrl, arm, data, info))
        assert ri["psv_chunks"].split(",")[0] == f"/nonexistent/data/{files_of(info, kind)[0][0]}:0:{RANGE}"
        def bad(**kw):
            return check_base_h({**mine, **kw}, ctrl, arm, data, info)
        assert bad(run_identity={**ri, "lr": 1.0}) == ["lr"]
        assert bad(run_identity={**ri, "seed": 1}) == ["seed"]
        assert any("path keys" in x for x in bad(run_identity={**ri, "ft_state_half": True}))
        other = [dict(c, source=dict(c["source"], sha256="0" * 64)) if k == 1 else c for k, c in enumerate(chunks)]
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": other}, chunks=other))
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": chunks[:-1]}, chunks=chunks[:-1]))
        swapped = chunks[3:] + chunks[:3]                          # the second file first
        assert any("chunks" in x for x in bad(run_identity={**ri, "chunks": swapped}, chunks=swapped))
        dk_spec = ",".join(f"{data / f['file']}:{lo}:{hi}" for f in info["dk"]["files"] for lo, hi in ranges(f["rows"]))
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": dk_spec}))   # another kind's files, same ranges
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": specs(data, info, "AL")}))
        assert any("n_train" in x for x in bad(n_train=rows - 1))
        assert any("updates" in x for x in bad(updates=kind_updates(info, kind) - 1))
        assert any("updates" in x for x in bad(history=list(range(ep - 1))))
        assert any("epochs" in x for x in bad(epochs=ep + 1))
        assert any("epochs" in x for x in bad(run_identity={**ri, "epochs": 3}))
    # the leftover-job check: finished jobs of Tasks 272 and 287 (DONE_<nonce>) and an old finished job (DONE) are
    # not listed; a job with an open START_<nonce>.d and an old job without DONE are (r1 mid)
    with tempfile.TemporaryDirectory() as d:
        jobs = Path(d) / "jobs"
        for name, files, dirs in (("task287_fin_done", ["chunks.sh", "DONE_abc"], ["START_abc.d"]),
                                  ("task272_task295_fin_dl15b-e3-s1_answer", ["chunks.sh", "DONE_x1"], ["START_x1.d"]),   # Task 295's
                                  ("task272_task296_fin_x_answer", ["chunks.sh", "DONE_x2"], ["START_x2.d"]),
                                  ("task272_task297_fin_y_answer", ["chunks.sh", "DONE_x3"], ["START_x3.d"]),
                                  ("task283_open", ["chunks.sh", "DONE_a"], ["START_a.d", "START_b.d"]),
                                  ("task199_old_done", ["chunks.sh", "DONE"], []),
                                  ("task294_fin_done", ["chunks.sh", "DONE_n4"], ["START_n4.d"]),     # Task 294's (r1 mid 1)
                                  ("task294_open", ["chunks.sh"], ["START_n5.d"]),
                                  ("task199_old_open", ["chunks.sh"], [])):
            (jobs / name).mkdir(parents=True)
            for f in files:
                (jobs / name / f).write_text("", encoding="utf-8")
            for x in dirs:
                (jobs / name / x).mkdir()
        got = subprocess.run(["bash", "-c", job_left_sh(d)], capture_output=True, text=True, check=True).stdout.split()
        assert sorted(Path(x).name for x in got) == ["task199_old_open", "task283_open", "task294_open"], got
    # the code must not change during the run (stats r1 mid 2, r2 mid 1; code r2 mid): a scratch repository
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        def git(*a):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", *a], cwd=d,
                                  capture_output=True, text=True, check=True).stdout.strip()
        src = {"experiments/alphazero/t297_mix.py": "import os\nimport b_top\n",
               "experiments/alphazero/b_top.py": "def f():\n    import c_lazy\n    from d_from import x\n",
               "experiments/alphazero/c_lazy.py": "import json\n", "experiments/alphazero/d_from.py": "x = 1\n",
               "experiments/alphazero/t999_other.py": "import b_top\n", "experiments/alphazero/t297_run.sh": "true\n",
               "trainer/a.py": "1\n", "trainer/sub/k.py": "1\n", "src/main.rs": "1\n", "docs/c.md": "1\n",
               **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        assert imported_files(root / "experiments/alphazero", "t297_mix.py") == [
            "b_top.py", "c_lazy.py", "d_from.py", "t297_mix.py"]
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
    print("T297_SELFTEST_QUICK ok")


def selftest(data, repo):
    selftest_quick()
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 4 and all(n.startswith("task297_") for n in names)
    assert NEW["MX_s2"] == dict(seed="s2", kind="MX", base="task297_base_mix-bt-dk175-e4-s2", fin="task297_fin_mix-bt-dk175-e4-s2")
    assert SEEDS == t290.SEEDS == t295.SEEDS == dict(s1=20260622, s2=20272002) and t292.SEEDS == dict(s3=20289003, s4=20289004)
    assert (CTRL_BASE, CTRL_FIN) == ("task277_base_e3-fx-s1", "task277_fin_e3-fx-s1") == (t290.CTRL_BASE, t290.CTRL_FIN) \
        == (t295.CTRL_BASE, t295.CTRL_FIN)
    first_names = [v[k] for v in FIRST.values() for k in ("base", "fin")]
    assert len(set(names) | set(first_names)) == 32 and all(n.startswith(("task290_", "task292_", "task293_", "task295_")) for n in first_names)
    info, old = slice_info(data), t290.slice_info(data)
    assert {k: v for k, v in info.items() if k not in ("mx", "dk", "both")} == old
    assert info["dk"] == t295.slice_info(data)["dk"] and info["both"] == t293.slice_info(data)["both"]
    assert (RANGE, SOURCE) == (t290.RANGE, t290.SOURCE) == (t295.RANGE, t295.SOURCE)
    rows = {k: rows_of(info, k) for k in KINDS}
    assert rows == dict(AL=1_002_028_204, MX=735_425_000), rows
    assert info["scale"] == 600.0
    assert source_problem(info) is None, source_problem(info)
    assert updates_problem(info) is None, updates_problem(info)
    assert updates_of(info) == dict(AL=2935671, MX=2872792) and updates_of(info)["AL"] == t290.updates_of(old)["AL"]
    assert ref_updates(info) == dict(BT=t293.updates_of(t293.slice_info(data))["BT"], DK=t295.updates_of(t295.slice_info(data))["DK"]) \
        == dict(BT=2908360, DK=2865072)
    shas = [sha for k in KINDS for _, _, sha in files_of(info, k)]
    assert len(set(shas)) == 3
    assert data_paths(data, info, "AL") == [t290.data_path(data, old, "AL")]
    for kind in THIN:
        for pth, (_, n, _) in zip(data_paths(data, info, kind), files_of(info, kind)):
            assert pth.stat().st_size == n * 40 and pth.is_file()
    ctrl_b = [str(x) for x in t277.base_args(data, "FU_s1")]
    ctrl_f = [str(x) for x in t277.fin_args(data, "FU_s1")]
    h = t258.history(data, CTRL_BASE)
    assert h["updates"] == 2997696 == planned_updates(h["n_train"], 3) and h["epochs"] == 3 and len(h["history"]) == 3
    assert [(c["lo"], c["hi"]) for c in h["run_identity"]["chunks"]][:4] == ranges(4 * RANGE)
    for arm, spec in NEW.items():
        kind = spec["kind"]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        assert len(a) == len(ctrl_b) and a[-3:] == t277.FLAGS and f[-3:] == t277.FLAGS, arm
        assert "--ft-state-half" not in a + f and "--psv-max-abs-cp" not in a + f
        diff = {ctrl_b[i - 1] for i, (x, y) in enumerate(zip(ctrl_b, a)) if x != y}
        assert diff == {"--psv-chunks", "--epochs"} | ({"--seed"} if spec["seed"] != "s1" else set()), (arm, diff)
        assert a[a.index("--seed") + 1] == str(SEEDS[spec["seed"]])
        assert a[a.index("--epochs") + 1] == "4" and a.count("--epochs") == 1 and a[a.index("--scale-cp") + 1] == "600"
        sp = a[a.index("--psv-chunks") + 1].split(",")
        want = [(str(data / fl), lo, hi) for fl, n, _ in files_of(info, kind) for lo, hi in ranges(n)]
        assert [(x.rsplit(":", 2)[0], *(int(y) for y in x.rsplit(":", 2)[1:])) for x in sp] == want and len(sp) == 46
        fdiff = {ctrl_f[i - 1] for i, (x, y) in enumerate(zip(ctrl_f, f)) if x != y}
        assert len(f) == len(ctrl_f) and fdiff == {"--init-weights"} | ({"--seed"} if spec["seed"] != "s1" else set()), (arm, fdiff)
        # the same command as Task 295's DK arm of this seed but for the rows, the epochs and the names
        twin = "DK_" + spec["seed"]
        ta, tf = [str(x) for x in t295.base_args(data, twin)], [str(x) for x in t295.fin_args(data, twin)]
        assert {ta[k - 1] for k, (x, y) in enumerate(zip(ta, a)) if x != y} == {"--psv-chunks", "--epochs"} and len(ta) == len(a), arm
        assert {tf[k - 1] for k, (x, y) in enumerate(zip(tf, f)) if x != y} == {"--init-weights"}, arm
        assert f[f.index("--init-weights") + 1] == str(data / "models" / spec["base"] / "nnue_final.pt")
        n, ep = rows[kind], EPOCHS[kind]
        chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=m * 40)) for _, m, sha in files_of(info, kind) for lo, hi in ranges(m)]
        ri = {**h["run_identity"], "seed": SEEDS[spec["seed"]], "out": "x", "chunks": chunks, "epochs": ep,
              "psv_chunks": specs(data, info, kind)}
        mine = {**h, "run_identity": ri, "chunks": chunks, "n_train": n, "updates": kind_updates(info, kind),
                "planned_updates": kind_updates(info, kind), "epochs": ep, "history": [h["history"][0]] * ep}
        assert check_base_h(mine, h, arm, data, info) == [], check_base_h(mine, h, arm, data, info)
        assert check_base_h({**mine, "run_identity": {**ri, "lr": 1.0}}, h, arm, data, info) == ["lr"]
        assert any("n_train" in x for x in check_base_h({**mine, "n_train": h["n_train"]}, h, arm, data, info))
    # the description's arms are their tasks' recipes on their own rows (as decide checks them)
    for arm in FIRST:
        FIRST_MOD[arm].check_base(data, arm)
        FIRST_MOD[arm].check_finish(data, arm)
    lists = {r_: chunks_of(r_) for r_ in NEW}
    every = {**lists, **{r_: FIRST_MOD[r_].chunks_of(r_) for r_ in FIRST}}
    assert len(every) == 16 and len({t.name for cl in every.values() for _, t in cl}) == 16 * t272.N_CHUNKS
    assert all(t.name.startswith(FIRST_MOD[r_].PREFIX) and FIRST[r_]["fin"] in t.name for r_ in FIRST for _, t in every[r_])
    assert {FIRST_MOD[r_].PREFIX for r_ in FIRST} == {"t290_", "t292_", "t293_", "t295_"}
    assert all(t.name.startswith(PREFIX) and NEW[r_]["fin"] in t.name for r_ in lists for _, t in lists[r_])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    assert sorted(n for n, _ in JOBS.values()) == ["461_t297_MX_s1.sh", "462_t297_MX_s2.sh", "463_t297_decide.sh"]
    assert all(c == (f"games {a}",) for a, (_, c) in JOBS.items() if a != "decide") and JOBS["decide"][1] == ("decide",)
    print("T297_SELFTEST ok")

def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd == "train" and arg not in NEW) or (cmd == "games" and arg not in NEW) or (cmd == "enqueue" and arg not in JOBS):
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
