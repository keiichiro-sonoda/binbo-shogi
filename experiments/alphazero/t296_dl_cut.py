#!/usr/bin/env python3
"""Task 296: bases on Task 295's DK rows (two files of the public DL Suisho 15b data, the scores divided by 1.75)
with the rows whose raw DL score is above 3000 in absolute value removed (CK), against the same rows with as many
rows removed at random (RK); two seeds each, the same rows count and epochs, read on the same openings as Tasks 290,
292 and 295 (reports/task296_dl_cut.md).

    CK_s1, CK_s2   work/task296/ck/*_k175_cut3000.bin   (687,201,352 rows), 4 epochs
    RK_s1, RK_s2   work/task296/rk/*_k175_rnd.bin       (687,201,352 rows), 4 epochs
                   (experiments/teacher_dl/make_cut.py; per file, RK removes exactly as many rows as CK)

The arms are trained with the recipe of Tasks 290 / 293 / 295 (Task 277's FU_s1 base and finish); only the rows and
the epochs differ. The verdict (report section 3) is c = mean(CK) - mean(RK) on the four arms' common pairs;
the description, on its own common pairs, puts the four against AL's and DD's four (Tasks 290, 292) and Task 295's DK
(two seeds; three epochs of all 977,929,962 rows: not the same updates). This file is a copy of t295_teacher_dl.py
with the kinds, the data record, the names, the queue jobs, the loss guard's factor and the reading changed (the
recipe checks, the code watch, the Xeon step and the queue step are that file's; DF is gone).

    python t296_dl_cut.py start           record the commit and the data files' stamps (the run script, once)
    python t296_dl_cut.py train <arm>     the base, its finish and the exports (GPU)
    python t296_dl_cut.py enqueue <arm>   one Xeon queue job: that arm's games
    python t296_dl_cut.py enqueue decide  the queue job of the reading
    python t296_dl_cut.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t296_dl_cut.py decide          (queue job) logs/task296_results.json, written once
    python t296_dl_cut.py selftest        names, arguments, the reading on made-up numbers (no GPU, no network)
    python t296_dl_cut.py selftest --quick   the parts that need no data directory (the push-time regression list)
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
import t295_teacher_dl as t295  # noqa: E402

TAG = "task296"
WORK = "work/task296"
PREFIX = "t296_"
SEEDS = {"s1": 20260622, "s2": 20272002}                    # Task 290's s1, s2 (other kinds, so no arm name is shared)
KINDS = {"AL": ("all", "slice-all"), "CK": ("ck", "dl15b-k175-cut3000"), "RK": ("rk", "dl15b-k175-rnd")}   # info key,
                                                            # name. AL is here for the loss guard; it is not trained
EPOCHS = {"AL": 3, "CK": 4, "RK": 4}                        # CK and RK: the same rows count and epochs (report section 3)
THIN = ("CK", "RK")                                         # the kinds trained here
NEW = {f"{k}_{s}": dict(seed=s, kind=k, base=f"{TAG}_base_{n}-e{EPOCHS[k]}-{s}", fin=f"{TAG}_fin_{n}-e{EPOCHS[k]}-{s}")
       for k, (_, n) in KINDS.items() if k in THIN for s in SEEDS}
ORDER = ["CK_s1", "RK_s1", "CK_s2", "RK_s2"]                # the training order (run script): the kinds alternate
CTRL_BASE, CTRL_FIN = t277.NEW["FU_s1"]["base"], t277.NEW["FU_s1"]["fin"]    # the recipe every arm is checked against
FIRST = {**{a: t290.NEW[a] for a in ("AL_s1", "AL_s2", "DD_s1", "DD_s2")},
         **{a: t292.NEW[a] for a in ("AL_s3", "AL_s4", "DD_s3", "DD_s4")},
         **{a: t295.NEW[a] for a in ("DK_s1", "DK_s2")}}   # the ten arms of the description, all played before these
FIRST_MOD = {**{a: t290 for a in ("AL_s1", "AL_s2", "DD_s1", "DD_s2")}, **{a: t292 for a in ("AL_s3", "AL_s4", "DD_s3", "DD_s4")},
             "DK_s1": t295, "DK_s2": t295}
SLICE = t290.SLICE           # Task 290's data files (work/task290/slice): finish.json, slice_all.bin (AL's rows)
CUTREC = f"{WORK}/cut.json"  # make_cut.py's record of the CK and RK files
CUT_LINE, CUT_SEED = 3000, 20261124   # make_cut.py's LINE and SEED (report section 1)
CUT_ROWS = (343_605_102, 343_596_250)   # rows kept per file (both kinds), from Task 295's score histograms
SOURCE = (125, 7_992_906_415)  # the public data the slice is cut from: files, rows (reports/dedup_count_2026-11-22.md)
RANGE = 15_987_500           # rows per range, as the control's (a quarter of a public chunk); the last one of a file is shorter
VAR_RATIO = {"AL": 1.0, "CK": 0.65, "RK": 1.027}     # the loss guard's extra factor. RK: the variance of the target win
                                                    # rate over AL's (Task 295's DK). CK: 0.65, not its measured 0.590
                                                    # (report section 4, stats r1 mid 3: the rows-count factor and the
                                                    # variance both count the removed, nearly lossless rows)
CUT_LINE_ELO = 10.0          # report section 3: c = mean(CK, 2 seeds) - mean(RK, 2 seeds) at or above -> CUT_BETTER,
                             # at or below -CUT_LINE_ELO -> CUT_WORSE, between -> CUT_EVEN
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"       # the commit the run started at and its watched files' sha256 (written once)
STAMPS = f"{WORK}/data_stamp.json"      # the data files' size and mtime at the start (written once)
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")   # the export's gate script and the environment it reads again
EPS_ELO = 1e-9                          # a value this close to the line is the line itself (as Task 289)
BOOT, BOOT_SEED = 10000, 20901122
RESULT = "task296_results.json"
AFTER = "task295_results.json"   # Task 295's reading (queue job 455): this task's games wait for it (existence only;
                                 # nothing is read), so that they run after Task 295's on the Xeon
GAME_ORDER = ["CK_s1", "RK_s1", "CK_s2", "RK_s2"]   # the queue jobs, in the order they are queued
JOBS = {**{arm: (f"{456 + i}_t296_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(GAME_ORDER)},
        "decide": ("460_t296_decide.sh", ("decide",))}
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
    files = [f"experiments/alphazero/{n}" for n in imported_files(here, "t296_dl_cut.py")]
    files.append("experiments/alphazero/t296_run.sh")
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
        raise SystemExit(f"T296: {f} does not look like Task 290's start record ({len(common)} common files)")
    bad = first_diff(files, first["files"])
    if bad:
        raise SystemExit(f"T296_CODE_NOT_FIRST the code is not what Task 290 started with ({first['head'][:7]}): "
                         f"{bad[:5]} ({len(bad)})")
    return first["head"], len(common)


def check_code(repo, data):
    """Every arm is trained by a new Python process over about eight hours and the games and the reading run
    hours later from the queue: stop if the code they depend on is not, byte for byte, what the run started with
    (reviewer-stats, 1st round: a change in between would reach only the later arms, and the comparison side is
    trained last). Restoring the start's content lets the run go on (report section 6)."""
    f = data / START
    if not f.exists():
        raise SystemExit(f"T296: {f} is missing (t296_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    changed = code_changed(repo, start["files"])
    if changed:
        raise SystemExit(f"T296_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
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
        raise SystemExit(f"T296: watched code is not committed:\n{dirty}")
    odd = not_head(repo, files)
    if odd:
        raise SystemExit(f"T296: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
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
    print(f"T296_SAME_AS_FIRST {n} files as at Task 290's start ({first_head[:7]})", flush=True)
    print(f"T296_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)




# ---------------------------------------------------------------- data and arguments
def cut_names(dl_file):
    """make_cut.py's output paths (CK, RK) of a downloaded file (checked in the DL files' order)."""
    n = Path(dl_file).name
    return (f"{WORK}/ck/{n.replace('.bin', f'_k175_cut{CUT_LINE}.bin')}", f"{WORK}/rk/{n.replace('.bin', '_k175_rnd.bin')}")


def cut_info(rec, dk_rec):
    """make_cut.py's record: the CK and RK files were made from Task 295's DL and DK files (dk_rec: Task 295's
    dl.json, itself checked by t295.dl_info) with CUT_LINE and CUT_SEED; each file keeps CUT_ROWS rows, the same for
    CK and RK, in the DL files' order; every sha256 is distinct."""
    t = t295.dl_info(dk_rec)
    dl, dk = t["dl"]["files"], t["dk"]["files"]
    ck, rk = rec.get("ck") or [], rec.get("rk") or []
    want_names = [cut_names(x["file"]) for x in dl]
    ok = (rec.get("line") == CUT_LINE and rec.get("seed") == CUT_SEED and rec.get("k") == t295.DL_K
          and rec.get("mate_cp") == t295.DL_MATE and rec.get("from_dl") == [x["sha256"] for x in dl]
          and rec.get("from_dk") == [x["sha256"] for x in dk] and len(ck) == len(rk) == len(dl) == len(CUT_ROWS)
          and all(sorted(f) == ["file", "rows", "sha256"] for f in ck + rk)
          and [(c["file"], r["file"]) for c, r in zip(ck, rk)] == want_names
          and [f["rows"] for f in ck] == [f["rows"] for f in rk] == list(CUT_ROWS)
          and len({f["sha256"] for f in ck + rk + dl + dk}) == 2 * len(ck) + 2 * len(dl))
    if not ok:
        raise SystemExit(f"T296: {CUTREC} is not make_cut.py's record of Task 295's files (line={CUT_LINE}, seed={CUT_SEED})")
    return dict(ck=dict(files=[dict(f) for f in ck]), rk=dict(files=[dict(f) for f in rk]))


def slice_info(data):
    """finish.json (Task 290's slice; AL's file under "all") with this task's files under "ck" and "rk"."""
    fin = json.loads((data / SLICE / "finish.json").read_text(encoding="utf-8"))
    rec = json.loads((data / CUTREC).read_text(encoding="utf-8"))
    return {**fin, **cut_info(rec, json.loads((data / t295.DLREC).read_text(encoding="utf-8")))}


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


def updates_problem(info):
    """Report section 3: CK and RK have the same rows in each file and the same epochs, so the same updates."""
    u = updates_of(info)
    same = [r for _, r, _ in files_of(info, "CK")] == [r for _, r, _ in files_of(info, "RK")] and EPOCHS["CK"] == EPOCHS["RK"]
    return None if same and u["CK"] == u["RK"] else f"CK and RK are not the same rows / epochs / updates: {u}"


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
    """Once, before the first arm: the slice is of the whole public data, every data file (AL's and the four of this
    task) is the recorded one (row counts and sha256; reading them takes about fifteen minutes), and their size and
    mtime are written down for the later checks."""
    info = slice_info(data)
    why = source_problem(info) or updates_problem(info)
    if why:
        raise SystemExit(f"T296: {why}")
    now = stamp_now(data, info)
    for kind in KINDS:
        for f, rows, _ in files_of(info, kind):
            if now[f]["size"] != rows * 40:
                raise SystemExit(f"T296: {f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        for kind in KINDS:
            for f, _, sha in files_of(info, kind):
                got = file_sha256(data / f)
                if got != sha:
                    raise SystemExit(f"T296: {f} is not the recorded file (sha256 {got[:12]})")
                print(f"T296_DATA_SHA {f} ok", flush=True)
        if stamp_now(data, info) != now:
            raise SystemExit("T296: a data file changed while it was being read")
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T296: data files are not the start's: {bad}")
    print(f"T296_DATA rows {dict((k, rows_of(info, k)) for k in KINDS)}", flush=True)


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
def as_t296():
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
    print(f"T296_DIVERGENCE_CHECK {arm} first={h:.6f} ctrl_first={ref:.6f} limit={limit:.6f} -> "
          f"{'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T296: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T296_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 4)")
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
        print(f"T296_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T296_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t296():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T296_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t296():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T296_TRAIN_DONE {arm}", flush=True)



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
    job_left_sh as the leftover-job check. Call inside as_t296()."""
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
        raise SystemExit("T296: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T296: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T296_ARM_ALREADY_DONE {tag}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)   # they would override the engine's options at isready (Task 295 r3 mid)
    if left:
        raise SystemExit(f"T296_OPTION_FILES on the Xeon: {left}")
    print(f"T296_NO_OPTION_FILES {tag}", flush=True)
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T296: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T296_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, tag)
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T296_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T296_ARM_DONE {tag}", flush=True)





def chunks_of(role):
    with as_t296():
        return t272.check_pairs(NEW[role]["fin"])[0]


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    check_code(repo, data)
    if not (logs / AFTER).exists():
        raise SystemExit(f"T296_WAIT_T295 {AFTER} is not there yet: queue this arm's games again after Task 295's reading")
    fin = NEW[arm]["fin"]
    with as_t296():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T296_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)  # remote job task272_<fin>_answer; <fin> starts with task296_
    print(f"T296_GAMES_DONE {arm}", flush=True)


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


def reading_from(p, b, val):
    """The verdict (report section 3). p: each arm's Elo against the anchors, the four arms CK_s1, CK_s2, RK_s1,
    RK_s2 only, on their own common pairs; b: its bootstrap draws (the same opening pairs for every arm); val: {arm:
    the base's per-epoch validation losses} (description only). c = mean(CK) - mean(RK): CUT_BETTER if c >= +10,
    CUT_WORSE if c <= -10, CUT_EVEN between. A value within EPS_ELO of a line is on it (and passes it)."""
    if sorted(p) != sorted(NEW):
        raise SystemExit(f"T296: the verdict is read on this task's four arms only, not {sorted(p)}")
    side = {k: _side(p, b, [f"{k}_{x}" for x in SEEDS]) for k in THIN}
    c, cv = _diff(side["CK"], side["RK"])
    cut = ("CUT_BETTER" if cv >= CUT_LINE_ELO - EPS_ELO else "CUT_WORSE" if cv <= -CUT_LINE_ELO + EPS_ELO else "CUT_EVEN")
    read = dict(cut=cut, c=c, means={k: round(v[0], 2) for k, v in side.items()},
                per_seed={s: round(float(p[f"CK_{s}"]) - float(p[f"RK_{s}"]), 2) for s in SEEDS})
    return dict(elo={k: round(float(v), 2) for k, v in p.items()}, val={k: list(v) for k, v in val.items()}, read=read)


def desc_reading(p, b):
    """The description (report section 3), apart from the verdict: the fourteen arms (this task's four, AL's and DD's
    four, Task 295's DK two) on their own common pairs. CK's and RK's means against DD's (the current data
    de-duplicated), AL's (all its rows) and Task 295's DK (all 977,929,962 rows, 3 epochs: about 7% more updates
    than CK / RK's), and c again on these pairs. Nothing here is a verdict."""
    if sorted(p) != sorted(set(NEW) | set(FIRST)):
        raise SystemExit(f"T296: the description is of the fourteen arms, not {sorted(p)}")
    side = {"AL": _side(p, b, [f"AL_s{n}" for n in (1, 2, 3, 4)]), "DD": _side(p, b, [f"DD_s{n}" for n in (1, 2, 3, 4)]),
            "DK": _side(p, b, ["DK_s1", "DK_s2"])}
    side.update({k: _side(p, b, [f"{k}_{x}" for x in SEEDS]) for k in THIN})
    out = {f"{k}_vs_{o}": _diff(side[k], side[o])[0] for k in THIN for o in ("DD", "AL", "DK")}
    return dict(**out, c=_diff(side["CK"], side["RK"])[0], means={k: round(v[0], 2) for k, v in side.items()},
                per_seed={s: round(float(p[f"CK_{s}"]) - float(p[f"RK_{s}"]), 2) for s in SEEDS},   # gpt-6.2-sol r1 low
                elo={k: round(float(v), 2) for k, v in p.items()})


def announce(res):
    """The queue log's line: that the reading was written, nothing of what it says (the verdict and the description
    are in the results file only, which is opened after the post-run check)."""
    return f"T296_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"

def load_scores(roles, first):
    """The pair scores of this task's arms (roles) and the description's ten (first), on the pairs every arm has."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    arms.update({r: FIRST_MOD[r].chunks_of(r) for r in first})
    if len(arms) != len(roles) + len(first):
        raise SystemExit("T296: an arm name is in both tasks")
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        raise SystemExit(f"T296: the arms' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T296_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T296: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())




def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        for name in (t290.RESULT, t292.RESULT, AFTER):   # their readings exist (existence only; nothing is read)
            if not (logs / name).exists():
                raise SystemExit(f"T296_FIRST_NOT_READ {name} is not there yet; queue the reading again later")
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T296: data files are not the start's: {changed}")
        roles = sorted(NEW)
        for arm in roles:                       # every arm is still the recipe on its own rows
            check_base(data, arm)
            check_finish(data, arm)
        first = sorted(FIRST)
        for arm in first:                       # ... and so are the description's ten (their files, by sha256)
            FIRST_MOD[arm].check_base(data, arm)
            FIRST_MOD[arm].check_finish(data, arm)
        sc, m = load_scores(roles, [])                           # the verdict: the four arms on their common pairs
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        sc_d, m_d = load_scores(roles, first)                    # the description: fourteen, on their own common pairs
        idx_d = np.random.default_rng(BOOT_SEED).integers(0, m_d, size=(BOOT, m_d))
        val = {a: val_losses(data, NEW[a]["base"]) for a in roles}
        val.update({a: val_losses(data, FIRST[a]["base"]) for a in first})
        info = slice_info(data)
        res = dict(task=TAG, arms_played={**{r: FIRST[r]["fin"] for r in first}, **{r: NEW[r]["fin"] for r in roles}},
                   pairs=m, dropped=t272.N_PAIRS - m, desc_pairs=m_d, desc_dropped=t272.N_PAIRS - m_d, boot=BOOT,
                   boot_seed=BOOT_SEED, cut_line_elo=CUT_LINE_ELO, start_head=start, eps_elo=EPS_ELO,
                   seeds=dict(new=SEEDS, others={**t290.SEEDS, **t292.SEEDS}),
                   rows={k: rows_of(info, k) for k in KINDS}, epochs=EPOCHS, updates=updates_of(info),
                   cut=dict(line=CUT_LINE, seed=CUT_SEED, k=t295.DL_K),
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), val), desc=desc_reading(*t257.g.t244.arm_boot(sc_d, idx_d)),
                   at=time.strftime("%F %T"),
                   note="The verdict: CK (Task 295's DK rows without the rows whose raw DL score is above 3000 in "
                        "absolute value, the mate values among them; on the current data's scale the line is about "
                        "1760) against RK (as many rows removed at random), seeds s1, s2 each, the same rows count "
                        "and 4 epochs, on the four arms' common pairs. c = mean(CK) - mean(RK); CUT_BETTER: c >= +10; "
                        "CUT_WORSE: c <= -10. The range is the games' only (with the training noise c has SD about "
                        "7.8). desc: the fourteen arms on their own pairs; DK (Task 295, 3 epochs of all the rows) "
                        "has about 7% more updates than CK and RK, AL and DD are the current data's.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)

def enqueue(data, key):
    """The queue job of one arm's games, or of the reading. Left alone if pending, running or done with rc 0; a
    failed record is moved aside and the job is queued again (as t277.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T296_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T296_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T296_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T296: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t296_dl_cut.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T296_ENQUEUED {job}", flush=True)




def selftest_quick():
    import inspect
    import tempfile
    import numpy as np
    # the verdict on made-up numbers (report section 3): CK's two seeds against RK's two
    def flat(p, d=None):
        r = reading_from(p, {k: np.full(200, v) for k, v in p.items()}, {k: [0.02, 0.016, 0.0155, 0.015] for k in p})
        return r["read"]
    p = {"CK_s1": 224.0, "CK_s2": 222.0, "RK_s1": 214.0, "RK_s2": 212.0}
    r = flat(p)
    assert r == dict(cut="CUT_BETTER", c=dict(v=10.0, lo=10.0, hi=10.0), means=dict(CK=223.0, RK=213.0),
                     per_seed=dict(s1=10.0, s2=10.0)), r
    assert flat({**p, "CK_s2": 222.0 - 0.0003})["cut"] == "CUT_EVEN"            # 9.99985: prints 10.0, below the line
    assert flat({**p, "RK_s1": 214.0 - 1e-13})["cut"] == "CUT_BETTER"          # a hair off by rounding: on the line
    assert flat({**p, "CK_s1": 204.0, "CK_s2": 202.0})["cut"] == "CUT_WORSE"     # -10 exactly
    assert flat({**p, "CK_s1": 204.0, "CK_s2": 202.0 + 0.0003})["cut"] == "CUT_EVEN"
    assert flat({**p, "CK_s1": 213.0, "CK_s2": 213.0})["c"]["v"] == 0.0
    assert flat({**p, "CK_s1": 244.0, "CK_s2": 182.0})["cut"] == "CUT_EVEN"      # the mean decides, not one seed
    r = flat({"CK_s2": 222.0, "RK_s2": 212.0, "RK_s1": 214.0, "CK_s1": 224.0})  # another order: the same
    assert r["c"]["v"] == 10.0 and r["cut"] == "CUT_BETTER"
    for wrong in ({**p, "DD_s1": 1.0}, {k: v for k, v in p.items() if k != "RK_s2"}):
        try:                                                    # the verdict is of the four arms, nothing else
            reading_from(wrong, {k: np.full(5, v) for k, v in wrong.items()}, {})
            raise AssertionError("reading_from read other arms")
        except SystemExit as e:
            assert "T296" in str(e)
    # the description: fourteen arms, against DD, AL and Task 295's DK
    q = {**p, "AL_s1": 190.0, "AL_s2": 192.0, "AL_s3": 194.0, "AL_s4": 196.0, "DD_s1": 210.0, "DD_s2": 212.0,
         "DD_s3": 214.0, "DD_s4": 216.0, "DK_s1": 218.0, "DK_s2": 216.0}
    dsc = desc_reading(q, {k: np.full(100, v) for k, v in q.items()})
    assert dsc["means"] == dict(AL=193.0, DD=213.0, DK=217.0, CK=223.0, RK=213.0), dsc["means"]
    assert (dsc["CK_vs_DD"]["v"], dsc["RK_vs_DD"]["v"], dsc["CK_vs_AL"]["v"], dsc["RK_vs_DK"]["v"], dsc["c"]["v"]) == \
        (10.0, 0.0, 30.0, -4.0, 10.0)
    assert sorted(dsc) == sorted([f"{k}_vs_{o}" for k in THIN for o in ("DD", "AL", "DK")] + ["c", "means", "per_seed", "elo"])
    assert dsc["per_seed"] == dict(s1=10.0, s2=10.0)
    try:
        desc_reading(p, {k: np.full(5, v) for k, v in p.items()})
        raise AssertionError("desc_reading read four arms")
    except SystemExit as e:
        assert "T296" in str(e)
    # the ranges come from the draws, both sides on the same draws
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 3, 500) for k, v in q.items()}
    r = reading_from(p, {k: b[k] for k in p}, {})
    want = np.percentile((b["CK_s1"] + b["CK_s2"]) / 2 - (b["RK_s1"] + b["RK_s2"]) / 2, [2.5, 97.5])
    assert abs(r["read"]["c"]["lo"] - float(want[0])) < 0.006 and abs(r["read"]["c"]["hi"] - float(want[1])) < 0.006
    dsc = desc_reading(q, b)
    want = np.percentile((b["RK_s1"] + b["RK_s2"]) / 2 - (b["DK_s1"] + b["DK_s2"]) / 2, [2.5, 97.5])
    assert abs(dsc["RK_vs_DK"]["lo"] - float(want[0])) < 0.006 and abs(dsc["RK_vs_DK"]["hi"] - float(want[1])) < 0.006
    assert CUT_LINE_ELO == 10.0 and (CUT_LINE, CUT_SEED) == (3000, 20261124) and SLICE == "work/task290/slice"
    assert sorted(FIRST) == sorted([f"{k}_s{n}" for k in ("AL", "DD") for n in (1, 2, 3, 4)] + ["DK_s1", "DK_s2"])
    assert not set(FIRST) & set(NEW) and all(FIRST_MOD[a].NEW[a] is FIRST[a] for a in FIRST) and sorted(FIRST_MOD) == sorted(FIRST)
    assert [FIRST_MOD[a] for a in sorted(FIRST)] == [t290, t290, t292, t292, t290, t290, t292, t292, t295, t295]
    assert sorted(NEW) == sorted(ORDER) == sorted(GAME_ORDER) == ["CK_s1", "CK_s2", "RK_s1", "RK_s2"] and THIN == ("CK", "RK")
    assert EPOCHS == dict(AL=3, CK=4, RK=4) and sum(CUT_ROWS) == 687_201_352
    # make_cut.py's record must be of Task 295's files, with this line and seed
    dl = [dict(file=f, rows=r_, sha256=h) for f, (r_, h) in t295.DL_SOURCES.items()]
    dk = [dict(file=t295.dk_name(x["file"]), rows=x["rows"], sha256=str(i) * 64) for i, x in enumerate(dl, 1)]
    dkrec = dict(dl=dict(files=dl), dk=dict(files=dk, k=1.75, mate_cp=30000, rule="r", from_sha256=[x["sha256"] for x in dl]), at="t")
    ck = [dict(file=cut_names(x["file"])[0], rows=n, sha256=c * 64) for x, n, c in zip(dl, CUT_ROWS, "ab")]
    rk = [dict(file=cut_names(x["file"])[1], rows=n, sha256=c * 64) for x, n, c in zip(dl, CUT_ROWS, "ce")]
    assert ck[0]["file"] == "work/task296/ck/dlsuisho_unique_001_k175_cut3000.bin" and rk[1]["file"] == "work/task296/rk/dlsuisho_unique_002_k175_rnd.bin"
    rec = dict(ck=ck, rk=rk, line=3000, seed=20261124, k=1.75, mate_cp=30000, from_dl=[x["sha256"] for x in dl],
               from_dk=[x["sha256"] for x in dk], rule="r", at="t")
    assert cut_info(rec, dkrec) == dict(ck=dict(files=ck), rk=dict(files=rk))
    for wrong in ({**rec, "line": 2000}, {**rec, "seed": 1}, {**rec, "k": 1.5}, {**rec, "ck": ck[::-1]},
                  {**rec, "rk": [rk[0], {**rk[1], "rows": 5}]}, {**rec, "ck": rk, "rk": ck},
                  {**rec, "from_dk": [x["sha256"] for x in dl]}, {**rec, "rk": [rk[0], {**rk[1], "sha256": ck[1]["sha256"]}]},
                  {**rec, "ck": ck[:1]}, {**rec, "rk": [{**rk[0], "extra": 1}, rk[1]]}):
        try:
            cut_info(wrong, dkrec)
            raise AssertionError("cut_info passed a record of other files or another rule")
        except SystemExit as e:
            assert "T296" in str(e)
    try:                                                         # Task 295's own record is checked too
        cut_info(rec, {**dkrec, "dk": {**dkrec["dk"], "k": 1.5}})
        raise AssertionError("cut_info passed another DK record")
    except SystemExit as e:
        assert "T295" in str(e)
    # the code of this task's arms is the code of Task 290's: a trainer file changed since then stops the start
    mine = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t296_dl_cut.py": "3", "scripts/env.sh": "4"}
    first = {"trainer/a.py": "1", "src/m.rs": "2", "experiments/alphazero/t290_run.sh": "5", "scripts/env.sh": "4"}
    assert first_diff(mine, first) == [] and first_diff({**mine, "trainer/a.py": "9"}, first) == ["trainer/a.py"]
    assert first_diff({**mine, "scripts/env.sh": "0", "src/m.rs": "0"}, first) == ["scripts/env.sh", "src/m.rs"]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / t290.START).parent.mkdir(parents=True)
        files = {**{f"trainer/t{i}.py": "x" for i in range(40)}, **{f"src/s{i}.rs": "y" for i in range(20)}}
        (Path(d) / t290.START).write_text(json.dumps(dict(head="abcdef0123", files=files)), encoding="utf-8")
        assert check_first(Path(d), {**files, "experiments/alphazero/t296_run.sh": "z"}) == ("abcdef0123", 60)
        for wrong in ({**files, "trainer/t3.py": "changed"}, {"trainer/t1.py": "x"}):
            try:
                check_first(Path(d), wrong)
                raise AssertionError("check_first passed a different or unrelated set of files")
            except SystemExit as e:
                assert "T296" in str(e)
    body = inspect.getsource(mark_start)                           # the first-run check comes before the record is written
    assert 0 < body.index("check_first(data, now)") < body.index("os.link(tmp, f)")
    body = inspect.getsource(mark_start)                           # the first-run check comes before the record is written
    assert 0 < body.index("check_first(data, now)") < body.index("os.link(tmp, f)")
    # the queue log's line carries nothing of the reading
    line = announce(dict(pairs=2400, dropped=0, read=r["read"]))
    assert line == "T296_RESULT written to task296_results.json pairs=2400 dropped=0", line
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and "print(announce(res), flush=True)" in body
    body = inspect.getsource(decide)                               # the verdict's pairs come from the four arms only
    assert "load_scores(roles, [])" in body and "reading_from(*t257.g.t244.arm_boot(sc, idx), val)" in body
    assert "desc_reading(*t257.g.t244.arm_boot(sc_d, idx_d))" in body and body.index("load_scores(roles, [])") < body.index("sc_d")
    body = inspect.getsource(games)                                # Task 295's reading first, before any Xeon work
    assert AFTER == "task295_results.json" and 0 < body.index("(logs / AFTER).exists()") < body.index("xeon(fin")
    assert "read_text" not in body and "open(" not in body
    # rows -> ranges -> the trainer's planned updates (the control: 64 ranges of RANGE rows, 2,997,696 updates)
    assert ranges(2 * RANGE + 5) == [(0, RANGE), (RANGE, 2 * RANGE), (2 * RANGE, 2 * RANGE + 5)]
    assert len(ranges(64 * RANGE)) == 64 and planned_updates(64 * RANGE, 3) == 2997696
    assert planned_updates(2 * RANGE + 5, 3) == 3 * (2 * 15613 + 1) and planned_updates(1024, 5) == 5
    # each file is cut on its own; CK and RK must have the same rows per file (and the same epochs)
    info = {"all": dict(file="slice_all.bin", rows=1_002_028_204, sha256="a" * 64),
            "ck": dict(files=[dict(file="d/a.bin", rows=CUT_ROWS[0], sha256="1" * 64), dict(file="d/b.bin", rows=CUT_ROWS[1], sha256="2" * 64)]),
            "rk": dict(files=[dict(file="d/c.bin", rows=CUT_ROWS[0], sha256="3" * 64), dict(file="d/e.bin", rows=CUT_ROWS[1], sha256="4" * 64)])}
    assert updates_of(info) == dict(AL=2935671, CK=2684420, RK=2684420), updates_of(info)
    assert updates_problem(info) is None and rows_of(info, "CK") == 687_201_352 and len(specs(Path("/x"), info, "CK").split(",")) == 44
    swapped = {**info, "rk": dict(files=info["rk"]["files"][::-1])}       # the same total, not the same per file
    assert rows_of(swapped, "RK") == rows_of(info, "CK") and updates_problem(swapped) is not None
    assert updates_problem({**info, "rk": dict(files=[info["rk"]["files"][0], {**info["rk"]["files"][1], "rows": CUT_ROWS[1] - 1}])}) is not None
    assert files_of(info, "AL") == [(f"{SLICE}/slice_all.bin", 1_002_028_204, "a" * 64)]
    good = dict(source_chunks=SOURCE[0], source_rows=SOURCE[1], keys_match_file=True)
    assert source_problem(good) is None and source_problem({**good, "source_chunks": 124}) is not None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.bin"
        f.write_bytes(b"abc" * 100000)
        assert file_sha256(f, 0, 7919) == hashlib.sha256(b"abc" * 100000).hexdigest()
    assert diverged_limit(0.03, 1000, 1000) == t272.DIVERGED * 0.03 and diverged_limit(0.03, 1000, 500) == t272.DIVERGED * 0.06
    assert diverged_limit(0.03, 1000, 1000) == t272.DIVERGED * 0.03 and diverged_limit(0.03, 1000, 500) == t272.DIVERGED * 0.06
    assert VAR_RATIO == dict(AL=1.0, CK=0.65, RK=1.027) and VAR_RATIO["RK"] == t295.VAR_RATIO["DK"]
    assert 0.057 < diverged_limit(0.030585, 1_002_028_204, 687_201_352, VAR_RATIO["CK"]) < 0.0658   # stats r1 mid 3
    # the recipe check on a made-up record: this arm's files, each whole, in order, with the recorded sha256
    data = Path("/nonexistent/data")
    info = {"all": dict(file="slice_all.bin", rows=3 * RANGE + 7, sha256="a" * 64),
            "ck": dict(files=[dict(file="t/a.bin", rows=2 * RANGE + 3, sha256="1" * 64), dict(file="t/b.bin", rows=RANGE - 1, sha256="2" * 64)]),
            "rk": dict(files=[dict(file="w/c.bin", rows=2 * RANGE + 3, sha256="3" * 64), dict(file="w/e.bin", rows=RANGE - 1, sha256="4" * 64)])}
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
        other_kind = "RK" if kind == "CK" else "CK"
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": specs(data, info, other_kind)}))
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
        src = {"experiments/alphazero/t296_dl_cut.py": "import os\nimport b_top\n",
               "experiments/alphazero/b_top.py": "def f():\n    import c_lazy\n    from d_from import x\n",
               "experiments/alphazero/c_lazy.py": "import json\n", "experiments/alphazero/d_from.py": "x = 1\n",
               "experiments/alphazero/t999_other.py": "import b_top\n", "experiments/alphazero/t296_run.sh": "true\n",
               "trainer/a.py": "1\n", "trainer/sub/k.py": "1\n", "src/main.rs": "1\n", "docs/c.md": "1\n",
               **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        assert imported_files(root / "experiments/alphazero", "t296_dl_cut.py") == [
            "b_top.py", "c_lazy.py", "d_from.py", "t296_dl_cut.py"]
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
    print("T296_SELFTEST_QUICK ok")


def selftest(data, repo):
    selftest_quick()
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 8 and all(n.startswith("task296_") for n in names)
    assert NEW["RK_s2"] == dict(seed="s2", kind="RK", base="task296_base_dl15b-k175-rnd-e4-s2", fin="task296_fin_dl15b-k175-rnd-e4-s2")
    assert NEW["CK_s1"]["base"] == "task296_base_dl15b-k175-cut3000-e4-s1"
    assert SEEDS == t290.SEEDS == t295.SEEDS == dict(s1=20260622, s2=20272002) and t292.SEEDS == dict(s3=20289003, s4=20289004)
    assert (CTRL_BASE, CTRL_FIN) == ("task277_base_e3-fx-s1", "task277_fin_e3-fx-s1") == (t290.CTRL_BASE, t290.CTRL_FIN) \
        == (t295.CTRL_BASE, t295.CTRL_FIN)
    first_names = [v[k] for v in FIRST.values() for k in ("base", "fin")]
    assert len(set(names) | set(first_names)) == 28 and all(n.startswith(("task290_", "task292_", "task295_")) for n in first_names)
    info, old = slice_info(data), t290.slice_info(data)
    assert {k: v for k, v in info.items() if k not in ("ck", "rk")} == old
    assert (RANGE, SOURCE) == (t290.RANGE, t290.SOURCE) == (t295.RANGE, t295.SOURCE)
    rows = {k: rows_of(info, k) for k in KINDS}
    assert rows == dict(AL=1_002_028_204, CK=687_201_352, RK=687_201_352), rows
    assert info["scale"] == 600.0
    assert source_problem(info) is None, source_problem(info)
    assert updates_problem(info) is None, updates_problem(info)
    assert updates_of(info) == dict(AL=2935671, CK=2684420, RK=2684420) and updates_of(info)["AL"] == t290.updates_of(old)["AL"]
    shas = [sha for k in KINDS for _, _, sha in files_of(info, k)]
    assert len(set(shas)) == 5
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
        assert [(x.rsplit(":", 2)[0], *(int(y) for y in x.rsplit(":", 2)[1:])) for x in sp] == want and len(sp) == 44
        fdiff = {ctrl_f[i - 1] for i, (x, y) in enumerate(zip(ctrl_f, f)) if x != y}
        assert len(f) == len(ctrl_f) and fdiff == {"--init-weights"} | ({"--seed"} if spec["seed"] != "s1" else set()), (arm, fdiff)
        # the same command as Task 295's DK arm of this seed but for the rows, the epochs and the output names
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
    assert len(every) == 14 and len({t.name for cl in every.values() for _, t in cl}) == 14 * t272.N_CHUNKS
    assert all(t.name.startswith(FIRST_MOD[r_].PREFIX) and FIRST[r_]["fin"] in t.name for r_ in FIRST for _, t in every[r_])
    assert {FIRST_MOD[r_].PREFIX for r_ in FIRST} == {"t290_", "t292_", "t295_"}
    assert all(t.name.startswith(PREFIX) and NEW[r_]["fin"] in t.name for r_ in lists for _, t in lists[r_])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    assert sorted(n for n, _ in JOBS.values()) == ["456_t296_CK_s1.sh", "457_t296_RK_s1.sh", "458_t296_CK_s2.sh",
                                                   "459_t296_RK_s2.sh", "460_t296_decide.sh"]
    assert all(c == (f"games {a}",) for a, (_, c) in JOBS.items() if a != "decide") and JOBS["decide"][1] == ("decide",)
    print("T296_SELFTEST ok")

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
