#!/usr/bin/env python3
"""Task 328: the same rows, order, updates and finish as Task 311, the teacher's values only changed: DL Suisho 15b's
value / 1.75 (DK, retrained with today's trainer) against the mean of DL Suisho 15b and AobaZero 2025 / 1.75 (AV),
two seeds each; AobaZero alone / 1.75 (AZ) only if the plan says so (description only). reports/task328_teacher_avg.md
§12 is the pre-record.

    DK_s1, DK_s2   work/task328/data/dk.bin (experiments/teacher_aoba/make_t328.py; its sha256 is Task 311's DK)
    AV_s1, AV_s2   work/task328/data/av.bin (the same rows, rint(((d + a) / 2) / 1.75))
    AZ_s1, AZ_s2   work/task328/data/az.bin (only with the plan's az = 1)

Each arm is Task 311's arm (Task 295's DK arm of the same seed with --psv-chunks and --epochs 7 replaced; the checks
compare each arm's trainer records with that twin's). The games: Task 311's frame (Task 272's 48 chunks = 2,400
opening pairs: Task 247's f247fresh and Task 257's cf570 / cf571 sets, the anchors and nodes of Task 203b's
yardstick, the wide AVX2 build, the Xeon), and with the plan's pairs = 4800 48 more chunks on three fresh sets
(c328 / c329 / c330, std_frame.spaced_set) made by the same command builder (t219_wide.chunk_list, as Task 257's
cf570 / cf571), the anchors and nodes the same.

The plan (work/task328/plan.json, written once by `plan` before `start`; decided before
any training): pairs 2400 or 4800, az 0 or 1. The lines follow it (§12.7): SD = sqrt(4.58^2 + 6.31^2 x 2400 / pairs)
x sqrt(2 / seeds), L = round(1.2816 x SD, 1) (10.0 at 2,400 pairs, 8.2 at 4,800), the tanuki- line L / 2.

The verdict, on the four main arms' common pairs: g = mean(AV) - mean(DK), g_T and g_A the same on the tanuki- and the
AobaNNUE pairs alone (Elo against the anchors; ranges from the bootstrap over the opening pairs, the games only):
    g >= L and g_T >= L/2  AVG_BETTER        g <= -L and g_T <= -L/2  AVG_WORSE
    g >= L and g_T <  L/2  AVG_ANCHOR_ONLY   g <= -L and g_T >  -L/2  AVG_ANCHOR_ONLY
    otherwise              AVG_EVEN          (a value within EPS_ELO of a line is on it)
Descriptions only: per seed AV - DK, g_A - g_T, the reference upper ends g + 1.96 SD (and with Task 311's SD range end,
11.5), AZ - DK (with az = 1), DK - Task 311's DK on the first 48 chunks, and whether each DK net is Task
311's file (exports' sha256).

    python t328_teacher_avg.py plan --pairs 2400|4800 --az 0|1   once, before start (decided before the run)
    python t328_teacher_avg.py start           record the commit and the data files (the run script, once)
    python t328_teacher_avg.py train <arm>     the base, its finish and the exports (GPU)
    python t328_teacher_avg.py enqueue <arm>   one Xeon queue job: that arm's games (or `decide`)
    python t328_teacher_avg.py games <arm>     (queue job) the arm's 48 or 96 chunks on the Xeon
    python t328_teacher_avg.py decide          (queue job) logs/task328_results.json, written once
    python t328_teacher_avg.py selftest [--quick]

This file is a copy of t311_teacher_value.py with the kinds (DK, AV, AZ), the data record (make_t328.py's), the
names, the queue jobs, the plan (pairs, az), the extra chunks, the lines and the reading changed.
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

TAG = "task328"
WORK = "work/task328"
PREFIX = "t328_"
SEEDS = {"s1": 20260622, "s2": 20272002}                    # Task 311's (each arm's twin is Task 295's DK_<seed>)
KINDS_ALL = {"DK": "dl15b-own-k175-r0", "AV": "avg-dl15b-aoba25-k175-r0", "AZ": "aoba25-k175-r0"}
MAIN = ("DK", "AV")
EPOCHS = 7
NEW_ALL = {f"{k}_{s}": dict(seed=s, kind=k, twin=f"DK_{s}", base=f"{TAG}_base_{n}-e{EPOCHS}-{s}",
                            fin=f"{TAG}_fin_{n}-e{EPOCHS}-{s}") for k, n in KINDS_ALL.items() for s in SEEDS}
ORDER_ALL = ["DK_s1", "AV_s1", "AZ_s1", "DK_s2", "AV_s2", "AZ_s2"]   # the training order: kinds alternate
DATAREC = f"{WORK}/data.json"     # make_t328.py's record
PLAN = f"{WORK}/plan.json"
DK_SHA_T311 = "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426"
RANGE = t295.RANGE                # 15,987,500 rows per range, as the twins'

SD_TRAIN, SE_GAMES_2400, Z90 = 4.58, 6.31, 1.2816        # §12.7 (Task 311's games: SE 6.31 of g at 2,400 pairs)
SD_RANGE_END = 11.5               # Task 311's one-run SD range end (description only; §12.7 lists 7.8 -> SD and 11.5)
EPS_ELO = 1e-9
BOOT, BOOT_SEED = 10000, 20901328
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"
STAMPS = f"{WORK}/data_stamp.json"
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh")
RESULT = "task328_results.json"
JOBS = {**{arm: (f"{6280 + i}_t328_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(ORDER_ALL)},
        "decide": ("6289_t328_decide.sh", ("decide",))}   # sorted after the 5xx jobs (names compare as text)
PIN = "taskset -c 12-15 nice -n 19"
ANCHOR_NODES = dict(std_frame.ANCHORS_TASK203)            # tanuki 56k, aoba 20k (Task 311's frame)
SETS_EXTRA = {f"c{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20328000, 20329000, 20330000)}


# ---------------------------------------------------------------- the plan and the lines
def sd_of(pairs, seeds=len(SEEDS)):
    return math.sqrt(SD_TRAIN ** 2 + SE_GAMES_2400 ** 2 * 2400 / pairs) * math.sqrt(2 / seeds)


def line_of(pairs):
    return round(Z90 * sd_of(pairs), 1)


def check_plan(p):
    if not isinstance(p, dict) or p.get("pairs") not in (2400, 4800) or p.get("az") not in (0, 1):
        raise SystemExit(f"T328: {PLAN} is not a plan (pairs 2400 or 4800, az 0 or 1): {p}")
    return p


def read_plan(data):
    f = data / PLAN
    if not f.exists():
        raise SystemExit(f"T328_NO_PLAN {f}: write it first (`plan --pairs N --az 0|1`, decided before the run)")
    return check_plan(json.loads(f.read_text(encoding="utf-8")))


def write_plan(data, pairs, az):
    p = check_plan(dict(pairs=pairs, az=az))
    f = data / PLAN
    if f.exists():
        old = read_plan(data)
        if (old["pairs"], old["az"]) != (pairs, az):
            raise SystemExit(f"T328: {f} exists with another plan {old}; it is written once")
        print(f"T328_PLAN already {old}", flush=True)
        return old
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(p, line=line_of(pairs), line_t=line_of(pairs) / 2, sd=round(sd_of(pairs), 3), at=time.strftime("%F %T"))
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, f)
    os.unlink(tmp)
    print(f"T328_PLAN {rec}", flush=True)
    return rec


def kinds(plan):
    return [*MAIN, "AZ"] if plan["az"] else list(MAIN)


def roles(plan):
    return [a for a in ORDER_ALL if NEW_ALL[a]["kind"] in kinds(plan)]


def n_chunks(plan):
    return t272.N_CHUNKS * plan["pairs"] // t272.N_PAIRS


# ---------------------------------------------------------------- the code stays what it was at the start
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t295.imported_files(here, "t328_teacher_avg.py")]
    files.append("experiments/alphazero/t328_run.sh")
    files += list(EXTRA)
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def check_code(repo, data):
    f = data / START
    if not f.exists():
        raise SystemExit(f"T328: {f} is missing (t328_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    now = snapshot(repo)
    changed = sorted(x for x in set(now) | set(start["files"]) if now.get(x) != start["files"].get(x))
    if changed:
        raise SystemExit(f"T328_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
                         f"nothing more is made or read")
    plan = read_plan(data)
    if start.get("plan") != {k: plan[k] for k in ("pairs", "az")}:
        raise SystemExit(f"T328: the plan {plan} is not the start's {start.get('plan')}")
    return start["head"]


def mark_start(repo, data, logs):
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    plan = read_plan(data)
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit(f"T328: watched code is not committed:\n{dirty}")
    odd = t295.not_head(repo, files)
    if odd:
        raise SystemExit(f"T328: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
    if plan["pairs"] == 4800:
        own = {t.name for a in NEW_ALL for _, t in extra_chunks(NEW_ALL[a]["fin"])}
        t247.fresh_check(logs, SETS_EXTRA, own)        # the extra sets' openings were not played by anything else
        print(f"T328_EXTRA_SETS_FRESH {sorted(SETS_EXTRA)}", flush=True)
    head = git("rev-parse", "HEAD").strip()
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), plan={k: plan[k] for k in ("pairs", "az")},
                                       files=snapshot(repo)), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    start = check_code(repo, data)
    sealed_ok(data)
    print(f"T328_START_HEAD {start} (HEAD now {head}, {len(files)} watched files) plan {plan}", flush=True)


# ---------------------------------------------------------------- data and arguments
def data_info(data):
    rec = json.loads((data / DATAREC).read_text(encoding="utf-8"))
    return check_info(rec, read_plan(data))


def check_info(rec, plan):
    f = rec.get("files", {})
    r = rec.get("rule", {})
    ks = kinds(plan)
    if (not set(ks) <= set(f) or len({f[k]["rows"] for k in ks}) != 1 or len({f[k]["sha256"] for k in ks}) != len(ks)
            or f["DK"]["sha256"] != DK_SHA_T311
            or (r.get("residue"), r.get("mod"), r.get("k"), r.get("mate_cp")) != (0, 8, 1.75, 30000)
            or any(not (0 < f[k].get("target_var", 0) < 0.25) for k in ks)
            or any(not (0 < f[k].get("first_range_var", 0) < 0.25) or f[k].get("first_range_rows") != min(RANGE, f[k]["rows"])
                   for k in ks)):
        raise SystemExit(f"T328: {DATAREC} is not make_t328.py's record of the files the plan needs ({ks})")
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
    spec = NEW_ALL[arm]
    a = t272.replace_one(t295.base_args(data, spec["twin"]), "--epochs", str(EPOCHS))
    return t272.replace_one(a, "--psv-chunks", specs(data, data_info(data), spec["kind"]))


def fin_args(data, arm):
    spec = NEW_ALL[arm]
    return t272.replace_one(t295.fin_args(data, spec["twin"]), "--init-weights",
                            data / "models" / spec["base"] / "nnue_final.pt")


def stamp_now(data, info, plan):
    out = {DATAREC: dict(sha256=hashlib.sha256((data / DATAREC).read_bytes()).hexdigest())}
    for kind in kinds(plan):
        for f, _, _ in files_of(info, kind):
            st = (data / f).stat()
            out[f] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def mark_data(data):
    plan = read_plan(data)
    info = data_info(data)
    now = stamp_now(data, info, plan)
    for kind in kinds(plan):
        for f, rows, _ in files_of(info, kind):
            if now[f]["size"] != rows * 40:
                raise SystemExit(f"T328: {f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        for kind in kinds(plan):
            for f, _, sha in files_of(info, kind):
                got = t295.file_sha256(data / f)
                if got != sha:
                    raise SystemExit(f"T328: {f} is not the recorded file (sha256 {got[:12]})")
                print(f"T328_DATA_SHA {f} ok", flush=True)
        if stamp_now(data, info, plan) != now:
            raise SystemExit("T328: a data file changed while it was being read")
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    bad = data_changed(data)
    if bad:
        raise SystemExit(f"T328: data files are not the start's: {bad}")
    print(f"T328_DATA rows {rows_of(info, 'DK')} updates {planned_updates(rows_of(info, 'DK'))} per arm", flush=True)


def data_changed(data):
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data, data_info(data), read_plan(data))
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


# ---------------------------------------------------------------- checks after training (t311's, these arms)
def check_base_h(mine, twin, arm, data, info):
    spec = NEW_ALL[arm]
    rows = rows_of(info, spec["kind"])
    a = mine["run_identity"]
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
    return t295.NEW[NEW_ALL[arm]["twin"]]


def check_base(data, arm):
    bad = check_base_h(t258.history(data, NEW_ALL[arm]["base"]), t258.history(data, twin_names(arm)["base"]), arm, data,
                       data_info(data))
    if bad:
        raise RuntimeError(f"{NEW_ALL[arm]['base']} is not its twin's recipe on {arm}'s rows: {bad}")


def check_finish(data, arm):
    spec = NEW_ALL[arm]
    mine, ref = t258.history(data, spec["fin"]), t258.history(data, twin_names(arm)["fin"])
    a = mine["run_identity"]
    bad = t295.identity_diff(mine, ref, ("out", "init_weights"))
    if a["init_weights"] != str(data / "models" / spec["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{spec['fin']} is not its twin's finish on {spec['base']}: {bad}")


@contextlib.contextmanager
def as_t328():
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


LIMIT_FRAC = t311.LIMIT_FRAC      # 0.8 x the kind's first range target variance (Task 311 §5)


def diverged_limit(var):
    return LIMIT_FRAC * var


def check_not_diverged(logs, data, arm):
    info = data_info(data)
    spec = NEW_ALL[arm]
    h = t272.first_chunk_loss(logs, spec["base"])
    try:
        ref = t272.first_chunk_loss(logs, twin_names(arm)["base"])
    except Exception:                      # noqa: BLE001
        ref = float("nan")
    var = info["files"][spec["kind"]]["first_range_var"]
    limit = diverged_limit(var)
    ok = math.isfinite(h) and h < limit
    print(f"T328_DIVERGENCE_CHECK {arm} first={h:.6f} twin_first={ref:.6f} limit={limit:.6f} -> {'ok' if ok else 'STOP'}",
          flush=True)
    if not ok:
        raise RuntimeError(f"T328: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    spec = NEW_ALL[arm]
    if arm not in roles(read_plan(data)):
        raise SystemExit(f"T328: {arm} is not in the plan")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T328_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training")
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
        print(f"T328_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, data, arm)
    print(f"T328_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t328():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T328_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t328():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T328_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games
def extra_chunks(fin):
    """The 48 extra chunks of the 4,800-pair plan: Task 257's cf570 / cf571 command builder on the fresh sets."""
    import t257_guarded512 as t257
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(fin, 1, sets=SETS_EXTRA, which=ANCHOR_NODES, prefix_tag="", engine=data / t257.ENGINE)]


def chunks_of_fin(fin, plan):
    with as_t328():
        mine = t272.check_pairs(fin)[0]
    if plan["pairs"] == 4800:
        mine = mine + extra_chunks(fin)
    if len(mine) != n_chunks(plan) or len({t.name for _, t in mine}) != len(mine):
        raise SystemExit(f"T328: not {n_chunks(plan)} distinct chunks for {fin}")
    return mine


def chunks_of(role, plan):
    return chunks_of_fin(NEW_ALL[role]["fin"], plan)


def anchor_of(tsv):
    hits = [a for a, n in ANCHOR_NODES.items() if f"_{a}{n}_" in tsv.name]
    if len(hits) != 1:
        raise SystemExit(f"T328: {tsv.name} names no single anchor")
    return hits[0]


def xeon(fin, plan):
    """t311.xeon's steps on this arm's 48 or 96 chunks. Call inside as_t328()."""
    import signal
    import t106_filter as t106
    import t242_wide_c32 as t242
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    theirs = t272.check_pairs(fin)[1]
    mine = chunks_of_fin(fin, plan)
    tag = f"task272_{fin}_answer"
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T328: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T328: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T328_ARM_ALREADY_DONE {tag}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        raise SystemExit(f"T328_OPTION_FILES on the Xeon: {left}")
    print(f"T328_NO_OPTION_FILES {tag}", flush=True)
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T328: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T328_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, tag)
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T328_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T328_ARM_DONE {tag} chunks={len(mine)}", flush=True)


SEALED_PREFIXES = t311.SEALED_PREFIXES


def sealed_ok(data):
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        raise SystemExit(f"T328_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before any game")


# jobs whose directories end with DONE_<nonce>: t311's list, the later tasks' (t327_judge.NONCE_JOBS, 12/15; code s2 r1
# mid 1: Task 327's finished jobs would look unfinished) and this task's own
NONCE_JOBS = (*t311.NONCE_JOBS, "task314_", "task313_", "task315_", "task316_", "task318_", "task322_", "task323_",
              "task324_", "task325_", "task326_", "task324c_", "task327_", "task328_")


def job_left_sh(root):
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    check_code(repo, data)
    sealed_ok(data)
    plan = read_plan(data)
    if arm not in roles(plan):
        raise SystemExit(f"T328: {arm} is not in the plan")
    fin = NEW_ALL[arm]["fin"]
    with as_t328():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T328_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin, plan)
    print(f"T328_GAMES_DONE {arm}", flush=True)


# ---------------------------------------------------------------- the reading
def verdict_of(g, gt, line):
    lt = line / 2
    if g >= line - EPS_ELO:
        return "AVG_BETTER" if gt >= lt - EPS_ELO else "AVG_ANCHOR_ONLY"
    if g <= -line + EPS_ELO:
        return "AVG_WORSE" if gt <= -lt + EPS_ELO else "AVG_ANCHOR_ONLY"
    return "AVG_EVEN"


def diff_of(p, b, x, y):
    """mean(x arms) - mean(y arms) (exact sums), the range from the same bootstrap draws."""
    import numpy as np
    xs, ys = [f"{x}_{s}" for s in SEEDS], [f"{y}_{s}" for s in SEEDS]
    v = math.fsum(float(p[k]) for k in xs) / len(xs) - math.fsum(float(p[k]) for k in ys) / len(ys)
    vb = np.mean([b[k] for k in xs], axis=0) - np.mean([b[k] for k in ys], axis=0)
    lo, hi = (round(float(np.percentile(vb, c)), 2) for c in (2.5, 97.5))
    return v, dict(v=round(v, 2), lo=lo, hi=hi)


def reading_from(all_, tan, aob, plan):
    """all_, tan, aob: (point Elo per arm, bootstrap Elo per arm) on all common pairs, the tanuki- pairs, the
    AobaNNUE pairs. The verdict uses the unrounded g and g_T."""
    line, sd = line_of(plan["pairs"]), sd_of(plan["pairs"])
    g, gd = diff_of(*all_, "AV", "DK")
    gt, gtd = diff_of(*tan, "AV", "DK")
    ga, gad = diff_of(*aob, "AV", "DK")
    out = dict(verdict=verdict_of(g, gt, line), line=line, line_t=line / 2, sd=round(sd, 3), g=gd, g_T=gtd, g_A=gad,
               g_raw=g, g_T_raw=gt, gA_minus_gT=round(ga - gt, 2),
               per_seed={s: round(float(all_[0][f"AV_{s}"]) - float(all_[0][f"DK_{s}"]), 2) for s in SEEDS},
               reference_upper=dict(sd=round(g + 1.96 * sd, 2), sd_range_end=round(g + 1.96 * SD_RANGE_END, 2)),
               elo={k: round(float(all_[0][k]), 2) for k in sorted(all_[0])})
    return out


def main_roles(plan):
    return [a for a in roles(plan) if NEW_ALL[a]["kind"] in MAIN]


def az_description(data, plan):
    """AZ - DK on the six arms' own common pairs (with az = 1), after the verdict; missing or broken AZ records do
    not stop the verdict (as t311's descriptions; stats s2 r1 high 1)."""
    import numpy as np
    if not plan["az"]:
        return None
    try:
        for arm in roles(plan):
            if NEW_ALL[arm]["kind"] == "AZ":
                check_base(data, arm)
                check_finish(data, arm)
        sc, _anch, m = load_scores({r: chunks_of(r, plan) for r in roles(plan)}, t272.ref_chunks())
        p, b = boot_on(sc, np.ones(m, bool), BOOT_SEED + 4)
        return dict(az_minus_dk=diff_of(p, b, "AZ", "DK")[1], av_minus_dk_same_pairs=diff_of(p, b, "AV", "DK")[1],
                    az_pairs=m)
    except (SystemExit, Exception) as e:            # noqa: BLE001
        return dict(missing=f"{type(e).__name__}: {e}")


def announce(res):
    return f"T328_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"


def load_scores(arm_chunks, ref_first):
    """Common pairs of the arms (each arm's chunks in the same order): the scores per arm and the anchor of each
    pair. The first 48 chunks must play the reference arm's openings (ref_first), the rest the first arm's."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    names = [t.name for cl in arm_chunks.values() for _, t in cl]
    if len(set(names)) != len(names):
        raise SystemExit("T328: the arms' files are not distinct")
    missing = [n for cl in arm_chunks.values() for _, t in cl for n in [t.name] if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T328_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    first = next(iter(arm_chunks.values()))
    for cl in arm_chunks.values():
        t258.same_openings(cl[:t272.N_CHUNKS], ref_first)
        t258.same_openings(cl[t272.N_CHUNKS:], first[t272.N_CHUNKS:])
        if [anchor_of(t) for _, t in cl] != [anchor_of(t) for _, t in first]:
            raise SystemExit("T328: the arms' chunks are not in the same anchor order")
    anchors = np.repeat([anchor_of(t) for _, t in first], std_frame.CHUNK // 2)
    sc = {r: t246.padded_scores(cl) for r, cl in arm_chunks.items()}
    if any(len(v) != len(anchors) for v in sc.values()):
        raise SystemExit(f"T328: pairs {[len(v) for v in sc.values()]}, expected {len(anchors)}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, anchors[keep], int(keep.sum())


def boot_on(sc, mask, seed):
    import numpy as np
    import t257_guarded512 as t257
    sub = {k: v[mask] for k, v in sc.items()}
    m = len(next(iter(sub.values())))
    idx = np.random.default_rng(seed).integers(0, m, size=(BOOT, m))
    return t257.g.t244.arm_boot(sub, idx)


def description_t311(data, plan):
    """DK - Task 311's DK on the first 48 chunks (their common pairs), and whether each DK net is Task 311's file."""
    import numpy as np
    out = {}
    try:
        ex311 = json.loads((data / t311.WORK / "exports.json").read_text(encoding="utf-8"))
        ex = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
        out["same_net_as_t311"] = {s: ex.get(NEW_ALL[f"DK_{s}"]["fin"]) == ex311.get(t311.NEW[f"DK_{s}"]["fin"])
                                   for s in SEEDS}
        arms = {f"DK_{s}": chunks_of(f"DK_{s}", plan)[:t272.N_CHUNKS] for s in SEEDS}
        arms.update({f"DK311_{s}": t311.chunks_of(f"DK_{s}") for s in SEEDS})
        sc, _anch, m = load_scores(arms, t272.ref_chunks())
        p, b = boot_on(sc, np.ones(m, bool), BOOT_SEED + 3)
        out["dk_minus_dk311"] = diff_of(p, b, "DK", "DK311")[1]
        out["pairs"] = m
    except (SystemExit, Exception) as e:            # noqa: BLE001  (a description; missing records do not stop)
        out["missing"] = f"{type(e).__name__}: {e}"
    return out


def decide(logs):
    def body():
        import numpy as np
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        changed = data_changed(data)
        if changed:
            raise SystemExit(f"T328: data files are not the start's: {changed}")
        plan = read_plan(data)
        rs = main_roles(plan)                                   # the verdict: the four main arms only
        for arm in rs:
            check_base(data, arm)
            check_finish(data, arm)
        sc, anch, m = load_scores({r: chunks_of(r, plan) for r in rs}, t272.ref_chunks())
        all_ = boot_on(sc, np.ones(m, bool), BOOT_SEED)
        tan = boot_on(sc, anch == "tanuki", BOOT_SEED + 1)
        aob = boot_on(sc, anch == "aoba", BOOT_SEED + 2)
        read = reading_from(all_, tan, aob, plan)
        info = data_info(data)
        res = dict(task=TAG, plan=plan, arms_played={r: NEW_ALL[r]["fin"] for r in rs}, pairs=m,
                   dropped=plan["pairs"] - m, pairs_tanuki=int((anch == "tanuki").sum()),
                   pairs_aoba=int((anch == "aoba").sum()), boot=BOOT, boot_seed=BOOT_SEED, eps_elo=EPS_ELO,
                   start_head=start, seeds=SEEDS, rows=rows_of(info, "DK"), epochs=EPOCHS,
                   updates=planned_updates(rows_of(info, "DK")), data={k: info["files"][k] for k in kinds(plan)},
                   read=read, desc=description_t311(data, plan), desc_az=az_description(data, plan),
                   val={a: val_losses(data, NEW_ALL[a]["base"]) for a in roles(plan)
                        if (data / "models" / NEW_ALL[a]["base"]).exists()}, at=time.strftime("%F %T"),
                   note="g = mean(AV) - mean(DK) on the main arms' common pairs (ranges: the games only). "
                        "AVG_BETTER g >= L and g_T >= L/2; AVG_WORSE g <= -L and g_T <= -L/2; AVG_ANCHOR_ONLY the "
                        "other side of g_T past a line; AVG_EVEN otherwise (reports/task328_teacher_avg.md §12.7).")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    q = data / "work/queue/xeon"
    if key != "decide" and key not in roles(read_plan(data)):
        raise SystemExit(f"T328: {key} is not in the plan")
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T328_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T328_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T328_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T328: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t328_teacher_avg.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T328_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- self-tests
def selftest_quick():
    import inspect
    import tempfile
    import numpy as np
    # the lines
    assert line_of(2400) == 10.0 and line_of(4800) == 8.2 and abs(sd_of(2400) - 7.797) < 1e-3
    assert abs(sd_of(2400, 4) - 7.797 / math.sqrt(2)) < 1e-3
    # the verdict at and around the lines, both plans
    for pairs in (2400, 4800):
        L = line_of(pairs)
        for g, gt, want in ((L, L / 2, "AVG_BETTER"), (L, L / 2 - 1e-6, "AVG_ANCHOR_ONLY"), (L - 1e-6, 30, "AVG_EVEN"),
                            (L - 1e-12, L / 2, "AVG_BETTER"), (-L, -L / 2, "AVG_WORSE"),
                            (-L, -L / 2 + 1e-6, "AVG_ANCHOR_ONLY"), (-L + 1e-6, -30, "AVG_EVEN"), (0, 0, "AVG_EVEN"),
                            (40, -3, "AVG_ANCHOR_ONLY"), (-40, 3, "AVG_ANCHOR_ONLY"), (40, 40, "AVG_BETTER")):
            assert verdict_of(g, gt, L) == want, (pairs, g, gt, want)

    def flat(p):
        return p, {k: np.full(200, v) for k, v in p.items()}
    p = {"DK_s1": 220.0, "DK_s2": 224.0, "AV_s1": 232.0, "AV_s2": 236.0}
    pt = {"DK_s1": 200.0, "DK_s2": 204.0, "AV_s1": 204.0, "AV_s2": 208.0}       # g_T +4
    pa = {"DK_s1": 240.0, "DK_s2": 244.0, "AV_s1": 260.0, "AV_s2": 264.0}       # g_A +20
    r = reading_from(flat(p), flat(pt), flat(pa), dict(pairs=2400, az=0))
    assert r["verdict"] == "AVG_ANCHOR_ONLY" and r["g"] == dict(v=12.0, lo=12.0, hi=12.0) and r["gA_minus_gT"] == 16.0
    assert r["per_seed"] == dict(s1=12.0, s2=12.0) and "az_minus_dk" not in r
    assert r["reference_upper"]["sd"] == round(12 + 1.96 * sd_of(2400), 2)
    r = reading_from(flat(p), flat({**pt, "AV_s1": 206.0, "AV_s2": 210.0}), flat(pa), dict(pairs=2400, az=0))
    assert r["verdict"] == "AVG_BETTER"                                           # g_T +6 >= 5
    r = reading_from(flat({**p, "AV_s1": 228.6, "AV_s2": 232.6}), flat({**pt, "AV_s1": 206.0, "AV_s2": 210.0}),
                     flat(pa), dict(pairs=4800, az=0))
    assert r["verdict"] == "AVG_BETTER" and r["line"] == 8.2                       # g 8.6 >= 8.2 at 4,800 pairs
    r = reading_from(flat({**p, "AV_s1": 228.6, "AV_s2": 232.6}), flat(pt), flat(pa), dict(pairs=2400, az=0))
    assert r["verdict"] == "AVG_EVEN"                                              # 8.6 < 10 at 2,400 pairs
    assert main_roles(dict(pairs=4800, az=1)) == ["DK_s1", "AV_s1", "DK_s2", "AV_s2"]
    rng = np.random.default_rng(1)
    b = {k: v + rng.normal(0, 3, 500) for k, v in p.items()}
    r = reading_from((p, b), flat(pt), flat(pa), dict(pairs=2400, az=0))
    want = np.percentile((b["AV_s1"] + b["AV_s2"]) / 2 - (b["DK_s1"] + b["DK_s2"]) / 2, [2.5, 97.5])
    assert abs(r["g"]["lo"] - want[0]) < 0.006 and abs(r["g"]["hi"] - want[1]) < 0.006
    assert announce(dict(pairs=4800, dropped=0)) == "T328_RESULT written to task328_results.json pairs=4800 dropped=0"
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and body.index("reading_from(") < body.index("description_t311(") \
        < body.index("az_description(") and "rs = main_roles(plan)" in body and "roles(plan)" not in body.split("load_scores")[1].split("reading_from")[0]
    azb = inspect.getsource(az_description)
    assert azb.index("try:") < azb.index("load_scores(") < azb.index("except (SystemExit, Exception)")
    # names, plan, roles, jobs, ranges, updates
    assert roles(dict(pairs=2400, az=0)) == ["DK_s1", "AV_s1", "DK_s2", "AV_s2"]
    assert roles(dict(pairs=4800, az=1)) == ORDER_ALL and n_chunks(dict(pairs=4800, az=0)) == 96
    assert n_chunks(dict(pairs=2400, az=0)) == 48
    names = [v[k] for v in NEW_ALL.values() for k in ("base", "fin")]
    assert len(set(names)) == 12 and all(n.startswith("task328_") for n in names)
    assert NEW_ALL["DK_s2"]["fin"] == "task328_fin_dl15b-own-k175-r0-e7-s2" != t311.NEW["DK_s2"]["fin"]
    assert [JOBS[a][0] for a in ORDER_ALL] == [f"628{i}_t328_{a}.sh" for i, a in enumerate(ORDER_ALL)]
    assert sorted(["599_x.sh", "4994_t311_decide.sh", *[n for n, _ in JOBS.values()]])[-7:] == sorted(n for n, _ in JOBS.values())
    assert ranges(2 * RANGE + 5) == [(0, RANGE), (RANGE, 2 * RANGE), (2 * RANGE, 2 * RANGE + 5)]
    assert planned_updates(2 * RANGE + 5) == 7 * (2 * 15613 + 1) and planned_updates(399_648_336) == 2_732_009
    assert abs(diverged_limit(0.1) - 0.08) < 1e-12
    assert set(t311.NONCE_JOBS) < set(NONCE_JOBS) and {"task327_", "task324c_", "task328_"} < set(NONCE_JOBS)
    assert len(set(NONCE_JOBS)) == len(NONCE_JOBS)
    assert SETS_EXTRA == {"c328": tuple(20328000 + 100 * i for i in range(8)), "c329": tuple(20329000 + 100 * i for i in range(8)),
                          "c330": tuple(20330000 + 100 * i for i in range(8))}
    seeds = sorted(s for ss in SETS_EXTRA.values() for s in ss)
    assert all(b - a >= std_frame.CHUNK // 2 for a, b in zip(seeds, seeds[1:]))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # the plan: written once, refused when different, malformed refused
        (d / "work/task328").mkdir(parents=True)
        try:
            read_plan(d)
            raise AssertionError("no plan passed")
        except SystemExit as e:
            assert "NO_PLAN" in str(e)
        rec = write_plan(d, 4800, 0)
        assert rec["line"] == 8.2 and read_plan(d)["pairs"] == 4800
        assert write_plan(d, 4800, 0)["pairs"] == 4800
        for bad in ((2400, 0), (4800, 1)):
            try:
                write_plan(d, *bad)
                raise AssertionError("a second plan passed")
            except SystemExit as e:
                assert "written once" in str(e)
        for bad in (dict(pairs=3000, az=0), dict(pairs=2400, az=2), dict(az=0)):
            try:
                check_plan(bad)
                raise AssertionError("bad plan passed")
            except SystemExit:
                pass
        # the sealed-prefix check
        (d / "work/monitor").mkdir(parents=True)
        f = d / SEALED_PREFIXES
        for text, ok in (("t311_\n", False), ("# t328_\n", False), ("t311_\nt328_\n", True)):
            f.write_text(text, encoding="utf-8")
            try:
                sealed_ok(d)
                assert ok, text
            except SystemExit as e:
                assert not ok and "T328_NOT_SEALED" in str(e), text
    # the data record
    fl = lambda name, sha: dict(file=f"work/task328/data/{name}", rows=400, sha256=sha, target_var=0.1,  # noqa: E731
                                first_range_var=0.1, first_range_rows=400)
    good = dict(files={"DK": fl("dk.bin", DK_SHA_T311), "AV": fl("av.bin", "a" * 64)},
                rule=dict(residue=0, mod=8, k=1.75, mate_cp=30000))
    p2 = dict(pairs=2400, az=0)
    assert check_info(good, p2) is good
    for wrong, plan in (({**good, "rule": {**good["rule"], "k": 1.5}}, p2),
                        ({**good, "files": {**good["files"], "DK": fl("dk.bin", "b" * 64)}}, p2),
                        ({**good, "files": {**good["files"], "AV": {**fl("av.bin", "a" * 64), "rows": 401}}}, p2),
                        ({**good, "files": {**good["files"], "AV": fl("av.bin", DK_SHA_T311)}}, p2),
                        (good, dict(pairs=2400, az=1)),
                        ({**good, "files": {**good["files"], "AV": {**fl("av.bin", "a" * 64), "first_range_rows": 399}}}, p2)):
        try:
            check_info(wrong, plan)
            raise AssertionError("check_info passed a wrong record")
        except SystemExit as e:
            assert "T328" in str(e)
    assert check_info({**good, "files": {**good["files"], "AZ": fl("az.bin", "c" * 64)}}, dict(pairs=2400, az=1))
    # the recipe check on made-up records (as t311's)
    data = Path("/nonexistent/data")
    info = dict(files={k: dict(file=f"w/{k}.bin", rows=2 * RANGE + 3, sha256=str(i) * 64, target_var=0.1)
                       for i, k in enumerate(KINDS_ALL)})
    val = dict(source=dict(sha256="v" * 64), lo=0, hi=200000)
    twin = dict(run_identity=dict(seed=20260622, out="c", psv_chunks="x", chunks=[], fused_ft=True, lr=6e-5,
                                  decoder_stamp=dict(sha256="d"), val_psv_stamp=val, epochs=3),
                batch_size=1024, lr=6e-5, epochs=3, lr_schedule="wsd", lr_decay_frac=1.0, val_every_chunks=32,
                n_train=977_929_962, updates=2865072, planned_updates=2865072, history=[1, 2, 3], chunks=[])
    for arm, spec in NEW_ALL.items():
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
        other = "DK" if kind != "DK" else "AV"
        assert any("psv_chunks" in x for x in bad(run_identity={**ri, "psv_chunks": specs(data, info, other)}))
        assert any("n_train" in x for x in bad(n_train=rows - 1))
        assert any("epochs" in x for x in bad(run_identity={**ri, "epochs": 3}))
    # the code watch
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src = {"experiments/alphazero/t328_teacher_avg.py": "import t311_x\n", "experiments/alphazero/t311_x.py": "x=1\n",
               "experiments/alphazero/t999.py": "x\n", "experiments/alphazero/t328_run.sh": "true\n",
               "trainer/a.py": "1\n", "src/m.rs": "1\n", **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        wl = watched(root)
        assert "experiments/alphazero/t311_x.py" in wl and "experiments/alphazero/t999.py" not in wl
    print("T328_SELFTEST_QUICK ok")


def selftest(data, repo, plan=None):
    """With the data and the models there (the run script, after make_t328.py and the plan): the arguments, the twin
    records, the chunk lists (the extra chunks built like Task 257's cf570 / cf571)."""
    import t257_guarded512 as t257
    selftest_quick()
    plan = plan or read_plan(data)
    # the extra chunks are Task 257's command builder: on cf570 / cf571 it gives the reference arm's commands
    ref = t272.ref_chunks()
    built = [([*c, "--isready-each-game", "1"], t) for c, t in
             w.chunk_list(t272.REF, 1, sets=t257.SETS_NEW, which=ANCHOR_NODES, prefix_tag="", engine=data / t257.ENGINE)]
    cf = [(c, t) for c, t in ref if "_cf57" in t.name]
    assert len(cf) == 32 and [[str(x) for x in c] for c, _ in built] == [[str(x) for x in c] for c, _ in cf]
    assert [t257.PREFIX + t.name for _, t in built] == [t.name for _, t in cf]
    lists = {r: chunks_of(r, dict(pairs=4800, az=1)) for r in ORDER_ALL}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 6 * 96
    assert all(t.name.startswith(PREFIX) and NEW_ALL[r]["fin"] in t.name for r in lists for _, t in lists[r])
    for r, cl in lists.items():
        for c, t in cl[48:]:
            a = [str(x) for x in c]
            assert a[a.index("--a-eval") + 1] == str(data / "eval_dirs" / NEW_ALL[r]["fin"])
            assert a[a.index("--a-bin") + 1] == str(data / t257.ENGINE) and anchor_of(t) in ANCHOR_NODES
        assert [anchor_of(t) for _, t in cl] == [anchor_of(t) for _, t in lists["DK_s1"]]
    assert sum(anchor_of(t) == "tanuki" for _, t in lists["DK_s1"]) == 48
    # the known answer (stats s2 r3 low 1): this file's reading path on Task 311's four arms gives Task 311's g
    import numpy as np
    sc, anch, m = load_scores({f"{k}_{s}": t311.chunks_of(f"{k}_{s}") for k in ("DK", "S5") for s in SEEDS},
                              t272.ref_chunks())
    sc = {k.replace("S5", "AV"): v for k, v in sc.items()}
    p, b = boot_on(sc, np.ones(m, bool), BOOT_SEED)
    g = diff_of(p, b, "DK", "AV")[0]            # Task 311's g = mean(DK) - mean(S5) = +47.92 (task311_results.json)
    assert m == 2400 and int((anch == "tanuki").sum()) == 1200 and abs(g - 47.92) < 0.01, (m, g)
    print(f"T328_KNOWN_ANSWER Task 311 pairs={m} g={g:.2f}")
    if (data / DATAREC).exists():
        info = data_info(data)
        rows = rows_of(info, "DK")
        for kind in kinds(plan):
            for f, n, _ in files_of(info, kind):
                assert (data / f).stat().st_size == n * 40
        print(f"T328_ROWS {rows} updates {planned_updates(rows)}")
        for arm in roles(plan):
            spec = NEW_ALL[arm]
            twin = spec["twin"]
            a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
            ta, tf = [str(x) for x in t295.base_args(data, twin)], [str(x) for x in t295.fin_args(data, twin)]
            diff = {ta[i - 1] for i, (x, y) in enumerate(zip(ta, a)) if x != y}
            assert len(a) == len(ta) and diff == {"--psv-chunks", "--epochs"}, (arm, diff)
            fdiff = {tf[i - 1] for i, (x, y) in enumerate(zip(tf, f)) if x != y}
            assert len(f) == len(tf) and fdiff == {"--init-weights"}, (arm, fdiff)
            h = t258.history(data, twin_names(arm)["base"])
            chunks = [dict(lo=lo, hi=hi, source=dict(sha256=sha, size=n * 40)) for _, n, sha in files_of(info, spec["kind"])
                      for lo, hi in ranges(n)]
            ri = {**h["run_identity"], "out": "x", "chunks": chunks, "epochs": EPOCHS,
                  "psv_chunks": specs(data, info, spec["kind"])}
            mine = {**h, "run_identity": ri, "chunks": chunks, "n_train": rows, "updates": planned_updates(rows),
                    "planned_updates": planned_updates(rows), "epochs": EPOCHS, "history": [h["history"][0]] * EPOCHS}
            assert check_base_h(mine, h, arm, data, info) == [], check_base_h(mine, h, arm, data, info)
    else:
        print("T328_SELFTEST no data.json yet: the data checks are left for the run script's selftest")
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    print("T328_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd in ("train", "games") and arg not in NEW_ALL) or (cmd == "enqueue" and arg not in JOBS):
        raise SystemExit(__doc__)
    if cmd == "plan":
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--pairs", type=int, required=True)
        p.add_argument("--az", type=int, required=True)
        a = p.parse_args(sys.argv[2:])
        write_plan(data, a.pairs, a.az)
    elif cmd == "start":
        mark_start(repo, data, logs)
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
        if arg == "--quick":
            selftest_quick()
        elif arg == "--frame":          # before the data exists: the chunk lists with the 4,800-pair plan
            selftest(data, repo, dict(pairs=4800, az=1))
        else:
            selftest(data, repo)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
