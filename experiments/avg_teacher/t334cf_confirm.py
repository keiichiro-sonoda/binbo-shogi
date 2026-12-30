#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run: it reads the copies beside it and the shared
modules of experiments/alphazero.

Task 334 section 3.3 (reports/task334_avg_full.md): the confirmation before adoption of
task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst (its verdict of 12/25 is STRONGER, logs/task334_judge_results.json)
against the adopted eval task313_base_dk15b-full-sfnn1536-e8. BOTH SIDES ARE PLAYED on a fresh set (cf898 =
spaced_set(20898000), reserved for this; if another tool drew any of its openings, the next free set by number, chosen by
`start` from file names alone) against three yardsticks (COCO @112k, AobaNNUE @80k, micro @62k), 100k nodes, the SFNN
1536 build, 24 chunks x 100 games a side: 1,200 opening pairs (800 on the routine two, 400 on micro).

The rule (section 3.3, Task 323's rule A, unchanged): ADOPT_CANDIDATE if the point estimate of the difference (this net -
the adopted eval) is > 0 both on the routine two pooled and on micro alone; NOT_CONFIRMED otherwise. Once. The intervals
(seed 33430898) are descriptions. If the project map's adopted eval is no longer the other side, `start`, `games` and
`decide` stop: no word.

A copy of t323cf_confirm.py (run 12/11: the commands, the rule and the readings are imported from it, unchanged) in the
shape of a later confirmation tool (not published; its pre-run reviews' fixes: both sides answer one clean readyok before either plays, the set's
check by file names, no number of fills in any mark, the adopted eval looked at again just before the result is
written). The later tools are NOT imported (they may still change; the watched code must not): the
pure checks come from t334_judge.py. Differences from t323cf_confirm.py: the adopted side is played here (cf884's games
of Task 318 were another adopted eval's), one Xeon job a side; both sides are on the same build, so the two sides'
commands differ in --a-eval only, and from Task 318's cf884 commands in --seed and --a-eval only (checked).

Sealed: t334cf_ in work/monitor/sealed_prefixes.txt; the games' whole output in work/task334/confirm/games.txt; decide
prints only T334CF_RESULT written (logs/task334_confirm_results.json: candidate, ref, final are read by
a later task's tool).

    python t334cf_confirm.py selftest | preflight | start | games | decide | match | enqueue games|decide
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "alphazero"))   # the modules shared with the other runs
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t279_confirm as t279c  # noqa: E402  (never modified)
import t309_sfnn1536 as t309  # noqa: E402  (never modified)
import t313cf_confirm as t313cf  # noqa: E402  (never modified)
import t314_deep as t314  # noqa: E402  (never modified)
import t318_recalibrate as t318  # noqa: E402  (never modified)
import t323cf_confirm as cf  # noqa: E402  (cf884's commands, the rule and the readings; never modified)
import t323_judge as t323  # noqa: E402  (never modified)
sys.path.insert(0, HERE)   # the copy beside this file
import t334_judge as j  # noqa: E402  (the verdict's names and the pure readers; never modified)
import xeon_frame  # noqa: E402

TAG = "task334_confirm"
PREFIX = "t334cf_"
WORK = "work/task334/confirm"
RESULT = "task334_confirm_results.json"
ARMS = ("cand", "ref")
SIDES = {"cand": (j.CAND, "8cbd834992009b250eccfa7a6773509343b4a83bc1364f8b497112da8760404f"),
         "ref": (j.REF, j.REF_SHA)}                        # (net, its nn.bin's sha256)
ENGINE, ENGINE_SHA = j.ENGINE, j.ENGINE_SHA                # the SFNN 1536 build, 1a66797f...: both sides
FIRST_SET, LAST_SET = 898, 920
ANCHORS, ALL3 = cf.ANCHORS, cf.ALL3
N_SIDE, GAMES, N_PAIRS = cf.N_CHUNKS, cf.GAMES, cf.N_PAIRS  # 24, 100, 1,200
BOOT_SEED = 33430898                                       # routine; +1 micro, +2 the three, +3 COCO, +4 AobaNNUE
JOB_NO = (6402, 6403)
PIN = "taskset -c 12-15 nice -n 19"
PARALLEL, FILL_ROUNDS = j.PARALLEL, j.FILL_ROUNDS


def stop(msg):
    raise SystemExit(f"T334CF: {msg}")


def jobs():
    return {"games": f"{JOB_NO[0]}_t334cf_confirm_games.sh", "decide": f"{JOB_NO[1]}_t334cf_confirm_decide.sh"}


# ---------------------------------------------------------------- the verdict, the adopted eval, the nets
def verdict_problem(res, st):
    """Why Task 334's results file (with its start record) does not ask for this confirmation; None if it does."""
    if res.get("final") != "STRONGER":
        return f"the verdict is {res.get('final')}: no confirmation (report 3.3)"
    if j.word_of(res["ci"], res["delta_coco"]) != "STRONGER":
        return "the verdict's word is not its own numbers'"
    (cand, csha), (ref, rsha) = SIDES["cand"], SIDES["ref"]
    if (res.get("candidate"), res.get("ref")) != (cand, ref):
        return "the verdict's names are not these two nets"
    if not (res.get("net_sha"), res.get("ref_net_sha"), res.get("engine_sha")) == \
            (st.get("net"), st.get("ref_net"), st.get("engine")) == (csha, rsha, ENGINE_SHA):
        return "the verdict's fingerprints (its results file, its start record) are not these nets' and build's"
    if not st.get("head") or res.get("start_head") != st["head"]:
        return "the verdict's results file is not of its own start record"
    return None


def verdict_of(data, logs):
    """Task 334's opened results file, asking for this confirmation."""
    try:
        st = json.loads((data / j.WORK / "start_code.json").read_text(encoding="utf-8"))
        res = json.loads((logs / j.RESULT).read_text(encoding="utf-8"))
        why = verdict_problem(res, st)
    except (OSError, ValueError, KeyError) as e:
        stop(f"T334CF_NO_VERDICT {e!r}"[:160])
    if why:
        stop(f"T334CF_NO_VERDICT {why}")
    return res


def check_adopted(repo):
    now = t323.adopted_now(repo)
    if now != SIDES["ref"][0]:
        stop(f"T334CF_ADOPTED_CHANGED the adopted eval is {now}, not {SIDES['ref'][0]}: no confirmation, ask")
    return now


def nets_problem(data):
    """The nets and the build here are the recorded ones; the candidate is the export the training's checks passed."""
    for net, sha in SIDES.values():
        if t323.net_sha(data, net) != sha:
            return f"eval_dirs/{net}/nn.bin changed"
    if j.cand_stamp(data) != SIDES["cand"][1]:
        return f"{j.CAND_STAMPS} is not the candidate's"
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != ENGINE_SHA:
        return f"{ENGINE} changed"
    return j.train_done_problem(data, SIDES["cand"][1])


# ---------------------------------------------------------------- the set and the commands
def seeds_of(k):
    return std_frame.spaced_set(20_000_000 + 1000 * k)


def draws(names, k):
    """File names of other tools that draw a seed from set k's first to its last (report 3.3: 20898000 .. 20898749, the
    seeds between its chunks too; a chunk of n games from seed s draws s .. s + n/2 - 1)."""
    first, end = min(seeds_of(k)), max(seeds_of(k)) + GAMES // 2
    hit = set()
    for name in names:
        m = t313cf.SEED_TSV.search(name)
        if m and not name.startswith(PREFIX):
            lo, hi = int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)
            if lo < end and first < hi:
                hit.add(re.sub(r"(_fill\d+)?\.tsv.*$", "", name))
    return sorted(hit)


def pick_set(names):
    """The first set by number from cf898 that nobody drew from (report 3.3: no choice is left)."""
    for k in range(FIRST_SET, LAST_SET):
        if not draws(names, k):
            return k
    stop("T334CF_NO_SET")


def chunks_of(data, arm, k):
    """Task 318's cf884 commands with the seed moved to set k and the side's net; nothing else (checked)."""
    net = SIDES[arm][0]
    move = dict(zip(seeds_of(884), seeds_of(k)))
    out = []
    for c, t in cf.ref_chunks(data):                       # checked there: this build, 100k nodes, --isready-each-game 1
        a = [str(x) for x in c]
        b = list(a)
        old = int(a[a.index("--seed") + 1])
        b[b.index("--seed") + 1] = str(move[old])
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / net)
        if len(a) != len(b) or sorted(a[i - 1] for i, (x, y) in enumerate(zip(a, b)) if x != y) != ["--a-eval", "--seed"]:
            stop(f"{t.name}: more than the seed and the net differs")
        name = PREFIX + t.name[len(cf.REF_PREFIX):].replace("cf884_", f"cf{k}_", 1).replace(cf.REF, net)
        out.append((b, t.with_name(name.replace(f"_seed{old}_", f"_seed{move[old]}_"))))
    if len(out) != N_SIDE or len({t.name for _, t in out}) != N_SIDE or \
            any(f"_seed{c[c.index('--seed') + 1]}_" not in t.name or t.name.count(net) != 1 for c, t in out):
        stop("the chunks' names")
    return out


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [os.path.normpath(f"experiments/alphazero/{n}") for x in ("t334cf_confirm.py", "t334_judge.py", "t334_avg_full.py")
             for n in t309.imported_files(here, f"../avg_teacher/{x}")]
    return sorted({*files, "experiments/avg_teacher/t334cf_confirm_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"})


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def sealed_ok(data):
    p = data / t318.SEALED_PREFIXES
    have = [x.strip() for x in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []
    if PREFIX not in have:
        stop(f"T334CF_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def all_names(logs):
    return [p.name for p in logs.glob("*.tsv*")] + j.remote_tsv_names()


def preflight(repo, data, chunks):
    """The adopted eval, the yardsticks' nodes, Task 318's frame pins, the nets, the build, the frame here and there."""
    check_adopted(repo)
    j.check_name(repo, data)
    if ANCHORS != {**std_frame.ANCHORS_TASK318, **std_frame.CONFIRM_ANCHORS_TASK318}:
        stop("T334CF_FRAME the yardsticks' nodes")
    why = nets_problem(data)
    if why:
        stop(f"T334CF_NETS {why}")
    t323.frame_checks(chunks, True)


def both(data, k):
    return chunks_of(data, "cand", k) + chunks_of(data, "ref", k)


def look(repo, data, logs):
    """Everything `start` looks at, nothing written: the set it would take."""
    verdict_of(data, logs)
    sealed_ok(data)
    k = pick_set(all_names(logs))
    preflight(repo, data, both(data, k))
    return k


def mark_start(repo, data, logs):
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    if git("status", "--porcelain", "--", *files).strip() or t309.not_head(repo, files):
        stop("watched code is not committed")
    if not (data / WORK / "XEON_OK").exists():
        stop(f"T334CF_XEON_NOT_GIVEN {WORK}/XEON_OK is missing (put by hand)")
    f = data / WORK / "start_code.json"
    if not f.exists():
        k = look(repo, data, logs)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"), set=k,
                                       sides={a: list(v) for a, v in SIDES.items()}, engine=ENGINE_SHA,
                                       verdict_sha=t318.sha_file(logs / j.RESULT), files=snapshot(repo)), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    st = check_start(repo, data, logs)
    print(f"T334CF_START_HEAD {st['head']} set=cf{st['set']} chunks={N_SIDE}x2 anchors={ANCHORS} against={SIDES['ref'][0]}",
          flush=True)


def check_start(repo, data, logs):
    f = data / WORK / "start_code.json"
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    st = json.loads(f.read_text(encoding="utf-8"))
    now = snapshot(repo)
    bad = [x for x in sorted({*now, *st["files"]}) if now.get(x) != st["files"].get(x)]
    if st["sides"] != {a: list(v) for a, v in SIDES.items()} or st["engine"] != ENGINE_SHA:
        bad.append("the sides")
    verdict_of(data, logs)
    if t318.sha_file(logs / j.RESULT) != st["verdict_sha"]:
        bad.append(j.RESULT)
    why = nets_problem(data)
    if bad or why:
        stop(f"T334CF_CHANGED since the start ({st['head'][:7]}): {bad[:5]} {why or ''}")
    return st


# ---------------------------------------------------------------- the Xeon
OWNER = re.compile(r"owner_(task334_confirm_(?:cand|ref)(?:_fill\d+)?)_([0-9a-f]{12})")


def return_stale_locks():
    """A lock of this task whose remote run wrote its DONE_<nonce> (the local side died) is returned."""
    R = xeon_frame.REMOTE
    r = xeon_frame.ssh(f"ls -1 {R}/jobs/.busy 2>/dev/null; true", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T334CF_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    for m in filter(None, (OWNER.fullmatch(x.strip()) for x in r.stdout.split())):
        rc = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if rc == 255:
            stop(f"T334CF_XEON_UNREACHABLE rc={rc} while reading the lock's DONE")
        if rc == 0:
            t257.g.t250.release(xeon_frame, m[0])
            print(f"T334CF_LOCK_RETURNED {j.hide_fill(m[1])}", flush=True)


def no_job_left():
    """No job of any task runs on the Xeon; this task's stale locks are returned before and after the look (a run may
    write its DONE in between, t323cf_confirm.no_job_left)."""
    return_stale_locks()
    r = xeon_frame.ssh(j.job_left_sh(xeon_frame.REMOTE), check=False, capture=True)
    if r.returncode != 0 or r.stdout.strip():
        stop(f"T334CF_XEON_JOB_LEFT rc={r.returncode} jobs without DONE: {j.hide_fill(r.stdout.split()[:3])}")
    return_stale_locks()


def ready(arm, job):
    """The build and the side's net copied to the Xeon and one clean readyok there with the recorded sha256."""
    data, R = std_frame.paths()[1], xeon_frame.REMOTE
    net, sha = SIDES[arm]
    for rel in (ENGINE, f"eval_dirs/{net}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(j.ready_sh(net), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [ENGINE_SHA, sha])
    print(f"T334CF_XEON_READY {j.hide_fill(job)} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"T334CF_XEON_NOT_READY {why}")


def xeon(mine, job, arm):
    """One side's chunks (or fills) as one remote job (Task 250's lock); the frame checked before and after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if all(t106.complete(t) for _, t in mine):
        t318.after_games(mine)                             # a run that imported all and stopped in this check
        print(f"T334CF_JOB_ALREADY_DONE {j.hide_fill(job)}", flush=True)
        return
    t323.frame_checks(mine)
    ready(arm, job)
    g = t257.g
    g.t250.PREFIX = PREFIX
    no_job_left()
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, SIDES[arm][0], mine, PARALLEL, job)
    finally:
        t318.after_games(mine)
    if any(not t106.complete(t) for _, t in mine):
        stop("T334CF_MISSING files after the Xeon job")
    print(f"T334CF_JOB_DONE {j.hide_fill(job)}", flush=True)


def shm_clean(data):
    """The rule of 12/11: with no engine of ours running, this user's sf_* files in the Xeon's /dev/shm go
    (t334_judge.shm_clean_sh). A note only, never a stop."""
    try:
        r = xeon_frame.ssh(j.shm_clean_sh(), check=False, capture=True)
        with open(data / WORK / "xeon_shm.txt", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%F %T')} T334CF_SHM_CLEAN rc={r.returncode} {r.stdout.strip()[:200]}\n")
    except Exception as e:   # noqa: BLE001
        print(f"T334CF_SHM_NOTE_FAILED {type(e).__name__}", flush=True)


def own_tsvs(logs):
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def record_sha(data, tsvs):
    """Each finished TSV's sha256 is recorded when first seen; another one later stops."""
    d = data / WORK / "done_sha"
    d.mkdir(parents=True, exist_ok=True)
    for t in tsvs:
        if t106.complete(t):
            rec, h = d / (t.name + ".sha256"), t318.sha_file(t)
            if not rec.exists():
                tmp = rec.with_suffix(".tmp")
                tmp.write_text(h + "\n", encoding="utf-8")
                os.replace(tmp, rec)
            elif rec.read_text(encoding="utf-8").strip() != h:
                stop(f"T334CF_TSV_CHANGED {j.hide_fill(t.name)}")


STOP_CODE = re.compile(r"\b(T334CF_[A-Z0-9_]+|T334J_[A-Z0-9_]+|T323CF_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|"
                       r"T306_[A-Z_]+)")


def stop_line(e):
    code = STOP_CODE.search(str(e))
    name = re.search(r"(t334cf_cf\d+_\S+?_n100)", str(e))
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hold_lock(data):
    import fcntl
    fd = os.open(data / WORK / "games.lock", os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T334CF_TWICE another `games` of this task runs on this machine")
    return fd


def play(data, logs, chunks, arm):
    """One side: its 24 chunks, then the fills until every chunk has its 100 games."""
    record_sha(data, own_tsvs(logs))
    xeon(chunks, f"{TAG}_{arm}", arm)
    record_sha(data, own_tsvs(logs))
    for rnd in range(1, FILL_ROUNDS + 2):
        for c, t in chunks:
            j.side_rows(c, t, SIDES[arm][0])               # a fault, an error game or a wrong header stops before a fill
        fills = t279c.fills_needed(chunks)
        if not fills:
            print("T334CF_FILLS_CHECKED", flush=True)      # no count, no side: the fills follow the games' results
            return
        if rnd > FILL_ROUNDS:
            stop("T334CF_FILL_LEFT")
        xeon(fills, f"{TAG}_{arm}_fill{rnd}", arm)
        record_sha(data, own_tsvs(logs))


def games():
    repo, data, logs, *_ = std_frame.paths()
    st = check_start(repo, data, logs)
    sealed_ok(data)
    held = hold_lock(data)   # noqa: F841 (kept open until the process ends)
    out = data / WORK / "games.txt"
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            chunks = {a: chunks_of(data, a, st["set"]) for a in ARMS}
            preflight(repo, data, chunks["cand"] + chunks["ref"])
            other = draws(all_names(logs), st["set"])
            if other:
                stop(f"T334CF_NOT_FRESH {other[:3]}")
            for a in ARMS:                                 # both sides answer before either plays
                ready(a, f"{TAG}_{a}_before")
            for a in ARMS:
                play(data, logs, chunks[a], a)
            return_stale_locks()
            shm_clean(data)
            check_start(repo, data, logs)
    except BaseException as e:   # noqa: B036
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(j.hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T334CF_GAMES_STOPPED (detail in {WORK}/games.txt, sealed)")
    (data / WORK / "games_done").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T334CF_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the reading
def load(data, k):
    """(the candidate's, the adopted eval's pair scores, the chunk names): every file as recorded, every chunk its 100
    games on its own net, the same openings and colours on both sides."""
    rows, names = {}, None
    for a in ARMS:
        ch = chunks_of(data, a, k)
        if any(not t106.complete(t) for _, t in ch):
            stop(f"T334CF_INCOMPLETE {a}")
        j.check_used_sha([p for _, t in ch for p in j.files_of(t)], data / WORK / "done_sha", "T334CF_TSV_CHANGED")
        rows[a] = [j.side_rows(c, t, SIDES[a][0]) for c, t in ch]
        if any(len(r) != GAMES for r in rows[a]):
            stop(f"T334CF_SHORT {a}")
        names = names or [t.name for _, t in ch]
    key = lambda rs: [[(r["opening_seed"], r["opening"], r["color"]) for r in x] for x in rs]  # noqa: E731
    if key(rows["cand"]) != key(rows["ref"]):
        stop("T334CF_OPENINGS the two sides do not play the same openings")
    a, b = cf.pair_scores(rows["cand"]), cf.pair_scores(rows["ref"])
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        stop("T334CF_SHORT pairs")
    return a, b, names


def judge(a, b, names, k):
    """Rule A on the two point estimates (t323cf_confirm's, unchanged); the rest is description."""
    routine = cf.compare_routine(a, b, names, BOOT_SEED)
    mi = cf.positions(names, ("micro",))
    micro = t260.compare(a[mi], b[mi], BOOT_SEED + 1)
    if (routine["pairs"], len(mi)) != (800, 400):
        stop("T334CF_SHORT not 800 and 400 pairs")
    res = dict(task=TAG, candidate=SIDES["cand"][0], ref=SIDES["ref"][0], sets=[f"cf{k}"], anchors=ANCHORS,
               routine=routine, micro=micro, final=cf.rule(routine["delta"], micro["delta"]),
               rule="ADOPT_CANDIDATE iff routine.delta > 0 and micro.delta > 0 (point estimates; intervals described)",
               desc={"all_three": cf.compare_all(a, b, names, BOOT_SEED + 2)})
    for n, y in enumerate(ALL3):
        i = cf.positions(names, (y,))
        r = dict(micro) if y == "micro" else t260.compare(a[i], b[i], BOOT_SEED + 3 + n)
        res["desc"][y] = dict(r, score={"candidate": float(np.mean(a[i])), "ref": float(np.mean(b[i]))})
        res[f"delta_{y}"] = r["delta"]
    return res


def decide():
    logs = std_frame.paths()[2]
    if (logs / RESULT).exists():
        stop(f"{logs / RESULT} exists; decide runs once")
    lock = logs / (RESULT + ".lock")                        # as t323cf_confirm.decide
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stop(f"T334CF_DECIDE_TWICE {lock} exists; another decide runs (remove it by hand only if none does)")
    try:
        decide_once()
    finally:
        os.close(fd)
        os.unlink(lock)


def decide_once():
    repo, data, logs, *_ = std_frame.paths()
    out = logs / RESULT
    st = check_start(repo, data, logs)
    rc = data / "work/queue/xeon/done" / (jobs()["games"] + ".rc")
    if not (data / WORK / "games_done").exists() or not rc.exists() or rc.read_text().split()[:1] != ["0"]:
        stop("T334CF_NOT_DONE the games job did not end with 0: queue it again (it takes what finished)")
    check_adopted(repo)
    try:
        res = judge(*load(data, st["set"]), st["set"])
    except BaseException as e:   # noqa: B036
        (data / WORK / "decide_stop_detail.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
        (data / WORK / "decide_stop.txt").write_text(stop_line(e) + "\n", encoding="utf-8")
        stop(f"T334CF_READ_STOPPED (detail in {WORK}/decide_stop.txt, sealed)")
    main = verdict_of(data, logs)
    res["adopted_at_decide"] = check_adopted(repo)          # once more, just before the result is written
    res.update(net_sha=SIDES["cand"][1], ref_net_sha=SIDES["ref"][1], engine=ENGINE, engine_sha=ENGINE_SHA,
               main_verdict={x: main[x] for x in ("final", "delta", "ci", "delta_coco", "delta_aoba")},
               start_head=st["head"], boot_seed=BOOT_SEED, at=time.strftime("%F %T"))
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)                                       # fails if a results file is there: one reading
    os.unlink(tmp)
    print(f"T334CF_RESULT written to {RESULT}", flush=True)


def enqueue(data, logs, key):
    q, name = data / "work/queue/xeon", jobs()[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T334CF_ENQUEUE already queued: {name}", flush=True)
        return
    rc = q / "done" / (name + ".rc")
    if rc.exists():
        mark = (data / WORK / "games_done") if key == "games" else (logs / RESULT)
        if rc.read_text().split()[:1] == ["0"] and mark.exists():
            print(f"T334CF_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
    tmp = q / "pending" / (name + ".tmp")
    tmp.write_text(f"set -e\n{PIN} $VENV_PY experiments/avg_teacher/t334cf_confirm.py {key}\n", encoding="utf-8")
    os.replace(tmp, q / "pending" / name)
    print(f"T334CF_ENQUEUED {name}", flush=True)


def match():
    """MATCH / DIFFER of the t334cf_ TSVs here and on the Xeon: no name, no count."""
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T334CF_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{x.split()[1]} {x.split()[0]}" for x in r.stdout.splitlines() if x.strip()]
    d = t318.t302.digest_lines
    print(f"T334CF_MATCH {'MATCH' if here and d(here) == d(there) else 'DIFFER'} {d(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test (made-up files only)
def fake_verdict():
    (cand, csha), (ref, rsha) = SIDES["cand"], SIDES["ref"]
    st = dict(head="h", net=csha, ref_net=rsha, engine=ENGINE_SHA)
    return dict(final="STRONGER", ci=[11.8, 34.7], delta=23.4, delta_coco=18.2, delta_aoba=28.5, candidate=cand, ref=ref,
                net_sha=csha, ref_net_sha=rsha, engine_sha=ENGINE_SHA, start_head="h"), st


def selftest():
    import contextlib
    import io
    import tempfile
    t260.BOOT = 500
    repo = std_frame.paths()[0]
    assert (N_SIDE, N_PAIRS, JOB_NO) == (24, 1200, (6402, 6403)) and seeds_of(884) == cf.SETS["cf884"]
    assert ANCHORS == {"coco": 112_000, "aoba": 80_000, "micro": 62_000} and "task334_" in j.NONCE_JOBS
    assert seeds_of(898) == tuple(20_898_000 + 100 * i for i in range(8))
    assert not [f for f in watched(repo) if "t336" in f or "t337" in f]
    # the set: cf898 unless another tool's file (a .part, a fill) draws one of 20898000 .. 20898749; then the next
    assert pick_set(["t334cf_cf898_x_c00_seed20898000_n100.tsv", "t323_cf890_x_c07_seed20890700_n100.tsv"]) == 898
    assert pick_set(["zz_cf898_x_c07_seed20898700_n100_fill064.tsv"]) == 899
    assert pick_set(["zz_seed20898749_n2.tsv.part", "zz_seed20899000_n100.tsv"]) == 900
    assert pick_set(["zz_seed20898050_n100.tsv"]) == 899           # between two chunks: the whole range counts
    assert pick_set(["zz_seed20898750_n2.tsv", "zz_seed20897950_n100.tsv"]) == 898
    # the verdict
    good, st = fake_verdict()
    assert verdict_problem(good, st) is None
    for w in ("STRONGER_ANCHOR_ONLY", "NOT_SHOWN", "WEAKER", None):
        assert "no confirmation" in verdict_problem(dict(good, final=w), st)
    assert "own numbers" in verdict_problem(dict(good, delta_coco=5.6), st)
    assert "names" in verdict_problem(dict(good, ref="x"), st)
    for x in ("net_sha", "ref_net_sha", "engine_sha"):
        assert "fingerprints" in verdict_problem(dict(good, **{x: "0" * 64}), st)
    assert "fingerprints" in verdict_problem(good, dict(st, net="0" * 64))
    assert "start record" in verdict_problem(dict(good, start_head="y"), st)
    assert OWNER.fullmatch("owner_task334_confirm_ref_fill2_0123456789ab") and \
        not OWNER.fullmatch("owner_task334_judge_0123456789ab")
    assert stop_line(SystemExit("T334CF: T334CF_TSV_CHANGED t334cf_cf898_x_c00_seed1_n100_fill###.tsv")) == \
        "STOP SystemExit T334CF_TSV_CHANGED t334cf_cf898_x_c00_seed1_n100"
    me, real_paths = globals(), std_frame.paths
    real = {k: me[k] for k in ("SIDES", "ENGINE_SHA")}
    real_look = t323.adopted_now
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        try:
            with contextlib.redirect_stdout(io.StringIO()):       # the made-up run's marks stay out of the launch log
                selftest_files(repo, d)
        finally:
            std_frame.paths, t323.adopted_now = real_paths, real_look
            me.update(real)
    print(f"T334CF_SELFTEST ok chunks={N_SIDE}x2 pairs={N_PAIRS}", flush=True)


def selftest_files(repo, d):
    me = globals()
    j.fake_root(d)
    (d / ENGINE).parent.mkdir(parents=True, exist_ok=True)
    (d / ENGINE).write_bytes(b"e")
    me["ENGINE_SHA"] = t309.sha256(d / ENGINE)
    me["SIDES"] = {a: (n, t323.net_sha(d, n)) for a, (n, _) in SIDES.items()}
    (d / WORK).mkdir(parents=True)
    # the verdict's files, the nets
    j.expect_stop(lambda: verdict_of(d, d), "T334CF_NO_VERDICT")
    res, st0 = fake_verdict()
    (d / j.WORK).mkdir(parents=True)
    (d / j.WORK / "start_code.json").write_text(json.dumps(st0))
    (d / j.RESULT).write_text(json.dumps(dict(res, final="NOT_SHOWN")))
    j.expect_stop(lambda: verdict_of(d, d), "T334CF_NO_VERDICT")
    (d / j.RESULT).write_text(json.dumps(res))
    assert verdict_of(d, d) == res
    assert "missing" in nets_problem(d)
    (d / j.TRAIN_DONE).write_text(json.dumps({SIDES["cand"][0]: SIDES["cand"][1]}))
    assert nets_problem(d) is None
    (d / ENGINE).write_bytes(b"another build")
    assert nets_problem(d) == f"{ENGINE} changed"
    (d / ENGINE).write_bytes(b"e")
    # the start record: unchanged passes; the results file written again, a changed net and changed code stop
    rec = dict(head="x" * 40, set=898, sides={a: list(v) for a, v in SIDES.items()}, engine=ENGINE_SHA,
               verdict_sha=t318.sha_file(d / j.RESULT), files=snapshot(repo))
    f = d / WORK / "start_code.json"
    f.write_text(json.dumps(rec))
    assert check_start(repo, d, d)["set"] == 898
    (d / j.RESULT).write_text(json.dumps(dict(res, delta=24.0)))
    j.expect_stop(lambda: check_start(repo, d, d), "T334CF_CHANGED")
    (d / j.RESULT).write_text(json.dumps(res))
    f.write_text(json.dumps(dict(rec, files=dict(rec["files"], **{"scripts/env.sh": "0"}))))
    j.expect_stop(lambda: check_start(repo, d, d), "T334CF_CHANGED")
    f.write_text(json.dumps(rec))
    # the commands: the two sides differ in --a-eval only; from Task 318's cf884 in the seed and the net
    ch = {a: chunks_of(d, a, 898) for a in ARMS}
    for (c, t), (e, u), (_, t0) in zip(ch["cand"], ch["ref"], cf.ref_chunks(d)):
        assert [c[i - 1] for i, (x, y) in enumerate(zip(c, e)) if x != y] == ["--a-eval"] and len(c) == len(e)
        assert t.name.startswith("t334cf_cf898_" + j.CAND + "_") and u.name.startswith("t334cf_cf898_" + j.REF + "_")
        assert cf.anchor_of(t.name) == cf.anchor_of(u.name) == cf.anchor_of(t0.name) and "_seed20898" in t.name
    assert sorted({int(c[c.index("--seed") + 1]) for c, _ in ch["cand"]}) == list(seeds_of(898))
    # made-up games: one candidate chunk ends early and is filled
    for a in ARMS:
        for c, t in ch[a]:
            t279c.fake_tsv(t, int(c[c.index("--seed") + 1]), GAMES)
            j.write_header(t, c, SIDES[a][0])
    c0, t0 = ch["cand"][0]
    s0 = int(c0[c0.index("--seed") + 1])
    t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
    j.write_header(t0, c0, SIDES["cand"][0])
    record_sha(d, own_tsvs(d))
    j.expect_stop(lambda: load(d, 898), "T334CF_SHORT")
    (fc, ft), = t279c.fills_needed(ch["cand"])
    t279c.fake_tsv(ft, s0, 64, k0=36)
    j.write_header(ft, fc, SIDES["cand"][0])
    j.expect_stop(lambda: load(d, 898), "T334CF_TSV_CHANGED")      # a fill nobody recorded
    record_sha(d, own_tsvs(d))
    a, b, names = load(d, 898)
    assert len(a) == N_PAIRS and np.allclose(a, b) and judge(a, b, names, 898)["final"] == "NOT_CONFIRMED"   # 0 is not > 0
    # the rule: both points above 0; micro alone below is not enough, nor the routine two alone; the sign's direction
    mi = cf.positions(names, ("micro",))
    up, down = np.clip(b + 0.05, 0, 1), np.clip(b - 0.05, 0, 1)
    mixed, other = up.copy(), down.copy()
    mixed[mi], other[mi] = down[mi], up[mi]
    r = judge(up, b, names, 898)
    assert r["final"] == "ADOPT_CANDIDATE" and set(r["desc"]) == {"all_three", *ALL3} and r["delta_micro"] == r["micro"]["delta"]
    assert min(r["delta_coco"], r["delta_aoba"], r["delta_micro"]) > 0 and r["desc"]["coco"]["score"]["candidate"] > \
        r["desc"]["coco"]["score"]["ref"]
    assert all(judge(x, b, names, 898)["final"] == "NOT_CONFIRMED" for x in (mixed, other, down))
    # a changed file, the other side's net in a header, other openings, a missing chunk
    (c, t), done = ch["ref"][0], d / WORK / "done_sha"
    keep = t.read_bytes()

    def put(body):
        t.write_bytes(body)
        (done / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n")
    t.write_bytes(keep + b"\n")
    j.expect_stop(lambda: load(d, 898), "T334CF_TSV_CHANGED")
    j.expect_stop(lambda: record_sha(d, [t]), "T334CF_TSV_CHANGED")
    put(keep.replace(SIDES["ref"][0].encode(), SIDES["cand"][0].encode()))
    j.expect_stop(lambda: load(d, 898), "T334J_HEADER")
    put(keep.replace(b"\top3\n", b"\topX\n"))
    j.expect_stop(lambda: load(d, 898), "T334CF_OPENINGS")
    put(keep)
    assert len(load(d, 898)[0]) == N_PAIRS
    t.rename(t.with_suffix(".tsv.part"))
    j.expect_stop(lambda: load(d, 898), "T334CF_INCOMPLETE")
    t.with_suffix(".tsv.part").rename(t)
    # decide: not before the games; the adopted eval changed (also between the two looks) -> no result; once
    now, q = SIDES["ref"][0], d / "work/queue/xeon"
    for x in ("pending", "running", "done"):
        (q / x).mkdir(parents=True, exist_ok=True)
    t323.adopted_now = lambda repo: now
    j.expect_stop(decide, "T334CF_NOT_DONE")
    (q / "done" / (jobs()["games"] + ".rc")).write_text("0 x\n")
    (d / WORK / "games_done").write_text("x")
    for calls in (["task999_x"], [SIDES["cand"][0]], [now, "task999_x"]):
        left = list(calls)
        t323.adopted_now = lambda repo: left.pop(0)
        j.expect_stop(decide, "T334CF_ADOPTED_CHANGED")
        assert not (d / RESULT).exists() and not left
    t323.adopted_now = lambda repo: now
    lock = d / (RESULT + ".lock")
    assert not lock.exists()                                       # every stop above gave it back
    lock.write_text("")
    j.expect_stop(decide, "T334CF_DECIDE_TWICE")
    assert lock.exists() and not (d / RESULT).exists()
    lock.unlink()
    decide()
    assert not lock.exists()
    r = json.loads((d / RESULT).read_text())
    assert (r["candidate"], r["ref"], r["final"], r["adopted_at_decide"]) == (j.CAND, j.REF, "NOT_CONFIRMED", now)
    assert r["main_verdict"]["final"] == "STRONGER" and r["net_sha"] == SIDES["cand"][1]
    j.expect_stop(decide, "decide runs once")
    # games: both sides' readiness comes before the first side's games; a stop leaves one fixed mark
    seen = []
    fake = dict(ready=lambda arm, job: seen.append(("ready", arm)), preflight=lambda *a: None, hold_lock=lambda *a: None,
                play=lambda data, logs, ch, arm: seen.append(("play", arm)), return_stale_locks=lambda: None,
                sealed_ok=lambda *a: None, all_names=lambda *a: [], shm_clean=lambda *a: None)
    real = {k: globals()[k] for k in fake}
    me.update(fake)
    try:
        games()
        assert seen == [("ready", "cand"), ("ready", "ref"), ("play", "cand"), ("play", "ref")], seen
        me["all_names"] = lambda *a: ["zz_seed20898000_n100.tsv"]
        j.expect_stop(games, "T334CF_GAMES_STOPPED")
        assert (d / WORK / "games.txt").read_text().splitlines()[-1] == "STOP SystemExit T334CF_NOT_FRESH -"
    finally:
        me.update(real)
    # play: the fills are asked for, no count in the marks; the sealed prefix; one `games` at a time; the queue
    import contextlib
    import io
    asked, real_xeon, buf = [], xeon, io.StringIO()
    me["xeon"] = lambda mine, job, arm: asked.append((job, arm, len(mine)))
    try:
        with contextlib.redirect_stdout(buf):
            play(d, d, ch["cand"], "cand")
            ft.unlink()
            j.expect_stop(lambda: play(d, d, ch["cand"], "cand"), "T334CF_FILL_LEFT")
    finally:
        me["xeon"] = real_xeon
    assert buf.getvalue() == "T334CF_FILLS_CHECKED\n" and asked[0] == ("task334_confirm_cand", "cand", N_SIDE)
    assert [x[0] for x in asked[2:]] == [f"task334_confirm_cand_fill{i}" for i in range(1, FILL_ROUNDS + 1)]
    j.expect_stop(lambda: sealed_ok(d), "T334CF_NOT_SEALED")
    (d / t318.SEALED_PREFIXES).parent.mkdir(parents=True, exist_ok=True)
    (d / t318.SEALED_PREFIXES).write_text("t334_\n")
    j.expect_stop(lambda: sealed_ok(d), "T334CF_NOT_SEALED")
    (d / t318.SEALED_PREFIXES).write_text("t334cf_\n")
    sealed_ok(d)
    held = hold_lock(d)
    j.expect_stop(lambda: hold_lock(d), "T334CF_TWICE")
    os.close(held)
    enqueue(d, d, "games")                                         # done (rc 0 and games_done): not queued again
    assert not list((q / "pending").iterdir())
    enqueue(d, d, "decide")
    assert (q / "pending" / "6403_t334cf_confirm_decide.sh").read_text().endswith("t334cf_confirm.py decide\n")
    (d / WORK / "games_done").unlink()
    enqueue(d, d, "games")
    assert (q / "pending" / "6402_t334cf_confirm_games.sh").read_text().endswith("t334cf_confirm.py games\n")


def main():
    a = sys.argv[1:]
    repo, data, logs, *_ = std_frame.paths()
    if a == ["selftest"]:
        selftest()
    elif a == ["preflight"]:
        print(f"T334CF_PREFLIGHT ok set=cf{look(repo, data, logs)}", flush=True)
    elif a == ["start"]:
        mark_start(repo, data, logs)
    elif a == ["games"]:
        games()
    elif a == ["decide"]:
        decide()
    elif a == ["match"]:
        match()
    elif a in (["enqueue", "games"], ["enqueue", "decide"]):
        enqueue(data, logs, a[1])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
