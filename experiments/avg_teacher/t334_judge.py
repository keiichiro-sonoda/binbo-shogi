#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run: it reads the copies beside it and the shared
modules of experiments/alphazero.

Task 334 (reports/task334_avg_full.md, section 3): the yardstick verdict of the adopted recipe trained on the adopted
eval's own rows with the averaged values (task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst, t334_avg_full.py) against the
adopted eval task313_base_dk15b-full-sfnn1536-e8 (the same rows, order, seed and updates with DL Suisho 15b's values and
float32 Adam moments), and beside it against Task 324's task324_base_dk15b-full-sfnn1536-e8-halfst (DL Suisho 15b's
values and the same float16 moments: only the values differ).
ONLY THE CANDIDATE IS PLAYED: the adopted side is Task 323's candidate side, already played on cf885 .. cf890 (COCO
@112k, AobaNNUE @80k, 100k nodes, the SFNN 1536 build of Task 318's frame, default hash, --isready-each-game 1; t323_
TSVs with their fills, sha256 in work/task323/judge/done_sha/), reused as the base (the rule of 12/10: reuse the
base's games, knowing the weaknesses).

96 chunks, 4,800 pairs. Delta = Elo(candidate) - Elo(base), bootstrap over the 2,400 openings (both yardsticks' pairs
of an opening, both sides, together), 10,000 draws, 2.5 / 97.5 percentiles, seed 33432700; Delta_C = the same on COCO's
2,400 pairs only (AobaNNUE is built from AobaZero's values, as half of the candidate's teacher is). One word:
    lower > 0 and Delta_C >= 5.7   STRONGER
    lower > 0 otherwise            STRONGER_ANCHOR_ONLY
    upper < 0                      WEAKER
    else                           NOT_SHOWN            (an edge within 1e-9 of 0 is on the NOT_SHOWN side)
The per-yardstick numbers are always written beside it. The word is the only word: it decides the road to the adoption.

`vs_half` (a description, no word): Delta_v = Elo(candidate) - Elo(Task 324's net) on the same 4,800 pairs (that net's
t324c_ files of stage (c)'s verdict, read only, checked as the base's), its range (seed 33432710), per yardstick, and
with the borrowed training noise; what is said about the VALUES' effect reads only this (report 3.1).

Copied from t327_judge.py (reviewed, run and checked: Task 327). What changed: names t334_, the candidate and its
export record, job numbers 6400 / 6401, the seeds, the word above (Task 327's three words, and COCO's half line as Task
332's), the training's own mark work/task334/train_done must name the net (as t329_judge.py), the games wait for the
maintainer's mark work/task334/judge/XEON_OK (Task 327: another verdict's queue records), the fresh check also allows
t327_, t329_ and t332_ (earlier verdicts on the same sets). The base's commands are exactly t323.cand_chunks; the
candidate's are those with --a-eval changed, nothing else (checked). The base's files are read and checked (sha256 =
Task 323's done_sha record, headers = the commands, 100 games with fills, no error game), never played, never written.

Sealed: t334_ in work/monitor/sealed_prefixes.txt; the games job's whole output in work/task334/judge/games.txt;
the queue log gets fixed marks only; decide writes logs/task334_judge_results.json and prints only
T334J_RESULT written. The Xeon's /dev/shm: as t327_judge.py.

    python t334_judge.py selftest [quick]
    python t334_judge.py start | games | decide | preflight | match
    python t334_judge.py enqueue games|decide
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
import t260_time2x as t260  # noqa: E402  (BOOT, delta, compare)
import t279_confirm as t279c  # noqa: E402  (rows_of, stack, fills_needed; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, imported_files, not_head, sha256; never modified)
import t313cf_confirm as t313cf  # noqa: E402  (headers_problem, SEED_TSV; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds; never modified)
import t318_recalibrate as t318  # noqa: E402  (sha_file, error_games, after_games, SEALED_PREFIXES; never modified)
import t323_judge as t323  # noqa: E402  (the base's chunks and the pure readers; never modified)
import xeon_frame  # noqa: E402

TAG = "task334"
PREFIX = "t334_"
CAND = "task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst"         # = t334_avg_full.NAME (checked in the selftest)
TRAIN_DONE = "work/task334/train_done"                     # t334_avg_full.py train: {name: sha256} after its checks
CAND_STAMPS = "work/task334/exports.json"                  # t334_avg_full.py's export record
REF = t323.CAND                                            # task313_base_dk15b-full-sfnn1536-e8: the adopted eval now
REF_SHA = t323.CAND_SHA                                    # 26e979e2...
REF_PREFIX = t323.PREFIX                                   # t323_
HALF_REF = "task324_base_dk15b-full-sfnn1536-e8-halfst"    # DK with the float16 moments (Task 324 stage (c))
HALF_SHA = "fd40bb4baf963b76266d987f2143e35d0354d5eeaeb1d9b44f43d3f33624f068"
HALF_PREFIX, HALF_WORK, HALF_RESULT = "t324c_", "work/task324/c/judge", "task324c_judge_results.json"
OTHER_PREFIXES = ("t326_", "t324c_", "t327_", "t329_", "t332_")   # earlier verdicts on the same sets
T323_DONE_SHA = t323.DONE_SHA                              # work/task323/judge/done_sha
T323_START = t323.START                                    # work/task323/judge/start_code.json
T323_RESULT = t323.RESULT                                  # logs/task323_judge_results.json (opened 12/11 09:23)
ENGINE, ENGINE_SHA = t323.ENGINE, t323.ENGINE_SHA          # the SFNN 1536 build, 1a66797f...
SETS = t323.SETS                                           # cf885 .. cf890
ANCHORS, ROUTINE = t323.ANCHORS, t323.ROUTINE              # coco 112k, aoba 80k
N_SIDE = t323.N_SIDE                                       # 96 chunks a side
GAMES = std_frame.CHUNK
N_PAIRS = N_SIDE * GAMES // 2                              # 4,800
N_OPENINGS = N_PAIRS // 2                                  # 2,400
HALF_SEED = 33432710                                       # candidate - Task 324's net; +1 / +2 per yardstick
BOOT_SEED = 33432700                                       # main; +1 / +2 per yardstick, +3 / +4 halves
CLEAN = "coco"                                             # Delta_C: no record that it is made from AobaZero
HALF = 5.7                                                 # half of 1.96 x 5.84 = 11.4 (report 3.1)
WORDS = ("STRONGER", "STRONGER_ANCHOR_ONLY", "WEAKER", "NOT_SHOWN")
SIGMA = 7.6                                                # borrowed training noise (HalfKP 512), a description only
EPS_ELO = 1e-9
PARALLEL = 19
FILL_ROUNDS = t279c.FILL_ROUNDS
HIGH_SCORE = 0.8                                           # the recalibration mark (evaluation_protocol 7): described only
FIRST_HALF, HALVES = t323.FIRST_HALF, t323.HALVES
JOB_NO = (6400, 6401)
WORK = "work/task334/judge"
RESULT = "task334_judge_results.json"
JOB = "task334_judge"
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t323.NONCE_JOBS, "task324_", "task325_", "task326_", "task324c_", "task327_", "task328_",
              "task329_", "task332_", "task334_")          # jobs ending with DONE_<nonce>


def stop(msg):
    raise SystemExit(f"T334J: {msg}")


def jobs():
    g, d = JOB_NO
    return {"games": (f"{g}_t334_judge_games.sh", ("games",)), "decide": (f"{d}_t334_judge_decide.sh", ("decide",))}


# ---------------------------------------------------------------- the name and the frame
def name_problems(repo, data, adopted=None):
    """Why this verdict is not against the adopted eval in Task 323's frame now; [] if it is."""
    bad = []
    now = adopted or t323.adopted_now(repo)
    if now != REF:
        bad.append(f"the adopted eval is {now}, not {REF}")
    if std_frame.NODES != 100_000 or ANCHORS != std_frame.ANCHORS_TASK318 or list(ANCHORS) != list(ROUTINE):
        bad.append("the candidate's or the yardsticks' nodes")
    bad += t323.pin_problems(repo, data)
    if REF == CAND:
        bad.append("the candidate is the adopted eval")
    return bad


def check_name(repo, data):
    bad = name_problems(repo, data)
    if bad:
        stop(f"T334J_REF_UNUSABLE {bad[:5]}")


# ---------------------------------------------------------------- chunks
def ref_chunks(data):
    """The base: exactly the commands and files Task 323 played for this net (t323.cand_chunks)."""
    out = t323.cand_chunks(data)
    for c, t in out:
        a = [str(x) for x in c]
        if a[a.index("--a-eval") + 1] != str(data / "eval_dirs" / REF) or a[a.index("--a-bin") + 1] != str(data / ENGINE):
            stop(f"{t.name} is not the adopted eval on the SFNN 1536 build")
        if not t.name.startswith(REF_PREFIX) or REF not in t.name:
            stop(f"{t.name} is not one of Task 323's files of the adopted eval")
    if len(out) != N_SIDE or len({t.name for _, t in out}) != N_SIDE:
        stop(f"{len(out)} base chunks, expected {N_SIDE}")
    return out


def chunks_of(data, name_, prefix):
    """The base's commands with --a-eval changed to `name_`, nothing else (checked); names <prefix><set>_<name_>_..."""
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        b = list(a)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / name_)
        if t.name.count(REF) != 1:
            stop(f"{t.name} has the base's name more than once")
        name = prefix + t.name[len(REF_PREFIX):].replace(REF, name_)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or len(a) != len(b):
            stop(f"{name}: more than --a-eval differs")
        out.append((b, t.with_name(name)))
    if len({t.name for _, t in out}) != N_SIDE:
        stop("the chunk names are not unique")
    return out


def cand_chunks(data):
    return chunks_of(data, CAND, PREFIX)


def eval_of(c):
    a = [str(x) for x in c]
    name = Path(a[a.index("--a-eval") + 1]).name
    if name != CAND:
        stop(f"a command's A side is {name}")
    return name


headers_problem = t313cf.headers_problem


# ---------------------------------------------------------------- fresh sets
def my_ranges():
    return sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)


def fresh_problems(names):
    """Names (here and on the Xeon: .tsv, .part, .bad-..., fills) other than t323_ (the base, both of Task 323's sides),
    t326_, t324c_, t327_, t329_, t332_ (earlier verdicts on the same sets) and t334_ that draw an opening of cf885 ..
    cf890."""
    mine = my_ranges()
    other = []
    for name in names:
        m = t313cf.SEED_TSV.search(name)
        if not m or name.startswith(PREFIX) or name.startswith(REF_PREFIX) or name.startswith(OTHER_PREFIXES):
            continue
        lo, hi = int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)
        if any(lo < b and a < hi for a, b in mine):
            other.append(re.sub(r"(_fill\d+)?\.tsv.*$", "", name))
    return sorted(set(other))


def fresh_check(logs, remote_names):
    other = fresh_problems([p.name for p in logs.glob("*.tsv*")] + list(remote_names))
    if other:
        stop(f"T334J_NOT_FRESH another tool played openings of cf885 .. cf890: {other[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T334J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the base (Task 323's candidate side), read only
def side_rows(c, t, eval_name):
    """A chunk with its fills: all 100 games, no fault game, headers = the command."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T334J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T334J_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_name}"):
        stop(f"T334J_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def files_of(t):
    return [t, *sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))]


def check_used_sha(tsvs, records, code="T334J_TSV_CHANGED"):
    for t in tsvs:
        rec = records / (t.name + ".sha256")
        if not rec.exists() or rec.read_text(encoding="utf-8").strip() != t318.sha_file(t):
            stop(f"{code} {hide_fill(t.name)} is not as its games job recorded it")


def ref_problems(data):
    """Task 323's records of the base: its start record and results file name this net and build; [] if so."""
    bad = []
    try:
        st = json.loads((data / T323_START).read_text(encoding="utf-8"))
        res = json.loads((std_frame.paths()[2] / T323_RESULT).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"Task 323's records: {e!r}"[:120]]
    if (st.get("net"), st.get("engine")) != (REF_SHA, ENGINE_SHA):
        bad.append("Task 323's start record")
    if (res.get("net_sha"), res.get("engine_sha"), res.get("candidate")) != (REF_SHA, ENGINE_SHA, REF):
        bad.append("Task 323's results file")
    if t323.net_sha(data, REF) != REF_SHA:
        bad.append(f"eval_dirs/{REF}/nn.bin")
    return bad


def played_scores(data, chunks, name_, done_sha):
    """An already played side's rows in chunk order, every file checked against its own verdict's records (never
    written)."""
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T334J_REF_UNUSABLE {len(missing)} played files missing, e.g. {missing[:1]}")
    check_used_sha([p for _, t in chunks for p in files_of(t)], done_sha, "T334J_REF_CHANGED")
    rows = [side_rows(c, t, name_) for c, t in chunks]
    if any(len(r) != GAMES for r in rows):
        stop("T334J_REF_UNUSABLE a played chunk without its 100 games")
    return rows


def ref_scores(data):
    """The base's (Task 323's candidate side)."""
    bad = ref_problems(data)
    if bad:
        stop(f"T334J_REF_UNUSABLE {bad[:3]}")
    chunks = ref_chunks(data)
    return chunks, played_scores(data, chunks, REF, data / T323_DONE_SHA)


def half_problems(data):
    """Task 324 stage (c)'s records name its net and this build; [] if so."""
    try:
        st = json.loads((data / HALF_WORK / "start_code.json").read_text(encoding="utf-8"))
        res = json.loads((std_frame.paths()[2] / HALF_RESULT).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"Task 324's records: {e!r}"[:120]]
    bad = []
    if (st.get("net"), st.get("engine"), st.get("ref_net")) != (HALF_SHA, ENGINE_SHA, REF_SHA):
        bad.append("Task 324's start record")
    if (res.get("net_sha"), res.get("engine_sha"), res.get("candidate")) != (HALF_SHA, ENGINE_SHA, HALF_REF):
        bad.append("Task 324's results file")
    return bad


def half_scores(data):
    """Task 324's net (its stage (c)'s candidate side)."""
    bad = half_problems(data)
    if bad:
        stop(f"T334J_REF_UNUSABLE {bad[:3]}")
    chunks = chunks_of(data, HALF_REF, HALF_PREFIX)
    return chunks, played_scores(data, chunks, HALF_REF, data / HALF_WORK / "done_sha")


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [os.path.normpath(f"experiments/alphazero/{n}") for x in ("t334_judge.py", "t334_avg_full.py")
             for n in t309.imported_files(here, f"../avg_teacher/{x}")]
    files += ["experiments/avg_teacher/t334_judge_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def cand_stamp(data):
    p = data / CAND_STAMPS
    return json.loads(p.read_text(encoding="utf-8")).get(CAND) if p.exists() else None


def problems(repo, data, start):
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != start["engine"]:
        bad.append(f"engine {ENGINE}")
    if t323.net_sha(data, CAND) != start["net"] or cand_stamp(data) != start["net"]:
        bad.append(f"net {CAND}")
    if t323.net_sha(data, REF) != start["ref_net"]:
        bad.append(f"net {REF}")
    return bad


def check_code(repo, data):
    f = data / WORK / "start_code.json"
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, start)
    if bad:
        stop(f"T334J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T334J_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def preflight(repo, data, xeon=True):
    logs = std_frame.paths()[2]
    check_name(repo, data)
    chunks = cand_chunks(data)
    t323.frame_checks(chunks, xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


XEON_OK = f"{WORK}/XEON_OK"                                # the maintainer's mark: the Xeon is handed to this verdict


def before_problem(data):
    """Report section 3.2: the games only after the maintainer gave the Xeon to this verdict (other games on it, such as
    Task 333's on a clock, would share its cores)."""
    return None if (data / XEON_OK).exists() else f"T334J_XEON_NOT_GIVEN {XEON_OK} is missing (put by hand)"


def train_done_problem(data, net):
    """Why the net now is not the one the training's checks passed (t329_judge.train_done_problem); None if it is."""
    try:
        rec = json.loads((data / TRAIN_DONE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{TRAIN_DONE} is missing or unreadable (t334_avg_full.py train has not passed)"
    return None if rec == {CAND: net} else "the net is not the one the training's checks recorded"


def mark_start(repo, data):
    if before_problem(data):
        stop(before_problem(data))

    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    if git("status", "--porcelain", "--", *files).strip():
        stop("watched code is not committed")
    odd = t309.not_head(repo, files)
    if odd:
        stop(f"watched files are not HEAD's content: {odd[:5]}")
    sealed_ok(data)
    if t309.sha256(data / ENGINE) != ENGINE_SHA:
        stop(f"{ENGINE} is not Task 309's build")
    net = t323.net_sha(data, CAND)
    if net is None or cand_stamp(data) != net:
        stop(f"{CAND}'s nn.bin is not t334_avg_full.py's export")
    if train_done_problem(data, net):
        stop(f"T334J_NOT_TRAINED {train_done_problem(data, net)}")
    ref_scores(data)                                     # both played sides' files and records (nothing shown)
    half_scores(data)
    preflight(repo, data)
    f = data / WORK / "start_code.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net, ref_net=REF_SHA), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T334J_START_HEAD {check_code(repo, data)['head']} chunks={N_SIDE} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task334_judge(?:_fill\d+)?)_([0-9a-f]{12})")


def stale_own_locks(listing, done):
    out = []
    for line in listing.split():
        m = OWNER.fullmatch(line.strip())
        if m and (m[1], m[2]) in done:
            out.append((line.strip(), m[1]))
    return out


def return_stale_locks():
    R = xeon_frame.REMOTE
    r = xeon_frame.ssh(f"ls -1 {R}/jobs/.busy 2>/dev/null; true", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T334J_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if not m:
            continue
        rc = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if rc == 255:
            stop(f"T334J_XEON_UNREACHABLE rc={rc} while looking for a lock's DONE")
        if rc == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T334J_LOCK_RETURNED {tag}", flush=True)


def ready_sh(name):
    R = xeon_frame.REMOTE
    return (f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{name}/nn.bin | cut -c1-64; echo ===; "
            f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{name}\\nsetoption name FV_SCALE value 16\\n"
            f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
            f"echo \"=== rc=$?\"")


def xeon(mine, job, start):
    """The SFNN build and the candidate's net copied to the Xeon, one clean readyok with the recorded sha256, then one
    remote job (Task 250's lock); the frame checked before and after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T334J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t323.frame_checks(mine)
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{CAND}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(ready_sh(CAND), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T334J_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T334J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, CAND, mine, PARALLEL, job)
    except BaseException:
        t318.after_games(mine)
        raise
    t318.after_games(mine)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T334J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T334J_JOB_DONE {job}", flush=True)


# ---------------------------------------------------------------- the Xeon's /dev/shm (no game value)
SHM_COUNT = ("find /dev/shm -maxdepth 1 -name 'sf_*' -user \"$(id -u)\" -printf '%s\\n' 2>/dev/null | "
             "awk '{n++; s+=$1} END {print n+0, s+0}'")


def shm_note(data, line):
    try:                                     # a note only: a failed write never stops the games (Codex r3 mid 2)
        p = data / WORK / "xeon_shm.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%F %T')} {line}\n")
    except OSError as e:
        print(f"T334J_SHM_NOTE_FAILED {type(e).__name__}", file=sys.stderr, flush=True)


def shm_clean_sh(shm="/dev/shm", engines=None, anywhere="|engines/*|*/engines/*"):
    """One remote shell: count this user's processes whose binary lies under engines/; with none, remove this user's
    regular files sf_* in shm (never other owners, never other names such as the 0-byte sfshm_*), and print the count
    and bytes removed. A note only: the caller never stops on it. anywhere: the extra command-line patterns (any engines/
    directory); the selftest leaves them out, since other engines may run on this machine meanwhile."""
    engines = engines or f"{xeon_frame.REMOTE}/engines"
    return (f"set -o pipefail; u=$(id -u); E0={engines}; E=$(readlink -f {engines}) || E={engines}; S={shm}; n=0; "
            "for p in /proc/[0-9]*; do [ \"$(stat -c %u \"$p\" 2>/dev/null)\" = \"$u\" ] || continue; "
            "[ \"${p#/proc/}\" = \"$$\" ] && continue; "
            "e=$(readlink \"$p/exe\" 2>/dev/null); a=$(tr '\\0' '\\n' < \"$p/cmdline\" 2>/dev/null | head -n 1); "
            "case \"$e\" in \"$E\"/*) n=$((n+1)); continue;; esac; "
            "case \"$a\" in \"$E\"/*|\"$E0\"/*" + anywhere + ") n=$((n+1));; esac; done; "
            "if [ \"$n\" -gt 0 ]; then echo \"kept engines_running=$n\"; exit 0; fi; "
            "f=$(find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" -printf '%s\\n' | "
            "awk '{n++; s+=$1} END {print n+0, s+0}') || { echo 'error count'; exit 3; }; "
            "find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" -delete || { echo \"error delete seen=$f\"; exit 3; }; "
            "l=$(find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" | wc -l) || { echo 'error left'; exit 3; }; "
            "echo \"removed_seen n_bytes=$f left=$l\"")


def shm_clean(data):
    try:
        r = xeon_frame.ssh(shm_clean_sh(), check=False, capture=True)
        shm_note(data, f"T334J_SHM_CLEAN rc={r.returncode} {r.stdout.strip()[:200]}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T334J_SHM_CLEAN error {type(e).__name__}")


def shm_report(data, where):
    try:
        r = xeon_frame.ssh(SHM_COUNT, check=False, capture=True)
        shm_note(data, f"T334J_SHM {where} n_bytes={r.stdout.strip() if r.returncode == 0 else 'rc=%d' % r.returncode}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T334J_SHM {where} error {type(e).__name__}")


# ---------------------------------------------------------------- stops (one line a person may read)
STOP_CODE = re.compile(r"\b(T334J_[A-Z0-9_]+|T323J_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|"
                       r"STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"((?:t334|t323)_cf8\d\d_\S+?_n100)")


def stop_line(e):
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    return re.sub(r"_fill\d+", "_fill###", str(text))


def own_tsvs(logs):
    return sorted(logs.glob(f"{PREFIX}*_{CAND}_*.tsv"))


def check_done_sha(data, tsvs):
    d = data / WORK / "done_sha"
    d.mkdir(parents=True, exist_ok=True)
    bad = []
    for t in tsvs:
        if not t106.complete(t):
            continue
        rec, h = d / (t.name + ".sha256"), t318.sha_file(t)
        if rec.exists():
            if rec.read_text(encoding="utf-8").strip() != h:
                bad.append(t.name)
        else:
            tmp = rec.with_suffix(".tmp")
            tmp.write_text(h + "\n", encoding="utf-8")
            os.replace(tmp, rec)
    if bad:
        stop(f"T334J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def hold_games_lock(data):
    import fcntl
    p = data / WORK / "games.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T334J_TWICE another `games` of this task runs on this machine")
    return fd


def games():
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    held = hold_games_lock(data)   # noqa: F841
    out = data / WORK / "games.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            chunks = preflight(repo, data)
            check_done_sha(data, own_tsvs(logs))
            shm_report(data, "before")
            xeon(chunks, JOB, start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T334J_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T334J_FAULT {t.name}: error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_of(c)}"):
                    stop(f"T334J_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T334J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T334J_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
                xeon(fills, f"{JOB}_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(side_rows(c, t, CAND)) != GAMES:
                    stop(f"T334J_SHORT {t.name}")
            return_stale_locks()
            shm_report(data, "after")
            shm_clean(data)                 # all games and fills are done (the rule of 12/11)
            shm_report(data, "after_clean")
            check_code(repo, data)
    except BaseException as e:   # noqa: B036
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T334J_GAMES_STOPPED the games or their check stopped (detail in {WORK}/games.txt, sealed)")
    print(f"T334J_JOB_DONE {JOB}", flush=True)
    (data / WORK / "games_done").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T334J_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdict (report section 9.4)
verdict = t323.verdict                                     # lower > EPS -> STRONGER, upper < -EPS -> WEAKER


def compare_openings(a, b, names, seed):
    return t323.compare_openings(a, b, names, seed)        # openings as the unit, both yardsticks' pairs together


def describe(a, b, names, seed, res):
    elo = t257.g.t240.elo
    res["per_anchor"], res["per_anchor_seeds"] = {}, [seed + 1, seed + 2]
    for k, y in enumerate(ROUTINE):
        idx = t323.slice_idx(names, lambda n, y=y: t323.anchor_of(n) == y)
        r = t260.compare(a[idx], b[idx], seed + 1 + k)
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        r["score"] = {"candidate": float(np.mean(a[idx])), "ref": float(np.mean(b[idx]))}
        r["candidate_above_0.8"] = bool(np.mean(a[idx]) > HIGH_SCORE)
        res["per_anchor"][y] = r
    res["halves"], res["halves_seeds"] = {}, [seed + 3, seed + 4]
    for k, (label, first) in enumerate(((HALVES[0], True), (HALVES[1], False))):
        keep = lambda n, first=first: (t323.set_of(n) in FIRST_HALF) == first  # noqa: E731
        idx = t323.slice_idx(names, keep)
        res["halves"][label] = compare_openings(a[idx], b[idx], [n for n in names if keep(n)], seed + 3 + k)
    lo, hi = res["ci"]
    se = (hi - lo) / (2 * 1.96)
    res["with_training_noise"] = dict(se=se, sigma=SIGMA, range=[res["delta"] - 1.96 * (se * se + SIGMA ** 2) ** 0.5,
                                                                 res["delta"] + 1.96 * (se * se + SIGMA ** 2) ** 0.5],
                                      note="a description: sigma borrowed from HalfKP 512 (two runs' difference)")
    return res


def word_of(ci, delta_c):
    """Section 3.1's one word from the pooled 95% range and COCO's own difference."""
    w = verdict(*ci)
    return "STRONGER_ANCHOR_ONLY" if w == "STRONGER" and not delta_c >= HALF else w


def judge(a, b, names, h=None):
    """Section 3.1: the word from the pooled 95% range (verdict) and COCO's difference (HALF); the rest is description.
    h: Task 324's net's pairs (vs_half; never part of the word)."""
    main = compare_openings(a, b, names, BOOT_SEED)
    res = dict(task=TAG, candidate=CAND, ref=REF, sets=list(SETS), anchors=ANCHORS, **main,
               ci_word=verdict(*main["ci"]), coco_half_line=HALF)
    describe(a, b, names, BOOT_SEED, res)
    d = {y: res["per_anchor"][y]["delta"] for y in ROUTINE}
    res.update(delta_coco=d[CLEAN], delta_aoba=d["aoba"], aoba_minus_coco=d["aoba"] - d[CLEAN])
    res["final"] = word_of(main["ci"], d[CLEAN])
    if h is not None:
        v = dict(ref=HALF_REF, **compare_openings(a, h, names, HALF_SEED))
        describe(a, h, names, HALF_SEED, v)
        d = {y: v["per_anchor"][y]["delta"] for y in ROUTINE}
        lo, hi = v["with_training_noise"]["range"]
        v.update(delta_coco=d[CLEAN], delta_aoba=d["aoba"], aoba_minus_coco=d["aoba"] - d[CLEAN],
                 value_range_excludes_0=bool(lo > 0 or hi < 0),      # sigma borrowed: report 3.1
                 note="a description, no word: only the rows' values differ between the two nets")
        res["vs_half"] = v
    return res


def cand_scores(repo, data):
    chunks = cand_chunks(data)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T334J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for c, t in chunks:
        if headers_problem(c, t, ENGINE, f"eval_dirs/{CAND}"):
            stop(f"T334J_HEADER {t.name}: the games played are not the commands")
    check_used_sha([p for _, t in chunks for p in files_of(t)], data / WORK / "done_sha")
    rows = [side_rows(c, t, CAND) for c, t in chunks]
    short = [t.name for (c, t), r in zip(chunks, rows) if len(r) != GAMES]
    if short:
        stop(f"T334J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
    return chunks, rows


def pairs(cand_rows, ref_rows, cand_chunks_):
    key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows]  # noqa: E731
    for (_, t), x, y in zip(cand_chunks_, cand_rows, ref_rows):
        if key(x) != key(y):
            stop(f"{t.name} and the base's chunk do not play the same openings")
    a, b = t323.pair_scores(cand_rows), t323.pair_scores(ref_rows)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        stop(f"{len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    return a, b


def load(repo, data):
    _, ref_rows = ref_scores(data)
    ch, rows = cand_scores(repo, data)
    a, b = pairs(rows, ref_rows, ch)
    a2, h = pairs(rows, half_scores(data)[1], ch)
    if not np.array_equal(a, a2):
        stop("the candidate's pairs differ between the two comparisons")
    return a, b, h, [t.name for _, t in ch]


def decide():
    repo, data, logs, *_ = std_frame.paths()
    out = logs / RESULT
    if out.exists():
        stop(f"{out} exists; decide runs once")
    lock = logs / (RESULT + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stop(f"{lock} exists; another decide runs (remove it by hand only if none does)")
    try:
        start = check_code(repo, data)
        check_name(repo, data)
        if not (data / WORK / "games_done").exists():
            stop("T334J_NOT_DONE games_done is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (jobs()["games"][0] + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T334J_NOT_DONE {jobs()['games'][0]} did not end with 0: queue games again, then decide")
        try:
            a, b, h, names = load(repo, data)
            res = judge(a, b, names, h)
        except BaseException as e:   # noqa: B036
            (data / WORK / "decide_stop_detail.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            (data / WORK / "decide_stop.txt").write_text(stop_line(e) + "\n", encoding="utf-8")
            stop(f"T334J_READ_STOPPED the reading's check stopped (detail in {WORK}/decide_stop.txt, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_net_sha=REF_SHA, half_net_sha=HALF_SHA, half_seed=HALF_SEED,
                   half_games="Task 324 stage (c)'s candidate side on cf885-cf890 (t324c_ TSVs with fills)", ref_games="Task 323's candidate side on cf885-cf890 (t323_ TSVs with fills)",
                   shared_base_with="Tasks 324 (c), 326, 327, 329 and 332 read the same base games",
                   boot_seed=BOOT_SEED, eps_elo=EPS_ELO, at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)
        os.unlink(tmp)
        print(f"T334J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, key):
    return (data / WORK / "games_done").exists() if key == "games" else (std_frame.paths()[2] / RESULT).exists()


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = jobs()[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T334J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, key)):
            print(f"T334J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T334J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    job.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/avg_teacher/t334_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T334J_ENQUEUED {job}", flush=True)


def match():
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*_{CAND}_*.tsv' "
                       f"-printf '%f\\0' | xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T334J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T334J_MATCH {'MATCH' if t318.t302.digest_lines(here) == t318.t302.digest_lines(there) else 'DIFFER'} "
          f"{t318.t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test (made-up files only)
def write_header(t, c, eval_a):
    t323.write_header(t, c, eval_a)


def expect_stop(fn, word):
    try:
        fn()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"no stop with {word}")


def fake_root(d):
    """A made-up data root: Task 318's picks (the real values), one frame pin, Task 323's start record, results file
    and done_sha of made-up base files, this task's export stamp. No real record is read."""
    t323.fake_root(d)
    (d / "eval_dirs" / REF).mkdir(parents=True)
    (d / "eval_dirs" / REF / "nn.bin").write_bytes(b"base")
    (d / CAND_STAMPS).parent.mkdir(parents=True, exist_ok=True)
    (d / "eval_dirs" / CAND).mkdir(parents=True)
    (d / "eval_dirs" / CAND / "nn.bin").write_bytes(CAND.encode())
    (d / CAND_STAMPS).write_text(json.dumps({CAND: t309.sha256(d / "eval_dirs" / CAND / "nn.bin")}), encoding="utf-8")
    (d / T323_START).parent.mkdir(parents=True, exist_ok=True)


def selftest_files():
    import tempfile
    real_paths = std_frame.paths
    real = (globals()["REF_SHA"], t323.FRAME_PINS_EXTRA)
    repo = real_paths()[0]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_root(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        globals()["REF_SHA"] = t309.sha256(d / "eval_dirs" / REF / "nn.bin")
        t323.FRAME_PINS_EXTRA = {}
        try:
            (d / T323_START).write_text(json.dumps(dict(net=REF_SHA, engine=ENGINE_SHA)), encoding="utf-8")
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha=REF_SHA, engine_sha=ENGINE_SHA, candidate=REF)))
            ref = ref_chunks(d)
            c1 = cand_chunks(d)
            (d / T323_DONE_SHA).mkdir(parents=True)
            hc = chunks_of(d, HALF_REF, HALF_PREFIX)
            (d / HALF_WORK / "done_sha").mkdir(parents=True)
            (d / HALF_WORK / "start_code.json").write_text(json.dumps(dict(net=HALF_SHA, engine=ENGINE_SHA, ref_net=REF_SHA)))
            (d / HALF_RESULT).write_text(json.dumps(dict(net_sha=HALF_SHA, engine_sha=ENGINE_SHA, candidate=HALF_REF)))
            for c, t in hc:
                t279c.fake_tsv(t, int(c[c.index("--seed") + 1]), GAMES)
                write_header(t, c, HALF_REF)
                (d / HALF_WORK / "done_sha" / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
            for (c, t), (e, u) in zip(ref, c1):
                s = int(c[c.index("--seed") + 1])
                for cmd, tsv, ev in ((c, t, REF), (e, u, CAND)):
                    t279c.fake_tsv(tsv, s, GAMES)
                    write_header(tsv, cmd, ev)
                (d / T323_DONE_SHA / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
            assert ref_problems(d) == []
            check_done_sha(d, own_tsvs(d))
            assert len(own_tsvs(d)) == N_SIDE
            a, b, h, names = load(repo, d)
            assert len(a) == N_PAIRS and np.allclose(a, b) and np.allclose(a, h)
            good = hc[0][1].read_bytes()                     # Task 324's side: a changed file or record stops
            hc[0][1].write_bytes(good + b"\n")
            expect_stop(lambda: load(repo, d), "T334J_REF_CHANGED")
            hc[0][1].write_bytes(good)
            (d / HALF_RESULT).write_text(json.dumps(dict(net_sha="0" * 64, engine_sha=ENGINE_SHA, candidate=HALF_REF)))
            expect_stop(lambda: load(repo, d), "T334J_REF_UNUSABLE")
            (d / HALF_RESULT).write_text(json.dumps(dict(net_sha=HALF_SHA, engine_sha=ENGINE_SHA, candidate=HALF_REF)))
            r = judge(a, b, names)
            assert r["ci_word"] == "NOT_SHOWN" and r["final"] == "NOT_SHOWN"
            # the start record's fingerprint: unchanged passes; another candidate net is caught
            st = dict(files=snapshot(repo), engine=ENGINE_SHA, net=cand_stamp(d), ref_net=REF_SHA)
            real_engine = d / ENGINE
            real_engine.parent.mkdir(parents=True, exist_ok=True)
            real_engine.write_bytes(b"e")
            st["engine"] = t309.sha256(real_engine)
            st["ref_net"] = t323.net_sha(d, REF)
            assert problems(repo, d, st) == [], problems(repo, d, st)
            assert problems(repo, d, dict(st, net="0" * 64)) == [f"net {CAND}"]
            # a base file changed after Task 323 recorded it stops; a base chunk with an SPRT stop and its fill reads
            (c0, t0), (e0, u0) = ref[0], c1[0]
            s0 = int(c0[c0.index("--seed") + 1])
            t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
            write_header(t0, c0, REF)
            expect_stop(lambda: ref_scores(d), "T334J_REF_CHANGED")
            (fc, ft), = t279c.fills_needed([(c0, t0)])
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            for p in (t0, ft):
                (d / T323_DONE_SHA / (p.name + ".sha256")).write_text(t318.sha_file(p) + "\n", encoding="utf-8")
            assert len(ref_scores(d)[1][0]) == GAMES
            ft.unlink()                                      # a fill gone: the chunk is short
            expect_stop(lambda: ref_scores(d), "T334J_REF_UNUSABLE")
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha="0" * 64, engine_sha=ENGINE_SHA, candidate=REF)))
            expect_stop(lambda: ref_scores(d), "T334J_REF_UNUSABLE")
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha=REF_SHA, engine_sha=ENGINE_SHA, candidate=REF)))
            # a candidate header naming the base stops; other openings stop; a missing chunk stops
            write_header(u0, e0, REF)
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d)
                raise AssertionError("a candidate header naming the base passed")
            except SystemExit as e:
                assert "T334J_HEADER" in str(e) and stop_line(e).endswith(u0.name[:-len(".tsv")]), stop_line(e)
            t279c.fake_tsv(u0, s0 + 1, GAMES)
            write_header(u0, e0, CAND)
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d)
                raise AssertionError("other openings passed")
            except SystemExit as e:
                assert "same openings" in str(e) or "T334J_FAULT" in str(e), e
            t279c.fake_tsv(u0, s0, GAMES)
            write_header(u0, e0, CAND)
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            expect_stop(lambda: check_used_sha([c1[1][1]], d / "nowhere"), "T334J_TSV_CHANGED")
            u1 = c1[1][1]
            u1.rename(u1.with_suffix(".tsv.part"))
            expect_stop(lambda: load(repo, d), "T334J_INCOMPLETE")
            u1.with_suffix(".tsv.part").rename(u1)
            assert len(load(repo, d)[0]) == N_PAIRS
            # the queue: decide queued again once its results file is gone
            q = d / "work/queue/xeon"
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True, exist_ok=True)
            enqueue(d, "games")
            assert (q / "pending" / "6400_t334_judge_games.sh").read_text().endswith("t334_judge.py games\n")
            name = jobs()["decide"][0]
            (q / "done" / name).write_text("x")
            (q / "done" / (name + ".rc")).write_text("0 x\n")
            (d / RESULT).write_text("{}")
            enqueue(d, "decide")
            assert not (q / "pending" / name).exists()
            (d / RESULT).unlink()
            enqueue(d, "decide")
            assert (q / "pending" / name).exists()
        finally:
            std_frame.paths = real_paths
            globals()["REF_SHA"], t323.FRAME_PINS_EXTRA = real


def selftest(quick=False):
    """quick (the push's regression list): the names, commands, words and marks, without the made-up game files."""
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_SIDE == 96 and N_PAIRS == 4800 and N_OPENINGS == 2400 and REF == "task313_base_dk15b-full-sfnn1536-e8"
    assert REF_SHA.startswith("26e979e2") and ENGINE_SHA.startswith("1a66797f") and REF_PREFIX == "t323_"
    import t324_c_judge as t324c                                # the names agree with stage (c)'s own tool
    assert (t324c.CAND, t324c.PREFIX, t324c.WORK, t324c.RESULT) == (HALF_REF, HALF_PREFIX, HALF_WORK, HALF_RESULT)
    assert set(SETS) == {f"cf{k}" for k in range(885, 891)} and ANCHORS == {"coco": 112_000, "aoba": 80_000}
    assert all(f"task{n}_" in NONCE_JOBS for n in (318, 322, 323, 324, 325, 326, "324c", 327, 328, 329, 332, 334)) and PIN.startswith("taskset -c 12-15 ")
    sys.path.insert(0, HERE)   # the copy beside this file
    import t334_avg_full                                         # the name agrees with the trainer's
    assert t334_avg_full.NAME == CAND and (t334_avg_full.EXPORTS, t334_avg_full.DONE) == (CAND_STAMPS, TRAIN_DONE)
    assert jobs()["games"][0] == "6400_t334_judge_games.sh" and jobs()["decide"][0] == "6401_t334_judge_decide.sh"
    # the name: the project map's adopted eval is the base
    assert name_problems(repo, data, REF) == [], name_problems(repo, data, REF)
    assert name_problems(repo, data, "task313_fin_dk15b-full-sfnn1536-e8")[0].startswith("the adopted eval is")
    assert t323.adopted_now(repo) == REF, "the project map's adopted eval is not the base"
    # the commands (built from the names; nothing read)
    import tempfile
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        t323.fake_root(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        try:
            ref, c1 = ref_chunks(d), cand_chunks(d)
            t323_side = t323.cand_chunks(d)
        finally:
            std_frame.paths = real_paths
    assert [(list(map(str, c)), t.name) for c, t in ref] == [(list(map(str, c)), t.name) for c, t in t323_side]
    for (c, t), (e, u) in zip(ref, c1):
        a = [str(x) for x in c]
        b = [str(x) for x in e]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], u.name
        assert b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / CAND) and eval_of(e) == CAND
        assert u.name == "t334_" + t.name[5:].replace(REF, CAND) and REF not in u.name
        assert t323.anchor_of(u.name) == t323.anchor_of(t.name) and t323.set_of(u.name) == t323.set_of(t.name)
        assert t.name.startswith("t323_") and REF in t.name and a[a.index("--a-eval") + 1] == str(d / "eval_dirs" / REF)
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/" + REF]), "A side is")
    # the verdict on made-up numbers (the word from the range alone; an edge at 0 is NOT_SHOWN)
    rng = np.random.default_rng(1)
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    names = [t.name for _, t in c1]
    up = np.clip(b + 0.1, 0, 1)
    down = np.clip(b - 0.1, 0, 1)
    r = judge(up, b, names)
    assert r["ci_word"] == "STRONGER" and r["final"] == "STRONGER" and r["openings"] == N_OPENINGS
    rd = judge(down, b, names)
    assert rd["ci_word"] == "WEAKER" and rd["final"] == "WEAKER"
    assert verdict(0.0, 5.0) == "NOT_SHOWN" and verdict(1e-6, 5.0) == "STRONGER" and verdict(-5.0, -1e-6) == "WEAKER"
    assert verdict(-5.0, 0.0) == "NOT_SHOWN"
    assert r["per_anchor_seeds"] == [33432701, 33432702] and r["halves_seeds"] == [33432703, 33432704]
    assert set(r["per_anchor"]) == set(ROUTINE) and "candidate_above_0.8" in r["per_anchor"]["coco"]
    w = r["with_training_noise"]["range"]
    assert w[0] < r["ci"][0] and w[1] > r["ci"][1]
    # COCO's half line: a gain on AobaNNUE alone is not STRONGER (made-up pairs: only AobaNNUE's scores move)
    aoba = np.repeat([t323.anchor_of(n) == "aoba" for n in names], GAMES // 2)
    ra = judge(np.where(aoba, np.clip(b + 0.2, 0, 1), b), b, names)
    assert (ra["ci_word"], ra["final"], ra["delta_coco"]) == ("STRONGER", "STRONGER_ANCHOR_ONLY", 0.0)
    assert ra["aoba_minus_coco"] == ra["delta_aoba"] > 0
    assert r["delta_coco"] >= HALF
    # Task 324's side: a description that never moves the word; Delta_v's own seeds; the flag from the widened range
    rh = judge(up, b, names, down)
    assert {k: v for k, v in rh.items() if k != "vs_half"} == r and rh["vs_half"]["delta"] > r["delta"]
    assert rh["vs_half"]["value_range_excludes_0"] is True and rh["vs_half"]["per_anchor_seeds"] == [33432711, 33432712]
    assert "final" not in rh["vs_half"] and "ci_word" not in rh["vs_half"]
    assert judge(up, b, names, up)["vs_half"]["value_range_excludes_0"] is False
    assert word_of((0.1, 20), 5.7) == "STRONGER" and word_of((0.1, 20), 5.69) == "STRONGER_ANCHOR_ONLY"
    assert word_of((0.1, 20), float("nan")) == "STRONGER_ANCHOR_ONLY"
    assert word_of((-20, -0.1), 9.0) == "WEAKER" and word_of((-1, 20), 9.0) == "NOT_SHOWN"
    assert {word_of(c, x) for c in ((1, 2), (-2, -1), (-1, 1)) for x in (0, 9)} == set(WORDS)
    # fresh sets: the earlier verdicts' names and t334_ may draw cf885 .. cf890
    assert fresh_problems(["t323_cf885_x_coco112000_c00_seed20885000_n100.tsv",
                           "t326_cf887_y_coco112000_c00_seed20887000_n100.tsv",
                           "t324c_cf890_y_aoba80000_c07_seed20890700_n100_fill064.tsv",
                           "t327_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t329_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t332_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t334_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t318_cf884_x_coco112000_c00_seed20884000_n100.tsv",          # cf884: not a range here
                           "t322_cf883_x_aoba80000_c07_seed20883700_n100.tsv"]) == []
    assert fresh_problems(["t318_cf885_x_coco112000_c00_seed20885000_n100.tsv.part"]) == [
        "t318_cf885_x_coco112000_c00_seed20885000_n100"]
    assert fresh_problems(["zz_x_seed20890749_n2.tsv"]) and fresh_problems(["zz_x_seed20890750_n2.tsv"]) == []
    # locks, stop lines, the games lock
    ls = "owner_task334_judge_0123456789ab\nowner_task334_judge_fill2_aaaaaaaaaaaa\nowner_task326_judge_s1_0123456789ab\n"
    assert stale_own_locks(ls, {("task334_judge", "0123456789ab")}) == [("owner_task334_judge_0123456789ab",
                                                                           "task334_judge")]
    assert stale_own_locks(ls, {("task326_judge_s1", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task334_judge_fill2", "aaaaaaaaaaaa")})[0][1] == "task334_judge_fill2"
    e_ = SystemExit("T334J: T334J_FAULT t334_cf885_task334_base_x_coco112000_c03_seed20885300_n100.tsv: game 0..57")
    assert stop_line(e_) == "STOP SystemExit T334J_FAULT t334_cf885_task334_base_x_coco112000_c03_seed20885300_n100"
    assert stop_line(SystemExit("T334J: T334J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100_fill###.tsv")) == \
        "STOP SystemExit T334J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100"
    assert stop_line(SystemExit("T318_PINS_AFTER x")).startswith("STOP SystemExit T318_PINS_AFTER")
    with tempfile.TemporaryDirectory() as d:
        held = hold_games_lock(Path(d))
        expect_stop(lambda: hold_games_lock(Path(d)), "T334J_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d)))
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    with tempfile.TemporaryDirectory() as d:                     # the maintainer's mark and the training's record come first
        d = Path(d)
        assert before_problem(d).startswith("T334J_XEON_NOT_GIVEN")
        (d / XEON_OK).parent.mkdir(parents=True)
        (d / XEON_OK).write_text("x")
        assert before_problem(d) is None
        assert "missing" in train_done_problem(d, "a" * 64)
        (d / TRAIN_DONE).write_text(json.dumps({CAND: "a" * 64}))
        assert train_done_problem(d, "a" * 64) is None and train_done_problem(d, "b" * 64)
    if quick:
        print("T334J_SELFTEST quick ok", flush=True)
        return
    selftest_files()
    selftest_shm()
    print(f"T334J_SELFTEST ok chunks={N_SIDE} pairs={N_PAIRS}", flush=True)


def selftest_shm():
    """The /dev/shm clean-up shell on a scratch directory: kept while an 'engine' (a copy of sleep under engines/)
    runs; otherwise only this user's sf_* regular files go (sfshm_x, other names and subdirectories stay)."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        shm, eng = t / "shm", t / "engines"
        shm.mkdir()
        eng.mkdir()
        (shm / "sf_a").write_bytes(b"x" * 10)
        (shm / "sf_b").write_bytes(b"y" * 5)
        (shm / "sfshm_x").write_bytes(b"")
        (shm / "other").write_bytes(b"z")
        (shm / "sf_dir").mkdir()
        sh = shm_clean_sh(str(shm), str(eng), anywhere="")
        assert "|engines/*|*/engines/*)" in shm_clean_sh()
        shutil.copy("/bin/sleep", eng / "fake_engine")
        pr = subprocess.Popen([str(eng / "fake_engine"), "30"])
        try:
            time.sleep(0.1)
            r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
            assert r.stdout.strip() == "kept engines_running=1", r.stdout
            assert (shm / "sf_a").exists()
        finally:
            pr.kill()
            pr.wait()
        r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
        assert r.stdout.strip() == "removed_seen n_bytes=2 15 left=0", r.stdout
        # an engine started through a link under engines/ to a binary elsewhere: its command line names engines/
        (shm / "sf_c").write_bytes(b"c")
        outside = t / "elsewhere"
        outside.mkdir()
        shutil.copy("/bin/sleep", outside / "real_engine")
        (eng / "linked").symlink_to(outside / "real_engine")
        pr = subprocess.Popen([str(eng / "linked"), "30"])
        try:
            time.sleep(0.1)
            r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
            assert r.stdout.strip() == "kept engines_running=1", r.stdout
        finally:
            pr.kill()
            pr.wait()
        # a failing find is an error, not a clean removal
        r = subprocess.run(["bash", "-c", shm_clean_sh(str(t / "no_such_dir"), str(eng), anywhere="")], capture_output=True, text=True)
        assert r.returncode == 3 and r.stdout.startswith("error"), (r.returncode, r.stdout)
        assert sorted(x.name for x in shm.iterdir()) == ["other", "sf_c", "sf_dir", "sfshm_x"]   # sf_c: kept


def main():
    a = sys.argv[1:]
    repo, data, *_ = std_frame.paths()
    if a in (["selftest"], ["selftest", "quick"]):
        selftest(quick=len(a) == 2)
        return
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "start":
        mark_start(repo, data)
    elif cmd == "preflight":
        preflight(repo, data, xeon="--local" not in a)
        print("T334J_PREFLIGHT ok", flush=True)
    elif cmd == "games":
        games()
    elif cmd == "decide":
        decide()
    elif cmd == "enqueue" and len(a) == 2 and a[1] in ("games", "decide"):
        enqueue(data, a[1])
    elif cmd == "match":
        match()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
