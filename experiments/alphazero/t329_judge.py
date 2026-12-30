#!/usr/bin/env python3
"""Task 329 (reports/task329_cont_avg.md, section 3): the yardstick games and the verdict of the two continued arms
of t329_cont_teacher.py (the adopted eval continued two epochs on Task 328's rows; dk = DL Suisho 15b values, the
control; av = the DL Suisho 15b / AobaZero average). BOTH ARMS ARE PLAYED, the adopted eval is not: its side is
Task 323's candidate side, already played on cf885 .. cf890 (COCO @112k, AobaNNUE @80k, 100k nodes, the SFNN 1536 build
of Task 318's frame, default hash, --isready-each-game 1; t323_ TSVs with their fills, sha256 in
work/task323/judge/done_sha/), reused as the base (the project's rule) for the adoption reading only.

96 chunks a side, 4,800 pairs a side (2,400 openings x 2 yardsticks), the same openings for the three sides.

    main (section 3.2)  g = Elo(av) - Elo(dk), both yardsticks together; g_C = the same on COCO's pairs only (its
                        teacher unknown, no record of AobaZero; AobaNNUE is built from AobaZero). Lines L = 12.3, L / 2 = 6.15:
                        g >= L and g_C >= L/2 -> CONT_AV_BETTER; g <= -L and g_C <= -L/2 -> CONT_AV_WORSE;
                        |g| >= L otherwise -> CONT_AV_ANCHOR_ONLY; else CONT_AV_EVEN. Range (a description):
                        bootstrap over the 2,400 openings (both yardsticks' pairs of an opening, both arms, together),
                        10,000 draws, seed 32932900.
    adoption (3.3)      Delta = Elo(av) - Elo(adopted), the 95% range from the same kind of bootstrap (seed 32932910):
                        lower > 0 -> STRONGER, upper < 0 -> WEAKER, else NOT_SHOWN (an edge within 1e-9 of 0 is
                        NOT_SHOWN). The dk arm's Delta is a description only (seed 32932920).

Copied from t327_judge.py (itself a copy of the reviewed t324_c_judge.py / t326_judge.py, built on Task 323's
t323_judge.py, which is imported for its chunk builders and pure readers, never modified): two candidates (arms) played
by two games jobs (6290 dk, 6291 av; one decide 6299); the verdict above instead of the range word alone; no "before"
job; names t329_; the fresh check allows t323_ (the base), t326_, t324c_, t327_ (the same base) and t329_ on cf885 ..
cf890. The base's commands are exactly t323.cand_chunks; each arm's are those with --a-eval changed, nothing else
(checked). The base's files are read and checked (sha256 = Task 323's done_sha record, headers = the commands, 100
games with fills, no error game), never played, never written.

Sealed: t329_ in work/monitor/sealed_prefixes.txt; each games job's whole output in work/task329/judge/games_<arm>.txt;
the queue log gets fixed marks only; decide writes logs/task329_judge_results.json and prints only
T329J_RESULT written. The Xeon's /dev/shm: as t327_judge.py (counts before and after each arm's games; after the
av arm's games, this user's sf_* files are removed when no process of this user runs a binary under engines/).

    python t329_judge.py selftest [--known | match]
    python t329_judge.py start | games dk|av | decide | preflight | match | count
    python t329_judge.py enqueue games_dk|games_av|decide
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

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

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

TAG = "task329"
PREFIX = "t329_"
ARMS = ("dk", "av")
CANDS = {"dk": "task329_base_dk15b-r0-sfnn1536-e8p2-rs",              # = t329_cont_teacher.NAMES (the selftest)
         "av": "task329_base_avg-dl15b-aoba25-r0-sfnn1536-e8p2-rs"}
CAND_STAMPS = "work/task329/exports.json"                  # t329_cont_teacher.py's export record
TRAIN_DONE = "work/task329/train_done"                     # t329_cont_teacher.py done: the two records compared
REF = t323.CAND                                            # task313_base_dk15b-full-sfnn1536-e8: the adopted eval now
REF_SHA = t323.CAND_SHA                                    # 26e979e2...
REF_PREFIX = t323.PREFIX                                   # t323_
OTHER_PREFIXES = ("t326_", "t324c_", "t327_")              # earlier verdicts against the same base
T323_DONE_SHA = t323.DONE_SHA                              # work/task323/judge/done_sha
T323_START = t323.START                                    # work/task323/judge/start_code.json
T323_RESULT = t323.RESULT                                  # logs/task323_judge_results.json (opened 12/11 09:23)
ENGINE, ENGINE_SHA = t323.ENGINE, t323.ENGINE_SHA          # the SFNN 1536 build, 1a66797f...
SETS = t323.SETS                                           # cf885 .. cf890
ANCHORS, ROUTINE = t323.ANCHORS, t323.ROUTINE              # coco 112k, aoba 80k
CLEAN = "coco"                                             # g_C: its teacher unknown, no record of AobaZero (report 3.2)
N_SIDE = t323.N_SIDE                                       # 96 chunks a side
GAMES = std_frame.CHUNK
N_PAIRS = N_SIDE * GAMES // 2                              # 4,800
N_OPENINGS = N_PAIRS // 2                                  # 2,400
SE_GAMES = 5.84                                            # g's game SE assumed (Task 327 section 3.1, equal levels)
SIGMA = 7.6                                                # training noise of a one-run difference (HalfKP 512)
LINE = 12.3                                                # 1.2816 x sqrt(7.6^2 + 5.84^2) = 12.28, rounded up
HALF = LINE / 2                                            # 6.15
BOOT_SEED = 32932900                                       # g; +1 / +2 per yardstick, +3 / +4 halves
ADOPT_SEED = 32932910                                      # av - adopted; +1 / +2 per yardstick
DK_SEED = 32932920                                         # dk - adopted (a description)
EPS_ELO = 1e-9
PARALLEL = 19
FILL_ROUNDS = t279c.FILL_ROUNDS
HIGH_SCORE = 0.8                                           # the recalibration mark (evaluation_protocol 7): described only
FIRST_HALF, HALVES = t323.FIRST_HALF, t323.HALVES
WORK = "work/task329/judge"
RESULT = "task329_judge_results.json"
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t323.NONCE_JOBS, "task324_", "task325_", "task326_", "task324c_", "task327_", "task328_", "task329_")
WORDS = ("CONT_AV_BETTER", "CONT_AV_WORSE", "CONT_AV_ANCHOR_ONLY", "CONT_AV_EVEN")


def stop(msg):
    raise SystemExit(f"T329J: {msg}")


def arm_of(a):
    if a not in ARMS:
        stop(f"the arm is one of {ARMS}, not {a!r}")
    return a


def job_name(arm):
    return f"{TAG}_judge_{arm}"


def jobs():
    return {"games_dk": ("6290_t329_judge_games_dk.sh", ("games dk",)),
            "games_av": ("6291_t329_judge_games_av.sh", ("games av",)),
            "decide": ("6299_t329_judge_decide.sh", ("decide",))}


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
    if REF in CANDS.values() or len(set(CANDS.values())) != 2:
        bad.append("the candidates")
    return bad


def check_name(repo, data):
    bad = name_problems(repo, data)
    if bad:
        stop(f"T329J_REF_UNUSABLE {bad[:5]}")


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


def chunks_of(data, cand, prefix):
    """The base's commands with --a-eval changed to `cand`, nothing else (checked); names <prefix><set>_<cand>_..."""
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        b = list(a)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / cand)
        if t.name.count(REF) != 1:
            stop(f"{t.name} has the base's name more than once")
        name = prefix + t.name[len(REF_PREFIX):].replace(REF, cand)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or len(a) != len(b):
            stop(f"{name}: more than --a-eval differs")
        out.append((b, t.with_name(name)))
    if len({t.name for _, t in out}) != N_SIDE:
        stop("the candidate's chunk names are not unique")
    return out


def cand_chunks(data, arm):
    return chunks_of(data, CANDS[arm_of(arm)], PREFIX)


def eval_of(c, arm):
    a = [str(x) for x in c]
    name = Path(a[a.index("--a-eval") + 1]).name
    if name != CANDS[arm]:
        stop(f"a command's A side is {name}")
    return name


headers_problem = t313cf.headers_problem


# ---------------------------------------------------------------- fresh sets
def my_ranges():
    return sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)


def fresh_problems(names):
    """Names (here and on the Xeon: .tsv, .part, .bad-..., fills) other than t323_ (the base, both of Task 323's sides),
    t326_, t324c_, t327_ (earlier verdicts against the same base) and t329_ that draw an opening of cf885 .. cf890."""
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
        stop(f"T329J_NOT_FRESH another tool played openings of cf885 .. cf890: {other[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T329J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the base (Task 323's candidate side), read only
def side_rows(c, t, eval_name):
    """A chunk with its fills: all 100 games, no fault game, headers = the command."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T329J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T329J_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_name}"):
        stop(f"T329J_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def files_of(t):
    return [t, *sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))]


def check_used_sha(tsvs, records, code="T329J_TSV_CHANGED"):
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


def ref_scores(data):
    """The base's pair scores in chunk order, every file checked against Task 323's records (never written)."""
    bad = ref_problems(data)
    if bad:
        stop(f"T329J_REF_UNUSABLE {bad[:3]}")
    chunks = ref_chunks(data)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T329J_REF_UNUSABLE {len(missing)} of Task 323's base files missing, e.g. {missing[:1]}")
    check_used_sha([p for _, t in chunks for p in files_of(t)], data / T323_DONE_SHA, "T329J_REF_CHANGED")
    rows = [side_rows(c, t, REF) for c, t in chunks]
    if any(len(r) != GAMES for r in rows):
        stop("T329J_REF_UNUSABLE a base chunk without its 100 games")
    return chunks, rows


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t329_judge.py")]
    files += ["experiments/alphazero/t329_judge_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def cand_stamp(data, arm):
    p = data / CAND_STAMPS
    return json.loads(p.read_text(encoding="utf-8")).get(CANDS[arm]) if p.exists() else None


def problems(repo, data, start):
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != start["engine"]:
        bad.append(f"engine {ENGINE}")
    for arm in ARMS:
        if t323.net_sha(data, CANDS[arm]) != start["nets"][arm] or cand_stamp(data, arm) != start["nets"][arm]:
            bad.append(f"net {CANDS[arm]}")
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
        stop(f"T329J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T329J_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def preflight(repo, data, xeon=True):
    logs = std_frame.paths()[2]
    check_name(repo, data)
    chunks = {arm: cand_chunks(data, arm) for arm in ARMS}
    for arm in ARMS:
        t323.frame_checks(chunks[arm], xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


def train_done_problem(done_text, nets):
    """Why the nets now are not the ones t329_cont_teacher.py's `done` compared and recorded (work/task329/train_done:
    {name: sha256} of both arms); None if they are (Codex r3 mid: a swap of nn.bin and exports.json after `done`)."""
    try:
        rec = json.loads(done_text)
    except ValueError:
        return "train_done is not JSON"
    want = {CANDS[arm]: nets[arm] for arm in ARMS}
    if rec != want:
        return "the nets are not the ones the training's `done` recorded"
    return None


def mark_start(repo, data):
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    if not (data / TRAIN_DONE).exists():
        stop(f"T329J_NOT_TRAINED {TRAIN_DONE} is missing (t329_cont_teacher.py done has not passed)")
    files = watched(repo)
    if git("status", "--porcelain", "--", *files).strip():
        stop("watched code is not committed")
    odd = t309.not_head(repo, files)
    if odd:
        stop(f"watched files are not HEAD's content: {odd[:5]}")
    sealed_ok(data)
    if t309.sha256(data / ENGINE) != ENGINE_SHA:
        stop(f"{ENGINE} is not Task 309's build")
    nets = {}
    for arm in ARMS:
        nets[arm] = t323.net_sha(data, CANDS[arm])
        if nets[arm] is None or cand_stamp(data, arm) != nets[arm]:
            stop(f"{CANDS[arm]}'s nn.bin is not t329_cont_teacher.py's export")
    if nets["dk"] == nets["av"]:
        stop("the two arms' nets are the same file")
    why = train_done_problem((data / TRAIN_DONE).read_text(encoding="utf-8"), nets)
    if why:
        stop(f"T329J_NOT_TRAINED {why}")
    ref_scores(data)                                     # the base's files and records (counts only, nothing shown)
    preflight(repo, data)
    f = data / WORK / "start_code.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, nets=nets, ref_net=REF_SHA), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T329J_START_HEAD {check_code(repo, data)['head']} chunks={N_SIDE}x{len(ARMS)} anchors={ANCHORS}",
          flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task329_judge_(?:dk|av)(?:_fill\d+)?)_([0-9a-f]{12})")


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
        stop(f"T329J_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if not m:
            continue
        rc = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if rc == 255:
            stop(f"T329J_XEON_UNREACHABLE rc={rc} while looking for a lock's DONE")
        if rc == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T329J_LOCK_RETURNED {tag}", flush=True)


def ready_sh(name):
    R = xeon_frame.REMOTE
    return (f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{name}/nn.bin | cut -c1-64; echo ===; "
            f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{name}\\nsetoption name FV_SCALE value 16\\n"
            f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
            f"echo \"=== rc=$?\"")


def xeon(mine, job, start, arm):
    """The SFNN build and the arm's net copied to the Xeon, one clean readyok with the recorded sha256, then one
    remote job (Task 250's lock); the frame checked before and after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T329J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t323.frame_checks(mine)
    R = xeon_frame.REMOTE
    cand = CANDS[arm]
    for rel in (ENGINE, f"eval_dirs/{cand}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(ready_sh(cand), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["nets"][arm]])
    print(f"T329J_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T329J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, cand, mine, PARALLEL, job)
    except BaseException:
        t318.after_games(mine)
        raise
    t318.after_games(mine)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T329J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T329J_JOB_DONE {job}", flush=True)


# ---------------------------------------------------------------- the Xeon's /dev/shm (no game value)
SHM_COUNT = ("find /dev/shm -maxdepth 1 -name 'sf_*' -user \"$(id -u)\" -printf '%s\\n' 2>/dev/null | "
             "awk '{n++; s+=$1} END {print n+0, s+0}'")


def shm_note(data, line):
    try:                                     # a note only: a failed write never stops the games
        p = data / WORK / "xeon_shm.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%F %T')} {line}\n")
    except OSError as e:
        print(f"T329J_SHM_NOTE_FAILED {type(e).__name__}", file=sys.stderr, flush=True)


def shm_clean_sh(shm="/dev/shm", engines=None):
    """One remote shell: count this user's processes whose binary lies under engines/; with none, remove this user's
    regular files sf_* in shm (never other owners, never other names such as the 0-byte sfshm_*), and print the count
    and bytes removed. A note only: the caller never stops on it."""
    engines = engines or f"{xeon_frame.REMOTE}/engines"
    return (f"set -o pipefail; u=$(id -u); E0={engines}; E=$(readlink -f {engines}) || E={engines}; S={shm}; n=0; "
            "for p in /proc/[0-9]*; do [ \"$(stat -c %u \"$p\" 2>/dev/null)\" = \"$u\" ] || continue; "
            "[ \"${p#/proc/}\" = \"$$\" ] && continue; "
            "e=$(readlink \"$p/exe\" 2>/dev/null); a=$(tr '\\0' '\\n' < \"$p/cmdline\" 2>/dev/null | head -n 1); "
            "case \"$e\" in \"$E\"/*) n=$((n+1)); continue;; esac; "
            "case \"$a\" in \"$E\"/*|\"$E0\"/*|engines/*|*/engines/*) n=$((n+1));; esac; done; "
            "if [ \"$n\" -gt 0 ]; then echo \"kept engines_running=$n\"; exit 0; fi; "
            "f=$(find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" -printf '%s\\n' | "
            "awk '{n++; s+=$1} END {print n+0, s+0}') || { echo 'error count'; exit 3; }; "
            "find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" -delete || { echo \"error delete seen=$f\"; exit 3; }; "
            "l=$(find \"$S\" -maxdepth 1 -type f -name 'sf_*' -user \"$u\" | wc -l) || { echo 'error left'; exit 3; }; "
            "echo \"removed_seen n_bytes=$f left=$l\"")


def shm_clean(data):
    try:
        r = xeon_frame.ssh(shm_clean_sh(), check=False, capture=True)
        shm_note(data, f"T329J_SHM_CLEAN rc={r.returncode} {r.stdout.strip()[:200]}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T329J_SHM_CLEAN error {type(e).__name__}")


def shm_report(data, where):
    try:
        r = xeon_frame.ssh(SHM_COUNT, check=False, capture=True)
        shm_note(data, f"T329J_SHM {where} n_bytes={r.stdout.strip() if r.returncode == 0 else 'rc=%d' % r.returncode}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T329J_SHM {where} error {type(e).__name__}")


# ---------------------------------------------------------------- stops (one line a person may read)
STOP_CODE = re.compile(r"\b(T329J_[A-Z0-9_]+|T323J_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|"
                       r"STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"((?:t329|t323)_cf8\d\d_\S+?_n100)")


def stop_line(e):
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    return re.sub(r"_fill\d+", "_fill###", str(text))


def own_tsvs(logs, arm):
    return sorted(logs.glob(f"{PREFIX}*_{CANDS[arm]}_*.tsv"))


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
        stop(f"T329J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def hold_games_lock(data):
    import fcntl
    p = data / WORK / "games.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T329J_TWICE another `games` of this task runs on this machine")
    return fd


def games_done_mark(arm):
    return f"games_done_{arm}"


def games(arm):
    arm_of(arm)
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    held = hold_games_lock(data)   # noqa: F841
    out = data / WORK / f"games_{arm}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    job = job_name(arm)
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            chunks = preflight(repo, data)[arm]
            check_done_sha(data, own_tsvs(logs, arm))
            shm_report(data, f"before_{arm}")
            xeon(chunks, job, start, arm)
            check_done_sha(data, own_tsvs(logs, arm))
            for c, t in chunks:
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T329J_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T329J_FAULT {t.name}: error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_of(c, arm)}"):
                    stop(f"T329J_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T329J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T329J_FILL_LEFT after {FILL_ROUNDS} rounds; stopped")
                xeon(fills, f"{job}_fill{rnd}", start, arm)
                check_done_sha(data, own_tsvs(logs, arm))
            for c, t in chunks:
                if len(side_rows(c, t, CANDS[arm])) != GAMES:
                    stop(f"T329J_SHORT {t.name}")
            return_stale_locks()
            shm_report(data, f"after_{arm}")
            if arm == ARMS[-1]:
                shm_clean(data)             # both arms' games and fills are done (docs/data_storage.md)
                shm_report(data, "after_clean")
            check_code(repo, data)
    except BaseException as e:   # noqa: B036
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T329J_GAMES_STOPPED the games or their check stopped (detail in {WORK}/games_{arm}.txt, sealed)")
    print(f"T329J_JOB_DONE {job}", flush=True)
    (data / WORK / games_done_mark(arm)).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print(f"T329J_GAMES_DONE {arm}", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3)
verdict = t323.verdict                                     # lower > EPS -> STRONGER, upper < -EPS -> WEAKER


def compare_openings(a, b, names, seed):
    return t323.compare_openings(a, b, names, seed)        # openings as the unit, both yardsticks' pairs together


def cont_word(g, gc):
    """Section 3.2: g >= L and g_C >= L/2 -> CONT_AV_BETTER; g <= -L and g_C <= -L/2 -> CONT_AV_WORSE; |g| >= L
    otherwise -> CONT_AV_ANCHOR_ONLY; else CONT_AV_EVEN."""
    if g >= LINE and gc >= HALF:
        return "CONT_AV_BETTER"
    if g <= -LINE and gc <= -HALF:
        return "CONT_AV_WORSE"
    if g >= LINE or g <= -LINE:
        return "CONT_AV_ANCHOR_ONLY"
    return "CONT_AV_EVEN"


def per_anchor(a, b, names, seed, la="candidate", lb="ref"):
    elo = t257.g.t240.elo
    out = {}
    for k, y in enumerate(ROUTINE):
        idx = t323.slice_idx(names, lambda n, y=y: t323.anchor_of(n) == y)
        r = t260.compare(a[idx], b[idx], seed + 1 + k)
        r["elo"] = {la: float(elo(np.mean(a[idx]))), lb: float(elo(np.mean(b[idx])))}
        r["score"] = {la: float(np.mean(a[idx])), lb: float(np.mean(b[idx]))}
        r[f"{la}_above_0.8"] = bool(np.mean(a[idx]) > HIGH_SCORE)
        out[y] = r
    return out


def halves(a, b, names, seed):
    out = {}
    for k, (label, first) in enumerate(((HALVES[0], True), (HALVES[1], False))):
        keep = lambda n, first=first: (t323.set_of(n) in FIRST_HALF) == first  # noqa: E731
        idx = t323.slice_idx(names, keep)
        out[label] = compare_openings(a[idx], b[idx], [n for n in names if keep(n)], seed + k)
    return out


def noise(res, sigma=SIGMA):
    lo, hi = res["ci"]
    se = (hi - lo) / (2 * 1.96)
    w = 1.96 * (se * se + sigma ** 2) ** 0.5
    return dict(se=se, sigma=sigma, range=[res["delta"] - w, res["delta"] + w],
                note="a description: sigma borrowed from HalfKP 512 (two runs' difference), not measured here")


def judge(av, dk, base, names):
    """Section 3.2 (the main word from g and g_C) and 3.3 (the adoption word of av from its 95% range); the rest is
    description. av[i], dk[i], base[i] are the same opening, yardstick and colours."""
    g = compare_openings(av, dk, names, BOOT_SEED)
    pa = per_anchor(av, dk, names, BOOT_SEED, "av", "dk")
    gc = pa[CLEAN]["delta"]
    word = cont_word(g["delta"], gc)
    res = dict(task=TAG, arms=dict(CANDS), ref=REF, sets=list(SETS), anchors=ANCHORS, line=LINE, half_line=HALF,
               g=g, g_per_anchor=pa, g_per_anchor_seeds=[BOOT_SEED + 1, BOOT_SEED + 2], g_c=gc,
               g_a=pa["aoba"]["delta"], g_a_minus_g_c=pa["aoba"]["delta"] - gc, word=word)
    res["g_halves"], res["g_halves_seeds"] = halves(av, dk, names, BOOT_SEED + 3), [BOOT_SEED + 3, BOOT_SEED + 4]
    res["g_with_training_noise"] = noise(g)
    ad = compare_openings(av, base, names, ADOPT_SEED)
    res["adopt"] = dict(**ad, word=verdict(*ad["ci"]), candidate=CANDS["av"],
                        per_anchor=per_anchor(av, base, names, ADOPT_SEED, "av", "ref"),
                        per_anchor_seeds=[ADOPT_SEED + 1, ADOPT_SEED + 2], with_training_noise=noise(ad))
    dd = compare_openings(dk, base, names, DK_SEED)
    res["dk_vs_ref"] = dict(**dd, per_anchor=per_anchor(dk, base, names, DK_SEED, "dk", "ref"),
                            per_anchor_seeds=[DK_SEED + 1, DK_SEED + 2], note="a description only")
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.mean(v))) for k, v in (("av", av), ("dk", dk), ("ref", base))}
    res["final"] = word
    return res


def arm_scores(data, cand, prefix, done_sha):
    """One candidate side's pair rows on the base's commands (--a-eval = cand), every file checked against its games
    job's sha256 record."""
    chunks = chunks_of(data, cand, prefix)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T329J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for c, t in chunks:
        if headers_problem(c, t, ENGINE, f"eval_dirs/{cand}"):
            stop(f"T329J_HEADER {t.name}: the games played are not the commands")
    check_used_sha([p for _, t in chunks for p in files_of(t)], done_sha)
    rows = [side_rows(c, t, cand) for c, t in chunks]
    short = [t.name for (c, t), r in zip(chunks, rows) if len(r) != GAMES]
    if short:
        stop(f"T329J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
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
    """(av, dk, base, names): the three sides' pair scores in the base's chunk order."""
    _, ref_rows = ref_scores(data)
    out = {}
    for arm in ARMS:
        ch, rows = arm_scores(data, CANDS[arm], PREFIX, data / WORK / "done_sha")
        out[arm] = (pairs(rows, ref_rows, ch), [t.name for _, t in ch])
    (av, base), names = out["av"]
    (dk, base2), _ = out["dk"]
    if not np.array_equal(base, base2):
        stop("the base's pairs differ between the arms")
    for (_, a), (_, b) in zip(cand_chunks(data, "av"), cand_chunks(data, "dk")):
        if (t323.anchor_of(a.name), t323.set_of(a.name)) != (t323.anchor_of(b.name), t323.set_of(b.name)):
            stop("the arms' chunks are not in the same order")
    return av, dk, base, names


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
        for arm in ARMS:
            if not (data / WORK / games_done_mark(arm)).exists():
                stop(f"T329J_NOT_DONE {games_done_mark(arm)} is not there: queue games_{arm} again (it takes what "
                     f"finished)")
            rc = data / "work/queue/xeon/done" / (jobs()[f"games_{arm}"][0] + ".rc")
            if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
                stop(f"T329J_NOT_DONE {jobs()[f'games_{arm}'][0]} did not end with 0: queue it again, then decide")
        try:
            av, dk, base, names = load(repo, data)
            res = judge(av, dk, base, names)
        except BaseException as e:   # noqa: B036
            (data / WORK / "decide_stop_detail.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            (data / WORK / "decide_stop.txt").write_text(stop_line(e) + "\n", encoding="utf-8")
            stop(f"T329J_READ_STOPPED the reading's check stopped (detail in {WORK}/decide_stop.txt, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["nets"],
                   ref_net_sha=REF_SHA, ref_games="Task 323's candidate side on cf885-cf890 (t323_ TSVs with fills)",
                   shared_base_with="Tasks 326, 324 stage (c) and 327 read the same base games (adoption reading only)",
                   boot_seeds=dict(g=BOOT_SEED, adopt=ADOPT_SEED, dk=DK_SEED), eps_elo=EPS_ELO,
                   at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)
        os.unlink(tmp)
        print(f"T329J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, key):
    if key.startswith("games_"):
        return (data / WORK / games_done_mark(key[len("games_"):])).exists()
    return (std_frame.paths()[2] / RESULT).exists()


def enqueue(data, key):
    q = data / "work/queue/xeon"
    if key not in jobs():
        stop(f"enqueue one of {sorted(jobs())}")
    name, cmds = jobs()[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T329J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, key)):
            print(f"T329J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T329J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    job.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t329_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T329J_ENQUEUED {job}", flush=True)


def match():
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for arm in ARMS for t in own_tsvs(logs, arm)]
    pats = " -o ".join(f"-name '{PREFIX}*_{CANDS[a]}_*.tsv'" for a in ARMS)
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 \\( {pats} \\) "
                       f"-printf '%f\\0' | xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T329J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(match_line(here, there), flush=True)


def match_line(here, there):
    """One line before the reading is opened: MATCH or DIFFER and a digest only. No count of files: the chunks with
    their fills (the fills' count follows the games' results, Codex r1 high) are compared, never counted aloud."""
    d = t318.t302.digest_lines
    return f"T329J_MATCH {'MATCH' if d(here) == d(there) else 'DIFFER'} {d(here)[:16]}"


MAIN_TSV = re.compile(r"^t329_.*_n100\.tsv$")                # a chunk's own file, never a fill (..._n100_fill064.tsv)


def count_line(names):
    """The post-run count before the reading is opened: the chunks' own files and the .part files, two numbers only
    (no names, no fills: the fills' number and positions follow the games' results, stats r2 high)."""
    main = sum(1 for n in names if MAIN_TSV.match(n))
    part = sum(1 for n in names if n.startswith(PREFIX) and n.endswith(".part"))
    return f"T329J_COUNT main={main} part={part} expected_main={N_SIDE * len(ARMS)}"


def count():
    print(count_line([p.name for p in std_frame.paths()[2].iterdir()]), flush=True)


def selftest_match():
    """match_line on made-up lines (about a second): one more fill changes the digest but no number in the line."""
    a = [f"t329_cf885_x_coco112000_c0{k}_seed1_n100.tsv {k:064x}" for k in range(3)]
    b = a + ["t329_cf885_x_coco112000_c00_seed1_n100_fill064.tsv " + "f" * 64]
    la, lb = match_line(a, list(reversed(a))), match_line(b, b)
    assert la.startswith("T329J_MATCH MATCH ") and lb.startswith("T329J_MATCH MATCH "), (la, lb)
    assert match_line(a, b).startswith("T329J_MATCH DIFFER ") and la != lb
    assert "files" not in la and len(la.split()) == len(lb.split()) == 3 and len(la) == len(lb), (la, lb)
    names = [f"t329_cf885_{c}_coco112000_c0{k}_seed1_n100.tsv" for c in CANDS.values() for k in range(3)]
    fills = ["t329_cf885_x_coco112000_c00_seed1_n100_fill064.tsv", "t329_cf885_x_coco112000_c01_seed1_n100_fill012.tsv"]
    other = ["t327_cf885_x_coco112000_c00_seed1_n100.tsv", "t329_cf885_x_c02_seed1_n100.tsv.part"]
    assert count_line(names) == count_line(names + fills) == "T329J_COUNT main=6 part=0 expected_main=192"
    assert count_line(names + fills + other) == "T329J_COUNT main=6 part=1 expected_main=192"
    nets = {"dk": "a" * 64, "av": "b" * 64}
    rec = json.dumps({CANDS["dk"]: "a" * 64, CANDS["av"]: "b" * 64})
    assert train_done_problem(rec, nets) is None
    assert train_done_problem(rec, {"dk": "b" * 64, "av": "a" * 64}) is not None          # swapped after `done`
    assert train_done_problem(rec, dict(nets, av="c" * 64)) is not None and train_done_problem("x", nets) is not None
    print("T329J_SELFTEST_MATCH ok", flush=True)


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
    and done_sha of made-up base files, this task's export stamps. No real record is read."""
    t323.fake_root(d)
    (d / "eval_dirs" / REF).mkdir(parents=True)
    (d / "eval_dirs" / REF / "nn.bin").write_bytes(b"base")
    (d / CAND_STAMPS).parent.mkdir(parents=True, exist_ok=True)
    stamps = {}
    for arm in ARMS:
        (d / "eval_dirs" / CANDS[arm]).mkdir(parents=True)
        (d / "eval_dirs" / CANDS[arm] / "nn.bin").write_bytes(CANDS[arm].encode())
        stamps[CANDS[arm]] = t309.sha256(d / "eval_dirs" / CANDS[arm] / "nn.bin")
    (d / CAND_STAMPS).write_text(json.dumps(stamps), encoding="utf-8")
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
            arms = {arm: cand_chunks(d, arm) for arm in ARMS}
            (d / T323_DONE_SHA).mkdir(parents=True)
            for k, (c, t) in enumerate(ref):
                s = int(c[c.index("--seed") + 1])
                t279c.fake_tsv(t, s, GAMES)
                write_header(t, c, REF)
                (d / T323_DONE_SHA / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
                for arm in ARMS:
                    e, u = arms[arm][k]
                    t279c.fake_tsv(u, s, GAMES)
                    write_header(u, e, CANDS[arm])
            assert ref_problems(d) == []
            for arm in ARMS:
                check_done_sha(d, own_tsvs(d, arm))
                assert len(own_tsvs(d, arm)) == N_SIDE
            av, dk, base, names = load(repo, d)
            assert len(av) == N_PAIRS and np.allclose(av, base) and np.allclose(dk, base)
            r = judge(av, dk, base, names)
            assert r["word"] == "CONT_AV_EVEN" and r["final"] == "CONT_AV_EVEN" and r["adopt"]["word"] == "NOT_SHOWN"
            # the start record's fingerprint: unchanged passes; another arm net is caught
            nets = {arm: cand_stamp(d, arm) for arm in ARMS}
            real_engine = d / ENGINE
            real_engine.parent.mkdir(parents=True, exist_ok=True)
            real_engine.write_bytes(b"e")
            st = dict(files=snapshot(repo), engine=t309.sha256(real_engine), nets=nets, ref_net=t323.net_sha(d, REF))
            assert problems(repo, d, st) == [], problems(repo, d, st)
            assert problems(repo, d, dict(st, nets=dict(nets, av="0" * 64))) == [f"net {CANDS['av']}"]
            assert problems(repo, d, dict(st, nets=dict(nets, dk="0" * 64))) == [f"net {CANDS['dk']}"]
            # a base file changed after Task 323 recorded it stops; a base chunk with an SPRT stop and its fill reads
            (c0, t0) = ref[0]
            (e0, u0) = arms["av"][0]
            s0 = int(c0[c0.index("--seed") + 1])
            t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
            write_header(t0, c0, REF)
            expect_stop(lambda: ref_scores(d), "T329J_REF_CHANGED")
            (fc, ft), = t279c.fills_needed([(c0, t0)])
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            for p in (t0, ft):
                (d / T323_DONE_SHA / (p.name + ".sha256")).write_text(t318.sha_file(p) + "\n", encoding="utf-8")
            assert len(ref_scores(d)[1][0]) == GAMES
            ft.unlink()                                      # a fill gone: the chunk is short
            expect_stop(lambda: ref_scores(d), "T329J_REF_UNUSABLE")
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha="0" * 64, engine_sha=ENGINE_SHA, candidate=REF)))
            expect_stop(lambda: ref_scores(d), "T329J_REF_UNUSABLE")
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha=REF_SHA, engine_sha=ENGINE_SHA, candidate=REF)))
            # an av header naming the dk net stops; other openings stop; a missing chunk stops
            write_header(u0, e0, CANDS["dk"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d)
                raise AssertionError("an av header naming the dk net passed")
            except SystemExit as e:
                assert "T329J_HEADER" in str(e) and stop_line(e).endswith(u0.name[:-len(".tsv")]), stop_line(e)
            t279c.fake_tsv(u0, s0 + 1, GAMES)
            write_header(u0, e0, CANDS["av"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d)
                raise AssertionError("other openings passed")
            except SystemExit as e:
                assert "same openings" in str(e) or "T329J_FAULT" in str(e), e
            t279c.fake_tsv(u0, s0, GAMES)
            write_header(u0, e0, CANDS["av"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            expect_stop(lambda: check_used_sha([arms["dk"][1][1]], d / "nowhere"), "T329J_TSV_CHANGED")
            u1 = arms["dk"][1][1]
            u1.rename(u1.with_suffix(".tsv.part"))
            expect_stop(lambda: load(repo, d), "T329J_INCOMPLETE")
            u1.with_suffix(".tsv.part").rename(u1)
            assert len(load(repo, d)[0]) == N_PAIRS
            # an arm's TSV changed after its games job recorded it stops
            (e1, u1) = arms["dk"][2]
            s1 = int(e1[e1.index("--seed") + 1])
            t279c.fake_tsv(u1, s1, GAMES, stop_at=60)
            write_header(u1, e1, CANDS["dk"])
            expect_stop(lambda: load(repo, d), "T329J_TSV_CHANGED")
            t279c.fake_tsv(u1, s1, GAMES)
            write_header(u1, e1, CANDS["dk"])
            assert len(load(repo, d)[0]) == N_PAIRS
            # the queue: three jobs in order; decide queued again once its results file is gone
            q = d / "work/queue/xeon"
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True, exist_ok=True)
            for key in ("games_dk", "games_av"):
                enqueue(d, key)
                assert (q / "pending" / jobs()[key][0]).read_text().endswith(f"t329_judge.py games {key[6:]}\n")
            expect_stop(lambda: enqueue(d, "games_az"), "enqueue one of")
            name = jobs()["decide"][0]
            (q / "done" / name).write_text("x")
            (q / "done" / (name + ".rc")).write_text("0 x\n")
            (d / RESULT).write_text("{}")
            enqueue(d, "decide")
            assert not (q / "pending" / name).exists()
            (d / RESULT).unlink()
            enqueue(d, "decide")
            assert (q / "pending" / name).exists()
            # decide: one arm's games not done stops before any reading
            (d / WORK / "start_code.json").write_text(json.dumps(dict(st, head="0" * 40)), encoding="utf-8")
            real_name = globals()["check_name"]
            globals()["check_name"] = lambda repo_, data_: None
            try:
                expect_stop(decide, "T329J_NOT_DONE games_done_dk")
                (d / WORK / games_done_mark("dk")).write_text("x")
                expect_stop(decide, "T329J_NOT_DONE 6290_t329_judge_games_dk.sh")
                (q / "done" / (jobs()["games_dk"][0] + ".rc")).write_text("0 x\n")
                expect_stop(decide, "T329J_NOT_DONE games_done_av")
                (d / WORK / games_done_mark("av")).write_text("x")
                (q / "done" / (jobs()["games_av"][0] + ".rc")).write_text("1 x\n")
                expect_stop(decide, "T329J_NOT_DONE 6291_t329_judge_games_av.sh")
                assert not (d / RESULT).exists() and not (d / (RESULT + ".lock")).exists()
                (q / "done" / (jobs()["games_av"][0] + ".rc")).write_text("0 x\n")
                decide()                                     # both arms done: the results file, once
                got = json.loads((d / RESULT).read_text(encoding="utf-8"))
                assert got["word"] == "CONT_AV_EVEN" and got["net_sha"] == nets and got["adopt"]["word"] == "NOT_SHOWN"
                expect_stop(decide, "decide runs once")
            finally:
                globals()["check_name"] = real_name
        finally:
            std_frame.paths = real_paths
            globals()["REF_SHA"], t323.FRAME_PINS_EXTRA = real


def selftest_known():
    """The readers on real files of verdicts already opened (Task 327 and Task 326's seed 1, both against this base):
    Task 327's Delta and range come out as its results file says (the same bootstrap and seed), and the g of the two
    candidates is the difference of their Deltas (the base's Elo cancels)."""
    repo, data, logs, *_ = std_frame.paths()
    _, ref_rows = ref_scores(data)
    got = {}
    for tag, cand, prefix, sha, res in (
            ("t327", "task327_base_dk15b-allrows-sfnn1536-u25m", "t327_", "work/task327/judge/done_sha",
             "task327_judge_results.json"),
            ("t326", "task326_fin_sp204dk-lrdecay", "t326_", "work/task326/judge_s1/done_sha",
             "task326_judge_s1_results.json")):
        ch, rows = arm_scores(data, cand, prefix, data / sha)
        a, b = pairs(rows, ref_rows, ch)
        got[tag] = (a, b, [t.name for _, t in ch], json.loads((logs / res).read_text(encoding="utf-8")))
    a7, b7, n7, r7 = got["t327"]
    a6, b6, n6, r6 = got["t326"]
    assert np.array_equal(b7, b6) and n7 != n6
    d7 = compare_openings(a7, b7, n7, 32732700)
    assert abs(d7["delta"] - r7["delta"]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in zip(d7["ci"], r7["ci"])), d7
    d6 = compare_openings(a6, b6, n6, 32603261)
    assert abs(d6["delta"] - r6["delta"]) < 1e-9, (d6, r6["delta"])
    g = compare_openings(a7, a6, n7, BOOT_SEED)
    assert abs(g["delta"] - (r7["delta"] - r6["delta"])) < 1e-9, g
    r = judge(a7, a6, b7, n7)
    assert abs(r["adopt"]["delta"] - r7["delta"]) < 1e-9 and abs(r["dk_vs_ref"]["delta"] - r6["delta"]) < 1e-9
    print(f"T329J_KNOWN_ANSWER t327 delta={d7['delta']:.4f} ci=[{d7['ci'][0]:.4f}, {d7['ci'][1]:.4f}] "
          f"t326 delta={d6['delta']:.4f} g(t327-t326)={g['delta']:.4f}", flush=True)


def selftest():
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_SIDE == 96 and N_PAIRS == 4800 and N_OPENINGS == 2400 and REF == "task313_base_dk15b-full-sfnn1536-e8"
    assert REF_SHA.startswith("26e979e2") and ENGINE_SHA.startswith("1a66797f") and REF_PREFIX == "t323_"
    assert set(SETS) == {f"cf{k}" for k in range(885, 891)} and ANCHORS == {"coco": 112_000, "aoba": 80_000}
    assert CLEAN in ROUTINE and CLEAN != "aoba"
    assert all(f"task{n}_" in NONCE_JOBS for n in (318, 322, 323, 324, 325, 326, "324c", 327, 328, 329))
    assert PIN.startswith("taskset -c 12-15 ")
    import t329_cont_teacher                                     # the names agree with the trainer's
    assert t329_cont_teacher.NAMES == CANDS and t329_cont_teacher.EXPORTS == CAND_STAMPS
    assert t329_cont_teacher.WORK + "/train_done" == TRAIN_DONE
    names_sorted = sorted([*(n for n, _ in jobs().values()), "599_t327_judge_decide.sh", "6289_t328_decide.sh"])
    assert names_sorted[-3:] == ["6290_t329_judge_games_dk.sh", "6291_t329_judge_games_av.sh",
                                 "6299_t329_judge_decide.sh"]          # the queue runs them in this order, after 6289
    # the line: 1.2816 x sqrt(7.6^2 + 5.84^2), rounded up to 0.1
    assert 12.2 < 1.2816 * (SIGMA ** 2 + SE_GAMES ** 2) ** 0.5 <= LINE and HALF == LINE / 2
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
            ref, cd, ca = ref_chunks(d), cand_chunks(d, "dk"), cand_chunks(d, "av")
            t323_side = t323.cand_chunks(d)
        finally:
            std_frame.paths = real_paths
    assert [(list(map(str, c)), t.name) for c, t in ref] == [(list(map(str, c)), t.name) for c, t in t323_side]
    for arm, c1 in (("dk", cd), ("av", ca)):
        for (c, t), (e, u) in zip(ref, c1):
            a = [str(x) for x in c]
            b = [str(x) for x in e]
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], u.name
            assert b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / CANDS[arm]) and eval_of(e, arm) == CANDS[arm]
            assert u.name == "t329_" + t.name[5:].replace(REF, CANDS[arm]) and REF not in u.name
            assert t323.anchor_of(u.name) == t323.anchor_of(t.name) and t323.set_of(u.name) == t323.set_of(t.name)
    assert not set(t.name for _, t in cd) & set(t.name for _, t in ca)
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/" + REF], "av"), "A side is")
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/" + CANDS["dk"]], "av"), "A side is")
    # the words on made-up numbers
    rng = np.random.default_rng(1)
    base = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    names = [t.name for _, t in ca]
    up, down = np.clip(base + 0.1, 0, 1), np.clip(base - 0.1, 0, 1)
    r = judge(up, base, base, names)
    assert r["word"] == "CONT_AV_BETTER" and r["adopt"]["word"] == "STRONGER" and r["g"]["openings"] == N_OPENINGS
    r = judge(down, base, base, names)
    assert r["word"] == "CONT_AV_WORSE" and r["adopt"]["word"] == "WEAKER"
    r = judge(base, up, up, names)                       # av = the base, dk and the adopted eval stronger
    assert r["word"] == "CONT_AV_WORSE" and r["adopt"]["word"] == "WEAKER" and r["dk_vs_ref"]["delta"] == 0.0
    coco = t323.slice_idx(names, lambda n: t323.anchor_of(n) == "coco")
    only_aoba = base.copy()
    only_aoba[np.setdiff1d(np.arange(N_PAIRS), coco)] = up[np.setdiff1d(np.arange(N_PAIRS), coco)]
    r = judge(only_aoba, base, base, names)              # a gain against AobaNNUE only: not BETTER
    assert r["g_c"] == 0.0 and r["g"]["delta"] >= LINE and r["word"] == "CONT_AV_ANCHOR_ONLY", (r["g"], r["g_c"])
    assert cont_word(LINE, HALF) == "CONT_AV_BETTER" and cont_word(LINE, HALF - 1e-9) == "CONT_AV_ANCHOR_ONLY"
    assert cont_word(LINE - 1e-9, 99) == "CONT_AV_EVEN" and cont_word(-LINE, -HALF) == "CONT_AV_WORSE"
    assert cont_word(-LINE, -HALF + 1e-9) == "CONT_AV_ANCHOR_ONLY" and cont_word(-LINE + 1e-9, -99) == "CONT_AV_EVEN"
    assert cont_word(0, 0) == "CONT_AV_EVEN" and set(WORDS) == {cont_word(*x) for x in
                                                               ((20, 10), (-20, -10), (20, 0), (0, 0))}
    assert verdict(0.0, 5.0) == "NOT_SHOWN" and verdict(1e-6, 5.0) == "STRONGER" and verdict(-5.0, -1e-6) == "WEAKER"
    assert r["g_per_anchor_seeds"] == [32932901, 32932902] and r["g_halves_seeds"] == [32932903, 32932904]
    assert r["adopt"]["per_anchor_seeds"] == [32932911, 32932912] and set(r["g_per_anchor"]) == set(ROUTINE)
    w = r["g_with_training_noise"]["range"]
    assert w[0] < r["g"]["ci"][0] and w[1] > r["g"]["ci"][1]
    # fresh sets: t323_, t326_, t324c_, t327_ and t329_ may draw cf885 .. cf890
    assert fresh_problems(["t323_cf885_x_coco112000_c00_seed20885000_n100.tsv",
                           "t326_cf887_y_coco112000_c00_seed20887000_n100.tsv",
                           "t324c_cf890_y_aoba80000_c07_seed20890700_n100_fill064.tsv",
                           "t327_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t329_cf888_y_aoba80000_c07_seed20888700_n100.tsv",
                           "t318_cf884_x_coco112000_c00_seed20884000_n100.tsv",          # cf884: not a range here
                           "t322_cf883_x_aoba80000_c07_seed20883700_n100.tsv"]) == []
    assert fresh_problems(["t318_cf885_x_coco112000_c00_seed20885000_n100.tsv.part"]) == [
        "t318_cf885_x_coco112000_c00_seed20885000_n100"]
    assert fresh_problems(["t328_cf886_x_coco112000_c00_seed20886000_n100.tsv"])
    assert fresh_problems(["zz_x_seed20890749_n2.tsv"]) and fresh_problems(["zz_x_seed20890750_n2.tsv"]) == []
    # locks, stop lines, the games lock
    ls = ("owner_task329_judge_dk_0123456789ab\nowner_task329_judge_av_fill2_aaaaaaaaaaaa\n"
          "owner_task327_judge_0123456789ab\n")
    assert stale_own_locks(ls, {("task329_judge_dk", "0123456789ab")}) == [("owner_task329_judge_dk_0123456789ab",
                                                                              "task329_judge_dk")]
    assert stale_own_locks(ls, {("task327_judge", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task329_judge_av_fill2", "aaaaaaaaaaaa")})[0][1] == "task329_judge_av_fill2"
    e_ = SystemExit("T329J: T329J_FAULT t329_cf885_task329_base_x_coco112000_c03_seed20885300_n100.tsv: game 0..57")
    assert stop_line(e_) == "STOP SystemExit T329J_FAULT t329_cf885_task329_base_x_coco112000_c03_seed20885300_n100"
    assert stop_line(SystemExit("T329J: T329J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100_fill###.tsv")) == \
        "STOP SystemExit T329J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100"
    with tempfile.TemporaryDirectory() as d:
        held = hold_games_lock(Path(d))
        expect_stop(lambda: hold_games_lock(Path(d)), "T329J_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d)))
    assert already_done("games_dk", "0 x", True) and not already_done("games_dk", "0 x", False)
    expect_stop(lambda: arm_of("az"), "the arm is one of")
    selftest_files()
    selftest_shm()
    selftest_match()
    print(f"T329J_SELFTEST ok chunks={N_SIDE}x{len(ARMS)} pairs={N_PAIRS} line={LINE}", flush=True)


def selftest_shm():
    """The /dev/shm clean-up shell on a scratch directory (as t327_judge.py)."""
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
        sh = shm_clean_sh(str(shm), str(eng))
        shutil.copy("/bin/sleep", eng / "fake_engine")
        pr = subprocess.Popen([str(eng / "fake_engine"), "30"])
        try:
            time.sleep(0.1)
            r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
            # >= 1: other engines of this user, under another engines/, count too
            assert re.fullmatch(r"kept engines_running=[1-9][0-9]*", r.stdout.strip()), r.stdout
            assert (shm / "sf_a").exists()
        finally:
            pr.kill()
            pr.wait()
        r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
        if r.stdout.strip().startswith("kept engines_running="):    # another engine of this user runs here now
            print("T329J_SELFTEST_SHM_PARTIAL the removal part is skipped: an engine of this user runs here",
                  flush=True)
            return
        assert r.stdout.strip() == "removed_seen n_bytes=2 15 left=0", r.stdout
        r = subprocess.run(["bash", "-c", shm_clean_sh(str(t / "no_such_dir"), str(eng))], capture_output=True, text=True)
        assert r.returncode == 3 and r.stdout.startswith("error"), (r.returncode, r.stdout)
        assert sorted(x.name for x in shm.iterdir()) == ["other", "sf_dir", "sfshm_x"]


def main():
    a = sys.argv[1:]
    repo, data, *_ = std_frame.paths()
    if a == ["selftest"]:
        selftest()
        return
    if a == ["selftest", "match"]:
        selftest_match()
        return
    if a == ["selftest", "--known"]:
        selftest_known()
        return
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "start" and len(a) == 1:
        mark_start(repo, data)
    elif cmd == "preflight":
        preflight(repo, data, xeon="--local" not in a)
        print("T329J_PREFLIGHT ok", flush=True)
    elif cmd == "games" and len(a) == 2:
        games(a[1])
    elif cmd == "decide" and len(a) == 1:
        decide()
    elif cmd == "enqueue" and len(a) == 2:
        enqueue(data, a[1])
    elif cmd == "match" and len(a) == 1:
        match()
    elif cmd == "count" and len(a) == 1:
        count()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
