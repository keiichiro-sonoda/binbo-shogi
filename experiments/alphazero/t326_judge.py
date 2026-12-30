#!/usr/bin/env python3
"""Task 326 section 3 (reports/task326_finish1536_retune.md): the yardstick verdict of the finish made again (plan A,
t326_finish.py: F204's rows with DL Suisho 15b's values, the LR decayed 1e-5 -> 1e-7, on the adopted eval's base)
against the adopted eval task313_base_dk15b-full-sfnn1536-e8. ONLY THE CANDIDATE IS PLAYED: the adopted side is Task
323's candidate side, already played on cf885 .. cf890 (COCO @112k, AobaNNUE @80k, 100k nodes, the SFNN 1536 build
of Task 318's frame, default hash, --isready-each-game 1; t323_ TSVs with their fills, sha256 in
work/task323/judge/done_sha/), reused as the base (the project's rule: reuse the base's games, knowing the
weaknesses; six sets, not twelve).

Two arms, one at a time:
  s1  task326_fin_sp204dk-lrdecay (finish seed 20260625): 96 chunks, 4,800 pairs. Its decide writes the s1 verdict
      and `next`: STOP_WEAKER (upper < 0), GO_SEED2 (STRONGER, or Delta > +4) or STOP_SMALL (else).
  s2  task326_fin_sp204dk-lrdecay-seed2 (seed 20261326), only after s1's results file says GO_SEED2: 96 chunks; its
      decide writes the verdict on the two seeds pooled: Delta = Elo(both seeds' games) - Elo(base), per pair the mean
      of the two seeds' pair scores against the same base pair.
  Both: bootstrap over the 2,400 openings (both yardsticks' pairs of an opening, all sides of it, together), 10,000
  draws, 2.5 / 97.5 percentiles; STRONGER if the lower end > 0, WEAKER if the upper end < 0, else NOT_SHOWN.

Built from Task 323's reviewed verdict tool (t323_judge.py, imported for its chunk builders and pure readers, never
modified): the base's commands are exactly t323.cand_chunks (the commands Task 323 played for this net); the
candidate's are those with --a-eval changed, nothing else (checked). The base's files are read and checked (sha256 =
Task 323's done_sha record, headers = the commands, 100 games with fills, no error game), never played, never written.
The frame: the adopted eval of the project map = the base; Task 318's frame pins and the wide build unchanged
(t323.pin_problems); the yardsticks' nodes (std_frame.ANCHORS_TASK318) = Task 323's; the fresh check allows only t323_ and
t326_ names on cf885 .. cf890.

Sealed: t326_ in work/monitor/sealed_prefixes.txt; the games job's whole output in work/task326/judge_<arm>/games.txt;
the queue log gets fixed marks only; decide writes logs/task326_judge_<arm>_results.json and prints only
T326J_RESULT written. The Xeon's /dev/shm: before and after the games the count and bytes of this user's sf_* files go
to work/task326/judge_<arm>/xeon_shm.txt (no game value). Nothing is removed there by this tool (Codex r1 mid 5).

    python t326_judge.py selftest
    python t326_judge.py <arm> start | games | decide | preflight | match
    python t326_judge.py <arm> enqueue games|decide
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

TAG = "task326"
PREFIX = "t326_"
ARMS = {"s1": "task326_fin_sp204dk-lrdecay", "s2": "task326_fin_sp204dk-lrdecay-seed2"}   # = t326_finish.ARMS
CAND_STAMPS = "work/task326/exports.json"                  # t326_finish.py's export record
REF = t323.CAND                                            # task313_base_dk15b-full-sfnn1536-e8: the adopted eval now
REF_SHA = t323.CAND_SHA                                    # 26e979e2...
REF_PREFIX = t323.PREFIX                                   # t323_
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
BOOT_SEED = {"s1": 32603261, "s2": 32603271}               # main; +1 / +2 per yardstick, +3 / +4 halves; s2: +5 seed 2 alone
SIGMA = 7.6                                                # borrowed training noise (HalfKP 512), a description only
EPS_ELO = 1e-9
GO_LINE = 4.0                                              # s1: the second seed only if Delta1 > +4 (stats r1 mid 1)
PARALLEL = 19
FILL_ROUNDS = t279c.FILL_ROUNDS
HIGH_SCORE = 0.8                                           # the recalibration mark (evaluation_protocol 7): described only
FIRST_HALF, HALVES = t323.FIRST_HALF, t323.HALVES
JOB_NO = {"s1": (590, 591), "s2": (592, 593)}
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t323.NONCE_JOBS, "task326_")


def stop(msg):
    raise SystemExit(f"T326J: {msg}")


def cand(arm):
    if arm not in ARMS:
        stop(f"{arm} is not an arm (s1, s2)")
    return ARMS[arm]


def work(arm):
    return f"work/task326/judge_{arm}"


def result_name(arm):
    return f"task326_judge_{arm}_results.json"


def jobs(arm):
    g, d = JOB_NO[arm]
    return {"games": (f"{g}_t326_judge_{arm}_games.sh", ("games",)),
            "decide": (f"{d}_t326_judge_{arm}_decide.sh", ("decide",))}


# ---------------------------------------------------------------- the name and the frame (report section 3.1)
def name_problems(repo, data, adopted=None):
    """Why this verdict is not against the adopted eval in Task 323's frame now; [] if it is."""
    bad = []
    now = adopted or t323.adopted_now(repo)
    if now != REF:
        bad.append(f"the adopted eval is {now}, not {REF}")
    if std_frame.NODES != 100_000 or ANCHORS != std_frame.ANCHORS_TASK318 or list(ANCHORS) != list(ROUTINE):
        bad.append("the candidate's or the yardsticks' nodes")
    bad += t323.pin_problems(repo, data)
    if REF in ARMS.values():
        bad.append("the candidate is the adopted eval")
    return bad


def check_name(repo, data):
    bad = name_problems(repo, data)
    if bad:
        stop(f"T326J_REF_UNUSABLE {bad[:5]}")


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


def cand_chunks(data, arm):
    """The base's commands with --a-eval changed, nothing else (checked); names t326_<set>_<cand>_..."""
    name_c = cand(arm)
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        b = list(a)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / name_c)
        if t.name.count(REF) != 1:
            stop(f"{t.name} has the base's name more than once")
        name = PREFIX + t.name[len(REF_PREFIX):].replace(REF, name_c)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or len(a) != len(b):
            stop(f"{name}: more than --a-eval differs")
        out.append((b, t.with_name(name)))
    if len({t.name for _, t in out}) != N_SIDE:
        stop("the candidate's chunk names are not unique")
    return out


def eval_of(c, arm):
    a = [str(x) for x in c]
    name = Path(a[a.index("--a-eval") + 1]).name
    if name != cand(arm):
        stop(f"a command's A side is {name}")
    return name


headers_problem = t313cf.headers_problem


# ---------------------------------------------------------------- fresh sets
def my_ranges():
    return sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)


def fresh_problems(names):
    """Names (here and on the Xeon: .tsv, .part, .bad-..., fills) other than t323_ (the base, both of Task 323's sides)
    and t326_ that draw an opening of cf885 .. cf890."""
    mine = my_ranges()
    other = []
    for name in names:
        m = t313cf.SEED_TSV.search(name)
        if not m or name.startswith(PREFIX) or name.startswith(REF_PREFIX):
            continue
        lo, hi = int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)
        if any(lo < b and a < hi for a, b in mine):
            other.append(re.sub(r"(_fill\d+)?\.tsv.*$", "", name))
    return sorted(set(other))


def fresh_check(logs, remote_names):
    other = fresh_problems([p.name for p in logs.glob("*.tsv*")] + list(remote_names))
    if other:
        stop(f"T326J_NOT_FRESH another tool played openings of cf885 .. cf890: {other[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T326J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the base (Task 323's candidate side), read only
def side_rows(c, t, eval_name):
    """A chunk with its fills: all 100 games, no fault game, headers = the command."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T326J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T326J_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_name}"):
        stop(f"T326J_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def files_of(t):
    return [t, *sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))]


def check_used_sha(tsvs, records, code="T326J_TSV_CHANGED"):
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
        stop(f"T326J_REF_UNUSABLE {bad[:3]}")
    chunks = ref_chunks(data)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T326J_REF_UNUSABLE {len(missing)} of Task 323's base files missing, e.g. {missing[:1]}")
    check_used_sha([p for _, t in chunks for p in files_of(t)], data / T323_DONE_SHA, "T326J_REF_CHANGED")
    rows = [side_rows(c, t, REF) for c, t in chunks]
    if any(len(r) != GAMES for r in rows):
        stop("T326J_REF_UNUSABLE a base chunk without its 100 games")
    return chunks, rows


# ---------------------------------------------------------------- start record (per arm)
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t326_judge.py")]
    files += ["experiments/alphazero/t326_judge_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def cand_stamp(data, arm):
    p = data / CAND_STAMPS
    return json.loads(p.read_text(encoding="utf-8")).get(cand(arm)) if p.exists() else None


def problems(repo, data, arm, start):
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != start["engine"]:
        bad.append(f"engine {ENGINE}")
    if t323.net_sha(data, cand(arm)) != start["net"] or cand_stamp(data, arm) != start["net"]:
        bad.append(f"net {cand(arm)}")
    if t323.net_sha(data, REF) != start["ref_net"]:
        bad.append(f"net {REF}")
    return bad


def check_code(repo, data, arm):
    f = data / work(arm) / "start_code.json"
    if not f.exists():
        stop(f"{f} is missing (run `{arm} start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, arm, start)
    if bad:
        stop(f"T326J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T326J_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def s1_next(logs):
    """s1's `next` from its results file (None if there is none)."""
    p = logs / result_name("s1")
    return json.loads(p.read_text(encoding="utf-8")).get("next") if p.exists() else None


def check_arm_allowed(arm, logs):
    if arm == "s2" and s1_next(logs) != "GO_SEED2":
        stop("T326J_S2_NOT_ALLOWED s1's results file does not say GO_SEED2")   # its value is not shown (Codex r2 mid 3)


def s1_same(repo, data):
    """s2 only with s1's code, engine and nets as s1 recorded them at its start (Codex r1 mid 3): s1's start record
    against the files now, not replaced by them."""
    f = data / work("s1") / "start_code.json"
    if not f.exists():
        stop("T326J_S1_CHANGED s1's start record is missing")
    bad = problems(repo, data, "s1", json.loads(f.read_text(encoding="utf-8")))
    if bad:
        stop(f"T326J_S1_CHANGED since s1's start: {bad[:5]}")


def preflight(repo, data, arm, xeon=True):
    logs = std_frame.paths()[2]
    check_name(repo, data)
    check_arm_allowed(arm, logs)
    if arm == "s2":
        s1_same(repo, data)
    chunks = cand_chunks(data, arm)
    t323.frame_checks(chunks, xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


def mark_start(repo, data, arm):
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
    net = t323.net_sha(data, cand(arm))
    if net is None or cand_stamp(data, arm) != net:
        stop(f"{cand(arm)}'s nn.bin is not t326_finish.py's export")
    ref_scores(data)                                     # the base's files and records (counts only, nothing shown)
    preflight(repo, data, arm)
    f = data / work(arm) / "start_code.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"), arm=arm,
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net, ref_net=REF_SHA), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T326J_START_HEAD {check_code(repo, data, arm)['head']} arm={arm} chunks={N_SIDE} anchors={ANCHORS}",
          flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task326_judge_s[12](?:_fill\d+)?)_([0-9a-f]{12})")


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
        stop(f"T326J_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if not m:
            continue
        rc = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if rc == 255:
            stop(f"T326J_XEON_UNREACHABLE rc={rc} while looking for a lock's DONE")
        if rc == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T326J_LOCK_RETURNED {tag}", flush=True)


def ready_sh(name):
    R = xeon_frame.REMOTE
    return (f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{name}/nn.bin | cut -c1-64; echo ===; "
            f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{name}\\nsetoption name FV_SCALE value 16\\n"
            f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
            f"echo \"=== rc=$?\"")


def xeon(mine, job, start, arm):
    """The SFNN build and the candidate's net copied to the Xeon, one clean readyok with the recorded sha256, then one
    remote job (Task 250's lock); the frame checked before and after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T326J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t323.frame_checks(mine)
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{cand(arm)}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(ready_sh(cand(arm)), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T326J_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T326J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, cand(arm), mine, PARALLEL, job)
    except BaseException:
        t318.after_games(mine)
        raise
    t318.after_games(mine)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T326J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T326J_JOB_DONE {job}", flush=True)


# ---------------------------------------------------------------- the Xeon's /dev/shm (no game value)
SHM_COUNT = ("find /dev/shm -maxdepth 1 -name 'sf_*' -user \"$(id -u)\" -printf '%s\\n' 2>/dev/null | "
             "awk '{n++; s+=$1} END {print n+0, s+0}'")


def shm_note(data, arm, line):
    p = data / work(arm) / "xeon_shm.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')} {line}\n")


def shm_report(data, arm, where):
    try:
        r = xeon_frame.ssh(SHM_COUNT, check=False, capture=True)
        shm_note(data, arm, f"T326J_SHM {where} n_bytes={r.stdout.strip() if r.returncode == 0 else 'rc=%d' % r.returncode}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, arm, f"T326J_SHM {where} error {type(e).__name__}")


# ---------------------------------------------------------------- stops (one line a person may read)
STOP_CODE = re.compile(r"\b(T326J_[A-Z0-9_]+|T323J_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|"
                       r"STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"((?:t326|t323)_cf8\d\d_\S+?_n100)")


def stop_line(e):
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    return re.sub(r"_fill\d+", "_fill###", str(text))


def own_tsvs(logs, arm):
    return sorted(logs.glob(f"{PREFIX}*_{cand(arm)}_*.tsv"))


def check_done_sha(data, arm, tsvs):
    d = data / work(arm) / "done_sha"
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
        stop(f"T326J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def hold_games_lock(data, arm):
    import fcntl
    p = data / work(arm) / "games.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T326J_TWICE another `games` of this task runs on this machine")
    return fd


def games(arm):
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data, arm)
    sealed_ok(data)
    held = hold_games_lock(data, arm)   # noqa: F841
    out = data / work(arm) / "games.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    job = f"task326_judge_{arm}"
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            chunks = preflight(repo, data, arm)
            check_done_sha(data, arm, own_tsvs(logs, arm))
            shm_report(data, arm, "before")
            xeon(chunks, job, start, arm)
            check_done_sha(data, arm, own_tsvs(logs, arm))
            for c, t in chunks:
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T326J_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T326J_FAULT {t.name}: error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_of(c, arm)}"):
                    stop(f"T326J_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T326J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T326J_FILL_LEFT after {FILL_ROUNDS} rounds; stopped")
                xeon(fills, f"{job}_fill{rnd}", start, arm)
                check_done_sha(data, arm, own_tsvs(logs, arm))
            for c, t in chunks:
                if len(side_rows(c, t, cand(arm))) != GAMES:
                    stop(f"T326J_SHORT {t.name}")
            return_stale_locks()
            shm_report(data, arm, "after")
            check_code(repo, data, arm)
    except BaseException as e:   # noqa: B036
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T326J_GAMES_STOPPED the games or their check stopped (detail in {work(arm)}/games.txt, sealed)")
    print(f"T326J_JOB_DONE {job}", flush=True)
    (data / work(arm) / "games_done").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T326J_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3)
verdict = t323.verdict                                     # lower > EPS -> STRONGER, upper < -EPS -> WEAKER


def compare_openings(a, b, names, seed):
    return t323.compare_openings(a, b, names, seed)        # openings as the unit, both yardsticks' pairs together


def next_step(res):
    """s1's rule (report section 3.1): WEAKER -> stop; STRONGER or Delta > +4 -> the second seed; else stop
    (Codex r2 high: STRONGER always goes on, even with Delta <= +4)."""
    if res["verdict"] == "WEAKER":
        return "STOP_WEAKER"
    return "GO_SEED2" if res["verdict"] == "STRONGER" or res["delta"] > GO_LINE + EPS_ELO else "STOP_SMALL"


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
                                      note="a description: sigma borrowed from HalfKP 512 (not measured for a finish)")
    return res


def judge_s1(a, b, names):
    seed = BOOT_SEED["s1"]
    main = compare_openings(a, b, names, seed)
    res = dict(task=TAG, arm="s1", candidate=cand("s1"), ref=REF, sets=list(SETS), anchors=ANCHORS, **main,
               verdict=verdict(*main["ci"]))
    res["next"] = next_step(res)
    return describe(a, b, names, seed, res)


def judge_s2(a1, a2, b, names1, names2):
    """The two seeds pooled: per pair the mean of the two seeds' pair scores (same opening, yardstick and colour
    order) against the same base pair. Seed 2 alone and the gap are descriptions."""
    seed = BOOT_SEED["s2"]
    strip = lambda ns, arm: [n.replace(cand(arm), "X") for n in ns]  # noqa: E731
    if strip(names1, "s1") != strip(names2, "s2"):
        stop("the two seeds' chunks are not in the same order")
    a = (a1 + a2) / 2
    main = compare_openings(a, b, names1, seed)
    res = dict(task=TAG, arm="s2", pooled=[cand("s1"), cand("s2")], ref=REF, sets=list(SETS), anchors=ANCHORS, **main,
               verdict=verdict(*main["ci"]))
    res = describe(a, b, names1, seed, res)
    res["seed2_alone"] = compare_openings(a2, b, names2, seed + 5)
    res["seed1_alone_same_draws"] = compare_openings(a1, b, names1, seed + 5)
    res["seed_gap"] = res["seed2_alone"]["delta"] - res["seed1_alone_same_draws"]["delta"]
    return res


def cand_scores(repo, data, arm):
    chunks = cand_chunks(data, arm)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T326J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for c, t in chunks:
        if headers_problem(c, t, ENGINE, f"eval_dirs/{cand(arm)}"):
            stop(f"T326J_HEADER {t.name}: the games played are not the commands")
    check_used_sha([p for _, t in chunks for p in files_of(t)], data / work(arm) / "done_sha")
    rows = [side_rows(c, t, cand(arm)) for c, t in chunks]
    short = [t.name for (c, t), r in zip(chunks, rows) if len(r) != GAMES]
    if short:
        stop(f"T326J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
    return chunks, rows


def pairs(cand_rows, ref_rows, cand_chunks_, arm):
    key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows]  # noqa: E731
    for (_, t), x, y in zip(cand_chunks_, cand_rows, ref_rows):
        if key(x) != key(y):
            stop(f"{t.name} and the base's chunk do not play the same openings")
    a, b = t323.pair_scores(cand_rows), t323.pair_scores(ref_rows)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        stop(f"{len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    return a, b


def load(repo, data, arm):
    _, ref_rows = ref_scores(data)
    ch, rows = cand_scores(repo, data, arm)
    a, b = pairs(rows, ref_rows, ch, arm)
    return a, b, [t.name for _, t in ch]


def decide(arm):
    repo, data, logs, *_ = std_frame.paths()
    out = logs / result_name(arm)
    if out.exists():
        stop(f"{out} exists; decide runs once")
    lock = logs / (result_name(arm) + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stop(f"{lock} exists; another decide runs (remove it by hand only if none does)")
    try:
        start = check_code(repo, data, arm)
        check_name(repo, data)
        check_arm_allowed(arm, logs)
        if not (data / work(arm) / "games_done").exists():
            stop(f"T326J_NOT_DONE games_done of {arm} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (jobs(arm)["games"][0] + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T326J_NOT_DONE {jobs(arm)['games'][0]} did not end with 0: queue games again, then decide")
        try:
            a, b, names = load(repo, data, arm)
            if arm == "s1":
                res = judge_s1(a, b, names)
            else:
                s1_same(repo, data)
                a1, b1, names1 = load(repo, data, "s1")
                if not np.array_equal(b, b1):
                    stop("T326J_REF_CHANGED the base's pairs differ between the arms")
                res = judge_s2(a1, a, b, names1, names)
        except BaseException as e:   # noqa: B036
            (data / work(arm) / "decide_stop_detail.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            (data / work(arm) / "decide_stop.txt").write_text(stop_line(e) + "\n", encoding="utf-8")
            stop(f"T326J_READ_STOPPED the reading's check stopped (detail in {work(arm)}/decide_stop.txt, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_net_sha=REF_SHA, ref_games="Task 323's candidate side on cf885-cf890 (t323_ TSVs with fills)",
                   boot_seed=BOOT_SEED[arm], eps_elo=EPS_ELO, at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)
        os.unlink(tmp)
        print(f"T326J_RESULT written to {result_name(arm)}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, arm, key):
    return (data / work(arm) / "games_done").exists() if key == "games" else \
        (std_frame.paths()[2] / result_name(arm)).exists()


def enqueue(data, arm, key):
    q = data / "work/queue/xeon"
    name, cmds = jobs(arm)[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T326J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, arm, key)):
            print(f"T326J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T326J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    job.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t326_judge.py {arm} {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T326J_ENQUEUED {job}", flush=True)


def match(arm):
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for t in own_tsvs(logs, arm)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*_{cand(arm)}_*.tsv' "
                       f"-printf '%f\\0' | xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T326J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T326J_MATCH {'MATCH' if t318.t302.digest_lines(here) == t318.t302.digest_lines(there) else 'DIFFER'} "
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
    and done_sha of made-up base files, this task's export stamps. No real record is read."""
    t323.fake_root(d)
    (d / "eval_dirs" / REF).mkdir(parents=True)
    (d / "eval_dirs" / REF / "nn.bin").write_bytes(b"base")
    (d / CAND_STAMPS).parent.mkdir(parents=True, exist_ok=True)
    stamps = {}
    for arm, n in ARMS.items():
        (d / "eval_dirs" / n).mkdir(parents=True)
        (d / "eval_dirs" / n / "nn.bin").write_bytes(n.encode())
        stamps[n] = t309.sha256(d / "eval_dirs" / n / "nn.bin")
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
            c1, c2 = cand_chunks(d, "s1"), cand_chunks(d, "s2")
            (d / T323_DONE_SHA).mkdir(parents=True)
            for (c, t), (e, u), (f_, v) in zip(ref, c1, c2):
                s = int(c[c.index("--seed") + 1])
                for cmd, tsv, ev in ((c, t, REF), (e, u, cand("s1")), (f_, v, cand("s2"))):
                    t279c.fake_tsv(tsv, s, GAMES)
                    write_header(tsv, cmd, ev)
                (d / T323_DONE_SHA / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
            assert ref_problems(d) == []
            for arm in ARMS:
                check_done_sha(d, arm, own_tsvs(d, arm))
                assert len(own_tsvs(d, arm)) == N_SIDE
            a, b, names = load(repo, d, "s1")
            assert len(a) == N_PAIRS and np.allclose(a, b)
            r = judge_s1(a, b, names)
            assert r["verdict"] == "NOT_SHOWN" and r["next"] == "STOP_SMALL"
            a2, b2, names2 = load(repo, d, "s2")
            assert np.array_equal(b, b2)
            r2 = judge_s2(a, a2, b, names, names2)
            assert r2["verdict"] == "NOT_SHOWN" and abs(r2["seed_gap"]) < 1e-9
            # a base file changed after Task 323 recorded it stops; a base chunk with an SPRT stop and its fill reads
            (c0, t0), (e0, u0) = ref[0], c1[0]
            s0 = int(c0[c0.index("--seed") + 1])
            t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
            write_header(t0, c0, REF)
            expect_stop(lambda: ref_scores(d), "T326J_REF_CHANGED")
            (fc, ft), = t279c.fills_needed([(c0, t0)])
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            for p in (t0, ft):
                (d / T323_DONE_SHA / (p.name + ".sha256")).write_text(t318.sha_file(p) + "\n", encoding="utf-8")
            assert len(ref_scores(d)[1][0]) == GAMES
            ft.unlink()                                      # a fill gone: the chunk is short
            expect_stop(lambda: ref_scores(d), "T326J_REF_UNUSABLE")
            t279c.fake_tsv(ft, s0, 64, k0=36)
            write_header(ft, fc, REF)
            # Task 323's records naming another net stop
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha="0" * 64, engine_sha=ENGINE_SHA, candidate=REF)))
            expect_stop(lambda: ref_scores(d), "T326J_REF_UNUSABLE")
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha=REF_SHA, engine_sha=ENGINE_SHA, candidate=REF)))
            # a candidate header naming the base stops; other openings stop; a missing chunk stops
            write_header(u0, e0, REF)
            (d / work("s1") / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d, "s1")
                raise AssertionError("a candidate header naming the base passed")
            except SystemExit as e:
                assert "T326J_HEADER" in str(e) and stop_line(e).endswith(u0.name[:-len(".tsv")]), stop_line(e)
            t279c.fake_tsv(u0, s0 + 1, GAMES)
            write_header(u0, e0, cand("s1"))
            (d / work("s1") / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d, "s1")
                raise AssertionError("other openings passed")
            except SystemExit as e:
                assert "same openings" in str(e) or "T326J_FAULT" in str(e), e
            t279c.fake_tsv(u0, s0, GAMES)
            write_header(u0, e0, cand("s1"))
            (d / work("s1") / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            expect_stop(lambda: check_used_sha([c1[1][1]], d / "nowhere"), "T326J_TSV_CHANGED")
            u1 = c1[1][1]
            u1.rename(u1.with_suffix(".tsv.part"))
            expect_stop(lambda: load(repo, d, "s1"), "T326J_INCOMPLETE")
            u1.with_suffix(".tsv.part").rename(u1)
            assert len(load(repo, d, "s1")[0]) == N_PAIRS
            # s2 only after s1's GO_SEED2
            expect_stop(lambda: check_arm_allowed("s2", d), "T326J_S2_NOT_ALLOWED")
            for v in ("STOP_SMALL", "STOP_WEAKER"):
                (d / result_name("s1")).write_text(json.dumps(dict(next=v)))
                try:
                    check_arm_allowed("s2", d)
                    raise AssertionError("s2 allowed")
                except SystemExit as e:
                    assert "T326J_S2_NOT_ALLOWED" in str(e) and "STOP" not in str(e).replace("T326J", ""), e
            (d / result_name("s1")).write_text(json.dumps(dict(next="GO_SEED2")))
            check_arm_allowed("s2", d)
            check_arm_allowed("s1", d)
            # the queue: names per arm, decide queued again once its results file is gone
            q = d / "work/queue/xeon"
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True, exist_ok=True)
            enqueue(d, "s2", "games")
            assert (q / "pending" / "592_t326_judge_s2_games.sh").read_text().endswith("t326_judge.py s2 games\n")
            name = jobs("s1")["decide"][0]
            (q / "done" / name).write_text("x")
            (q / "done" / (name + ".rc")).write_text("0 x\n")
            (d / result_name("s1")).write_text("{}")
            enqueue(d, "s1", "decide")
            assert not (q / "pending" / name).exists()
            (d / result_name("s1")).unlink()
            enqueue(d, "s1", "decide")
            assert (q / "pending" / name).exists()
        finally:
            std_frame.paths = real_paths
            globals()["REF_SHA"], t323.FRAME_PINS_EXTRA = real


def selftest():
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_SIDE == 96 and N_PAIRS == 4800 and N_OPENINGS == 2400 and REF == "task313_base_dk15b-full-sfnn1536-e8"
    assert REF_SHA.startswith("26e979e2") and ENGINE_SHA.startswith("1a66797f") and REF_PREFIX == "t323_"
    assert set(SETS) == {f"cf{k}" for k in range(885, 891)} and ANCHORS == {"coco": 112_000, "aoba": 80_000}
    assert "task326_" in NONCE_JOBS and PIN.startswith("taskset -c 12-15 ")
    src = (Path(__file__).parent / "t326_finish.py").read_text(encoding="utf-8")   # the names agree with the trainer's
    assert '_fin_sp204dk-lrdecay", 20260625)' in src and '_fin_sp204dk-lrdecay-seed2", 20261326)' in src
    assert all(n.startswith("task326_fin_sp204dk-lrdecay") for n in ARMS.values())
    assert jobs("s1")["games"][0] == "590_t326_judge_s1_games.sh" and jobs("s2")["decide"][0] == "593_t326_judge_s2_decide.sh"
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
            ref, c1, c2 = ref_chunks(d), cand_chunks(d, "s1"), cand_chunks(d, "s2")
            t323_side = t323.cand_chunks(d)
        finally:
            std_frame.paths = real_paths
    assert [(list(map(str, c)), t.name) for c, t in ref] == [(list(map(str, c)), t.name) for c, t in t323_side]
    for (c, t), (e, u), (f_, v) in zip(ref, c1, c2):
        a = [str(x) for x in c]
        for arm, cmd, tsv in (("s1", e, u), ("s2", f_, v)):
            b = [str(x) for x in cmd]
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], tsv.name
            assert b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / cand(arm)) and eval_of(cmd, arm) == cand(arm)
            assert tsv.name == "t326_" + t.name[5:].replace(REF, cand(arm)) and REF not in tsv.name
            assert t323.anchor_of(tsv.name) == t323.anchor_of(t.name) and t323.set_of(tsv.name) == t323.set_of(t.name)
        assert t.name.startswith("t323_") and REF in t.name and a[a.index("--a-eval") + 1] == str(d / "eval_dirs" / REF)
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/" + REF], "s1"), "A side is")
    # the verdict and the rule after s1 on made-up numbers
    rng = np.random.default_rng(1)
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    names = [t.name for _, t in c1]
    up = np.clip(b + 0.1, 0, 1)
    down = np.clip(b - 0.1, 0, 1)
    r = judge_s1(up, b, names)
    assert r["verdict"] == "STRONGER" and r["next"] == "GO_SEED2" and r["openings"] == N_OPENINGS
    assert judge_s1(down, b, names)["next"] == "STOP_WEAKER"
    half = np.full(N_PAIRS, 0.5)                                  # small deltas: not WEAKER / STRONGER
    perm = rng.permutation(N_PAIRS)
    for nu, nd, want in ((1390, 1420, "STOP_SMALL"), (1420, 1390, "STOP_SMALL"), (1440, 1360, "GO_SEED2")):
        small = half.copy()
        small[perm[:nu]] += 0.5
        small[perm[nu:nu + nd]] -= 0.5
        rs = judge_s1(small, half, names)
        assert rs["verdict"] == "NOT_SHOWN" and rs["next"] == want, (nu, nd, rs["delta"], rs["next"])
        assert (rs["delta"] > GO_LINE) == (want == "GO_SEED2") and (rs["delta"] > 0) == (nu > nd)
    assert next_step(dict(verdict="NOT_SHOWN", delta=0.0)) == "STOP_SMALL"
    assert next_step(dict(verdict="NOT_SHOWN", delta=4.0)) == "STOP_SMALL"
    assert next_step(dict(verdict="NOT_SHOWN", delta=4.01)) == "GO_SEED2"
    assert next_step(dict(verdict="STRONGER", delta=1.3)) == "GO_SEED2"
    assert next_step(dict(verdict="WEAKER", delta=-1.3)) == "STOP_WEAKER"
    assert r["per_anchor_seeds"] == [32603262, 32603263] and r["halves_seeds"] == [32603264, 32603265]
    assert set(r["per_anchor"]) == set(ROUTINE) and "candidate_above_0.8" in r["per_anchor"]["coco"]
    w = r["with_training_noise"]["range"]
    assert w[0] < r["ci"][0] and w[1] > r["ci"][1]
    names2 = [t.name for _, t in c2]
    p = judge_s2(up, b, b, names, names2)                         # pooled: half the step of seed 1
    assert p["verdict"] == "STRONGER" and 0 < p["delta"] < r["delta"] and p["seed2_alone"]["delta"] == 0.0
    assert abs(p["seed_gap"] + p["seed1_alone_same_draws"]["delta"]) < 1e-9 and p["openings"] == N_OPENINGS
    expect_stop(lambda: judge_s2(up, b, b, names, names2[::-1]), "same order")
    # fresh sets: only t323_ and t326_ may draw cf885 .. cf890
    assert fresh_problems(["t323_cf885_x_coco112000_c00_seed20885000_n100.tsv",
                           "t326_cf890_y_aoba80000_c07_seed20890700_n100_fill064.tsv",
                           "t318_cf884_x_coco112000_c00_seed20884000_n100.tsv",          # cf884: not a range here
                           "t322_cf883_x_aoba80000_c07_seed20883700_n100.tsv"]) == []
    assert fresh_problems(["t318_cf885_x_coco112000_c00_seed20885000_n100.tsv.part"]) == [
        "t318_cf885_x_coco112000_c00_seed20885000_n100"]
    assert fresh_problems(["zz_x_seed20890749_n2.tsv"]) and fresh_problems(["zz_x_seed20890750_n2.tsv"]) == []
    # locks, stop lines, the games lock
    ls = "owner_task326_judge_s1_0123456789ab\nowner_task326_judge_s2_fill2_aaaaaaaaaaaa\nowner_task323_judge_0123456789ab\n"
    assert stale_own_locks(ls, {("task326_judge_s1", "0123456789ab")}) == [("owner_task326_judge_s1_0123456789ab",
                                                                             "task326_judge_s1")]
    assert stale_own_locks(ls, {("task323_judge", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task326_judge_s2_fill2", "aaaaaaaaaaaa")})[0][1] == "task326_judge_s2_fill2"
    e_ = SystemExit("T326J: T326J_FAULT t326_cf885_task326_fin_x_coco112000_c03_seed20885300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == "STOP SystemExit T326J_FAULT t326_cf885_task326_fin_x_coco112000_c03_seed20885300_n100"
    assert stop_line(SystemExit("T326J: T326J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100_fill###.tsv")) == \
        "STOP SystemExit T326J_REF_CHANGED t323_cf886_a_aoba80000_c01_seed1_n100"
    assert stop_line(SystemExit("T318_PINS_AFTER x")).startswith("STOP SystemExit T318_PINS_AFTER")
    with tempfile.TemporaryDirectory() as d:
        held = hold_games_lock(Path(d), "s1")
        expect_stop(lambda: hold_games_lock(Path(d), "s1"), "T326J_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d), "s1"))
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    selftest_files()
    print(f"T326J_SELFTEST ok chunks={N_SIDE} pairs={N_PAIRS}", flush=True)


def main():
    a = sys.argv[1:]
    repo, data, *_ = std_frame.paths()
    if a == ["selftest"]:
        selftest()
        return
    if len(a) < 2 or a[0] not in ARMS:
        sys.exit(__doc__)
    arm, cmd = a[0], a[1]
    if cmd == "start":
        mark_start(repo, data, arm)
    elif cmd == "preflight":
        preflight(repo, data, arm, xeon="--local" not in a)
        print("T326J_PREFLIGHT ok", flush=True)
    elif cmd == "games":
        games(arm)
    elif cmd == "decide":
        decide(arm)
    elif cmd == "enqueue" and len(a) == 3 and a[2] in ("games", "decide"):
        enqueue(data, arm, a[2])
    elif cmd == "match":
        match(arm)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
