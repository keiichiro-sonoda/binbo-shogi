#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run: it reads the copies beside it and the shared
modules of experiments/alphazero.

Task 332 (reports/task332_avg1536_scratch.md, section 3): the yardstick games and the verdict of the two arms of one
size of t332_scratch1536.py (the adopted recipe trained from scratch; size 4 = Task 328's 400 million rows, size 8 =
residues 0 and 1, 800 million rows; dk = DL Suisho 15b values, the control; av = the DL Suisho 15b / AobaZero
average). BOTH ARMS ARE PLAYED. The commands are Task 323's candidate side's on cf885 .. cf890 (COCO @112k, AobaNNUE
@80k, 100k nodes, the SFNN 1536 build of Task 318's frame, default hash, --isready-each-game 1) with --a-eval changed;
Task 323's files of the adopted eval are read (never played, never written) for the openings' order and for two
descriptions only (each arm against the adopted eval).

96 chunks a side, 4,800 pairs a side (2,400 openings x 2 yardsticks), the same openings for both sizes and arms.

    per size (3.2)   g = Elo(av) - Elo(dk), both yardsticks together; g_C = the same on COCO's pairs only (its teacher
                     unknown, no record of AobaZero; AobaNNUE is built from AobaZero). Lines L = 12.3, L / 2 = 6.15:
                     g >= L and g_C >= L/2 -> AV_BETTER; g <= -L and g_C <= -L/2 -> AV_WORSE; |g| >= L otherwise ->
                     AV_ANCHOR_ONLY; else AV_EVEN. Range (a description): bootstrap over the 2,400 openings (both
                     yardsticks' pairs of an opening, both arms, together), 10,000 draws, seed 33240000 (size 4) /
                     33280000 (size 8).
    combined (3.3)   only in size 8's decide, after size 4's: gbar = (g4 + g8) / 2, gbar_C = (g_C4 + g_C8) / 2; lines
                     Lc = 10.2, Lc / 2 = 5.1 (training noise independent: the sizes' seeds differ; game noise fully
                     shared, the cautious bound: the same openings and yardsticks), the same four forms ->
                     COMB_AV_BETTER / COMB_AV_WORSE / COMB_AV_ANCHOR_ONLY / COMB_AV_EVEN. Range: one opening draw for
                     both sizes (seed 33290000). Size 8's `final` is the combined word (its own word: `size_word`).
                     The recomputed g4 / g_C4 must equal size 4's fixed results file.
    slope (3.4)      s = g8 - g4 with its range from the same draws: a description only, no word.
    route (3.6)      size 4: HOLD_ASK on AV_WORSE or a losing AV_ANCHOR_ONLY, else CONTINUE; size 8 from the combined
                     word and gbar: CONTINUE (COMB_AV_BETTER, or COMB_AV_EVEN with gbar >= 0), PAUSE_ASK_STOP
                     (COMB_AV_EVEN, gbar < 0), PAUSE_ASK_OTHER_RULER (a winning COMB_AV_ANCHOR_ONLY),
                     PAUSE_ASK_INVESTIGATE (a losing COMB_AV_ANCHOR_ONLY or COMB_AV_WORSE).

Copied from t329_judge.py (reviewed, run and checked: Task 329). What changed: the size argument (names, work
directories, results files, queue numbers 6320 / 6321 for size 4 and 6380 / 6381 for size 8); the lines and words
above; no adoption word (each arm's Delta against the adopted eval is a description; the check that the adopted eval
is still Task 313's base is dropped: Task 323's commands are only the frame); decide is NOT queued: it is run by hand
once, after the post-run check, and refuses without the mark work/task332/s<size>/judge/INSPECTED; the fresh
check also allows t329_ and t332_; the count line counts this size's chunks only; the known-answer test reads Task
329's opened verdict.

Sealed: t332_ in work/monitor/sealed_prefixes.txt; each games job's whole output in work/task332/s<size>/judge/
games_<arm>.txt; the queue log gets fixed marks only; decide writes logs/task332_s<size>_judge_results.json and
prints only T332J_RESULT written. The Xeon's /dev/shm: as t329_judge.py.

    python t332_judge.py selftest [--known | match]
    python t332_judge.py SIZE start | games dk|av | decide | preflight | match | count
    python t332_judge.py SIZE enqueue games_dk|games_av
"""

from __future__ import annotations

import hashlib
import json
import math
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

TAG = "task332"
PREFIX = "t332_"
ARMS = ("dk", "av")
SIZES = ("4", "8")
ALL_CANDS = {"4": {"dk": "task332_base_dk15b-r0-sfnn1536-e8",          # = t332_scratch1536.NAMES (the selftest)
                   "av": "task332_base_avg-dl15b-aoba25-r0-sfnn1536-e8"},
             "8": {"dk": "task332_base_dk15b-r01-sfnn1536-e8-seed20260626",
                   "av": "task332_base_avg-dl15b-aoba25-r01-sfnn1536-e8-seed20260626"}}
ALL_JOBS = {"4": {"games_dk": "6320_t332_s4_judge_games_dk.sh", "games_av": "6321_t332_s4_judge_games_av.sh"},
            "8": {"games_dk": "6380_t332_s8_judge_games_dk.sh", "games_av": "6381_t332_s8_judge_games_av.sh"}}
ALL_SEEDS = {"4": 33240000, "8": 33280000}                 # g; +1 / +2 per yardstick, +3 / +4 halves
SIZE = None                                                # set by set_size
CANDS = CAND_STAMPS = TRAIN_DONE = WORK = RESULT = BOOT_SEED = REF_SEED = None


def set_size(s):
    """The size's names, records and seeds into this module's globals (every function reads them from here)."""
    global SIZE, CANDS, CAND_STAMPS, TRAIN_DONE, WORK, RESULT, BOOT_SEED, REF_SEED
    if s not in SIZES:
        stop(f"the size is one of {SIZES}, not {s!r}")
    SIZE, CANDS = s, dict(ALL_CANDS[s])
    CAND_STAMPS = f"work/task332/s{s}/exports.json"       # t332_scratch1536.py's export record
    TRAIN_DONE = f"work/task332/s{s}/train_done"          # t332_scratch1536.py done: the two records compared
    WORK = f"work/task332/s{s}/judge"
    RESULT = f"task332_s{s}_judge_results.json"
    BOOT_SEED = ALL_SEEDS[s]
    REF_SEED = ALL_SEEDS[s] + 10                           # av - adopted (+1 / +2 per yardstick); dk - adopted: +20


REF = t323.CAND                                            # task313_base_dk15b-full-sfnn1536-e8: Task 323's commands
REF_SHA = t323.CAND_SHA                                    # 26e979e2...
REF_PREFIX = t323.PREFIX                                   # t323_
OTHER_PREFIXES = ("t326_", "t324c_", "t327_", "t329_")     # earlier verdicts on the same sets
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
SE_GAMES = 5.84                                            # g's game SE assumed (Task 327 / 329 section 3.1)
SIGMA = 7.6                      # training noise of a one-net-each difference (5.4 x sqrt 2, reports/task290_thin_data.md
                                 # section 3; t329_judge.py's SIGMA; width 512, not measured at 1536)
LINE = 12.3                      # 1.2816 x sqrt(7.6^2 + 5.84^2) = 12.28, rounded up (Task 329's line)
HALF = LINE / 2                  # 6.15
COMB_LINE = 10.2                 # 1.2816 x sqrt((7.6^2 + 2 x 5.84^2) / 2) = 10.17, rounded up: training noise independent
COMB_HALF = COMB_LINE / 2        # 5.1  (seeds differ), game noise fully shared (rho_game = 1, the cautious bound)
ROUTES4 = ("CONTINUE", "HOLD_ASK")
ROUTES8 = ("CONTINUE", "PAUSE_ASK_STOP", "PAUSE_ASK_OTHER_RULER", "PAUSE_ASK_INVESTIGATE")
FIXED_TOL = 1e-9                 # size 8's recomputed g4 / g_C4 against size 4's results file
COMB_SEED = 33290000
COMB_SIZE = "8"                                            # the combined reading is made in this size's decide
EPS_ELO = 1e-9
PARALLEL = 19
FILL_ROUNDS = t279c.FILL_ROUNDS
HIGH_SCORE = 0.8                                           # the recalibration mark (evaluation_protocol 7): described only
FIRST_HALF, HALVES = t323.FIRST_HALF, t323.HALVES
INSPECTED = "INSPECTED"                                    # the mark in WORK, put by hand: the post-run check committed
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t323.NONCE_JOBS, "task324_", "task325_", "task326_", "task324c_", "task327_", "task328_", "task329_",
              "task332_")
WORDS = ("AV_BETTER", "AV_WORSE", "AV_ANCHOR_ONLY", "AV_EVEN")
COMB_WORDS = tuple("COMB_" + w for w in WORDS)


def stop(msg):
    raise SystemExit(f"T332J: {msg}")


def arm_of(a):
    if a not in ARMS:
        stop(f"the arm is one of {ARMS}, not {a!r}")
    return a


def job_name(arm):
    return f"{TAG}_judge_s{SIZE}_{arm}"


def jobs():
    return {k: (v, (f"{SIZE} {k.replace('_', ' ')}",)) for k, v in ALL_JOBS[SIZE].items()}


# ---------------------------------------------------------------- the name and the frame
def name_problems(repo, data):
    """Why Task 323's frame is not usable now; [] if it is (the adopted eval may have changed: its commands are only
    the frame here)."""
    bad = []
    if std_frame.NODES != 100_000 or ANCHORS != std_frame.ANCHORS_TASK318 or list(ANCHORS) != list(ROUTINE):
        bad.append("the candidate's or the yardsticks' nodes")
    bad += t323.pin_problems(repo, data)
    if REF in CANDS.values() or len(set(CANDS.values())) != 2:
        bad.append("the candidates")
    return bad


def check_name(repo, data):
    bad = name_problems(repo, data)
    if bad:
        stop(f"T332J_REF_UNUSABLE {bad[:5]}")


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
    t326_, t324c_, t327_, t329_ (earlier verdicts on the same sets) and t332_ that draw an opening of cf885 .. cf890."""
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
        stop(f"T332J_NOT_FRESH another tool played openings of cf885 .. cf890: {other[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T332J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the base (Task 323's candidate side), read only
def side_rows(c, t, eval_name):
    """A chunk with its fills: all 100 games, no fault game, headers = the command."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T332J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T332J_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_name}"):
        stop(f"T332J_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def files_of(t):
    return [t, *sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))]


def check_used_sha(tsvs, records, code="T332J_TSV_CHANGED"):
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
        stop(f"T332J_REF_UNUSABLE {bad[:3]}")
    chunks = ref_chunks(data)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T332J_REF_UNUSABLE {len(missing)} of Task 323's base files missing, e.g. {missing[:1]}")
    check_used_sha([p for _, t in chunks for p in files_of(t)], data / T323_DONE_SHA, "T332J_REF_CHANGED")
    rows = [side_rows(c, t, REF) for c, t in chunks]
    if any(len(r) != GAMES for r in rows):
        stop("T332J_REF_UNUSABLE a base chunk without its 100 games")
    return chunks, rows


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [os.path.normpath(f"experiments/alphazero/{n}") for x in ("t332_judge.py", "t332_scratch1536.py")
             for n in t309.imported_files(here, f"../avg_teacher/{x}")]
    files += ["experiments/avg_teacher/t332_judge_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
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
        stop(f"T332J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T332J_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def preflight(repo, data, xeon=True):
    logs = std_frame.paths()[2]
    check_name(repo, data)
    chunks = {arm: cand_chunks(data, arm) for arm in ARMS}
    for arm in ARMS:
        t323.frame_checks(chunks[arm], xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


def train_done_problem(done_text, nets):
    """Why the nets now are not the ones t332_scratch1536.py's `done` compared and recorded (work/task332/s<size>/train_done:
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
        stop(f"T332J_NOT_TRAINED {TRAIN_DONE} is missing (t332_scratch1536.py done has not passed)")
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
            stop(f"{CANDS[arm]}'s nn.bin is not t332_scratch1536.py's export")
    if nets["dk"] == nets["av"]:
        stop("the two arms' nets are the same file")
    why = train_done_problem((data / TRAIN_DONE).read_text(encoding="utf-8"), nets)
    if why:
        stop(f"T332J_NOT_TRAINED {why}")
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
    print(f"T332J_START_HEAD size={SIZE} {check_code(repo, data)['head']} chunks={N_SIDE}x{len(ARMS)} anchors={ANCHORS}",
          flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task332_judge_s[48]_(?:dk|av)(?:_fill\d+)?)_([0-9a-f]{12})")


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
        stop(f"T332J_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if not m:
            continue
        rc = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if rc == 255:
            stop(f"T332J_XEON_UNREACHABLE rc={rc} while looking for a lock's DONE")
        if rc == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T332J_LOCK_RETURNED {tag}", flush=True)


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
        print(f"T332J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t323.frame_checks(mine)
    R = xeon_frame.REMOTE
    cand = CANDS[arm]
    for rel in (ENGINE, f"eval_dirs/{cand}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(ready_sh(cand), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["nets"][arm]])
    print(f"T332J_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T332J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, cand, mine, PARALLEL, job)
    except BaseException:
        t318.after_games(mine)
        raise
    t318.after_games(mine)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T332J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T332J_JOB_DONE {job}", flush=True)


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
        print(f"T332J_SHM_NOTE_FAILED {type(e).__name__}", file=sys.stderr, flush=True)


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
        shm_note(data, f"T332J_SHM_CLEAN rc={r.returncode} {r.stdout.strip()[:200]}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T332J_SHM_CLEAN error {type(e).__name__}")


def shm_report(data, where):
    try:
        r = xeon_frame.ssh(SHM_COUNT, check=False, capture=True)
        shm_note(data, f"T332J_SHM {where} n_bytes={r.stdout.strip() if r.returncode == 0 else 'rc=%d' % r.returncode}")
    except Exception as e:   # noqa: BLE001 - a note only, never a stop
        shm_note(data, f"T332J_SHM {where} error {type(e).__name__}")


# ---------------------------------------------------------------- stops (one line a person may read)
STOP_CODE = re.compile(r"\b(T332J_[A-Z0-9_]+|T323J_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|"
                       r"STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"((?:t332|t323)_cf8\d\d_\S+?_n100)")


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
        stop(f"T332J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def hold_games_lock(data):
    import fcntl
    p = data / WORK / "games.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T332J_TWICE another `games` of this task runs on this machine")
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
                    stop(f"T332J_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T332J_FAULT {t.name}: error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{eval_of(c, arm)}"):
                    stop(f"T332J_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T332J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T332J_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
                xeon(fills, f"{job}_fill{rnd}", start, arm)
                check_done_sha(data, own_tsvs(logs, arm))
            for c, t in chunks:
                if len(side_rows(c, t, CANDS[arm])) != GAMES:
                    stop(f"T332J_SHORT {t.name}")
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
        stop(f"T332J_GAMES_STOPPED the games or their check stopped (detail in {WORK}/games_{arm}.txt, sealed)")
    print(f"T332J_JOB_DONE {job}", flush=True)
    (data / WORK / games_done_mark(arm)).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print(f"T332J_GAMES_DONE {arm}", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3)
verdict = t323.verdict                                     # lower > EPS -> STRONGER, upper < -EPS -> WEAKER (unused)


def compare_openings(a, b, names, seed):
    return t323.compare_openings(a, b, names, seed)        # openings as the unit, both yardsticks' pairs together


def word_of(g, gc, line=LINE, half=HALF, prefix=""):
    """Section 3.2 (3.3 with prefix COMB_ and the combined lines): g >= L and g_C >= L/2 -> AV_BETTER; g <= -L and
    g_C <= -L/2 -> AV_WORSE; |g| >= L otherwise -> AV_ANCHOR_ONLY; else AV_EVEN."""
    if g >= line and gc >= half:
        return prefix + "AV_BETTER"
    if g <= -line and gc <= -half:
        return prefix + "AV_WORSE"
    if g >= line or g <= -line:
        return prefix + "AV_ANCHOR_ONLY"
    return prefix + "AV_EVEN"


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
                note="a description: sigma = 7.6 (one-net-each difference, training only), borrowed from HalfKP 512, "
                     "not measured here")


def judge(av, dk, base, names):
    """Section 3.2: the size's word from g and g_C; the rest is description (each arm against the adopted eval: no
    word). av[i], dk[i], base[i] are the same opening, yardstick and colours."""
    g = compare_openings(av, dk, names, BOOT_SEED)
    pa = per_anchor(av, dk, names, BOOT_SEED, "av", "dk")
    gc = pa[CLEAN]["delta"]
    word = word_of(g["delta"], gc)
    res = dict(task=TAG, size=SIZE, arms=dict(CANDS), sets=list(SETS), anchors=ANCHORS, line=LINE, half_line=HALF,
               g=g, g_per_anchor=pa, g_per_anchor_seeds=[BOOT_SEED + 1, BOOT_SEED + 2], g_c=gc,
               g_a=pa["aoba"]["delta"], g_a_minus_g_c=pa["aoba"]["delta"] - gc, word=word)
    res["g_halves"], res["g_halves_seeds"] = halves(av, dk, names, BOOT_SEED + 3), [BOOT_SEED + 3, BOOT_SEED + 4]
    res["g_with_training_noise"] = noise(g)
    for arm, x, sd in (("av", av, REF_SEED), ("dk", dk, REF_SEED + 10)):
        d = compare_openings(x, base, names, sd)
        res[f"{arm}_vs_adopted"] = dict(**d, per_anchor=per_anchor(x, base, names, sd, arm, "ref"),
                                        per_anchor_seeds=[sd + 1, sd + 2], ref=REF,
                                        note="a description only (Task 323's games of the adopted eval, reused)")
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.mean(v))) for k, v in (("av", av), ("dk", dk), ("ref", base))}
    return res


def finish4(res):
    """Size 4: its word is an interim reading (`interim_word`, used only for the route); no conclusion (report 3.2)."""
    res["interim_word"] = res.pop("word")
    res["conclusion"] = None
    res["interim_note"] = ("an interim reading used only for the route; Task 332's conclusion is size 8's combined "
                           "word; at a true difference of 0 this word is AV_BETTER about 9.4% of the time (report 3.2)")
    res["route"] = route4(res["interim_word"], res["g"]["delta"])
    return res


def route4(word, g):
    """Section 3.6, size 4: HOLD_ASK (do not start the next residue; ask) on AV_WORSE or a losing AV_ANCHOR_ONLY."""
    return "HOLD_ASK" if word == "AV_WORSE" or (word == "AV_ANCHOR_ONLY" and g < 0) else "CONTINUE"


def route8(cword, gbar):
    """Section 3.6, size 8, from the combined word and gbar."""
    if cword == "COMB_AV_BETTER" or (cword == "COMB_AV_EVEN" and gbar >= 0):
        return "CONTINUE"
    if cword == "COMB_AV_EVEN":
        return "PAUSE_ASK_STOP"
    if cword == "COMB_AV_ANCHOR_ONLY" and gbar > 0:
        return "PAUSE_ASK_OTHER_RULER"
    return "PAUSE_ASK_INVESTIGATE"


def finish8(res, comb, fixed4):
    """Size 8: the recomputed g4 / g_C4 equal size 4's fixed results (both finite); `conclusion` (Task 332's only
    conclusion) and `route` from the combined reading, the size's own word kept as `size_word` (a description). No
    `final` key in either size's file (dropped: `conclusion` is the one to read)."""
    for k, key in (("g4", ("g", "delta")), ("g_c4", ("g_c",))):
        want = fixed4
        for x in key:
            want = want.get(x) if isinstance(want, dict) else None
        got = comb.get(k)
        if not all(isinstance(v, float) and math.isfinite(v) for v in (want, got)) or abs(got - want) > FIXED_TOL:
            stop(f"T332J_SIZE4_DIFFERS the recomputed {k} is not size 4's results file's (or one is not finite)")
    res["combined"] = comb
    res["size_word"] = res.pop("word")
    res["size_route_note"] = "size 8's own word is a description; the route is the combined reading's (report 3.6)"
    res["conclusion"] = comb["word"]
    res["route"] = route8(comb["word"], comb["gbar"])
    return res


def combined(s4, s8):
    """Section 3.3 and 3.4: s4 / s8 = (av, dk, names) of the two sizes (the same openings in the same order). gbar and
    gbar_C from the two sizes' point estimates; one draw of openings for both sizes gives gbar's and the slope's ranges
    (game noise only)."""
    (a4, d4, n4), (a8, d8, n8) = s4, s8
    g4, g8 = opening_keys_of(n4), opening_keys_of(n8)
    if g4 != g8:
        stop("the two sizes' pairs are not the same openings in the same order")
    groups = np.array(g4)
    rng = np.random.default_rng(COMB_SEED)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    x4, b4 = t260.delta(a4, d4, idx)
    x8, b8 = t260.delta(a8, d8, idx)
    gc4, gc8 = (per_anchor(a, d, n, COMB_SEED)[CLEAN]["delta"] for a, d, n in (s4, s8))
    gbar, gbar_c = (x4 + x8) / 2, (gc4 + gc8) / 2
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    ci = pct((b4 + b8) / 2)
    se = (ci[1] - ci[0]) / (2 * 1.96)
    w = 1.96 * (se * se + SIGMA ** 2 / 2) ** 0.5
    return dict(gbar=float(gbar), gbar_ci=ci,
                gbar_with_training_noise=dict(se=se, sd=(se * se + SIGMA ** 2 / 2) ** 0.5,
                                              range=[float(gbar - w), float(gbar + w)],
                                              note="a description: SD = sqrt(se_boot^2 + 7.6^2 / 2), the two "
                                                   "sizes' training noise independent (report 3.3)"), gbar_c=float(gbar_c), g4=float(x4), g8=float(x8),
                g_c4=float(gc4), g_c8=float(gc8), line=COMB_LINE, half_line=COMB_HALF, seed=COMB_SEED,
                word=word_of(gbar, gbar_c, COMB_LINE, COMB_HALF, "COMB_"),
                slope=dict(delta=float(x8 - x4), ci=pct(b8 - b4), note="g8 - g4, game noise only: a description, "
                                                                     "no word (report 3.4)"),
                note="the lines assume the two sizes' training noise independent (different seeds; the residue-0 "
                     "rows are still shared: an assumption, not measured) and their game noise fully shared (the "
                     "same openings and yardsticks: the cautious bound; report 3.3); with training noise fully "
                     "shared too the line would be 12.3 (reference only)")


def opening_keys_of(names):
    return [list(map(int, v)) for v in t323.opening_keys(names)]


def arm_scores(data, cand, prefix, done_sha):
    """One candidate side's pair rows on the base's commands (--a-eval = cand), every file checked against its games
    job's sha256 record."""
    chunks = chunks_of(data, cand, prefix)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T332J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for c, t in chunks:
        if headers_problem(c, t, ENGINE, f"eval_dirs/{cand}"):
            stop(f"T332J_HEADER {t.name}: the games played are not the commands")
    check_used_sha([p for _, t in chunks for p in files_of(t)], done_sha)
    rows = [side_rows(c, t, cand) for c, t in chunks]
    short = [t.name for (c, t), r in zip(chunks, rows) if len(r) != GAMES]
    if short:
        stop(f"T332J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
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


def load(repo, data, cands=None, work=None):
    """(av, dk, base, names): the arms' and the base's pair scores in the base's chunk order (cands / work: another
    size's, for the combined reading)."""
    cands, work = cands or CANDS, work or WORK
    _, ref_rows = ref_scores(data)
    out = {}
    for arm in ARMS:
        ch, rows = arm_scores(data, cands[arm], PREFIX, data / work / "done_sha")
        out[arm] = (pairs(rows, ref_rows, ch), [t.name for _, t in ch])
    (av, base), names = out["av"]
    (dk, base2), names_dk = out["dk"]
    if not np.array_equal(base, base2):
        stop("the base's pairs differ between the arms")
    for a, b in zip(names, names_dk):
        if (t323.anchor_of(a), t323.set_of(a)) != (t323.anchor_of(b), t323.set_of(b)):
            stop("the arms' chunks are not in the same order")
    return av, dk, base, names


def games_ok(data, size, work):
    """Why the size's two games jobs are not both finished; None if they are."""
    for arm in ARMS:
        if not (data / work / games_done_mark(arm)).exists():
            return f"{games_done_mark(arm)} is not there: queue games_{arm} again (it takes what finished)"
        name = ALL_JOBS[size][f"games_{arm}"]
        rc = data / "work/queue/xeon/done" / (name + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            return f"{name} did not end with 0: queue it again, then decide"
    return None


def decide():
    """Once, by hand, after the post-run check: the size's results file (and in size 8 the combined reading)."""
    repo, data, logs, *_ = std_frame.paths()
    out = logs / RESULT
    if out.exists():
        stop(f"{out} exists; decide runs once")
    if not (data / WORK / INSPECTED).exists():
        stop(f"T332J_NOT_INSPECTED {WORK}/{INSPECTED} is missing: the post-run check (report section 6) is not "
             f"committed")
    lock = logs / (RESULT + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        stop(f"{lock} exists; another decide runs (remove it by hand only if none does)")
    try:
        start = check_code(repo, data)
        check_name(repo, data)
        why = games_ok(data, SIZE, WORK)
        if why:
            stop(f"T332J_NOT_DONE {why}")
        other = None
        if SIZE == COMB_SIZE:
            o = "4"
            ow = f"work/task332/s{o}/judge"
            if not (logs / f"task332_s{o}_judge_results.json").exists() or games_ok(data, o, ow):
                stop("T332J_NOT_DONE size 4's decide has not run: the combined reading needs it first")
            other = (ALL_CANDS[o], ow)
            fixed4 = json.loads((logs / f"task332_s{o}_judge_results.json").read_text(encoding="utf-8"))
        try:
            av, dk, base, names = load(repo, data)
            res = judge(av, dk, base, names)
            if not other:
                finish4(res)
            if other:
                a4, d4, _, n4 = load(repo, data, *other)
                finish8(res, combined((a4, d4, n4), (av, dk, names)), fixed4)
        except BaseException as e:   # noqa: B036
            (data / WORK / "decide_stop_detail.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            (data / WORK / "decide_stop.txt").write_text(stop_line(e) + "\n", encoding="utf-8")
            stop(f"T332J_READ_STOPPED the reading's check stopped (detail in {WORK}/decide_stop.txt, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["nets"],
                   ref_net_sha=REF_SHA, ref_games="Task 323's candidate side on cf885-cf890 (t323_ TSVs with fills)",
                   boot_seeds=dict(g=BOOT_SEED, vs_adopted=[REF_SEED, REF_SEED + 10], combined=COMB_SEED),
                   eps_elo=EPS_ELO, at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)
        os.unlink(tmp)
        print(f"T332J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, key):
    return (data / WORK / games_done_mark(key[len("games_"):])).exists()


def enqueue(data, key):
    q = data / "work/queue/xeon"
    if key not in jobs():
        stop(f"enqueue one of {sorted(jobs())} (decide is run by hand after the post-run check)")
    name, cmds = jobs()[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T332J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, key)):
            print(f"T332J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T332J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    job.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/avg_teacher/t332_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T332J_ENQUEUED {job}", flush=True)


def match():
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for arm in ARMS for t in own_tsvs(logs, arm)]
    pats = " -o ".join(f"-name '{PREFIX}*_{CANDS[a]}_*.tsv'" for a in ARMS)
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 \\( {pats} \\) "
                       f"-printf '%f\\0' | xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T332J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(match_line(here, there), flush=True)


def match_line(here, there):
    """One line before the reading is opened: MATCH or DIFFER and a digest only. No count of files: the chunks with
    their fills (the fills' count follows the games' results, Codex r1 high) are compared, never counted aloud."""
    d = t318.t302.digest_lines
    return f"T332J_MATCH size={SIZE} {'MATCH' if d(here) == d(there) else 'DIFFER'} {d(here)[:16]}"


def count_line(names):
    """The post-run count before the reading is opened: this size's chunks' own files and its .part files, two numbers
    only (no names, no fills: the fills' number and positions follow the games' results, Task 329 stats r2 high)."""
    mine = [n for n in names if n.startswith(PREFIX) and any(f"_{c}_" in n for c in CANDS.values())]
    main = sum(1 for n in mine if re.fullmatch(r"t332_.*_n100\.tsv", n))
    part = sum(1 for n in mine if n.endswith(".part"))
    return f"T332J_COUNT size={SIZE} main={main} part={part} expected_main={N_SIDE * len(ARMS)}"


def count():
    print(count_line([p.name for p in std_frame.paths()[2].iterdir()]), flush=True)


def selftest_match():
    """match_line and count_line on made-up lines (about a second): one more fill changes the digest but no number in
    the line; the other size's files are not counted."""
    a = [f"t332_cf885_x_coco112000_c0{k}_seed1_n100.tsv {k:064x}" for k in range(3)]
    b = a + ["t332_cf885_x_coco112000_c00_seed1_n100_fill064.tsv " + "f" * 64]
    la, lb = match_line(a, list(reversed(a))), match_line(b, b)
    assert la.startswith(f"T332J_MATCH size={SIZE} MATCH ") and lb.startswith(f"T332J_MATCH size={SIZE} MATCH ")
    assert match_line(a, b).startswith(f"T332J_MATCH size={SIZE} DIFFER ") and la != lb
    assert "files" not in la and len(la.split()) == len(lb.split()) == 4 and len(la) == len(lb), (la, lb)
    names = [f"t332_cf885_{c}_coco112000_c0{k}_seed1_n100.tsv" for c in CANDS.values() for k in range(3)]
    other_size = [f"t332_cf885_{c}_coco112000_c0{k}_seed1_n100.tsv" for s in SIZES if s != SIZE
                  for c in ALL_CANDS[s].values() for k in range(3)]
    fills = [f"t332_cf885_{CANDS['dk']}_coco112000_c00_seed1_n100_fill064.tsv",
             f"t332_cf885_{CANDS['av']}_coco112000_c01_seed1_n100_fill012.tsv"]
    other = [f"t329_cf885_{CANDS['dk']}_coco112000_c00_seed1_n100.tsv",
             f"t332_cf885_{CANDS['av']}_c02_seed1_n100.tsv.part"]
    want = f"T332J_COUNT size={SIZE} main=6 part=0 expected_main=192"
    assert count_line(names) == count_line(names + fills) == count_line(names + other_size) == want
    assert count_line(names + fills + other) == want.replace("part=0", "part=1")
    nets = {"dk": "a" * 64, "av": "b" * 64}
    rec = json.dumps({CANDS["dk"]: "a" * 64, CANDS["av"]: "b" * 64})
    assert train_done_problem(rec, nets) is None
    assert train_done_problem(rec, {"dk": "b" * 64, "av": "a" * 64}) is not None          # swapped after `done`
    assert train_done_problem(rec, dict(nets, av="c" * 64)) is not None and train_done_problem("x", nets) is not None
    print(f"T332J_SELFTEST_MATCH size={SIZE} ok", flush=True)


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
    and done_sha of made-up base files, both sizes' export stamps. No real record is read."""
    t323.fake_root(d)
    (d / "eval_dirs" / REF).mkdir(parents=True)
    (d / "eval_dirs" / REF / "nn.bin").write_bytes(b"base")
    for s in SIZES:
        stamps = {}
        for arm in ARMS:
            n = ALL_CANDS[s][arm]
            (d / "eval_dirs" / n).mkdir(parents=True)
            (d / "eval_dirs" / n / "nn.bin").write_bytes(n.encode())
            stamps[n] = t309.sha256(d / "eval_dirs" / n / "nn.bin")
        p = d / f"work/task332/s{s}/exports.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stamps), encoding="utf-8")
    (d / T323_START).parent.mkdir(parents=True, exist_ok=True)


def fake_arms(d, ref, shift):
    """This size's two arms' chunks as made-up TSVs (the base's openings; `shift`: av's games drawn from other seeds,
    so that the two arms differ) and their done_sha records."""
    arms = {arm: cand_chunks(d, arm) for arm in ARMS}
    for k, (c, t) in enumerate(ref):
        s = int(c[c.index("--seed") + 1])
        for arm in ARMS:
            e, u = arms[arm][k]
            t279c.fake_tsv(u, s, GAMES)
            write_header(u, e, CANDS[arm])
    for arm in ARMS:
        check_done_sha(d, own_tsvs(d, arm))
        assert len(own_tsvs(d, arm)) == N_SIDE
    return arms


def selftest_files():
    """The files' readers, the queue and decide on a made-up root, both sizes (minutes: 96 x 4 made-up chunks)."""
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
        real_name = globals()["check_name"]
        try:
            (d / T323_START).write_text(json.dumps(dict(net=REF_SHA, engine=ENGINE_SHA)), encoding="utf-8")
            (d / T323_RESULT).write_text(json.dumps(dict(net_sha=REF_SHA, engine_sha=ENGINE_SHA, candidate=REF)))
            set_size("4")
            ref = ref_chunks(d)
            (d / T323_DONE_SHA).mkdir(parents=True)
            for c, t in ref:
                t279c.fake_tsv(t, int(c[c.index("--seed") + 1]), GAMES)
                write_header(t, c, REF)
                (d / T323_DONE_SHA / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
            assert ref_problems(d) == []
            arms = fake_arms(d, ref, 0)
            av, dk, base, names = load(repo, d)
            assert len(av) == N_PAIRS and np.allclose(av, base) and np.allclose(dk, base)
            r = judge(av, dk, base, names)
            assert r["word"] == "AV_EVEN" and "final" not in r and r["size"] == "4" and r["av_vs_adopted"]["delta"] == 0.0
            # the start record's fingerprint: unchanged passes; another arm net is caught
            nets = {arm: cand_stamp(d, arm) for arm in ARMS}
            real_engine = d / ENGINE
            real_engine.parent.mkdir(parents=True, exist_ok=True)
            real_engine.write_bytes(b"e")
            st = dict(files=snapshot(repo), engine=t309.sha256(real_engine), nets=nets, ref_net=t323.net_sha(d, REF))
            assert problems(repo, d, st) == [], problems(repo, d, st)
            assert problems(repo, d, dict(st, nets=dict(nets, av="0" * 64))) == [f"net {CANDS['av']}"]
            # a base file changed after Task 323 recorded it stops
            (c0, t0) = ref[0]
            s0 = int(c0[c0.index("--seed") + 1])
            good0 = t0.read_bytes()
            t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
            write_header(t0, c0, REF)
            expect_stop(lambda: ref_scores(d), "T332J_REF_CHANGED")
            t0.write_bytes(good0)
            # an av header naming the dk net stops; other openings stop; a missing chunk stops
            (e0, u0) = arms["av"][0]
            write_header(u0, e0, CANDS["dk"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            expect_stop(lambda: load(repo, d), "T332J_HEADER")
            t279c.fake_tsv(u0, s0 + 1, GAMES)
            write_header(u0, e0, CANDS["av"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            try:
                load(repo, d)
                raise AssertionError("other openings passed")
            except SystemExit as e:
                assert "same openings" in str(e) or "T332J_FAULT" in str(e), e
            t279c.fake_tsv(u0, s0, GAMES)
            write_header(u0, e0, CANDS["av"])
            (d / WORK / "done_sha" / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n")
            u1 = arms["dk"][1][1]
            u1.rename(u1.with_suffix(".tsv.part"))
            expect_stop(lambda: load(repo, d), "T332J_INCOMPLETE")
            u1.with_suffix(".tsv.part").rename(u1)
            (e2, u2) = arms["dk"][2]
            s2 = int(e2[e2.index("--seed") + 1])
            t279c.fake_tsv(u2, s2, GAMES, stop_at=60)            # changed after its games job recorded it
            write_header(u2, e2, CANDS["dk"])
            expect_stop(lambda: load(repo, d), "T332J_TSV_CHANGED")
            t279c.fake_tsv(u2, s2, GAMES)
            write_header(u2, e2, CANDS["dk"])
            assert len(load(repo, d)[0]) == N_PAIRS
            # the queue: the two games jobs; decide is not a queue job
            q = d / "work/queue/xeon"
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True, exist_ok=True)
            for key in ("games_dk", "games_av"):
                enqueue(d, key)
                assert (q / "pending" / jobs()[key][0]).read_text().endswith(
                    f"t332_judge.py 4 games {key[6:]}\n")
            expect_stop(lambda: enqueue(d, "decide"), "by hand")
            # decide: the inspection mark first, then both games jobs
            globals()["check_name"] = lambda repo_, data_: None
            for s in SIZES:
                (d / f"work/task332/s{s}/judge").mkdir(parents=True, exist_ok=True)
                (d / f"work/task332/s{s}/judge/start_code.json").write_text(json.dumps(dict(
                    st, head="0" * 40, nets={a: t323.net_sha(d, ALL_CANDS[s][a]) for a in ARMS})), encoding="utf-8")
            expect_stop(decide, "T332J_NOT_INSPECTED")
            (d / WORK / INSPECTED).write_text("x")
            expect_stop(decide, "T332J_NOT_DONE games_done_dk")
            (d / WORK / games_done_mark("dk")).write_text("x")
            expect_stop(decide, f"T332J_NOT_DONE {jobs()['games_dk'][0]}")
            (q / "done" / (jobs()["games_dk"][0] + ".rc")).write_text("0 x\n")
            (d / WORK / games_done_mark("av")).write_text("x")
            (q / "done" / (jobs()["games_av"][0] + ".rc")).write_text("1 x\n")
            expect_stop(decide, f"T332J_NOT_DONE {jobs()['games_av'][0]}")
            assert not (d / RESULT).exists() and not (d / (RESULT + ".lock")).exists()
            (q / "done" / (jobs()["games_av"][0] + ".rc")).write_text("0 x\n")
            decide()
            got = json.loads((d / RESULT).read_text(encoding="utf-8"))
            assert got["interim_word"] == "AV_EVEN" and got["conclusion"] is None and "final" not in got and \
                "word" not in got and got["route"] == "CONTINUE" and \
                got["net_sha"] == nets and "combined" not in got
            expect_stop(decide, "decide runs once")
            # size 8: its own files and names; decide adds the combined reading of both sizes
            set_size("8")
            fake_arms(d, ref, 0)
            assert not set(t.name for _, t in cand_chunks(d, "dk")) & set(t.name for _, t in arms["dk"])
            for arm in ARMS:
                (d / WORK / games_done_mark(arm)).write_text("x")
                (q / "done" / (jobs()[f"games_{arm}"][0] + ".rc")).write_text("0 x\n")
            (d / WORK / INSPECTED).write_text("x")
            (d / "task332_s4_judge_results.json").rename(d / "s4.json")
            expect_stop(decide, "size 4's decide has not run")
            (d / "s4.json").rename(d / "task332_s4_judge_results.json")
            fixed = (d / "task332_s4_judge_results.json").read_text(encoding="utf-8")
            (d / "task332_s4_judge_results.json").write_text(json.dumps(dict(json.loads(fixed), g_c=0.5)))
            expect_stop(decide, "T332J_READ_STOPPED")                          # size 4's file is not what is recomputed
            assert "T332J_SIZE4_DIFFERS" in (d / WORK / "decide_stop.txt").read_text() and not (d / RESULT).exists()
            (d / "task332_s4_judge_results.json").write_text(fixed)
            decide()
            got8 = json.loads((d / RESULT).read_text(encoding="utf-8"))
            cb = got8["combined"]
            assert got8["size"] == "8" and cb["word"] == "COMB_AV_EVEN" and cb["gbar"] == 0.0 and cb["slope"]["delta"] == 0.0
            assert got8["conclusion"] == cb["word"] and "final" not in got8 and "interim_word" not in got8 and \
                got8["size_word"] == "AV_EVEN" and "word" not in got8 and \
                got8["route"] == "CONTINUE"
            assert set(got8["net_sha"]) == set(ARMS) and got8["net_sha"] != got["net_sha"]
        finally:
            globals()["check_name"] = real_name
            std_frame.paths = real_paths
            globals()["REF_SHA"], t323.FRAME_PINS_EXTRA = real
            set_size("4")


def selftest_known():
    """The readers on real files of a verdict already opened (Task 329: two arms played on cf885 .. cf890, both
    against Task 323's base): its g, range and per-yardstick deltas come out as its results file says (the same
    bootstrap and seeds), through this tool's load and judge."""
    repo, data, logs, *_ = std_frame.paths()
    c329 = {"dk": "task329_base_dk15b-r0-sfnn1536-e8p2-rs", "av": "task329_base_avg-dl15b-aoba25-r0-sfnn1536-e8p2-rs"}
    _, ref_rows = ref_scores(data)
    got = {}
    for arm in ARMS:
        ch, rows = arm_scores(data, c329[arm], "t329_", data / "work/task329/judge/done_sha")
        got[arm] = (*pairs(rows, ref_rows, ch), [t.name for _, t in ch])
    (av, base, names), (dk, _, _) = got["av"], got["dk"]
    r329 = json.loads((logs / "task329_judge_results.json").read_text(encoding="utf-8"))
    g = compare_openings(av, dk, names, 32932900)
    assert abs(g["delta"] - r329["g"]["delta"]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in
                                                                 zip(g["ci"], r329["g"]["ci"])), (g, r329["g"])
    pa = per_anchor(av, dk, names, 32932900, "av", "dk")
    assert abs(pa["coco"]["delta"] - r329["g_c"]) < 1e-9 and abs(pa["aoba"]["delta"] - r329["g_a"]) < 1e-9
    r = judge(av, dk, base, names)
    assert abs(r["g"]["delta"] - r329["g"]["delta"]) < 1e-9 and r["word"] == word_of(r329["g"]["delta"], r329["g_c"])
    assert abs(r["av_vs_adopted"]["delta"] - r329["adopt"]["delta"]) < 1e-9
    # the combined reading of a size with itself: gbar = g, slope = 0
    cb = combined((av, dk, names), (av, dk, names))
    assert abs(cb["gbar"] - r329["g"]["delta"]) < 1e-9 and cb["slope"]["delta"] == 0.0
    print(f"T332J_KNOWN_ANSWER t329 g={g['delta']:.4f} ci=[{g['ci'][0]:.4f}, {g['ci'][1]:.4f}] "
          f"g_c={pa['coco']['delta']:.4f}", flush=True)


def selftest_quick():
    """No files (seconds): the names, the queue numbers, the lines and the words, the combined reading, fresh sets,
    locks, stop lines, the count and match lines of both sizes."""
    t0 = time.time()
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_SIDE == 96 and N_PAIRS == 4800 and N_OPENINGS == 2400 and REF == "task313_base_dk15b-full-sfnn1536-e8"
    assert REF_SHA.startswith("26e979e2") and ENGINE_SHA.startswith("1a66797f") and REF_PREFIX == "t323_"
    assert set(SETS) == {f"cf{k}" for k in range(885, 891)} and ANCHORS == {"coco": 112_000, "aoba": 80_000}
    assert CLEAN in ROUTINE and CLEAN != "aoba" and PIN.startswith("taskset -c 12-15 ")
    assert all(f"task{n}_" in NONCE_JOBS for n in (318, 322, 323, 324, 325, 326, "324c", 327, 328, 329, 332))
    sys.path.insert(0, HERE)   # the copy beside this file
    import t332_scratch1536 as tr                              # the names agree with the trainer's
    for s in SIZES:
        set_size(s)
        assert tr.NAMES[s] == CANDS and tr.exports(s) == CAND_STAMPS and tr.work(s) + "/train_done" == TRAIN_DONE
    assert len({n for s in SIZES for n in ALL_CANDS[s].values()}) == 4
    # the queue runs the games after Task 329's jobs, size 4's before size 8's (names sort as strings)
    names_sorted = sorted([*(n for s in SIZES for n in ALL_JOBS[s].values()), "6299_t329_judge_decide.sh",
                           "599_t327_judge_decide.sh"])
    assert names_sorted[-4:] == ["6320_t332_s4_judge_games_dk.sh", "6321_t332_s4_judge_games_av.sh",
                                 "6380_t332_s8_judge_games_dk.sh", "6381_t332_s8_judge_games_av.sh"]
    set_size("8")
    assert jobs()["games_av"] == ("6381_t332_s8_judge_games_av.sh", ("8 games av",)) and "decide" not in jobs()
    assert job_name("dk") == "task332_judge_s8_dk" and RESULT == "task332_s8_judge_results.json"
    # the lines: 1.2816 x sqrt(7.6^2 + 5.84^2) (Task 329's) and the combined one (training independent, games shared)
    assert SIGMA == 7.6 and 12.2 < 1.2816 * (SIGMA ** 2 + SE_GAMES ** 2) ** 0.5 <= LINE < 12.35 and HALF == LINE / 2
    assert 10.1 < 1.2816 * ((SIGMA ** 2 + 2 * SE_GAMES ** 2) / 2) ** 0.5 <= COMB_LINE < 10.25 and \
        COMB_HALF == COMB_LINE / 2 == 5.1
    # the routes (report 3.6), every branch, gbar just below and above 0
    assert route4("AV_WORSE", -20) == route4("AV_ANCHOR_ONLY", -LINE) == "HOLD_ASK"
    assert route4("AV_ANCHOR_ONLY", LINE) == route4("AV_BETTER", 20) == route4("AV_EVEN", -12) == "CONTINUE"
    assert route8("COMB_AV_BETTER", 30) == route8("COMB_AV_EVEN", 0.0) == route8("COMB_AV_EVEN", 1e-9) == "CONTINUE"
    assert route8("COMB_AV_EVEN", -1e-9) == route8("COMB_AV_EVEN", -10) == "PAUSE_ASK_STOP"
    assert route8("COMB_AV_ANCHOR_ONLY", COMB_LINE) == "PAUSE_ASK_OTHER_RULER"
    assert route8("COMB_AV_ANCHOR_ONLY", -COMB_LINE) == route8("COMB_AV_WORSE", -20) == "PAUSE_ASK_INVESTIGATE"
    assert {route8(w, x) for w in COMB_WORDS for x in (-20, -1e-9, 0.0, 20)} == set(ROUTES8)
    assert {route4(w, x) for w in WORDS for x in (-20, 20)} == set(ROUTES4)
    # finish8: final = the combined word; the size's own word kept; size 4's fixed numbers checked
    c_ = dict(word="COMB_AV_EVEN", gbar=-0.5, g4=3.0, g_c4=1.0)
    r_ = finish8(dict(word="AV_BETTER"), dict(c_),
                 dict(g=dict(delta=3.0), g_c=1.0 + 5e-10))
    assert r_["conclusion"] == "COMB_AV_EVEN" == r_["combined"]["word"] and r_["size_word"] == "AV_BETTER" and \
        "word" not in r_ and "final" not in r_ and r_["route"] == "PAUSE_ASK_STOP"
    for bad in (float("nan"), float("inf"), -float("inf")):           # a non-finite value never passes, either side
        expect_stop(lambda b=bad: finish8(dict(word="AV_EVEN"), dict(c_), dict(g=dict(delta=b), g_c=1.0)),
                    "T332J_SIZE4_DIFFERS")
        expect_stop(lambda b=bad: finish8(dict(word="AV_EVEN"), dict(c_, g_c4=b), dict(g=dict(delta=3.0), g_c=b)),
                    "T332J_SIZE4_DIFFERS")
    expect_stop(lambda: finish8(dict(word="AV_EVEN"), dict(c_), dict(g_c=1.0)), "T332J_SIZE4_DIFFERS")
    r4 = finish4(dict(word="AV_ANCHOR_ONLY", g=dict(delta=-LINE)))
    assert r4["interim_word"] == "AV_ANCHOR_ONLY" and r4["conclusion"] is None and "final" not in r4 and \
        "word" not in r4 and r4["route"] == "HOLD_ASK"
    for fx in (dict(g=dict(delta=3.0 + 2e-9), g_c=1.0), dict(g=dict(delta=3.0), g_c=1.1), dict(g=dict(delta=3), g_c=1.0)):
        expect_stop(lambda fx=fx: finish8(dict(word="AV_EVEN", route="CONTINUE"), dict(c_), fx), "T332J_SIZE4_DIFFERS")
    assert name_problems(repo, data) == [], name_problems(repo, data)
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
            set_size("4")
            c4 = cand_chunks(d, "dk")
        finally:
            std_frame.paths = real_paths
    assert [(list(map(str, c)), t.name) for c, t in ref] == [(list(map(str, c)), t.name) for c, t in t323_side]
    set_size("8")
    for arm, c1 in (("dk", cd), ("av", ca)):
        for (c, t), (e, u) in zip(ref, c1):
            a = [str(x) for x in c]
            b = [str(x) for x in e]
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], u.name
            assert b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / CANDS[arm]) and eval_of(e, arm) == CANDS[arm]
            assert u.name == "t332_" + t.name[5:].replace(REF, CANDS[arm]) and REF not in u.name
    assert not set(t.name for _, t in cd) & set(t.name for _, t in ca) and not set(t.name for _, t in cd) & \
        set(t.name for _, t in c4)
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/" + REF], "av"), "A side is")
    # the words on made-up numbers
    rng = np.random.default_rng(1)
    base = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    names = [t.name for _, t in ca]
    up, down = np.clip(base + 0.1, 0, 1), np.clip(base - 0.1, 0, 1)
    assert judge(up, base, base, names)["word"] == "AV_BETTER" and judge(down, base, base, names)["word"] == "AV_WORSE"
    coco = t323.slice_idx(names, lambda n: t323.anchor_of(n) == "coco")
    rest = np.setdiff1d(np.arange(N_PAIRS), coco)
    only_aoba = base.copy()
    only_aoba[rest] = up[rest]
    r = judge(only_aoba, base, base, names)              # a gain against AobaNNUE only: not BETTER
    assert r["g_c"] == 0.0 and r["g"]["delta"] >= LINE and r["word"] == "AV_ANCHOR_ONLY", (r["g"], r["g_c"])
    assert "adopt" not in r and r["dk_vs_adopted"]["delta"] == 0.0 and r["av_vs_adopted"]["delta"] > 0
    assert word_of(LINE, HALF) == "AV_BETTER" and word_of(LINE, HALF - 1e-9) == "AV_ANCHOR_ONLY"
    assert word_of(LINE - 1e-9, 99) == "AV_EVEN" and word_of(-LINE, -HALF) == "AV_WORSE"
    assert word_of(-LINE, -HALF + 1e-9) == "AV_ANCHOR_ONLY" and word_of(-LINE + 1e-9, -99) == "AV_EVEN"
    assert set(WORDS) == {word_of(*x) for x in ((20, 10), (-20, -10), (20, 0), (0, 0))}
    assert word_of(10.2, 5.1, COMB_LINE, COMB_HALF, "COMB_") == "COMB_AV_BETTER" and \
        word_of(10.1, 99, COMB_LINE, COMB_HALF, "COMB_") == "COMB_AV_EVEN" and \
        word_of(10.2, 5.0, COMB_LINE, COMB_HALF, "COMB_") == "COMB_AV_ANCHOR_ONLY"
    assert r["g_per_anchor_seeds"] == [33280001, 33280002] and r["g_halves_seeds"] == [33280003, 33280004]
    w = r["g_with_training_noise"]["range"]
    assert w[0] < r["g"]["ci"][0] and w[1] > r["g"]["ci"][1]
    # the combined reading: gbar is the mean of the two g, the slope their difference; one size better only
    cb = combined((up, base, [t.name for _, t in c4]), (base, base, names))
    g_up = judge(up, base, base, names)["g"]["delta"]
    assert abs(cb["gbar"] - g_up / 2) < 1e-9 and abs(cb["slope"]["delta"] + g_up) < 1e-9 and cb["g8"] == 0.0
    assert cb["gbar_ci"][0] < cb["gbar"] < cb["gbar_ci"][1] and cb["word"] in COMB_WORDS
    tn = cb["gbar_with_training_noise"]
    assert abs(tn["sd"] - (tn["se"] ** 2 + 7.6 ** 2 / 2) ** 0.5) < 1e-12 and tn["range"][0] < cb["gbar_ci"][0] and \
        tn["range"][1] > cb["gbar_ci"][1]
    cb2 = combined((up, base, [t.name for _, t in c4]), (up, base, names))
    assert cb2["word"] == "COMB_AV_BETTER" and abs(cb2["slope"]["delta"]) < 1e-9
    expect_stop(lambda: combined((up, base, names[1:] + names[:1]), (up, base, names)), "same openings")
    # fresh sets: t323_, t326_, t324c_, t327_, t329_ and t332_ may draw cf885 .. cf890
    assert fresh_problems(["t323_cf885_x_coco112000_c00_seed20885000_n100.tsv",
                           "t329_cf888_y_aoba80000_c07_seed20888700_n100.tsv",
                           "t332_cf889_y_aoba80000_c07_seed20889700_n100.tsv",
                           "t318_cf884_x_coco112000_c00_seed20884000_n100.tsv",          # cf884: not a range here
                           "t322_cf883_x_aoba80000_c07_seed20883700_n100.tsv"]) == []
    assert fresh_problems(["t328_cf886_x_coco112000_c00_seed20886000_n100.tsv"])
    # locks, stop lines, the games lock
    ls = ("owner_task332_judge_s8_dk_0123456789ab\nowner_task332_judge_s4_av_fill2_aaaaaaaaaaaa\n"
          "owner_task329_judge_dk_0123456789ab\n")
    assert stale_own_locks(ls, {("task332_judge_s8_dk", "0123456789ab")}) == [
        ("owner_task332_judge_s8_dk_0123456789ab", "task332_judge_s8_dk")]
    assert stale_own_locks(ls, {("task329_judge_dk", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task332_judge_s4_av_fill2", "aaaaaaaaaaaa")})[0][1] == "task332_judge_s4_av_fill2"
    e_ = SystemExit("T332J: T332J_FAULT t332_cf885_task332_base_x_coco112000_c03_seed20885300_n100.tsv: game 0..57")
    assert stop_line(e_) == "STOP SystemExit T332J_FAULT t332_cf885_task332_base_x_coco112000_c03_seed20885300_n100"
    with tempfile.TemporaryDirectory() as d:
        held = hold_games_lock(Path(d))
        expect_stop(lambda: hold_games_lock(Path(d)), "T332J_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d)))
    assert already_done("games_dk", "0 x", True) and not already_done("games_dk", "0 x", False)
    expect_stop(lambda: arm_of("az"), "the arm is one of")
    expect_stop(lambda: set_size("2"), "the size is one of")
    for s in SIZES:
        set_size(s)
        selftest_match()
    set_size("4")
    print(f"T332J_SELFTEST_QUICK ok ({time.time() - t0:.1f} s)", flush=True)


def selftest():
    selftest_quick()
    selftest_files()
    selftest_shm()
    print(f"T332J_SELFTEST ok chunks={N_SIDE}x{len(ARMS)} pairs={N_PAIRS} line={LINE} comb_line={COMB_LINE}", flush=True)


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
            # >= 1: other engines of this user (a floodgate run's, under another engines/) count too
            assert re.fullmatch(r"kept engines_running=[1-9][0-9]*", r.stdout.strip()), r.stdout
            assert (shm / "sf_a").exists()
        finally:
            pr.kill()
            pr.wait()
        r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True)
        if r.stdout.strip().startswith("kept engines_running="):    # another engine of this user runs here now
            print("T332J_SELFTEST_SHM_PARTIAL the removal part is skipped: an engine of this user runs here",
                  flush=True)
            return
        assert r.stdout.strip() == "removed_seen n_bytes=2 15 left=0", r.stdout
        r = subprocess.run(["bash", "-c", shm_clean_sh(str(t / "no_such_dir"), str(eng))], capture_output=True, text=True)
        assert r.returncode == 3 and r.stdout.startswith("error"), (r.returncode, r.stdout)
        assert sorted(x.name for x in shm.iterdir()) == ["other", "sf_dir", "sfshm_x"]




def main():
    a = sys.argv[1:]
    repo, data, *_ = std_frame.paths()
    set_size("4")                                          # the default for the self-tests only
    if a == ["selftest"]:
        selftest()
        return
    if a == ["selftest", "quick"]:
        selftest_quick()
        return
    if a == ["selftest", "match"]:
        for s in SIZES:
            set_size(s)
            selftest_match()
        return
    if a == ["selftest", "--known"]:
        selftest_known()
        return
    if len(a) < 2:
        sys.exit(__doc__)
    set_size(a[0])
    cmd, rest = a[1], a[2:]
    if cmd == "start" and not rest:
        mark_start(repo, data)
    elif cmd == "preflight":
        preflight(repo, data, xeon="--local" not in rest)
        print("T332J_PREFLIGHT ok", flush=True)
    elif cmd == "games" and len(rest) == 1:
        games(rest[0])
    elif cmd == "decide" and not rest:
        decide()
    elif cmd == "enqueue" and len(rest) == 1:
        enqueue(data, rest[0])
    elif cmd == "match" and not rest:
        match()
    elif cmd == "count" and not rest:
        count()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
