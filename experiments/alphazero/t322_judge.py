#!/usr/bin/env python3
"""Task 322 section 3.1 (reports/task322_resume1536.md): the yardstick verdict of task322_fin_dk15b-full-sfnn1536-e8p4-rs
(the adopted eval's base + 4 epochs from its weights, the adopted finish) against the adopted eval
task313_fin_dk15b-full-sfnn1536-e8, in the frame Task 318 recalibrated (std_frame.NEXT_REF_TASK318): the twelve sets cf872 ..
cf883, COCO @112k and AobaNNUE @80k, 100k nodes, default hash, --isready-each-game 1, 192 chunks x 100 games, 9,600
opening pairs.

A copy of Task 313's reviewed verdict tool (t313_judge.py, run 12/3-12/4) with:
  - the reference: std_frame.NEXT_REF_TASK318 (checked by std_frame.check_next_ref against the adopted eval of the project map's
    section 1) instead of NEXT_REF_TASK302; the adopted side's games are Task 318's frame stage (t318_ TSVs with its
    fills, work/task318/done_sha/, picks.json, code_frame.json, job 553), read as they are, never played again.
  - the yardsticks: COCO and AobaNNUE (ROUTINE), every count and slice by these names; COCO's and micro's pins
    (t318.check_pins: t306.check_coco, t283c.check_micro, the SFNN build, the adopted net = its export stamp; here and on
    the Xeon) and the option files the engines read (t318.check_option_files: COCO's and micro's pinned eval_options.txt
    only), before and after every Xeon job (t318.after_games).
  - the candidate's commands: the reference's with --a-eval changed, nothing else (both sides play on the same SFNN 1536
    build, NEXT_REF["engine"]); names t322_<set>_<FIN>_... .
  - the frame pins: the non-code fingerprints of Task 318's frame stage (NEXT_REF["frame_pins"] = code_frame.json, and
    frame_pins_extra: the wide build) must be the files now, at `start` and at every `games` start.
  - the sets are fresh: no TSV here or on the Xeon (.tsv, .part, .bad-..., fills) but t318_ and t322_ draws an opening
    of cf872 .. cf884 (Task 318's fresh_check pattern, names only).
  - a lock of this task left on the Xeon after its remote job ended (the local side died before freeing it; Task 318's
    resume after an interrupted run left one, 12/8) is returned at the start of each Xeon job and at the end of `games`, only
    when its owner file is this task's and that run's DONE_<nonce> exists (T322J_LOCK_RETURNED <tag>).
  - the reading: Delta = Elo(candidate) - Elo(adopted) over 4,800 openings (both yardsticks' pairs of an opening drawn
    together), 10,000 draws, 2.5 / 97.5 percentiles, seed 32203322; per-yardstick seeds 32203323 / 32203324. Descriptions:
    the range with training noise (sigma 7.6), per-yardstick Elo and score of both sides, the first and last six sets,
    the base's validation loss beside Task 313's, Delta per GPU hour.

Sealed (as Task 313): the monitor page hides t322_ TSVs (sealed_prefixes.txt), the games job's whole output goes to
work/task322/judge/games.txt, the queue log gets fixed marks only (T322J_JOB_DONE task322_judge, T322J_GAMES_DONE, or
T322J_GAMES_STOPPED); decide writes logs/task322_judge_results.json and prints only T322J_RESULT written (or
T322J_READ_STOPPED). The adopted side's cf872 .. cf883 values are counted here from the t318_ TSVs; Task 318's results
file, its sealed output and the cf884 TSVs are never read.

Resuming: `games` may be queued again after a stop or a fault; pre_import takes the finished chunks and
fills, a .part is played again from its start; the run goes on only when the watched code, the engine and the net have
the sha256 of the first `start` (work/task322/judge/start_code.json); otherwise T322J_CHANGED. Each finished t322_ TSV's
sha256 is recorded when first seen; a later start that finds another stops (T322J_TSV_CHANGED).

    python t322_judge.py selftest       names, commands, the reference's checks and the reading on made-up files
    python t322_judge.py start          once: the watched code, the engine and the net (needs everything committed)
    python t322_judge.py games          the Xeon: the 192 chunks, then the fills (a queue job)
    python t322_judge.py decide         once: the verdict (logs/task322_judge_results.json)
    python t322_judge.py enqueue games|decide
    python t322_judge.py preflight      the reference's checks, the frame, the fresh sets, here and on the Xeon (no games)
    python t322_judge.py match          MATCH / DIFFER of the t322_ TSVs here and on the Xeon (no names, no counts)
"""

from __future__ import annotations

import hashlib
import importlib.util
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
import t260_time2x as t260  # noqa: E402  (compare: the paired bootstrap over openings, BOOT 10,000)
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: rows_of, stack, fills_needed; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, imported_files, not_head, sha256; never modified)
import t313cf_confirm as t313cf  # noqa: E402  (headers_problem, fill_cmd, SEED_TSV; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds; never modified)
import t318_recalibrate as t318  # noqa: E402  (the adopted side's chunks, picks, records, pins; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task322"
WORK = "work/task322/judge"
PREFIX = "t322_"
FIN = "task322_fin_dk15b-full-sfnn1536-e8p4-rs"
FIN_STAMPS = "work/task322/exports.json"                   # the training run's export record
NR = std_frame.NEXT_REF_TASK318                            # Task 318's frame stage, the adopted eval's games
REF = NR["ref"]                                            # task313_fin_dk15b-full-sfnn1536-e8, the adopted eval
REF_PREFIX = NR["prefix"]                                  # t318_
ENGINE = NR["engine"]                                      # engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2
ENGINE_SHA = t318.ENGINE_SHA                               # 1a66797f... (820940e, unmodified, Task 309)
SETS = NR["sets"]                                          # cf872 .. cf883
CONFIRM_SETS = NR["confirm"]                               # cf884 (not played here; kept fresh too)
ANCHORS = NR["anchors"]                                    # coco 112k, aoba 80k
ROUTINE = ("coco", "aoba")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 192
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 9,600
BOOT_SEED = 32203322
SIGMA = 7.6                                                # the report's training noise (borrowed from HalfKP 512), described
EPS_ELO = 1e-9
PARALLEL = 19                                              # as Tasks 309, 313-318
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop
REF_JOB = t318.JOBS["frame"]                               # 553_t318_frame.sh (the adopted side's games)
FIRST_HALF = tuple(f"cf{k}" for k in range(872, 878))      # descriptions only
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t322_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
GAMES_LOCK = f"{WORK}/games.lock"                          # flock held while `games` runs (code r1 mid 2: one at a time)
RESULT = "task322_judge_results.json"
GAMES_JOB = "560_t322_judge_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("561_t322_judge_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"                        # as Task 313's verdict (CPUs 0-3 stay free)
NONCE_JOBS = (*t318.NONCE_JOBS, "task322_")
TRAIN_LOG = "t322_run_20261209-104835.log"                 # the training run's log (logs/): T322_BASE_VAL, descriptions
GPU_SECONDS = "work/task322/gpu_seconds"
T313_BASE_VAL = (0.016091, 0.016103, 0.016090)             # Task 313's base, epochs 6-8 (the report section 0)


def stop(msg):
    raise SystemExit(f"T322J: {msg}")


# ---------------------------------------------------------------- the name of the reference (report section 3.1)
def adopted_now(repo):
    """The adopted eval named by the project map's section 1, read with yardstick_drift.py."""
    spec = importlib.util.spec_from_file_location("yardstick_drift", repo / "tools/yardstick_drift.py")
    drift = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drift)
    priv = repo / drift.PRIVATE_MAP
    if priv.is_file():
        try:
            return drift.adopted(priv.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return drift.adopted((repo / drift.MAP).read_text(encoding="utf-8"))


def name_problems(repo, adopted=None):
    """Why this verdict may not name NEXT_REF's sets now (the machine reasons of Task 318 section 1); [] if it may."""
    bad = []
    try:
        std_frame.check_next_ref(adopted or adopted_now(repo), NR, REF, REF_PREFIX, current=std_frame.NEXT_REF_TASK318)
    except SystemExit as e:
        bad.append(f"next_ref {str(e)[:120]}")
    if (REF, REF_PREFIX, ENGINE, SETS) != (t318.FIN, t318.PREFIX, t318.ENGINE, t318.SETS) or CONFIRM_SETS != t318.CONF:
        bad.append("NEXT_REF is not Task 318's frame stage")
    if NR["nodes"] != std_frame.NODES or std_frame.NODES != 100_000:
        bad.append("the candidate's nodes")
    if ANCHORS != std_frame.ANCHORS_TASK318 or list(ANCHORS) != list(ROUTINE):
        bad.append("the yardsticks' nodes (std_frame.ANCHORS_TASK318)")
    if NR.get("frame_pins") != t318.CODE.format(stage="frame"):
        bad.append("frame_pins is not Task 318's code_frame.json")
    return bad


def check_name(repo):
    bad = name_problems(repo)
    if bad:
        stop(f"T322J_REF_UNUSABLE {bad[:5]}")


# ---------------------------------------------------------------- chunks
def picks(data):
    """Task 318's picks (checked against the sha256 it wrote with them); the routine two must be NEXT_REF's anchors."""
    p = data / t318.PICKS
    rec = p.with_name(p.name + ".sha256")
    if not p.exists() or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t318.sha_file(p):
        stop("T322J_REF_UNUSABLE Task 318's picks.json is missing or not the file its ladder wrote")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or {k: got["picks"].get(k) for k in ROUTINE} != ANCHORS:
        stop(f"T322J_REF_UNUSABLE Task 318's picks {got['picks']} are not NEXT_REF's anchors {ANCHORS}")
    return got["picks"]


def ref_chunks(data):
    """The adopted eval's 192 routine chunks of Task 318's frame stage (its cf884 chunks are left out), in its order."""
    out = [(c, t) for c, t in t318.frame_chunks(picks(data))
           if any(t.name.startswith(f"{REF_PREFIX}{s}_") for s in SETS)]
    if len(out) != N_CHUNKS:
        stop(f"{len(out)} reference chunks, expected {N_CHUNKS}")
    return out


def cand_chunks(data):
    """The reference's commands with --a-eval changed, nothing else (checked); names t322_<set>_<FIN>_..."""
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        if a.count("--a-bin") != 1 or a.count("--a-eval") != 1 or \
                (a[a.index("--a-bin") + 1], a[a.index("--a-eval") + 1]) != (str(data / ENGINE),
                                                                            str(data / "eval_dirs" / REF)):
            stop(f"{t.name} is not the adopted eval on the SFNN 1536 build")
        b = list(a)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / FIN)
        if not t.name.startswith(REF_PREFIX) or t.name.count(REF) != 1:
            stop(f"{t.name} is not a {REF_PREFIX} name with the adopted eval's name once")
        name = PREFIX + t.name[len(REF_PREFIX):].replace(REF, FIN)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or len(a) != len(b):
            stop(f"{name}: more than --a-eval differs")
        out.append((b, t.with_name(name)))
    names = [t.name for _, t in out]
    if len(set(names)) != N_CHUNKS:
        stop("the candidate's chunk names are not unique")
    return out


CHUNK_KEY = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")


def opening_keys(names):
    """Each pair's opening: (chunk seed, pair in chunk). The two yardsticks' chunks of a set use the same eight seeds, so
    every opening has exactly two pairs, one per yardstick (checked). The bootstrap draws openings."""
    keys = []
    for n in names:
        m = CHUNK_KEY.search(n)
        if not m:
            stop(f"{n}: no chunk seed in the name")
        keys += [(int(m[2]), j) for j in range(GAMES // 2)]
    pos = {}
    for i, k in enumerate(keys):
        pos.setdefault(k, []).append(i)
    if any(len(v) != 2 or {anchor_of(names[v[0] // (GAMES // 2)]), anchor_of(names[v[1] // (GAMES // 2)])} != set(ROUTINE)
           for v in pos.values()):
        stop("an opening is not played once against each yardstick")
    return [pos[k] for k in sorted(pos)]


def anchor_of(name):
    hits = [y for y in ROUTINE if f"_{y}{ANCHORS[y]}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one routine anchor")
    return hits[0]


def set_of(name):
    m = re.search(r"_(cf\d+)_", name)
    if not m or m[1] not in SETS:
        stop(f"{name}: not one of the twelve sets")
    return m[1]


headers_problem = t313cf.headers_problem                   # the chunk's and its fills' headers are its command


# ---------------------------------------------------------------- the adopted side (Task 318's games)
def fill_problems(t, records):
    """The fills of chunk t against their records. No name in the message: a fill's number tells where the SPRT
    stopped."""
    bad = []
    for f in t.parent.glob(f"{t.stem}_fill*.tsv"):
        r = records / (f.name + ".sha256")
        if not r.exists() or r.read_text(encoding="utf-8").strip() != t318.sha_file(f):
            bad.append("a fill of Task 318 is not as it recorded")
    for r in records.glob(f"{t.stem}_fill*.tsv.sha256"):
        if not (t.parent / r.name[:-len(".sha256")]).is_file():
            bad.append("a fill Task 318 recorded is missing")
    return bad


def pin_problems(repo, data):
    """The frame files now against Task 318's frame-stage fingerprints (code_frame.json, its non-code keys) and
    frame_pins_extra (the wide build)."""
    bad = []
    p = data / NR["frame_pins"]
    if not p.is_file():
        return [f"frame pins {NR['frame_pins']} missing"]
    old = json.loads(p.read_text(encoding="utf-8"))["files"]
    want = {k: v for k, v in old.items() if not k.endswith(".py")}
    if not want:
        return [f"frame pins {NR['frame_pins']} hold no frame file"]
    want.update(NR.get("frame_pins_extra") or {})
    for k, h in want.items():
        if k == "stamp":
            got = t318.fin_stamp(data)
        else:
            f = repo / k if k == "target/release/binbo-shogi" else (Path(k) if os.path.isabs(k) else data / k)
            got = t318.sha_file(f) if f.is_file() else None
        if got != h:
            bad.append(f"frame file {k}")
    return bad


def ref_problems(repo, data, reading=False):
    """Why Task 318's games cannot be named as the adopted side now; [] if they can (report section 3.1). `reading`
    (decide, after the games): the frame files here are not checked (the games are played by the Xeon's files, checked
    by the pins and check_frame_xeon at every job's start and end, and the TSV headers are checked)."""
    bad = []
    rc = data / "work/queue/xeon/done" / (REF_JOB + ".rc")
    if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
        bad.append(f"{REF_JOB} did not end with 0")
    records = data / t318.DONE_SHA
    for c, t in ref_chunks(data):
        rec = records / (t.name + ".sha256")
        if not t106.complete(t) or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t318.sha_file(t):
            bad.append(f"chunk {t.name}")
        elif headers_problem(c, t, ENGINE, f"eval_dirs/{REF}"):
            bad.append(f"header {t.name}")
        bad += fill_problems(t, records)
        if not bad:
            try:                                                  # a fill lost with its record (rows counted, no score)
                if len(t318.frame_stack(c, t)) != GAMES:
                    bad.append("a reference chunk does not stack to its 100 games")
            except SystemExit:
                bad.append("a reference chunk does not stack to its 100 games")
    bad = list(dict.fromkeys(bad))                                # a repeated line would count the fills
    if reading:
        return bad
    return bad + pin_problems(repo, data)


# ---------------------------------------------------------------- fresh sets
def my_ranges():
    return sorted((s, s + GAMES // 2) for d in (SETS, CONFIRM_SETS) for ss in d.values() for s in ss)


def fresh_problems(names):
    """Names (here and on the Xeon: .tsv, .part, .bad-..., fills) of TSVs other than t318_ / t322_ that draw an opening
    of cf872 .. cf884 (a chunk with seed s and n games draws s .. s + n/2 - 1). Chunk names only (no fill number)."""
    mine = my_ranges()
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    other = []
    for name in names:
        m = t313cf.SEED_TSV.search(name)
        if m and not name.startswith((REF_PREFIX, PREFIX)) and overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(re.sub(r"(_fill\d+)?\.tsv.*$", "", name))
    return sorted(set(other))


def fresh_check(logs, remote_names):
    other = fresh_problems([p.name for p in logs.glob("*.tsv*")] + list(remote_names))
    if other:
        stop(f"T322J_NOT_FRESH another tool played openings of cf872 .. cf884: {other[:3]}")


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t322_judge.py")]
    files += ["experiments/alphazero/t322_judge_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def fin_stamp(data):
    p = data / FIN_STAMPS
    return json.loads(p.read_text(encoding="utf-8")).get(FIN) if p.exists() else None


def problems(repo, data, start):
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != start["engine"]:
        bad.append(f"engine {ENGINE}")
    f = data / "eval_dirs" / FIN / "nn.bin"
    if not f.is_file() or t309.sha256(f) != start["net"] or fin_stamp(data) != start["net"]:
        bad.append(f"net {FIN}")
    return bad


def check_code(repo, data):
    f = data / START
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, start)
    if bad:
        stop(f"T322J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T322J_NOT_SEALED add {PREFIX} to {t318.SEALED_PREFIXES} before any game")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T322J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


def frame_checks(chunks, xeon=True):
    """The frame (t257), the pins (COCO, micro, the SFNN build, the adopted net = its stamp; here and on the Xeon) and
    the option files the engines would read."""
    t257.check_frame()
    if xeon:
        t257.check_frame_xeon()
    t318.check_pins(xeon)
    t318.check_option_files(chunks, xeon)


def preflight(repo, data, xeon=True):
    """Every check `start` and `games` make before any game, without writing anything (report section 3.1)."""
    logs = std_frame.paths()[2]
    check_name(repo)
    bad = ref_problems(repo, data)
    if bad:
        stop(f"T322J_REF_UNUSABLE {bad[:5]}")
    chunks = cand_chunks(data)
    frame_checks(chunks, xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


def mark_start(repo, data):
    """Once: the commit, the watched files, the engine and the net (each the recorded one), the reference's checks."""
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
    net = t309.sha256(data / "eval_dirs" / FIN / "nn.bin")
    if not fin_stamp(data) or net != fin_stamp(data):
        stop(f"{FIN}'s nn.bin is not the exported one")
    preflight(repo, data)
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T322J_START_HEAD {check_code(repo, data)['head']} chunks={N_CHUNKS} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task322_judge(?:_fill\d+)?)_([0-9a-f]{12})")


def stale_own_locks(listing, done):
    """The owner files of this task in the Xeon's jobs/.busy whose run has its DONE_<nonce> (`done`: the set of
    (tag, nonce) with a DONE file): those runs ended, and only the dead local side kept the lock."""
    out = []
    for line in listing.split():
        m = OWNER.fullmatch(line.strip())
        if m and (m[1], m[2]) in done:
            out.append((line.strip(), m[1]))
    return out


def return_stale_locks():
    """A stale lock (Task 318's resume after an interrupted run left one): t250.remote_run frees its lock itself;
    only a local side that died keeps it. Return a lock of this task whose remote run wrote its DONE_<nonce>."""
    R = xeon_frame.REMOTE
    r = xeon_frame.ssh(f"ls -1 {R}/jobs/.busy 2>/dev/null; true", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T322J_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if m and xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T322J_LOCK_RETURNED {tag}", flush=True)


def xeon(mine, job, start):
    """One engine (the SFNN build) and one net (this task's): copied to the same relative path on the Xeon, checked to
    answer one clean readyok first, then one remote job (Task 250's lock); the frame checked before and after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T322J_JOB_ALREADY_DONE {job}", flush=True)
        return
    frame_checks(mine)
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{FIN}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{FIN}/nn.bin | cut -c1-64; echo ===; "
                       f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{FIN}\\nsetoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\n"
                       f"isready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; echo \"=== rc=$?\"",
                       check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T322J_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T322J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, FIN, mine, PARALLEL, job)
    except BaseException:
        t318.after_games(mine)                           # finished chunks were imported: their frame is checked too
        raise
    t318.after_games(mine)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T322J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T322J_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T322J_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"(t3(?:22|18)_cf8\d\d_\S+?_n100)")


def stop_line(e):
    """The one line a person may read after a stop: a fixed code and the chunk's name only, no number from the text
    (a game index or a fill's number tells where the SPRT stopped)."""
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    """A fill's number is where the SPRT stopped a chunk (it tells the score): STOP lines carry the chunk only."""
    return re.sub(r"_fill\d+", "_fill###", str(text))


def check_used_sha(data, tsvs, records=None):
    """Every file the reading uses has the sha256 recorded when the games job first saw it."""
    for t in tsvs:
        rec = (records or data / DONE_SHA) / (t.name + ".sha256")
        if not rec.exists() or rec.read_text(encoding="utf-8").strip() != t318.sha_file(t):
            stop(f"T322J_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


def own_tsvs(logs):
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
    """Each finished TSV's sha256 is recorded when first seen; another one later stops."""
    d = data / DONE_SHA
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
        stop(f"T322J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def cand_rows(c, t):
    """A candidate chunk with its fills: all 100 games, no fault game, headers = the commands."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T322J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T322J_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}"):
        stop(f"T322J_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def hold_games_lock(data):
    """Code r1 mid 2: `games` runs once at a time on this machine (an flock, freed by the kernel when the process dies),
    so return_stale_locks never returns the lock of a live `games` whose remote run has just written its DONE."""
    import fcntl
    p = data / GAMES_LOCK
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T322J_TWICE another `games` of this task runs on this machine")
    return fd


def games():
    """The 192 chunks in one job, then up to FILL_ROUNDS rounds of fills, then the mark GAMES_DONE. Run again after a
    stop: finished files are kept."""
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    held = hold_games_lock(data)   # noqa: F841 (kept open until the process ends)
    out = data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            chunks = preflight(repo, data)
            check_done_sha(data, own_tsvs(logs))
            xeon(chunks, "task322_judge", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T322J_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T322J_FAULT {t.name}: {t318.error_games(rows)} error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}"):
                    stop(f"T322J_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T322J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T322J_FILL_LEFT after {FILL_ROUNDS} rounds; stopped")
                xeon(fills, f"task322_judge_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(cand_rows(c, t)) != GAMES:
                    stop(f"T322J_SHORT {t.name}")
            return_stale_locks()
            check_code(repo, data)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)     # the detail (sealed: not the line read after a stop)
            print(stop_line(e), file=f)                           # the last line: the one read after a stop
        stop(f"T322J_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T322J_JOB_DONE task322_judge", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T322J_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3.1)
def verdict(lo, hi):
    """STRONGER if the lower end is above 0, WEAKER if the upper end is below 0, else NOT_SHOWN (an end within EPS_ELO
    of 0 counts as 0: the NOT_SHOWN side)."""
    return "STRONGER" if lo > EPS_ELO else ("WEAKER" if hi < -EPS_ELO else "NOT_SHOWN")


def compare_openings(a, b, names, seed):
    """t260.compare with the opening as the bootstrap unit: each draw takes the openings with replacement and both
    yardsticks' pairs of each, so the yardsticks weigh half each in every draw and their shared openings stay together.
    The point estimate is t260's (all pairs)."""
    groups = np.array(opening_keys(names))                  # (openings, 2) pair positions
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    d, db = t260.delta(a, b, idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(a), dropped=0, openings=len(groups), unit="opening")


def pair_scores(stacks):
    return np.array([p for rows in stacks for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])


def slice_idx(names, keep):
    per = GAMES // 2
    return np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if keep(n)])


def judge(a, b, names):
    """The verdict and the descriptions from pair scores in chunk order (50 pairs a chunk)."""
    main = compare_openings(a, b, names, BOOT_SEED)
    lo, hi = main["ci"]
    se = (hi - lo) / (2 * 1.96)
    res = dict(task=TAG, candidate=FIN, ref=REF, sets=list(SETS), anchors=ANCHORS, **main, verdict=verdict(lo, hi))
    res["with_training_noise"] = dict(se=se, sigma=SIGMA, range=[main["delta"] - 1.96 * (se * se + SIGMA ** 2) ** 0.5,
                                                                 main["delta"] + 1.96 * (se * se + SIGMA ** 2) ** 0.5],
                                      note="a description: one seed on each side (sharing the base's weights), sigma "
                                           "from HalfKP 512 (not measured for SFNN 1536)")
    elo = t257.g.t240.elo
    res["per_anchor"] = {}
    for k, y in enumerate(ROUTINE):
        idx = slice_idx(names, lambda n, y=y: anchor_of(n) == y)
        r = t260.compare(a[idx], b[idx], BOOT_SEED + 1 + k)
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        r["score"] = {"candidate": float(np.mean(a[idx])), "ref": float(np.mean(b[idx]))}
        res["per_anchor"][y] = r
    res["halves"], res["halves_seeds"] = {}, [BOOT_SEED + 3, BOOT_SEED + 4]   # stats r1 low 1: described
    for k, (label, first) in enumerate((("cf872-cf877", True), ("cf878-cf883", False))):
        keep = lambda n, first=first: (set_of(n) in FIRST_HALF) == first  # noqa: E731
        idx = slice_idx(names, keep)
        res["halves"][label] = compare_openings(a[idx], b[idx], [n for n in names if keep(n)], BOOT_SEED + 3 + k)
    return res


def training_description(data, logs):
    """The base's validation loss beside Task 313's and Delta per GPU hour (descriptions, no line)."""
    out = {}
    try:
        line = [x for x in (logs / TRAIN_LOG).read_text(encoding="utf-8").splitlines() if x.startswith("T322_BASE_VAL ")]
        out["base_val"] = [float(v) for v in re.findall(r"[\d.]+", line[-1].split(" ", 1)[1])]
    except (OSError, IndexError, ValueError):
        out["base_val"] = None
    out["t313_base_val_e6_e8"] = list(T313_BASE_VAL)
    try:
        out["gpu_hours"] = sum(int(x.split()[0]) for x in (data / GPU_SECONDS).read_text(encoding="utf-8").splitlines()
                               if x.strip()) / 3600
    except (OSError, ValueError, IndexError):
        out["gpu_hours"] = None
    return out


def load_pairs(repo, data):
    bad = ref_problems(repo, data, reading=True)
    if bad:
        stop(f"T322J_REF_UNUSABLE {bad[:5]}")
    cand, ref = cand_chunks(data), ref_chunks(data)
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        stop(f"T322J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for (c, t), (d, u) in zip(cand, ref):
        if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}") or headers_problem(d, u, ENGINE, f"eval_dirs/{REF}"):
            stop(f"T322J_HEADER {t.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand for p in (t, *t.parent.glob(f"{t.stem}_fill*.tsv"))])
    sa = [cand_rows(c, t) for c, t in cand]
    sb = [t318.frame_stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != GAMES]
    if short:
        stop(f"T322J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
    key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows]  # noqa: E731
    for (_, t), x, y in zip(cand, sa, sb):
        if key(x) != key(y):
            stop(f"{t.name} and the reference's chunk do not play the same openings")
    a, b = pair_scores(sa), pair_scores(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        stop(f"{len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    return a, b, [t.name for _, t in cand]


def decide():
    """Once (results file written with os.link; an O_EXCL lock stops two at once). Only a fixed line goes out."""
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
        check_name(repo)
        if not (data / GAMES_DONE).exists():
            stop(f"T322J_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T322J_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        try:
            a, b, names = load_pairs(repo, data)
            res = judge(a, b, names)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T322J_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        tr = training_description(data, logs)
        tr["delta_per_gpu_hour"] = res["delta"] / tr["gpu_hours"] if tr["gpu_hours"] else None
        res.update(training=tr, start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_games="Task 318's frame stage (t318_ TSVs cf872-cf883 with its fills), not played again",
                   boot_seed=BOOT_SEED, eps_elo=EPS_ELO, at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T322J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    """A job whose .rc says 0 is not queued again, except when its mark is gone: `games` without games_done, `decide`
    without the results file (r2 stats mid 2 / code mid 3, as t313cf_confirm: after a failed post-run check the unopened
    results file is moved aside, then decide is queued again)."""
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, key):
    return (data / GAMES_DONE).exists() if key == "games" else (std_frame.paths()[2] / RESULT).exists()


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T322J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, key)):
            print(f"T322J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T322J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t322_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T322J_ENQUEUED {job}", flush=True)


def match():
    """The t322_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T322J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T322J_MATCH {'MATCH' if t318.t302.digest_lines(here) == t318.t302.digest_lines(there) else 'DIFFER'} "
          f"{t318.t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test (made-up files only)
def write_header(t, c, eval_a):
    """A fake TSV's first two lines: the harness's header for command c (as the Xeon writes it), A side eval_a."""
    data = std_frame.paths()[1]
    a = [str(x) for x in c]
    rel = lambda p: os.path.relpath(p, data)  # noqa: E731
    R = xeon_frame.REMOTE
    h0 = (f"yane-vs-yane-ex bin_a={R}/{ENGINE} eval_dir_a(cand)={R}/eval_dirs/{eval_a} "
          f"bin_b={R}/{rel(a[a.index('--b-bin') + 1])} eval_dir_b(base)={R}/{rel(a[a.index('--b-eval') + 1])} "
          f"seed={a[a.index('--seed') + 1]} max_games={a[a.index('--games') + 1]} opening_plies=6 max_plies=320 "
          f"isready_each_game=1")
    h1 = (f"yane_options=USI_OwnBook:false,Threads:1 extra_a=[] extra_b=[] go_a='go nodes 100000' "
          f"go_b='go nodes {a[a.index('--b-nodes') + 1]}'")
    lines = t.read_text(encoding="utf-8").splitlines()
    t.write_text("\n".join([h0, h1, *lines[2:]]) + "\n", encoding="utf-8")


def expect_stop(fn, word):
    try:
        fn()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"no stop with {word}")


def fake_root(d, real_data):
    """A made-up data root: Task 318's picks (the real values, written here with their sha256), the rc of its frame
    job, the frame pins of one file, the candidate's export stamp. No real record is read."""
    (d / "work/task318").mkdir(parents=True)
    p = d / t318.PICKS
    p.write_text(json.dumps(dict(picks={"coco": 112_000, "aoba": 80_000, "micro": 62_000}, flags=[])), encoding="utf-8")
    p.with_name(p.name + ".sha256").write_text(t318.sha_file(p) + "\n", encoding="utf-8")
    (d / "work/queue/xeon/done").mkdir(parents=True)
    (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("0 x\n", encoding="utf-8")
    (d / "engines").mkdir()
    (d / "engines/e").write_bytes(b"engine")
    (d / NR["frame_pins"]).write_text(json.dumps(dict(files={"engines/e": t318.sha_file(d / "engines/e"),
                                                             "experiments/x.py": "y"})), encoding="utf-8")
    (d / "work/task322").mkdir(parents=True)
    (d / FIN_STAMPS).write_text(json.dumps({FIN: "0" * 64}), encoding="utf-8")
    (d / t318.DONE_SHA).mkdir(parents=True)


def selftest_files():
    """The whole reading on made-up TSVs (t279c.fake_tsv with this frame's headers) in a made-up data root: the
    reference's checks, the candidate's rows, the opening keys, the verdict; and the stops."""
    import tempfile
    real_paths, real_extra = std_frame.paths, NR.get("frame_pins_extra")
    repo = real_paths()[0]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_root(d, real_paths()[1])
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        NR["frame_pins_extra"] = {}
        try:
            ref, cand = ref_chunks(d), cand_chunks(d)
            assert all(t.parent == d for _, t in ref + cand)
            for (c, t), (e, u) in zip(ref, cand):
                s = int(c[c.index("--seed") + 1])
                t279c.fake_tsv(t, s, GAMES)
                write_header(t, c, REF)
                (d / t318.DONE_SHA / (t.name + ".sha256")).write_text(t318.sha_file(t) + "\n", encoding="utf-8")
                t279c.fake_tsv(u, s, GAMES)
                write_header(u, e, FIN)
            assert ref_problems(repo, d, reading=True) == [] and ref_problems(repo, d) == []
            check_done_sha(d, own_tsvs(d))
            a, b, names = load_pairs(repo, d)
            assert len(a) == N_PAIRS and np.allclose(a, b)        # the same fake games on both sides
            assert judge(a, b, names)["verdict"] == "NOT_SHOWN"
            # one candidate chunk with an SPRT stop and its fill: stacks to 100 (the reading reads the fill too)
            (c0, t0), (e0, u0) = ref[0], cand[0]
            s0 = int(e0[e0.index("--seed") + 1])
            t279c.fake_tsv(u0, s0, GAMES, stop_at=37)
            write_header(u0, e0, FIN)
            (f0c, f0t), = t279c.fills_needed([(e0, u0)])
            t279c.fake_tsv(f0t, s0, 64, k0=36)
            write_header(f0t, f0c, FIN)
            assert len(cand_rows(e0, u0)) == GAMES
            expect_stop(lambda: check_used_sha(d, [u0]), "T322J_TSV_CHANGED")   # changed after the games job saw it
            # a reference chunk changed after Task 318 recorded it: the adopted side is not usable
            t0.write_text(t0.read_text(encoding="utf-8") + "x\n", encoding="utf-8")
            assert any(x.startswith("chunk ") for x in ref_problems(repo, d, reading=True))
            expect_stop(lambda: load_pairs(repo, d), "T322J_REF_UNUSABLE")
            t279c.fake_tsv(t0, int(c0[c0.index("--seed") + 1]), GAMES)
            write_header(t0, c0, REF)
            assert ref_problems(repo, d, reading=True) == []
            # a reference chunk whose header names another A side eval (the candidate's)
            write_header(t0, c0, FIN)
            (d / t318.DONE_SHA / (t0.name + ".sha256")).write_text(t318.sha_file(t0) + "\n", encoding="utf-8")
            assert any(x.startswith("header ") for x in ref_problems(repo, d, reading=True))
            write_header(t0, c0, REF)
            (d / t318.DONE_SHA / (t0.name + ".sha256")).write_text(t318.sha_file(t0) + "\n", encoding="utf-8")
            # a reference fill without its record, and a recorded fill gone
            fr = t0.with_name(f"{t0.stem}_fill064.tsv")
            fr.write_text("x\n", encoding="utf-8")
            assert "a fill of Task 318 is not as it recorded" in ref_problems(repo, d, reading=True)
            fr.unlink()
            (d / t318.DONE_SHA / (fr.name + ".sha256")).write_text("0\n", encoding="utf-8")
            assert "a fill Task 318 recorded is missing" in ref_problems(repo, d, reading=True)
            (d / t318.DONE_SHA / (fr.name + ".sha256")).unlink()
            # Task 318's job did not end with 0
            (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("1 x\n", encoding="utf-8")
            assert f"{REF_JOB} did not end with 0" in ref_problems(repo, d, reading=True)
            (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("0 x\n", encoding="utf-8")
            # the frame pins: a pinned file changed, an extra pin, no pins
            assert pin_problems(repo, d) == []
            (d / "engines/e").write_bytes(b"rebuilt")
            assert pin_problems(repo, d) == ["frame file engines/e"] and ref_problems(repo, d, reading=True) == []
            (d / "engines/e").write_bytes(b"engine")
            NR["frame_pins_extra"] = {"engines/w": "0" * 64}
            assert pin_problems(repo, d) == ["frame file engines/w"]
            NR["frame_pins_extra"] = {}
            (d / NR["frame_pins"]).write_text(json.dumps(dict(files={"experiments/x.py": "y"})), encoding="utf-8")
            assert pin_problems(repo, d)[0].endswith("hold no frame file")
            # picks that are not NEXT_REF's anchors stop
            p = d / t318.PICKS
            p.write_text(json.dumps(dict(picks={"coco": 80_000, "aoba": 80_000, "micro": 62_000}, flags=[])))
            expect_stop(lambda: picks(d), "T322J_REF_UNUSABLE")
            p.with_name(p.name + ".sha256").write_text(t318.sha_file(p) + "\n", encoding="utf-8")
            expect_stop(lambda: picks(d), "T322J_REF_UNUSABLE")
        finally:
            std_frame.paths = real_paths
            NR["frame_pins_extra"] = real_extra


def selftest():
    """The bootstrap runs at 1,000 draws here (the rule's 10,000 is only in decide). No real t318_ / t322_ record is
    read: the commands are built from the names, the reading runs on made-up files in a made-up data root."""
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_CHUNKS == 192 and N_PAIRS == 9600 and set(SETS) == {f"cf{k}" for k in range(872, 884)}
    assert ANCHORS == {"coco": 112_000, "aoba": 80_000} and REF == "task313_fin_dk15b-full-sfnn1536-e8"
    assert REF_PREFIX == "t318_" and set(CONFIRM_SETS) == {"cf884"} and BOOT_SEED == 32203322
    assert ENGINE == "engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" and ENGINE_SHA.startswith("1a66797f")
    assert "task322_" in NONCE_JOBS and "task318_" in NONCE_JOBS and "task313_" in NONCE_JOBS
    assert PIN.startswith("taskset -c 12-15 ") and REF_JOB == "553_t318_frame.sh"
    # the name: NEXT_REF read, the adopted eval named; another adopted eval, an old reference dict stop
    assert name_problems(repo, REF) == []
    assert name_problems(repo, "task299_fin_dl15b-k175-x8-e8-fx")[0].startswith("next_ref STD_FRAME_NEXT_REF_STALE")
    assert adopted_now(repo) == REF, "the project map's adopted eval is not NEXT_REF's (the verdict may not name it)"
    expect_stop(lambda: std_frame.check_next_ref(REF, std_frame.NEXT_REF_TASK302, REF, REF_PREFIX, current=std_frame.NEXT_REF_TASK318), "STALE")
    # the commands and names (built from the names only; nothing read)
    import tempfile
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_root(d, data)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        try:
            ref, cand = ref_chunks(d), cand_chunks(d)
        finally:
            std_frame.paths = real_paths
    for (c, t), (e, u) in zip(ref, cand):
        a, b = [str(x) for x in c], [str(x) for x in e]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], t.name
        assert b[b.index("--a-bin") + 1] == str(d / ENGINE) and b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / FIN)
        assert a[-2:] == ["--isready-each-game", "1"] and a[a.index("--a-nodes") + 1] == str(std_frame.NODES)
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)])
        assert u.name.startswith(PREFIX) and FIN in u.name and REF not in u.name and u.name[len(PREFIX):] == \
            t.name[len(REF_PREFIX):].replace(REF, FIN)
        assert t.name.startswith(REF_PREFIX) and set_of(t.name) in SETS
    assert sum(anchor_of(t.name) == "coco" for _, t in cand) == N_CHUNKS // 2
    assert sum(set_of(t.name) in FIRST_HALF for _, t in cand) == N_CHUNKS // 2
    # the verdict rule on made-up numbers
    assert verdict(0.5, 9) == "STRONGER" and verdict(-9, -0.5) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    assert verdict(1e-10, 5) == "NOT_SHOWN" and verdict(-5, -1e-10) == "NOT_SHOWN"
    rng = np.random.default_rng(1)
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    a = np.clip(b + 0.1, 0, 1)
    names = [t.name for _, t in cand]
    r = judge(a, b, names)
    assert r["verdict"] == "STRONGER" and r["pairs"] == N_PAIRS and set(r["per_anchor"]) == set(ROUTINE)
    assert judge(b, b, names)["verdict"] == "NOT_SHOWN" and judge(b, a, names)["verdict"] == "WEAKER"
    assert set(r["halves"]) == {"cf872-cf877", "cf878-cf883"} and all(h["openings"] == 2400 for h in r["halves"].values())
    co = np.array([anchor_of(names[i // 50]) == "coco" for i in range(N_PAIRS)])
    rt = judge(np.where(co, np.clip(b + 0.1, 0, 1), b), b, names)["per_anchor"]
    assert rt["coco"]["delta"] > 10 and rt["aoba"]["delta"] == 0.0
    assert abs(rt["coco"]["score"]["ref"] - float(np.mean(b[co]))) < 1e-12
    w = r["with_training_noise"]["range"]
    assert w[0] < r["ci"][0] and w[1] > r["ci"][1]
    assert pair_scores([[{"score": 1.0}, {"score": 0.0}], [{"score": 0.5}, {"score": 0.5}]]).tolist() == [0.5, 0.5]
    g = opening_keys(names)
    assert len(g) == N_PAIRS // 2 and all(anchor_of(names[i // 50]) != anchor_of(names[j // 50]) for i, j in g)
    r2 = compare_openings(a, b, names, 5)
    assert r2["openings"] == N_PAIRS // 2 and abs(r2["delta"] - t260.compare(a, b, 5)["delta"]) < 1e-9
    base = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS // 2)
    bb, aa = np.zeros(N_PAIRS), np.zeros(N_PAIRS)
    for k, (i, j) in enumerate(g):
        aa[i] = aa[j] = base[k]
        bb[i] = bb[j] = 0.5
    assert np.diff(compare_openings(aa, bb, names, 7)["ci"])[0] > 1.2 * np.diff(t260.compare(aa, bb, 7)["ci"])[0]
    # fresh sets: another tool's name drawing cf872 .. cf884 stops; t318_ / t322_ and other ranges do not
    assert fresh_problems(["t318_cf872_x_coco112000_c00_seed20872000_n100.tsv",
                           "t322_cf883_x_aoba80000_c07_seed20883700_n100_fill064.tsv",
                           "t316_cf870_x_aoba56000_c00_seed20870000_n100.tsv",
                           "t318_ladder_x_coco80000_c00_seed20884800_n26.tsv"]) == []
    assert fresh_problems(["zz_cf9_x_c00_seed20872049_n100.tsv.part"]) == ["zz_cf9_x_c00_seed20872049_n100"]
    assert fresh_problems(["zz_x_seed20884690_n120_fill010.tsv.bad-1"]) == ["zz_x_seed20884690_n120"]
    assert fresh_problems(["zz_x_seed20871990_n20.tsv"]) == [] and fresh_problems(["zz_x_seed20871990_n22.tsv"])
    # the stale lock: only this task's owner files whose run wrote its DONE
    ls = "owner_task322_judge_0123456789ab\nowner_task322_judge_fill2_aaaaaaaaaaaa\nowner_task318_frame_0123456789ab\n"
    assert stale_own_locks(ls, {("task322_judge", "0123456789ab")}) == [("owner_task322_judge_0123456789ab", "task322_judge")]
    assert stale_own_locks(ls, set()) == [] and stale_own_locks(ls, {("task318_frame", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task322_judge_fill2", "aaaaaaaaaaaa")}) == [
        ("owner_task322_judge_fill2_aaaaaaaaaaaa", "task322_judge_fill2")]
    # STOP lines hide a fill's number
    assert hide_fill("t322_cf872_x_coco112000_c00_seed1_n100_fill064.tsv") == "t322_cf872_x_coco112000_c00_seed1_n100_fill###.tsv"
    e_ = SystemExit("T322J: T322J_FAULT t322_cf872_task322_fin_x_coco112000_c03_seed20872300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == "STOP SystemExit T322J_FAULT t322_cf872_task322_fin_x_coco112000_c03_seed20872300_n100"
    assert stop_line(ValueError("rows 0..63 of t318_cf880_z_aoba80000_c01_seed1_n100_fill064.tsv")) == \
        "STOP ValueError ? t318_cf880_z_aoba80000_c01_seed1_n100"
    assert stop_line(SystemExit("T318_PINS_AFTER x")).startswith("STOP SystemExit T318_PINS_AFTER")
    assert stop_line(SystemExit("T318_OPTION_FILES_AFTER x")).startswith("STOP SystemExit T318_OPTION_FILES_AFTER")
    assert r["halves_seeds"] == [32203325, 32203326]
    with tempfile.TemporaryDirectory() as d:                     # code r1 mid 2: a second `games` stops at once
        held = hold_games_lock(Path(d))
        expect_stop(lambda: hold_games_lock(Path(d)), "T322J_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d)))                        # freed: the next one runs
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    assert already_done("decide", "0 x", True) and not already_done("decide", "0 x", False)
    assert not already_done("games", "1 x", True) and not already_done("decide", "1 x", True)
    with tempfile.TemporaryDirectory() as d:                     # r2: decide is queued again once its results file is gone
        d = Path(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        try:
            q = d / "work/queue/xeon"
            for sub in ("pending", "running", "done"):
                (q / sub).mkdir(parents=True)
            name = JOBS["decide"][0]
            (q / "done" / name).write_text("x", encoding="utf-8")
            (q / "done" / (name + ".rc")).write_text("0 x\n", encoding="utf-8")
            (d / RESULT).write_text("{}", encoding="utf-8")
            enqueue(d, "decide")
            assert not (q / "pending" / name).exists()
            (d / RESULT).unlink()
            enqueue(d, "decide")
            assert (q / "pending" / name).exists() and list((q / "done").glob(name + ".rc.failed-*"))
        finally:
            std_frame.paths = real_paths
    selftest_files()
    print(f"T322J_SELFTEST ok chunks={len(cand)} pairs={N_PAIRS}", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    repo, data, *_ = std_frame.paths()
    if cmd == "selftest":
        selftest()
    elif cmd == "start":
        mark_start(repo, data)
    elif cmd == "preflight":
        preflight(repo, data, xeon="--local" not in sys.argv)
        print("T322J_PREFLIGHT ok", flush=True)
    elif cmd == "games":
        games()
    elif cmd == "decide":
        decide()
    elif cmd == "enqueue" and len(sys.argv) == 3 and sys.argv[2] in JOBS:
        enqueue(data, sys.argv[2])
    elif cmd == "match":
        match()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
