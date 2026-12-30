#!/usr/bin/env python3
"""Task 323 section 3.2 (reports/task323_nofinish1536.md): the confirmation before adoption of
task313_base_dk15b-full-sfnn1536-e8 (the adopted eval's base without its finish; section 3.1 said STRONGER) against
the adopted eval task313_fin_dk15b-full-sfnn1536-e8, on the set Task 318 played for it (std_frame.NEXT_REF_TASK318["confirm"]:
cf884 = spaced_set(20884000)) against three yardsticks (NEXT_REF["confirm_anchors"]: COCO @112k, AobaNNUE @80k,
micro @62k), 100k nodes, the SFNN 1536 build, default hash, --isready-each-game 1: 24 chunks x 100 games, 1,200
opening pairs (800 on the routine two, 400 on micro).

The rule (section 3.2, reports/task302_recalibrate.md section 10 "A", fixed): ADOPT_CANDIDATE if the point estimate
of the difference (this eval - the adopted eval) is > 0 both on the routine two pooled (800 pairs) and on micro alone
(400 pairs); NOT_CONFIRMED otherwise. Once: only the first confirmation against the adopted eval names cf884 (Task 318
section 1; Task 322 pre-registered one but never played it); it is not played again. The intervals (seed 32303884)
are descriptions.

A copy of Task 313's reviewed confirmation tool (t313cf_confirm.py, run 12/6) with:
  - the reference: std_frame.NEXT_REF_TASK318 (checked by std_frame.check_next_ref against the adopted eval of the project
    map's section 1) instead of NEXT_REF_TASK302; the adopted side's games are Task 318's frame stage on cf884 (t318_
    TSVs with their fills, work/task318/done_sha/, picks.json, job 553), read as they are, never played again.
    Task 318's results file (logs/task318_results.json) and its sealed output are never read.
  - the yardsticks: COCO, AobaNNUE (ROUTINE) and micro; the pins (t318.check_pins: COCO, micro, the SFNN build, the
    adopted net = its export stamp; here and on the Xeon) and the option files the engines read
    (t318.check_option_files: COCO's and micro's pinned eval_options.txt only), before and after every Xeon job
    (t318.after_games), as Tasks 322 and 323's verdict tools.
  - the candidate's commands: the reference's with --a-eval changed, nothing else (both sides on the same SFNN 1536
    build, NEXT_REF["engine"]); names t323cf_<set>_<CAND>_... .
  - the frame pins held here (FRAME_PINS = Task 318's code_frame.json, its non-code keys; FRAME_PINS_EXTRA = the wide
    build), as t323_judge (NEXT_REF's frame_pins keys were removed on 12/10).
  - the fresh check: no TSV here or on the Xeon (.tsv, .part, .bad-..., fills) but t318_ and t323cf_ draws an opening
    of cf884.
  - Task 322's stale-lock return (T323CF_LOCK_RETURNED) and one `games` at a time (an flock, T323CF_TWICE).

Sealed (as t313cf_confirm): the monitor page hides t323cf_ TSVs (sealed_prefixes.txt; t318_ must stay there too), the
games job's whole output goes to work/task323/confirm/games.txt, the queue log gets fixed marks only
(T323CF_JOB_DONE task323_confirm, T323CF_GAMES_DONE, or T323CF_GAMES_STOPPED); decide writes
logs/task323_confirm_results.json and prints only T323CF_RESULT written (or T323CF_READ_STOPPED, detail sealed).

Resuming: `games` may be queued again after a stop or a fault; pre_import takes the finished chunks and
fills, a .part is played again from its start; the run goes on only when the watched code, the engine and the net
have the sha256 of the first `start` (work/task323/confirm/start_code.json); otherwise T323CF_CHANGED. Each finished
t323cf_ TSV's sha256 is recorded when first seen; a later start that finds another stops (T323CF_TSV_CHANGED).

    python t323cf_confirm.py selftest   names, commands, the checks and the rule on made-up files (no real record read)
    python t323cf_confirm.py start      once: the watched code, the engine and the net (needs everything committed)
    python t323cf_confirm.py games      the Xeon: the 24 chunks, then the fills (a queue job)
    python t323cf_confirm.py decide     once: the verdict (logs/task323_confirm_results.json)
    python t323cf_confirm.py enqueue games|decide
    python t323cf_confirm.py preflight  the name, the reference's records, the frame, the fresh set, here and on the Xeon
    python t323cf_confirm.py match      MATCH / DIFFER of the t323cf_ TSVs here and on the Xeon (no names, no counts)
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
import t260_time2x as t260  # noqa: E402  (compare: the paired bootstrap, BOOT 10,000)
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: rows_of, stack, fills_needed; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, imported_files, not_head, sha256; never modified)
import t313cf_confirm as t313cf  # noqa: E402  (headers_problem, SEED_TSV, rule; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds; never modified)
import t318_recalibrate as t318  # noqa: E402  (the adopted side's chunks, picks, records, pins; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task323_confirm"
WORK = "work/task323/confirm"
PREFIX = "t323cf_"
CAND = "task313_base_dk15b-full-sfnn1536-e8"               # the adopted eval's base, not finished (nnue_final.pt)
CAND_STAMPS = "work/task323/exports.json"                  # Task 323's export record (export + gate, 12/10)
CAND_SHA = "26e979e2c3d38823875325118ec5c12d053729320317a5d812b308fe17f4cda4"
NR = std_frame.NEXT_REF_TASK318                            # Task 318's frame stage, the adopted eval's games
REF = NR["ref"]                                            # task313_fin_dk15b-full-sfnn1536-e8, the adopted eval
REF_PREFIX = NR["prefix"]                                  # t318_
ENGINE = NR["engine"]                                      # engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2
ENGINE_SHA = t318.ENGINE_SHA                               # 1a66797f... (820940e, unmodified, Task 309)
SETS = NR["confirm"]                                       # cf884 only
ANCHORS = NR["confirm_anchors"]                            # coco 112k, aoba 80k, micro 62k
ROUTINE = ("coco", "aoba")
ALL3 = ("coco", "aoba", "micro")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 24
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 1,200
PER_ANCHOR = N_PAIRS // len(ANCHORS)                       # 400
BOOT_SEED = 32303884                                       # report section 3.2
VERDICTS = ("ADOPT_CANDIDATE", "NOT_CONFIRMED")
PARALLEL = 19                                              # as Tasks 309, 313-323
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop
REF_JOB = t318.JOBS["frame"]                               # 553_t318_frame.sh (the adopted side's games)
FRAME_PINS = "work/task318/code_frame.json"                # Task 318's frame-stage fingerprints (as t323_judge)
FRAME_PINS_EXTRA = {"engines/yaneuraou_wide/wide-avx2":    # checked by t257.check_frame but not in the record
                    "d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942"}
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t323cf_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
GAMES_LOCK = f"{WORK}/games.lock"                          # flock held while `games` runs (one at a time)
RESULT = "task323_confirm_results.json"
GAMES_JOB = "574_t323cf_confirm_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("575_t323cf_confirm_decide.sh", ("decide",))}
PIN = "taskset -c 4-11 nice -n 19"                         # CPUs 0-3 free, 12-15 the GPU trainer, 16-27 another task
NONCE_JOBS = (*t318.NONCE_JOBS, "task322_", "task323_")   # task323_confirm* are nonce jobs (as task323_judge*)


def stop(msg):
    raise SystemExit(f"T323CF: {msg}")


# ---------------------------------------------------------------- the name of the reference (report section 3.2)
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
    """Why this confirmation may not name cf884 now (Task 318 section 1's machine reasons: the adopted eval changed,
    the yardsticks' nodes differ; the frame pins and the records are checked by ref_problems); [] if it may."""
    bad = []
    try:
        std_frame.check_next_ref(adopted or adopted_now(repo), NR, REF, REF_PREFIX, current=std_frame.NEXT_REF_TASK318)
    except SystemExit as e:
        bad.append(f"next_ref {str(e)[:120]}")
    if (REF, REF_PREFIX, ENGINE) != (t318.FIN, t318.PREFIX, t318.ENGINE) or SETS != t318.CONF:
        bad.append("NEXT_REF is not Task 318's frame stage")
    if NR["nodes"] != std_frame.NODES or std_frame.NODES != 100_000:
        bad.append("the candidate's nodes")
    if ANCHORS != {**std_frame.ANCHORS_TASK318, **std_frame.CONFIRM_ANCHORS_TASK318} or list(ANCHORS) != list(ALL3) or \
            {k: ANCHORS[k] for k in ROUTINE} != NR["anchors"]:
        bad.append("the yardsticks' nodes (std_frame.ANCHORS_TASK318, CONFIRM_ANCHORS_TASK318)")
    if FRAME_PINS != t318.CODE.format(stage="frame"):
        bad.append("FRAME_PINS is not Task 318's code_frame.json")
    if CAND == REF:
        bad.append("the candidate is the adopted eval")
    return bad


def check_name(repo):
    bad = name_problems(repo)
    if bad:
        stop(f"T323CF_REF_UNUSABLE {bad[:5]}")


# ---------------------------------------------------------------- chunks
def picks(data):
    """Task 318's picks (checked against the sha256 it wrote with them); all three must be NEXT_REF's confirm
    anchors."""
    p = data / t318.PICKS
    rec = p.with_name(p.name + ".sha256")
    if not p.exists() or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t318.sha_file(p):
        stop("T323CF_REF_UNUSABLE Task 318's picks.json is missing or not the file its ladder wrote")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or {k: got["picks"].get(k) for k in ALL3} != ANCHORS:
        stop(f"T323CF_REF_UNUSABLE Task 318's picks {got['picks']} are not NEXT_REF's confirm anchors {ANCHORS}")
    return got["picks"]


def ref_chunks(data):
    """The adopted eval's 24 cf884 chunks of Task 318's frame stage (its routine twelve sets are left out), in its
    order; each is Task 318's frame command for the adopted eval on the SFNN build (checked)."""
    out = [(c, t) for c, t in t318.frame_chunks(picks(data))
           if any(t.name.startswith(f"{REF_PREFIX}{s}_") for s in SETS)]
    for c, t in out:
        a = [str(x) for x in c]
        if a.count("--a-bin") != 1 or a.count("--a-eval") != 1 or \
                (a[a.index("--a-bin") + 1], a[a.index("--a-eval") + 1]) != (str(data / ENGINE),
                                                                            str(data / "eval_dirs" / REF)):
            stop(f"{t.name} is not the adopted eval on the SFNN 1536 build")
        if a[-2:] != ["--isready-each-game", "1"] or a[a.index("--a-nodes") + 1] != str(std_frame.NODES):
            stop(f"{t.name} is not Task 318's frame command")
    if len(out) != N_CHUNKS:
        stop(f"{len(out)} reference chunks, expected {N_CHUNKS}")
    return out


def cand_chunks(data):
    """The reference's commands with --a-eval changed, nothing else (checked); names t323cf_<set>_<CAND>_..."""
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        b = list(a)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / CAND)
        if not t.name.startswith(REF_PREFIX) or t.name.count(REF) != 1:
            stop(f"{t.name} is not a {REF_PREFIX} name with the adopted eval's name once")
        name = PREFIX + t.name[len(REF_PREFIX):].replace(REF, CAND)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or len(a) != len(b):
            stop(f"{name}: more than --a-eval differs")
        out.append((b, t.with_name(name)))
    names = [t.name for _, t in out]
    if len(set(names)) != N_CHUNKS:
        stop("the candidate's chunk names are not unique")
    return out


def eval_of(c):
    """The A side's eval name of a command (the adopted eval or the candidate; anything else stops)."""
    a = [str(x) for x in c]
    name = Path(a[a.index("--a-eval") + 1]).name
    if name not in (REF, CAND):
        stop(f"a command's A side is {name}")
    return name


CHUNK_KEY = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")


def opening_keys(names):
    """Each pair's opening: (chunk seed, pair in chunk). The three yardsticks' chunks of cf884 use the same eight seeds,
    so every opening has exactly three pairs, one per yardstick (checked). Returned as {anchor: position} per opening."""
    keys = []
    for n in names:
        m = CHUNK_KEY.search(n)
        if not m:
            stop(f"{n}: no chunk seed in the name")
        keys += [(int(m[2]), j) for j in range(GAMES // 2)]
    pos = {}
    for i, k in enumerate(keys):
        pos.setdefault(k, []).append((anchor_of(names[i // (GAMES // 2)]), i))
    if any(len(v) != len(ALL3) or {y for y, _ in v} != set(ALL3) for v in pos.values()):
        stop("an opening is not played once against each yardstick")
    return [dict(pos[k]) for k in sorted(pos)]


def anchor_of(name):
    hits = [y for y in ALL3 if f"_{y}{ANCHORS[y]}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one confirm anchor")
    return hits[0]


headers_problem = t313cf.headers_problem                   # the chunk's and its fills' headers are its command


# ---------------------------------------------------------------- the adopted side (Task 318's cf884 games)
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
    FRAME_PINS_EXTRA (the wide build)."""
    bad = []
    p = data / FRAME_PINS
    if not p.is_file():
        return [f"frame pins {FRAME_PINS} missing"]
    old = json.loads(p.read_text(encoding="utf-8"))["files"]
    want = {k: v for k, v in old.items() if not k.endswith(".py")}
    if not want:
        return [f"frame pins {FRAME_PINS} hold no frame file"]
    want.update(FRAME_PINS_EXTRA)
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
    """Why Task 318's cf884 games cannot be named as the adopted side now; [] if they can (Task 318 section 1: job 553
    ended with 0, every chunk and fill has the sha256 Task 318 recorded, the headers are the commands, each stacks to
    100 games, the frame files have Task 318's frame-stage fingerprints). `reading` (decide, after the games): the frame
    files here are not checked (the games are played by the Xeon's files, checked by the pins and check_frame_xeon at
    every job's start and end, and the TSV headers are checked)."""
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


# ---------------------------------------------------------------- the fresh set
def my_ranges():
    return sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)


def fresh_problems(names):
    """Names (here and on the Xeon: .tsv, .part, .bad-..., fills) of TSVs other than t318_ (Task 318 played the
    adopted side) and t323cf_ (this tool) that draw an opening of cf884 (a chunk with seed s and n games draws s ..
    s + n/2 - 1). Chunk names only (no fill number)."""
    mine = my_ranges()
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    other = []
    for name in names:
        m = t313cf.SEED_TSV.search(name)
        if m and not name.startswith((REF_PREFIX, PREFIX)) and \
                overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(re.sub(r"(_fill\d+)?\.tsv.*$", "", name))
    return sorted(set(other))


def fresh_check(logs, remote_names):
    other = fresh_problems([p.name for p in logs.glob("*.tsv*")] + list(remote_names))
    if other:
        stop(f"T323CF_NOT_FRESH another tool played openings of cf884: {other[:3]}")


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t323cf_confirm.py")]
    files += ["experiments/alphazero/t323cf_confirm_run.sh", "scripts/env.sh", "tools/yardstick_drift.py"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def cand_stamp(data):
    p = data / CAND_STAMPS
    return json.loads(p.read_text(encoding="utf-8")).get(CAND) if p.exists() else None


def net_sha(data, name):
    f = data / "eval_dirs" / name / "nn.bin"
    return t309.sha256(f) if f.is_file() else None


def problems(repo, data, start):
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    if not (data / ENGINE).is_file() or t309.sha256(data / ENGINE) != start["engine"]:
        bad.append(f"engine {ENGINE}")
    if net_sha(data, CAND) != start["net"] or cand_stamp(data) != start["net"]:
        bad.append(f"net {CAND}")
    return bad


def check_code(repo, data):
    f = data / START
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, start)
    if bad:
        stop(f"T323CF_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t318.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    have = [x.strip() for x in lines if not x.startswith("#")]
    for p in (PREFIX, REF_PREFIX):            # Task 318's cf884 stays sealed until this reading (t313cf's rule)
        if p not in have:
            stop(f"T323CF_NOT_SEALED {p} must be in {t318.SEALED_PREFIXES} (add {PREFIX}; keep {REF_PREFIX})")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T323CF_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


def frame_checks(chunks, xeon=True):
    """The frame (t257), the pins (COCO, micro, the SFNN build, the adopted net = its stamp; here and on the Xeon) and
    the option files the engines would read (COCO's and micro's pinned eval_options.txt only)."""
    t257.check_frame()
    if xeon:
        t257.check_frame_xeon()
    t318.check_pins(xeon)
    t318.check_option_files(chunks, xeon)


def preflight(repo, data, xeon=True):
    """Every check `start` and `games` make before any game, without writing anything (report section 3.2)."""
    logs = std_frame.paths()[2]
    check_name(repo)
    bad = ref_problems(repo, data)
    if bad:
        stop(f"T323CF_REF_UNUSABLE {bad[:5]}")
    chunks = cand_chunks(data)
    frame_checks(chunks, xeon)
    fresh_check(logs, remote_tsv_names() if xeon else ())
    return chunks


def mark_start(repo, data):
    """Once: the commit, the watched files, the engine and the net (each the recorded one), the checks."""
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
    net = net_sha(data, CAND)
    if net != CAND_SHA or cand_stamp(data) != CAND_SHA:
        stop(f"{CAND}'s nn.bin is not the exported one")
    preflight(repo, data)
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T323CF_START_HEAD {check_code(repo, data)['head']} chunks={N_CHUNKS} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


OWNER = re.compile(r"owner_(task323_confirm(?:_fill\d+)?)_([0-9a-f]{12})")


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
    """Task 322's: a lock of this task whose remote run wrote its DONE_<nonce> is returned (the local side died)."""
    R = xeon_frame.REMOTE
    r = xeon_frame.ssh(f"ls -1 {R}/jobs/.busy 2>/dev/null; true", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T323CF_XEON_UNREACHABLE rc={r.returncode} while reading the lock")
    owners = [OWNER.fullmatch(x.strip()) for x in r.stdout.split()]
    done = set()
    for m in owners:
        if not m:
            continue
        t = xeon_frame.ssh(f"test -f {R}/jobs/{m[1]}/DONE_{m[2]}", check=False).returncode
        if t == 255:                                     # Codex cf2 mid 1: no answer is not "no DONE"
            stop(f"T323CF_XEON_UNREACHABLE rc={t} while reading the lock's DONE")
        if t == 0:
            done.add((m[1], m[2]))
    for owner, tag in stale_own_locks(r.stdout, done):
        t257.g.t250.release(xeon_frame, owner)
        print(f"T323CF_LOCK_RETURNED {tag}", flush=True)


def no_job_left(R):
    """No job of any task runs on the Xeon, and this task's stale locks are returned. Codex cf1 mid 2: the locks are
    returned again AFTER the check, so a previous run that wrote its DONE between the first return and the check does
    not leave its lock behind (with no job running, an owner whose DONE exists is stale)."""
    return_stale_locks()
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T323CF_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    return_stale_locks()


def after_ok(mine, job):
    """t318.after_games (the frame, the pins and the option files, here and on the Xeon), then the mark the post-run
    check counts (T323CF_AFTER_OK <job>, in the sealed games.txt)."""
    t318.after_games(mine)
    print(f"T323CF_AFTER_OK {job}", flush=True)


def ready_sh(name):
    R = xeon_frame.REMOTE
    return (f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{name}/nn.bin | cut -c1-64; echo ===; "
            f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{name}\\nsetoption name FV_SCALE value 16\\n"
            f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
            f"echo \"=== rc=$?\"")


def xeon(mine, job, start):
    """The SFNN build and the candidate's net: copied to the same relative path on the Xeon, checked to answer one
    clean readyok with the recorded sha256, then one remote job (Task 250's lock); the frame checked before and
    after."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        # Codex cf1 mid 1: a run that imported every file and then stopped in its after-games check (e.g. the Xeon did
        # not answer) is checked again here before it counts as done
        after_ok(mine, job)
        print(f"T323CF_JOB_ALREADY_DONE {job}", flush=True)
        return
    frame_checks(mine)
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{CAND}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(ready_sh(CAND), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T323CF_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    no_job_left(R)
    g.t250.pre_import(xeon_frame, mine, job)
    try:
        g.t250.remote_run(xeon_frame, CAND, mine, PARALLEL, job)   # rsyncs eval_dirs/CAND again (the same file)
    except BaseException:
        t318.after_games(mine)                           # finished chunks were imported: their frame is checked too
        raise
    after_ok(mine, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T323CF_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T323CF_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T323CF_[A-Z_]+|T318_[A-Z_]+|T279C|T250_[A-Z_]+|T257_[A-Z_]+|T306_[A-Z_]+|T283C[A-Z_]*|"
                       r"STD_FRAME_[A-Z_]+)")
CHUNK_NAME = re.compile(r"((?:t323cf|t318)_cf884_\S+?_n100)")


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
            stop(f"T323CF_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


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
        stop(f"T323CF_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def cand_rows(c, t):
    """A candidate chunk with its fills: all 100 games, no fault game, headers = the command."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T323CF_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t318.error_games(rows):
        stop(f"T323CF_FAULT {t.name}: error games (with its fills)")
    if headers_problem(c, t, ENGINE, f"eval_dirs/{CAND}"):
        stop(f"T323CF_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


def hold_games_lock(data):
    """`games` runs once at a time on this machine (an flock, freed by the kernel when the process dies), so
    return_stale_locks never returns the lock of a live `games` whose remote run has just written its DONE."""
    import fcntl
    p = data / GAMES_LOCK
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        stop("T323CF_TWICE another `games` of this task runs on this machine")
    return fd


def games():
    """The 24 chunks in one job, then up to FILL_ROUNDS rounds of fills, then the mark GAMES_DONE. Run again after a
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
            xeon(chunks, "task323_confirm", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T323CF_FAULT {t.name}: {str(e)[:80]}")
                if t318.error_games(rows):
                    stop(f"T323CF_FAULT {t.name}: {t318.error_games(rows)} error games")
                if headers_problem(c, t, ENGINE, f"eval_dirs/{CAND}"):
                    stop(f"T323CF_HEADER {t.name}: the header is not the command")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T323CF_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T323CF_FILL_LEFT after {FILL_ROUNDS} rounds; stopped")
                xeon(fills, f"task323_confirm_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(cand_rows(c, t)) != GAMES:
                    stop(f"T323CF_SHORT {t.name}")
            return_stale_locks()
            check_code(repo, data)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)     # the detail (sealed: not the line read after a stop)
            print(stop_line(e), file=f)                           # the last line: the one read after a stop
        stop(f"T323CF_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T323CF_JOB_DONE task323_confirm", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T323CF_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3.2, rule A)
def rule(routine_point, micro_point):
    """Section 3.2 / Task 302's rule A: both point estimates strictly above 0 (t313cf_confirm.rule, unchanged)."""
    return t313cf.rule(routine_point, micro_point)


def positions(names, which):
    """The pair positions (50 a chunk, in chunk order) of the chunks against the yardsticks in `which`."""
    per = GAMES // 2
    return np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) in which])


def compare_routine(a, b, names, seed):
    """The routine two pooled (800 pairs): the point is t260.delta's on all of them; the interval (a description)
    draws the 400 openings with both their routine pairs together (t313cf_confirm.compare_routine)."""
    pos = positions(names, ROUTINE)                                              # the 800 routine pair positions
    groups = np.array([[g["coco"], g["aoba"]] for g in opening_keys(names)])     # (400, 2) pair positions
    if len(pos) != 2 * PER_ANCHOR or sorted(groups.ravel().tolist()) != sorted(pos.tolist()):
        stop("the routine two are not 800 pairs of 400 openings")
    at = {int(p): i for i, p in enumerate(pos)}                                  # position in a -> position in a[pos]
    groups = np.vectorize(at.__getitem__)(groups)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    d, db = t260.delta(a[pos], b[pos], idx)          # the point is on the arrays given: the 800 pairs only
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(pos), dropped=0, openings=len(groups), unit="opening")


def compare_all(a, b, names, seed):
    """The three pooled (a description): the 400 openings drawn with their three pairs together."""
    groups = np.array([[g[y] for y in ALL3] for g in opening_keys(names)])
    rng = np.random.default_rng(seed)
    idx = groups[rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))].reshape(t260.BOOT, -1)
    d, db = t260.delta(a, b, idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(a), dropped=0, openings=len(groups), unit="opening")


def pair_scores(stacks):
    return np.array([p for rows in stacks for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])


def judge(a, b, names):
    """The rule's two point estimates and the descriptions, from pair scores in chunk order (50 pairs a chunk)."""
    routine = compare_routine(a, b, names, BOOT_SEED)
    mi = positions(names, ("micro",))
    if len(mi) != PER_ANCHOR:
        stop("micro is not 400 pairs")
    micro = t260.compare(a[mi], b[mi], BOOT_SEED + 1)
    res = dict(task=TAG, candidate=CAND, ref=REF, sets=list(SETS), anchors=ANCHORS, routine=routine, micro=micro,
               verdict=rule(routine["delta"], micro["delta"]),
               rule="ADOPT_CANDIDATE iff routine.delta > 0 and micro.delta > 0 (point estimates; intervals described)")
    elo = t257.g.t240.elo
    res["desc"] = {"all_three": compare_all(a, b, names, BOOT_SEED + 2)}
    for k, y in enumerate(ALL3):
        idx = positions(names, (y,))
        r = dict(micro) if y == "micro" else t260.compare(a[idx], b[idx], BOOT_SEED + 3 + k)
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        r["score"] = {"candidate": float(np.mean(a[idx])), "ref": float(np.mean(b[idx]))}
        res["desc"][y] = r
    return res


def load_pairs(repo, data):
    bad = ref_problems(repo, data, reading=True)
    if bad:
        stop(f"T323CF_REF_UNUSABLE {bad[:5]}")
    cand, ref = cand_chunks(data), ref_chunks(data)
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        stop(f"T323CF_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for (c, t), (d, u) in zip(cand, ref):                 # the stop names the side whose header is bad
        for e, v, name in ((c, t, CAND), (d, u, REF)):
            if headers_problem(e, v, ENGINE, f"eval_dirs/{name}"):
                stop(f"T323CF_HEADER {v.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand for p in (t, *t.parent.glob(f"{t.stem}_fill*.tsv"))])
    sa = [cand_rows(c, t) for c, t in cand]
    sb = [t318.frame_stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != GAMES]
    if short:
        stop(f"T323CF_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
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
            stop(f"T323CF_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T323CF_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        try:
            a, b, names = load_pairs(repo, data)
            res = judge(a, b, names)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T323CF_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_games="Task 318's cf884 (t318_ TSVs with its fills), not played again", boot_seed=BOOT_SEED,
                   at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T323CF_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    """A job whose .rc says 0 is not queued again, except when its mark is gone: `games` without games_done, `decide`
    without the results file (after a failed post-run check the unopened results file is moved aside, then decide is
    queued again)."""
    return rc_text.split()[:1] == ["0"] and marked


def mark_of(data, key):
    return (data / GAMES_DONE).exists() if key == "games" else (std_frame.paths()[2] / RESULT).exists()


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T323CF_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark_of(data, key)):
            print(f"T323CF_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T323CF_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t323cf_confirm.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T323CF_ENQUEUED {job}", flush=True)


def match():
    """The t323cf_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t318.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T323CF_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T323CF_MATCH {'MATCH' if t318.t302.digest_lines(here) == t318.t302.digest_lines(there) else 'DIFFER'} "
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


def fake_root(d):
    """A made-up data root: Task 318's picks (the real values, written here with their sha256), job 553's rc, the
    frame pins of one file, the candidate's export stamp. No real record is read."""
    (d / "work/task318").mkdir(parents=True)
    p = d / t318.PICKS
    p.write_text(json.dumps(dict(picks={"coco": 112_000, "aoba": 80_000, "micro": 62_000}, flags=[])), encoding="utf-8")
    p.with_name(p.name + ".sha256").write_text(t318.sha_file(p) + "\n", encoding="utf-8")
    (d / "work/queue/xeon/done").mkdir(parents=True)
    (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("0 x\n", encoding="utf-8")
    (d / "engines").mkdir()
    (d / "engines/e").write_bytes(b"engine")
    (d / FRAME_PINS).write_text(json.dumps(dict(files={"engines/e": t318.sha_file(d / "engines/e"),
                                                       "experiments/x.py": "y"})), encoding="utf-8")
    (d / "work/task323").mkdir(parents=True)
    (d / CAND_STAMPS).write_text(json.dumps({CAND: "0" * 64}), encoding="utf-8")


def record_ref(d, t):
    """Task 318's record of a made-up adopted-side chunk (and its fills), as its frame stage wrote them."""
    rec = d / t318.DONE_SHA
    rec.mkdir(parents=True, exist_ok=True)
    for f in (t, *t.parent.glob(f"{t.stem}_fill*.tsv")):
        (rec / (f.name + ".sha256")).write_text(t318.sha_file(f) + "\n", encoding="utf-8")


def selftest_files():
    """The whole reading on made-up TSVs (t279c.fake_tsv with this frame's headers) in a made-up data root: Task 318's
    records and the candidate's, the opening keys, the rule; and the stops."""
    import tempfile
    global FRAME_PINS_EXTRA
    real_paths, real_extra = std_frame.paths, FRAME_PINS_EXTRA
    repo = real_paths()[0]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_root(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        FRAME_PINS_EXTRA = {}
        try:
            ref, cand = ref_chunks(d), cand_chunks(d)
            assert all(t.parent == d for _, t in ref + cand)
            # before the adopted side's records exist, the reference is not usable
            assert any(x.startswith("chunk t318_cf884_") for x in ref_problems(repo, d))
            for (c, t), (e, u) in zip(ref, cand):
                s = int(c[c.index("--seed") + 1])
                t279c.fake_tsv(t, s, GAMES)
                write_header(t, c, REF)
                record_ref(d, t)
                t279c.fake_tsv(u, s, GAMES)
                write_header(u, e, CAND)
            assert ref_problems(repo, d) == [] and ref_problems(repo, d, reading=True) == []
            check_done_sha(d, own_tsvs(d))
            a, b, names = load_pairs(repo, d)
            assert len(a) == N_PAIRS and np.allclose(a, b)        # the same fake games on both sides
            assert judge(a, b, names)["verdict"] == "NOT_CONFIRMED"
            # an adopted-side chunk with an SPRT stop and its fill (both recorded by Task 318): stacks to 100
            (c0, t0), (e0, u0) = ref[0], cand[0]
            s0 = int(c0[c0.index("--seed") + 1])
            t279c.fake_tsv(t0, s0, GAMES, stop_at=37)
            write_header(t0, c0, REF)
            (f0c, f0t), = t279c.fills_needed([(c0, t0)])
            t279c.fake_tsv(f0t, s0, 64, k0=36)
            write_header(f0t, f0c, REF)
            assert ref_problems(repo, d, reading=True) == [f"chunk {t0.name}",   # changed after Task 318 recorded it
                                                           "a fill of Task 318 is not as it recorded"]
            record_ref(d, t0)
            assert ref_problems(repo, d, reading=True) == []
            assert len(load_pairs(repo, d)[1]) == N_PAIRS
            f0t.write_text(f0t.read_text(encoding="utf-8") + "x\n", encoding="utf-8")
            assert ref_problems(repo, d, reading=True) == ["a fill of Task 318 is not as it recorded"]
            expect_stop(lambda: load_pairs(repo, d), "T323CF_REF_UNUSABLE")
            f0t.unlink()
            assert "a fill Task 318 recorded is missing" in ref_problems(repo, d, reading=True)
            t279c.fake_tsv(f0t, s0, 64, k0=36)
            write_header(f0t, f0c, REF)
            record_ref(d, t0)
            (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("1 x\n", encoding="utf-8")
            assert ref_problems(repo, d, reading=True) == [f"{REF_JOB} did not end with 0"]
            (d / "work/queue/xeon/done" / (REF_JOB + ".rc")).write_text("0 x\n", encoding="utf-8")
            # an adopted-side header that names the candidate: not usable
            write_header(t0, c0, CAND)
            record_ref(d, t0)
            assert ref_problems(repo, d, reading=True) == [f"header {t0.name}"]
            write_header(t0, c0, REF)
            record_ref(d, t0)
            # the candidate's records: changed after the games job saw it
            t279c.fake_tsv(u0, s0, GAMES, stop_at=41)
            write_header(u0, e0, CAND)
            expect_stop(lambda: check_used_sha(d, [u0]), "T323CF_TSV_CHANGED")
            expect_stop(lambda: load_pairs(repo, d), "T323CF_TSV_CHANGED")
            expect_stop(lambda: check_done_sha(d, [u0]), "T323CF_TSV_CHANGED")   # first record differs
            (d / DONE_SHA / (u0.name + ".sha256")).unlink()
            check_done_sha(d, [u0])
            # a short candidate chunk (an SPRT stop without its fill) stops the reading
            try:
                load_pairs(repo, d)
                raise AssertionError("a short chunk passed")
            except SystemExit as e:
                assert "T323CF_FAULT" in str(e) or "T323CF_SHORT" in str(e), e
            (g0c, g0t), = t279c.fills_needed([(e0, u0)])
            t279c.fake_tsv(g0t, s0, 60, k0=40)
            write_header(g0t, g0c, CAND)
            check_done_sha(d, [g0t])
            assert len(load_pairs(repo, d)[0]) == N_PAIRS
            # a candidate chunk whose header names the adopted eval: the stop names the candidate's chunk
            write_header(u0, e0, REF)
            (d / DONE_SHA / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n", encoding="utf-8")
            try:
                load_pairs(repo, d)
                raise AssertionError("a candidate header passed")
            except SystemExit as e:
                assert stop_line(e) == f"STOP SystemExit T323CF_HEADER {u0.name[:-len('.tsv')]}", stop_line(e)
            write_header(u0, e0, CAND)
            (d / DONE_SHA / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n", encoding="utf-8")
            # a candidate chunk on other openings stops
            g0t.unlink()
            t279c.fake_tsv(u0, s0 + 1, GAMES)
            write_header(u0, e0, CAND)
            (d / DONE_SHA / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n", encoding="utf-8")
            try:
                load_pairs(repo, d)
                raise AssertionError("other openings passed")
            except SystemExit as e:
                assert "same openings" in str(e) or "T323CF_FAULT" in str(e), e
            t279c.fake_tsv(u0, s0, GAMES)
            write_header(u0, e0, CAND)
            (d / DONE_SHA / (u0.name + ".sha256")).write_text(t318.sha_file(u0) + "\n", encoding="utf-8")
            # a missing chunk stops
            u1 = cand[1][1]
            u1.rename(u1.with_suffix(".tsv.part"))
            expect_stop(lambda: load_pairs(repo, d), "T323CF_INCOMPLETE")
            u1.with_suffix(".tsv.part").rename(u1)
            assert len(load_pairs(repo, d)[0]) == N_PAIRS
            # the frame pins: a pinned file changed, an extra pin, no pins (reading=True does not look at them)
            assert pin_problems(repo, d) == []
            (d / "engines/e").write_bytes(b"rebuilt")
            assert pin_problems(repo, d) == ["frame file engines/e"] == ref_problems(repo, d)
            assert ref_problems(repo, d, reading=True) == []
            (d / "engines/e").write_bytes(b"engine")
            FRAME_PINS_EXTRA = {"engines/w": "0" * 64}
            assert pin_problems(repo, d) == ["frame file engines/w"]
            FRAME_PINS_EXTRA = {}
            (d / FRAME_PINS).write_text(json.dumps(dict(files={"experiments/x.py": "y"})), encoding="utf-8")
            assert pin_problems(repo, d)[0].endswith("hold no frame file")
            (d / FRAME_PINS).unlink()
            assert pin_problems(repo, d)[0].endswith("missing")
            # picks that are not NEXT_REF's confirm anchors stop (micro too)
            p = d / t318.PICKS
            p.write_text(json.dumps(dict(picks={"coco": 112_000, "aoba": 80_000, "micro": 44_000}, flags=[])))
            expect_stop(lambda: picks(d), "T323CF_REF_UNUSABLE")
            p.with_name(p.name + ".sha256").write_text(t318.sha_file(p) + "\n", encoding="utf-8")
            expect_stop(lambda: picks(d), "T323CF_REF_UNUSABLE")
        finally:
            std_frame.paths = real_paths
            FRAME_PINS_EXTRA = real_extra


def selftest():
    """The bootstrap runs at 1,000 draws here (the rule's 10,000 is only in decide). No real t318_ / t323cf_ record is
    read: the commands are built from the names, the reading runs on made-up files in a made-up data root."""
    import tempfile
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_CHUNKS == 24 and N_PAIRS == 1200 and PER_ANCHOR == 400 and set(SETS) == {"cf884"}
    assert SETS["cf884"] == std_frame.spaced_set(20884000) == t318.CONF["cf884"]
    assert ANCHORS == {"coco": 112_000, "aoba": 80_000, "micro": 62_000} and REF == "task313_fin_dk15b-full-sfnn1536-e8"
    assert CAND == "task313_base_dk15b-full-sfnn1536-e8" and CAND_SHA.startswith("26e979e2") and BOOT_SEED == 32303884
    assert ENGINE == "engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" and ENGINE_SHA.startswith("1a66797f")
    assert "task323_" in NONCE_JOBS and "task318_" in NONCE_JOBS and REF_JOB == "553_t318_frame.sh"
    assert all(n.startswith(("574_", "575_")) for n, _ in JOBS.values()) and "t323cf_confirm.py" in __file__
    assert PIN.startswith("taskset -c 4-11 ") and FRAME_PINS == "work/task318/code_frame.json"
    assert "frame_pins" not in NR                                  # removed 12/10: this tool holds the pins
    # the name: NEXT_REF read, the adopted eval named; another adopted eval stops
    assert name_problems(repo, REF) == []
    assert name_problems(repo, "task299_fin_dl15b-k175-x8-e8-fx")[0].startswith("next_ref STD_FRAME_NEXT_REF_STALE")
    assert adopted_now(repo) == REF, "the project map's adopted eval is not NEXT_REF's"
    # the commands and names (built from the names only; nothing read)
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_root(d)
        std_frame.paths = lambda: (repo, d, d, *real_paths()[3:])
        try:
            ref, cand = ref_chunks(d), cand_chunks(d)
            fr = [x for x in t318.frame_chunks({"coco": 112_000, "aoba": 80_000, "micro": 62_000})
                  if x[1].name.startswith("t318_cf884_")]
        finally:
            std_frame.paths = real_paths
    assert len(ref) == len(cand) == N_CHUNKS and [t for _, t in ref] == [t for _, t in fr]
    for (c, t), (e, u) in zip(ref, cand):
        a, b = [str(x) for x in c], [str(x) for x in e]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-eval"], t.name
        assert b[b.index("--a-bin") + 1] == str(d / ENGINE) and b[b.index("--a-eval") + 1] == str(d / "eval_dirs" / CAND)
        assert a[a.index("--a-eval") + 1] == str(d / "eval_dirs" / REF)
        assert a[-2:] == ["--isready-each-game", "1"] and a[a.index("--a-nodes") + 1] == str(std_frame.NODES)
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)])
        assert t.name.startswith(f"{REF_PREFIX}cf884_") and int(a[a.index("--seed") + 1]) in SETS["cf884"]
        assert u.name.startswith(PREFIX) and CAND in u.name and REF not in u.name and u.name[len(PREFIX):] == \
            t.name[len(REF_PREFIX):].replace(REF, CAND)
        assert eval_of(c) == REF and eval_of(e) == CAND
    assert all(sum(anchor_of(t.name) == y for _, t in cand) == 8 for y in ALL3)
    expect_stop(lambda: eval_of(["--a-eval", "/x/eval_dirs/other"]), "A side is other")
    # the rule on made-up numbers (t299_confirm's cases)
    assert rule(0.1, 0.1) == "ADOPT_CANDIDATE" and rule(0.1, -0.1) == rule(-0.1, 0.1) == rule(0, 5) == rule(5, 0) == \
        "NOT_CONFIRMED"
    rng = np.random.default_rng(1)
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    names = [t.name for _, t in cand]
    mask = lambda ys: np.array([anchor_of(names[i // 50]) in ys for i in range(N_PAIRS)])  # noqa: E731
    up = np.clip(b + 0.1, 0, 1)
    r = judge(up, b, names)
    assert r["verdict"] == "ADOPT_CANDIDATE" and r["routine"]["pairs"] == 800 and r["micro"]["pairs"] == 400
    assert set(r["desc"]) == {"all_three", *ALL3} and r["desc"]["all_three"]["pairs"] == N_PAIRS
    e = judge(b, b, names)
    assert e["verdict"] == "NOT_CONFIRMED" and e["routine"]["delta"] == 0 and e["micro"]["delta"] == 0
    ro = judge(np.where(mask(ROUTINE), up, b), b, names)
    assert ro["routine"]["delta"] > 10 and ro["micro"]["delta"] == 0 and ro["verdict"] == "NOT_CONFIRMED"
    mo = judge(np.where(mask(("micro",)), up, b), b, names)
    assert mo["micro"]["delta"] > 10 and mo["routine"]["delta"] == 0 and mo["verdict"] == "NOT_CONFIRMED"
    tk = judge(np.where(mask(("coco",)), up, b), b, names)["desc"]
    assert r["desc"]["micro"]["ci"] == r["micro"]["ci"] and r["desc"]["micro"]["delta"] == r["micro"]["delta"]
    assert tk["coco"]["delta"] > 10 and tk["aoba"]["delta"] == 0.0 and tk["micro"]["delta"] == 0.0
    assert abs(tk["coco"]["score"]["ref"] - float(np.mean(b[mask(("coco",))]))) < 1e-12
    pos = positions(names, ROUTINE)
    assert abs(r["routine"]["delta"] - t260.compare(up[pos], b[pos], 5)["delta"]) < 1e-9
    assert pair_scores([[{"score": 1.0}, {"score": 0.0}], [{"score": 0.5}, {"score": 0.5}]]).tolist() == [0.5, 0.5]
    g = opening_keys(names)
    assert len(g) == PER_ANCHOR and all(set(x) == set(ALL3) for x in g)
    assert sorted(i for x in g for i in x.values()) == list(range(N_PAIRS))
    # the fresh set: another tool's name drawing cf884 stops; t318_ / t323cf_ and other ranges do not
    assert fresh_problems(["t318_cf884_x_coco112000_c00_seed20884000_n100.tsv",
                           "t318_cf884_x_micro62000_c07_seed20884700_n100_fill064.tsv",
                           f"{PREFIX}cf884_x_aoba80000_c07_seed20884700_n100_fill064.tsv",
                           "t323_cf885_x_coco112000_c00_seed20885000_n100.tsv",   # cf885: not this set
                           "t318_ladder_x_coco80000_c00_seed20884800_n26.tsv"]) == []
    assert fresh_problems(["t323_cf884_x_coco112000_c00_seed20884000_n100.tsv.part"]) == [
        "t323_cf884_x_coco112000_c00_seed20884000_n100"]                 # Task 323's verdict did not play cf884
    assert fresh_problems(["t322_cf884_x_coco112000_c00_seed20884000_n100.tsv"]) == [
        "t322_cf884_x_coco112000_c00_seed20884000_n100"]                 # Task 322's confirmation was never played
    assert fresh_problems(["zz_x_seed20884690_n120_fill010.tsv.bad-1"]) == ["zz_x_seed20884690_n120"]
    assert fresh_problems(["zz_x_seed20884749_n2.tsv"]) and fresh_problems(["zz_x_seed20884750_n2.tsv"]) == []
    assert fresh_problems(["zz_x_seed20883980_n40.tsv"]) == [] and fresh_problems(["zz_x_seed20883980_n42.tsv"])
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "zz_x_seed20884000_n100.tsv").write_text("")
        expect_stop(lambda: fresh_check(Path(d), []), "T323CF_NOT_FRESH")
        try:
            fresh_check(Path(d), ["zz_x_c03_seed20884300_n100_fill064.tsv"])
        except SystemExit as e_:
            assert "fill" not in str(e_) and ".tsv" not in str(e_), e_
    # the stale lock: only this task's owner files whose run wrote its DONE
    ls = "owner_task323_confirm_0123456789ab\nowner_task323_confirm_fill2_aaaaaaaaaaaa\nowner_task323_judge_0123456789ab\n"
    assert stale_own_locks(ls, {("task323_confirm", "0123456789ab")}) == [
        ("owner_task323_confirm_0123456789ab", "task323_confirm")]
    assert stale_own_locks(ls, set()) == [] and stale_own_locks(ls, {("task323_judge", "0123456789ab")}) == []
    assert stale_own_locks(ls, {("task323_confirm_fill2", "aaaaaaaaaaaa")}) == [
        ("owner_task323_confirm_fill2_aaaaaaaaaaaa", "task323_confirm_fill2")]
    # STOP lines hide a fill's number
    assert hide_fill("t323cf_cf884_x_micro62000_c00_seed1_n100_fill064.tsv") == \
        "t323cf_cf884_x_micro62000_c00_seed1_n100_fill###.tsv"
    e_ = SystemExit("T323CF: T323CF_FAULT t323cf_cf884_task313_base_x_micro62000_c03_seed20884300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == "STOP SystemExit T323CF_FAULT t323cf_cf884_task313_base_x_micro62000_c03_seed20884300_n100"
    assert stop_line(ValueError("rows 0..63 of t323cf_cf884_z_aoba80000_c01_seed1_n100_fill064.tsv")) == \
        "STOP ValueError ? t323cf_cf884_z_aoba80000_c01_seed1_n100"
    assert stop_line(ValueError("t318_cf884_z_coco112000_c01_seed1_n100.tsv")) == \
        "STOP ValueError ? t318_cf884_z_coco112000_c01_seed1_n100"
    assert stop_line(SystemExit("T318_PINS_AFTER x")).startswith("STOP SystemExit T318_PINS_AFTER")
    assert stop_line(SystemExit("T318_OPTION_FILES_AFTER x")).startswith("STOP SystemExit T318_OPTION_FILES_AFTER")
    assert stop_line(SystemExit("T283C: micro differs from its pin: ['Xeon x']")) == "STOP SystemExit T283C -"
    # Codex cf1 mid 1: a job whose files are all there still runs the after-games check (and marks it)
    calls = []
    real_after, real_ssh, real_ret = t318.after_games, xeon_frame.ssh, globals()["return_stale_locks"]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x_seed1_n100.tsv"
        f.write_text("games_played=100 elapsed_ms=1 verdict=continue\n", encoding="utf-8")
        t318.after_games = lambda m: calls.append(("after", len(m)))
        try:
            xeon([(["c"], f)], "task323_confirm", {})
            assert calls == [("after", 1)], calls
            t318.after_games = lambda m: stop("T318_XEON_UNREACHABLE after")
            expect_stop(lambda: xeon([(["c"], f)], "task323_confirm", {}), "T318_XEON_UNREACHABLE")
        finally:
            t318.after_games = real_after
    # Codex cf1 mid 2: the stale locks are returned before and after the job-left check
    calls = []

    class _R:
        returncode, stdout = 0, ""
    xeon_frame.ssh = lambda *a, **k: (calls.append("left"), _R())[1]
    globals()["return_stale_locks"] = lambda: calls.append("return")
    try:
        no_job_left("/r")
        assert calls == ["return", "left", "return"], calls
        _R.stdout = "/r/jobs/other/"
        calls.clear()
        expect_stop(lambda: no_job_left("/r"), "T323CF_XEON_JOB_LEFT")
        assert calls == ["return", "left"], calls
    finally:
        xeon_frame.ssh, globals()["return_stale_locks"] = real_ssh, real_ret
    # Codex cf2 mid 1: an ssh failure while looking for a lock's DONE stops (it is not read as "no DONE")
    class _L:
        returncode, stdout = 0, "owner_task323_confirm_0123456789ab\n"

    class _X:
        returncode, stdout = 255, ""
    xeon_frame.ssh = lambda cmd, **k: _L() if cmd.startswith("ls ") else _X()
    try:
        expect_stop(return_stale_locks, "T323CF_XEON_UNREACHABLE")
    finally:
        xeon_frame.ssh = real_ssh
    with tempfile.TemporaryDirectory() as d:                     # a second `games` stops at once
        held = hold_games_lock(Path(d))
        expect_stop(lambda: hold_games_lock(Path(d)), "T323CF_TWICE")
        os.close(held)
        os.close(hold_games_lock(Path(d)))                        # freed: the next one runs
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    assert already_done("decide", "0 x", True) and not already_done("decide", "0 x", False)
    assert not already_done("games", "1 x", True) and not already_done("decide", "1 x", True)
    with tempfile.TemporaryDirectory() as d:                     # decide is queued again once its results file is gone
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
            assert (q / "pending" / name).read_text(encoding="utf-8").splitlines()[1] == \
                f"{PIN} $VENV_PY experiments/alphazero/t323cf_confirm.py decide"
        finally:
            std_frame.paths = real_paths
    with tempfile.TemporaryDirectory() as d:                     # the seal needs both prefixes
        d = Path(d)
        (d / "work/monitor").mkdir(parents=True)
        (d / t318.SEALED_PREFIXES).write_text(f"{REF_PREFIX}\n", encoding="utf-8")
        expect_stop(lambda: sealed_ok(d), "T323CF_NOT_SEALED")
        (d / t318.SEALED_PREFIXES).write_text(f"{PREFIX}\n", encoding="utf-8")
        expect_stop(lambda: sealed_ok(d), "T323CF_NOT_SEALED")
        (d / t318.SEALED_PREFIXES).write_text(f"{REF_PREFIX}\n{PREFIX}\n", encoding="utf-8")
        sealed_ok(d)
    selftest_files()
    print(f"T323CF_SELFTEST ok chunks={N_CHUNKS} pairs={N_PAIRS}", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    repo, data, *_ = std_frame.paths()
    if cmd == "selftest":
        selftest()
    elif cmd == "start":
        mark_start(repo, data)
    elif cmd == "games":
        games()
    elif cmd == "decide":
        decide()
    elif cmd == "enqueue" and len(sys.argv) == 3 and sys.argv[2] in JOBS:
        enqueue(data, sys.argv[2])
    elif cmd == "preflight":
        preflight(repo, data, xeon=len(sys.argv) < 3 or sys.argv[2] != "local")
        print("T323CF_PREFLIGHT ok", flush=True)
    elif cmd == "match":
        match()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
