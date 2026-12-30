#!/usr/bin/env python3
"""Task 313 section 3.3 (reports/task313_sfnn_full.md): the confirmation before adoption of
task313_fin_dk15b-full-sfnn1536-e8 (SFNN 1536) against the adopted eval task299_fin_dl15b-k175-x8-e8-fx, on the set
Task 302 played for it (std_frame.NEXT_REF_TASK302["confirm"]: cf858 = spaced_set(20858000)) against three yardsticks
(NEXT_REF["confirm_anchors"]: tanuki- @160k, AobaNNUE @56k, micro @44k), 100k nodes, default hash,
--isready-each-game 1: 24 chunks x 100 games, 1,200 opening pairs (800 on the routine two, 400 on micro).

The rule (section 3.3, reports/task302_recalibrate.md section 10 "A", unchanged): ADOPT_CANDIDATE if the point estimate
of the difference (this eval - the adopted eval) is > 0 both on the routine two pooled (800 pairs) and on micro alone
(400 pairs); NOT_CONFIRMED otherwise. Once: only the first confirmation against the adopted eval names cf858; it is not
played again. The intervals are descriptions.

A copy of t313_judge.py (section 10, reviewed j1-j3 (j4 after the third) and run 12/4). Changed: the names (t313cf_, T313CF_,
task313_confirm, work/task313/confirm, queue 534 / 535), the set (cf858 instead of cf846 .. cf857) and the three
yardsticks (micro too: its pins here and on the Xeon by t283_confirm.check_micro), the reading (the two point
estimates and the rule; the bootstrap intervals are descriptions), the bootstrap seed, a fresh-set check (no TSV
here or on the Xeon but Task 302's, this tool's and Task 306's COCO games of the adopted eval draws cf858's openings),
micro's pinned eval_options.txt allowed on the Xeon (allowed_option_files), and both t302_ and t313cf_ sealed.

This is the first confirmation against the adopted eval pre-registered after Task 302, so it names cf858 as its own and
does NOT play the adopted side again: the adopted eval's games are Task 302's cf858 chunks (t302_ TSVs, with its
fills), read as they are. They may be used only if Task 302's frame job ended with 0, every reference chunk has the
sha256 Task 302 recorded, and the frame files (binbo-shogi, the wide build, the yardsticks incl. micro, the adopted
nn.bin and its stamp) have the fingerprints of Task 302's first start (work/task302/code.json); otherwise
T313CF_REF_UNUSABLE (then stop and report; the adopted side is not played again by this tool).

The candidate's 24 commands are the reference's with two arguments changed: --a-bin (Task 309's unmodified 820940e
SFNN 1536 Linux AVX2 build, 1a66797f..., the one section 3.1's verdict played) and --a-eval (this task's export).
The Xeon part is t313_judge's. Chunks the harness's SPRT stopped are filled (t279_confirm.fills_needed / stack), up to
FILL_ROUNDS rounds, as Task 302's frame did.

Sealed (as t313_judge): the monitor page hides t313cf_ TSVs (sealed_prefixes.txt), the games job's whole output goes to
work/task313/confirm/games.txt, the queue log gets fixed marks only (T313CF_JOB_DONE task313_confirm, T313CF_GAMES_DONE,
or T313CF_GAMES_STOPPED); decide writes the results file and prints only T313CF_RESULT written (or
T313CF_READ_STOPPED, detail in decide_stop.txt).

Resuming: as t313_judge (start_code.json under work/task313/confirm; T313CF_CHANGED, T313CF_TSV_CHANGED).

    python t313cf_confirm.py selftest   names, commands, the reference's checks, the rule on made-up numbers
    python t313cf_confirm.py start      once: the watched code, the engine and the net (needs everything committed)
    python t313cf_confirm.py games      the Xeon: the 24 chunks, then the fills (a queue job)
    python t313cf_confirm.py decide     once: the verdict (logs/task313_confirm_results.json)
    python t313cf_confirm.py enqueue games|decide
    python t313cf_confirm.py match      MATCH / DIFFER of the t313cf_ TSVs here and on the Xeon (no names, no counts)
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
import t260_time2x as t260  # noqa: E402  (compare: the paired bootstrap over openings, BOOT 10,000)
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: rows_of, stack, fills_needed; never modified)
import t283_confirm as t283c  # noqa: E402  (micro's pins: check_micro; never modified)
import t302_recalibrate as t302  # noqa: E402  (the adopted side's chunks, its picks, its records; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (the SFNN 1536 build, ready_problem, imported_files; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds, the nonce jobs; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task313_confirm"
WORK = "work/task313/confirm"
PREFIX = "t313cf_"
FIN = "task313_fin_dk15b-full-sfnn1536-e8"
FIN_STAMPS = "work/task313/exports.json"                   # the training run's export record
REF = t302.REF                                             # task299_fin_dl15b-k175-x8-e8-fx, the adopted eval
ENGINE = f"{t309.ENGINE_DIR}/{t309.LINUX['L'][0]}"         # engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2
ENGINE_SHA = t309.LINUX["L"][1]                            # 1a66797f... (820940e, unmodified, Task 309)
SETS = std_frame.NEXT_REF_TASK302["confirm"]                       # cf858 only
ANCHORS = std_frame.NEXT_REF_TASK302["confirm_anchors"]            # tanuki 160k, aoba 56k, micro 44k
ROUTINE = ("tanuki", "aoba")
ALL3 = ("tanuki", "aoba", "micro")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 24
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 1,200
PER_ANCHOR = N_PAIRS // len(ANCHORS)                       # 400
BOOT_SEED = 31302858
VERDICTS = ("ADOPT_CANDIDATE", "NOT_CONFIRMED")
PARALLEL = 19                                              # as Tasks 309, 313 and 314
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
REF_JOB = "481_t302_frame.sh"                              # Task 302's frame job (the adopted side's games)
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t313cf_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
RESULT = "task313_confirm_results.json"
GAMES_JOB = "534_t313cf_confirm_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("535_t313cf_confirm_decide.sh", ("decide",))}
PIN = "taskset -c 16-27 nice -n 19"                        # 12-15 is Task 315's trainer; light work only
NONCE_JOBS = (*t314.NONCE_JOBS, "task313_")                # the job names task313_confirm* are nonce jobs


def stop(msg):
    raise SystemExit(f"T313CF: {msg}")


# ---------------------------------------------------------------- chunks
def picks(data):
    """Task 302's picks (checked against the sha256 it wrote with them); the three must be NEXT_REF's confirm anchors,
    std_frame's ANCHORS (the routine two) and CONFIRM_ANCHORS (micro)."""
    p = data / t302.PICKS
    rec = p.with_name(p.name + ".sha256")
    if not p.exists() or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(p):
        stop("T313CF_REF_UNUSABLE Task 302's picks.json is missing or not the file its ladder wrote")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or {k: got["picks"][k] for k in ALL3} != ANCHORS or \
            {**std_frame.ANCHORS_TASK302, **std_frame.CONFIRM_ANCHORS_TASK302} != ANCHORS:
        stop(f"T313CF_REF_UNUSABLE Task 302's picks {got['picks']} are not NEXT_REF's confirm anchors {ANCHORS}")
    return got["picks"]


def ref_chunks(data):
    """The adopted eval's 24 cf858 chunks of Task 302's frame (its routine twelve sets are left out), in its order."""
    if t302.CONF != SETS:
        stop("Task 302's confirmation set is not NEXT_REF's")
    out = [(c, t) for c, t in t302.frame_chunks(picks(data)) if any(t.name.startswith(f"{t302.PREFIX}{s}_") for s in SETS)]
    if len(out) != N_CHUNKS:
        stop(f"{len(out)} reference chunks, expected {N_CHUNKS}")
    return out


def cand_chunks(data):
    """The reference's commands with --a-bin and --a-eval changed, nothing else (checked); names t313cf_<set>_<FIN>_..."""
    out = []
    for c, t in ref_chunks(data):
        a = [str(x) for x in c]
        if a.count("--a-bin") != 1 or a.count("--a-eval") != 1 or \
                (a[a.index("--a-bin") + 1], a[a.index("--a-eval") + 1]) != (str(data / t257.ENGINE),
                                                                            str(data / "eval_dirs" / REF)):
            stop(f"{t.name} is not the adopted eval on the wide AVX2 build")
        b = list(a)
        b[b.index("--a-bin") + 1] = str(data / ENGINE)
        b[b.index("--a-eval") + 1] = str(data / "eval_dirs" / FIN)
        if not t.name.startswith(t302.PREFIX) or t.name.count(REF) != 1:
            stop(f"{t.name} is not a t302_ name with the adopted eval's name once")
        name = PREFIX + t.name[len(t302.PREFIX):].replace(REF, FIN)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-bin") + 1, a.index("--a-eval") + 1] \
                or len(a) != len(b):
            stop(f"{name}: more than the two arguments differ")
        out.append((b, t.with_name(name)))
    names = [t.name for _, t in out]
    if len(set(names)) != N_CHUNKS:
        stop("the candidate's chunk names are not unique")
    return out


CHUNK_KEY = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")


def opening_keys(names):
    """Each pair's opening: (chunk seed, pair in chunk). The three yardsticks' chunks of cf858 use the same eight seeds,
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


def header(t):
    """The first two lines of a finished TSV: the harness's record of what it played (bins, evals, seed, games, plies,
    options, go commands). Conditions only, no result."""
    with open(t, encoding="utf-8") as f:
        return [f.readline().rstrip("\n") for _ in range(2)]


def header_problem(c, t, bin_a, eval_a):
    """Why the TSV's header is not the command (seed, games, the yardstick's bin, eval and nodes, the candidate's nodes,
    the A side's bin and eval); None if it is. Paths are compared relative to the data root (the Xeon's REMOTE)."""
    a = [str(x) for x in c]
    data = std_frame.paths()[1]
    rel = lambda p: os.path.relpath(p, data)  # noqa: E731
    want = {"bin_a": f"{xeon_frame.REMOTE}/{bin_a}", "eval_dir_a(cand)": f"{xeon_frame.REMOTE}/{eval_a}",
            "bin_b": f"{xeon_frame.REMOTE}/{rel(a[a.index('--b-bin') + 1])}",
            "eval_dir_b(base)": f"{xeon_frame.REMOTE}/{rel(a[a.index('--b-eval') + 1])}",
            "seed": a[a.index("--seed") + 1], "max_games": a[a.index("--games") + 1],
            "opening_plies": a[a.index("--opening-plies") + 1], "max_plies": a[a.index("--max-plies") + 1],
            "isready_each_game": "1"}
    h = header(t)
    got = dict(x.split("=", 1) for x in h[0].split()[1:] if "=" in x)
    bad = [k for k, v in want.items() if got.get(k) != v]
    if any(x in a for x in ("--a-opt", "--b-opt")) or "extra_a=[]" not in h[1].split() or "extra_b=[]" not in h[1].split():
        bad.append("extra")                                  # Codex round 2 mid: no engine option on either side
    if f"go_a='go nodes {a[a.index('--a-nodes') + 1]}'" not in h[1] or f"go_b='go nodes {a[a.index('--b-nodes') + 1]}'" not in h[1]:
        bad.append("go")
    return bad or None


FILL_K = re.compile(r"_fill(\d+)\.tsv$")


def fill_cmd(c, f):
    """The command a fill file f of chunk command c was played with (t279c.fills_needed: --seed s + k/2, --games 100 - k)."""
    k = int(FILL_K.search(f.name)[1])
    b = [str(x) for x in c]
    b[b.index("--seed") + 1] = str(int(b[b.index("--seed") + 1]) + k // 2)
    b[b.index("--games") + 1] = str(int(b[b.index("--games") + 1]) - k)
    return b


def headers_problem(c, t, bin_a, eval_a):
    """header_problem for the chunk and each of its fills (Codex round 2 mid)."""
    if header_problem(c, t, bin_a, eval_a):
        return True
    return any(header_problem(fill_cmd(c, f), f, bin_a, eval_a) for f in t.parent.glob(f"{t.stem}_fill*.tsv"))


def anchor_of(name):
    hits = [y for y in ALL3 if f"_{y}{ANCHORS[y]}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one confirm anchor")
    return hits[0]


# ---------------------------------------------------------------- the adopted side (Task 302's games)
def fill_problems(t, records):
    """The fills of chunk t against their records (Codex r1 / stats r1 mid: the fills read with it; Codex r2 mid: a
    recorded fill is there). No name in the message: a fill's number tells where the SPRT stopped."""
    bad = []
    for f in t.parent.glob(f"{t.stem}_fill*.tsv"):
        r = records / (f.name + ".sha256")
        if not r.exists() or r.read_text(encoding="utf-8").strip() != t302.sha_file(f):
            bad.append("a fill of Task 302 is not as it recorded")
    for r in records.glob(f"{t.stem}_fill*.tsv.sha256"):
        if not (t.parent / r.name[:-len(".sha256")]).is_file():
            bad.append("a fill Task 302 recorded is missing")
    return bad


def ref_problems(repo, data, reading=False):
    """Why Task 302's games cannot be named as the adopted side now; [] if they can (report sections 3.3, 15). `reading`
    (decide, after the games): this machine's binbo-shogi is not checked (stats r1 mid 2: the games are played by the
    Xeon's binbo-shogi, checked by check_frame_xeon at every job's start, and the TSV headers are checked)."""
    bad = []
    rc = data / "work/queue/xeon/done" / (REF_JOB + ".rc")
    if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
        bad.append(f"{REF_JOB} did not end with 0")
    for c, t in ref_chunks(data):
        rec = data / t302.DONE_SHA / (t.name + ".sha256")
        if not t106.complete(t) or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(t):
            bad.append(f"chunk {t.name}")
        elif headers_problem(c, t, t257.ENGINE, f"eval_dirs/{REF}"):       # Codex round 1/2 mid: what was played, fills too
            bad.append(f"header {t.name}")
        bad += fill_problems(t, data / t302.DONE_SHA)
        if not bad:
            try:                                                  # Codex r3 mid: a fill lost with its record (rows counted, no score)
                if len(t302.frame_stack(c, t)) != GAMES:
                    bad.append("a reference chunk does not stack to its 100 games")
            except SystemExit:
                bad.append("a reference chunk does not stack to its 100 games")
    bad = list(dict.fromkeys(bad))                                # Codex r3 mid: a repeated line would count the fills
    if reading:
        # stats r2 mid: after the games only what they depend on is checked (the job's rc, the chunks' and fills'
        # sha256, their headers, the picks); the frame files here played nothing (the Xeon's were checked by
        # check_frame_xeon at each job's start), so a later change here does not void Task 302's games
        return bad
    old = json.loads((data / t302.CODE).read_text(encoding="utf-8"))["files"]
    for k, want in old.items():
        if k.endswith(".py"):
            continue                                        # Task 302's code; its games are what is read
        if k == "stamp":
            got = t302.stamped_sha(data)
        else:
            p = repo / k if k == "target/release/binbo-shogi" else (Path(k) if os.path.isabs(k) else data / k)
            got = t302.sha_file(p) if p.is_file() else None
        if got != want:
            bad.append(f"frame file {k}")
    return bad


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t313cf_confirm.py")]
    files += ["experiments/alphazero/t313cf_confirm_run.sh", "scripts/env.sh"]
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
        stop(f"T313CF_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t309.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    have = [x.strip() for x in lines if not x.startswith("#")]
    for p in (PREFIX, t302.PREFIX):          # Codex-substitute cf2 low 3: Task 302's cf858 stays sealed until this reading
        if p not in have:
            stop(f"T313CF_NOT_SEALED {p} must be in {t309.SEALED_PREFIXES} (add {PREFIX}; keep {t302.PREFIX})")


SEED_TSV = re.compile(r"_seed(\d+)_n(\d+)(?:_fill\d+)?\.tsv")   # Codex cf3 mid: fills too (they draw inside the chunk's range)
# Task 306 (reports/task306_coco_calibrate.md section 1, stage 2) played the adopted eval against another yardstick
# (COCO) on cf846 .. cf858's openings on purpose (to compare yardsticks on the same openings); not a confirmation, and
# none of the three yardsticks here. Its COCO games of the adopted eval (t306_, _coco, the adopted eval's name) are
# allowed; any other name on cf858's openings stops.
FRESH_OK = (t302.PREFIX, PREFIX)


def fresh_ok(name):
    """Task 302's, this tool's, and Task 306's COCO games only (stats cf1 low 4: not any t306_ name)."""
    return name.startswith(FRESH_OK) or (name.startswith("t306_") and "_coco" in name and f"_{REF}_" in name)


def fresh_check(logs, remote_names=()):
    """cf858 is the first confirmation against the adopted eval (report section 3.3: once): no TSV here or on the Xeon
    (.tsv, .tsv.part, .tsv.bad-...) but Task 302's (t302_), Task 306's (t306_, above) and this tool's (t313cf_) draws
    cf858's openings (a chunk with seed s and n games draws s .. s + n/2 - 1). Names only, no result."""
    mine = sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        m = SEED_TSV.search(name)
        if m and not fresh_ok(name) and \
                overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(name)
    if other:
        # Codex cf5 mid: chunk names only (a fill's name, even with its number hidden, tells that and how often a
        # chunk was stopped): strip _fill<k> and what follows .tsv, then dedupe
        chunks = sorted({re.sub(r"(_fill\d+)?\.tsv.*$", "", x) for x in other})
        stop(f"T313CF_NOT_FRESH cf858's openings were played by another task: {chunks[:3]}")


def remote_tsv_names():
    """The Xeon's TSV names (read only, for fresh_check)."""
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T313CF_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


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
    bad = ref_problems(repo, data)
    if bad:
        stop(f"T313CF_REF_UNUSABLE {bad[:5]}")
    cand_chunks(data)
    t283c.check_micro(False)
    fresh_check(std_frame.paths()[2], remote_tsv_names())
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T313CF_START_HEAD {check_code(repo, data)['head']} chunks={N_CHUNKS} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(mine, job, start):
    """t314.xeon for one engine and one net: copied to the same relative path on the Xeon, checked to answer one clean
    readyok first, then one remote job (Task 250's lock)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T313CF_JOB_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    t283c.check_micro(True)                                  # micro here and on the Xeon as pinned (t302's check)
    left = unexpected_option_files(xeon_frame.remote_option_files(mine))
    if left:
        stop(f"T313CF_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{FIN}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{FIN}/nn.bin | cut -c1-64; echo ===; "
                       f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{FIN}\\nsetoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\n"
                       f"isready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; echo \"=== rc=$?\"",
                       check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T313CF_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T313CF_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, FIN, mine, PARALLEL, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T313CF_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T313CF_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T313CF_[A-Z_]+|T279C|T250_[A-Z_]+|T302_[A-Z_]+|T283C[A-Z_]*)")
CHUNK_NAME = re.compile(r"((?:t313cf|t302)_cf8\d\d_\S+?_n100)")


def allowed_option_files():
    """Codex cf3 high: micro reads its pinned eval_options.txt (t283_confirm.MICRO_SHA; checked by check_micro(True)
    just before, here and on the Xeon; Task 302's adopted side played with the same file). Only that one is allowed."""
    return {f"{xeon_frame.REMOTE}/{t283c.MICRO_DIR}/eval_options.txt"}


def unexpected_option_files(found):
    return sorted(set(found) - allowed_option_files())


def stop_line(e):
    """The one line a person may read after a stop (Codex round 2 mid): a fixed code and the chunk's name only, no
    number from the text (a game index or a fill's number tells where the SPRT stopped)."""
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    """A fill's number is where the SPRT stopped a chunk (it tells the score): STOP lines carry the chunk only."""
    return re.sub(r"_fill\d+", "_fill###", str(text))


def check_used_sha(data, tsvs, records=None):
    """Codex round 1 mid: every file the reading uses has the sha256 recorded when the games job first saw it."""
    for t in tsvs:
        rec = (records or data / DONE_SHA) / (t.name + ".sha256")
        if not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(t):
            stop(f"T313CF_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


def own_tsvs(logs):
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
    """As t302.check_done_sha: each finished TSV's sha256 is recorded when first seen; another one later stops."""
    d = data / DONE_SHA
    d.mkdir(parents=True, exist_ok=True)
    bad = []
    for t in tsvs:
        if not t106.complete(t):
            continue
        rec, h = d / (t.name + ".sha256"), t302.sha_file(t)
        if rec.exists():
            if rec.read_text(encoding="utf-8").strip() != h:
                bad.append(t.name)
        else:
            tmp = rec.with_suffix(".tmp")
            tmp.write_text(h + "\n", encoding="utf-8")
            os.replace(tmp, rec)
    if bad:
        stop(f"T313CF_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def cand_rows(c, t):
    """A candidate chunk with its fills: all 100 games, no fault game (t302.frame_stack's rule, with this task's word)."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T313CF_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t302.error_games(rows):
        stop(f"T313CF_FAULT {t.name}: error games (with its fills)")
    return rows


def games():
    """The 24 chunks in one job, then up to FILL_ROUNDS rounds of fills, then the mark GAMES_DONE. Run again after a
    stop: finished files are kept."""
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    out = data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            bad = ref_problems(repo, data)
            if bad:
                stop(f"T313CF_REF_UNUSABLE {bad[:5]}")
            fresh_check(logs, remote_tsv_names())
            chunks = cand_chunks(data)
            check_done_sha(data, own_tsvs(logs))
            xeon(chunks, "task313_confirm", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill (t302's order)
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T313CF_FAULT {t.name}: {str(e)[:80]}")
                if t302.error_games(rows):
                    stop(f"T313CF_FAULT {t.name}: {t302.error_games(rows)} error games")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T313CF_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T313CF_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
                xeon(fills, f"task313_confirm_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(cand_rows(c, t)) != GAMES:
                    stop(f"T313CF_SHORT {t.name}")
            check_code(repo, data)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)     # the detail (sealed: not the line read after a stop)
            print(stop_line(e), file=f)                           # the last line: the one read after a stop
        stop(f"T313CF_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T313CF_JOB_DONE task313_confirm", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T313CF_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdict (report section 3.3)
def rule(routine_point, micro_point):
    """Section 3.3 / Task 302's rule A: both point estimates strictly above 0 (t299_confirm.rule, unchanged)."""
    return VERDICTS[0] if routine_point > 0 and micro_point > 0 else VERDICTS[1]


def positions(names, which):
    """The pair positions (50 a chunk, in chunk order) of the chunks against the yardsticks in `which`."""
    per = GAMES // 2
    return np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) in which])


def compare_routine(a, b, names, seed):
    """The routine two pooled (800 pairs): the point is t260.delta's on all of them (as t299_confirm's t260.compare on
    the routine slice); the interval (a description) draws the 400 openings with both their routine pairs together
    (t313_judge.compare_openings' unit)."""
    pos = positions(names, ROUTINE)                                              # the 800 routine pair positions
    groups = np.array([[g["tanuki"], g["aoba"]] for g in opening_keys(names)])   # (400, 2) pair positions
    if len(pos) != 2 * PER_ANCHOR or sorted(groups.ravel().tolist()) != sorted(pos.tolist()):
        stop("the routine two are not 800 pairs of 400 openings")
    at = {int(p): i for i, p in enumerate(pos)}                                  # position in a -> position in a[pos]
    groups = np.vectorize(at.__getitem__)(groups)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    d, db = t260.delta(a[pos], b[pos], idx)          # t258.delta's point is on the arrays given: the 800 pairs only
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(pos), dropped=0, openings=len(groups), unit="opening")


def compare_all(a, b, names, seed):
    """The three pooled (a description, stats cf3 low 1): the 400 openings drawn with their three pairs together."""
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
    res = dict(task=TAG, candidate=FIN, ref=REF, sets=list(SETS), anchors=ANCHORS, routine=routine, micro=micro,
               verdict=rule(routine["delta"], micro["delta"]),
               rule="ADOPT_CANDIDATE iff routine.delta > 0 and micro.delta > 0 (point estimates; intervals described)")
    elo = t257.g.t240.elo
    res["desc"] = {"all_three": compare_all(a, b, names, BOOT_SEED + 2)}
    for k, y in enumerate(ALL3):
        idx = positions(names, (y,))
        # stats cf2 low 1: micro's description is the rule's micro (same seed, one interval for one quantity)
        r = dict(micro) if y == "micro" else t260.compare(a[idx], b[idx], BOOT_SEED + 3 + k)
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        res["desc"][y] = r
    return res


def load_pairs(repo, data):
    bad = ref_problems(repo, data, reading=True)
    if bad:
        stop(f"T313CF_REF_UNUSABLE {bad[:5]}")
    cand, ref = cand_chunks(data), ref_chunks(data)
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        stop(f"T313CF_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for (c, t), (d, u) in zip(cand, ref):
        if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}") or headers_problem(d, u, t257.ENGINE, f"eval_dirs/{REF}"):
            stop(f"T313CF_HEADER {t.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand for p in (t, *t.parent.glob(f"{t.stem}_fill*.tsv"))])
    sa = [cand_rows(c, t) for c, t in cand]
    sb = [t302.frame_stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != GAMES]
    if short:
        stop(f"T313CF_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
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
        if not (data / GAMES_DONE).exists():
            stop(f"T313CF_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T313CF_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        try:
            a, b, names = load_pairs(repo, data)
            res = judge(a, b, names)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T313CF_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_games="Task 302's cf858 (t302_ TSVs with its fills), not played again", boot_seed=BOOT_SEED,
                   at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T313CF_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    """A job whose .rc says 0 is not queued again, except when its mark is gone: `games` without games_done (Codex r3
    mid), `decide` without the results file (Codex cf4 mid: after a failed post-run check the unopened results file is
    moved aside, then decide is queued again)."""
    return rc_text.split()[:1] == ["0"] and marked


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T313CF_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        # Codex r3 mid: a games job that ended with 0 is queued again when its mark was removed (report section 10: after
        # T313CF_INCOMPLETE / a moved-aside chunk, remove games_done, then enqueue games)
        mark = (data / GAMES_DONE) if key == "games" else (std_frame.paths()[2] / RESULT)
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark.exists()):
            print(f"T313CF_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T313CF_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t313cf_confirm.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T313CF_ENQUEUED {job}", flush=True)


def match():
    """The t313cf_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    import xeon_frame
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t302.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T313CF_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T313CF_MATCH {'MATCH' if t302.digest_lines(here) == t302.digest_lines(there) else 'DIFFER'} "
          f"{t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test
def selftest():
    """Stats r2 low 4: the bootstrap runs at 1,000 draws here (the rule's 10,000 is only in decide)."""
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_CHUNKS == 24 and N_PAIRS == 1200 and PER_ANCHOR == 400 and set(SETS) == {"cf858"}
    assert SETS["cf858"] == std_frame.spaced_set(20858000) == t302.CONF["cf858"]
    assert ANCHORS == {"tanuki": 160_000, "aoba": 56_000, "micro": 44_000} and REF == "task299_fin_dl15b-k175-x8-e8-fx"
    assert ENGINE == "engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" and ENGINE_SHA.startswith("1a66797f")
    assert "task313_" in NONCE_JOBS and "task314_" in NONCE_JOBS and "task302_" in NONCE_JOBS
    assert all(n.startswith(("534_", "535_")) for n, _ in JOBS.values()) and "t313cf_confirm.py" in __file__
    ref, cand = ref_chunks(data), cand_chunks(data)
    assert len(ref) == len(cand) == N_CHUNKS
    for (c, t), (d, u) in zip(ref, cand):
        a, b = [str(x) for x in c], [str(x) for x in d]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-bin", "--a-eval"], t.name
        assert b[b.index("--a-bin") + 1] == str(data / ENGINE) and b[b.index("--a-eval") + 1] == str(data / "eval_dirs" / FIN)
        assert a[-2:] == ["--isready-each-game", "1"] and a[a.index("--a-nodes") + 1] == str(std_frame.NODES)
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)])
        assert t.name.startswith(f"{t302.PREFIX}cf858_") and int(a[a.index("--seed") + 1]) in SETS["cf858"]
        assert u.name.startswith(PREFIX) and FIN in u.name and REF not in u.name and u.name[len(PREFIX):] == \
            t.name[len(t302.PREFIX):].replace(REF, FIN)
    assert all(sum(anchor_of(t.name) == y for _, t in cand) == 8 for y in ALL3)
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
    # better on the routine two only / on micro only: NOT_CONFIRMED; the slices do not leak into each other
    ro = judge(np.where(mask(ROUTINE), up, b), b, names)
    assert ro["routine"]["delta"] > 10 and ro["micro"]["delta"] == 0 and ro["verdict"] == "NOT_CONFIRMED"
    mo = judge(np.where(mask(("micro",)), up, b), b, names)
    assert mo["micro"]["delta"] > 10 and mo["routine"]["delta"] == 0 and mo["verdict"] == "NOT_CONFIRMED"
    tk = judge(np.where(mask(("tanuki",)), up, b), b, names)["desc"]
    assert r["desc"]["micro"]["ci"] == r["micro"]["ci"] and r["desc"]["micro"]["delta"] == r["micro"]["delta"]
    assert tk["tanuki"]["delta"] > 10 and tk["aoba"]["delta"] == 0.0 and tk["micro"]["delta"] == 0.0
    # the routine point is the pooled 800 pairs' (t299_confirm: t260.compare on the routine slice)
    pos = positions(names, ROUTINE)
    assert abs(r["routine"]["delta"] - t260.compare(up[pos], b[pos], 5)["delta"]) < 1e-9
    assert pair_scores([[{"score": 1.0}, {"score": 0.0}], [{"score": 0.5}, {"score": 0.5}]]).tolist() == [0.5, 0.5]
    # each opening is played once against each of the three yardsticks
    g = opening_keys(names)
    assert len(g) == PER_ANCHOR and all(set(x) == set(ALL3) for x in g)
    assert sorted(i for x in g for i in x.values()) == list(range(N_PAIRS))
    # the fresh check: another task's TSV on cf858's openings stops; Task 302's and this tool's do not
    import tempfile
    from pathlib import Path as _P
    with tempfile.TemporaryDirectory() as td:
        lg = _P(td)
        s0 = SETS["cf858"][3]
        fresh_check(lg, [f"t302_cf858_x_seed{s0}_n100.tsv", f"{PREFIX}cf858_x_seed{s0}_n100.tsv",
                         f"t306_cf858_{REF}_coco80000_c03_seed{s0}_n100.tsv",
                         f"t999_x_seed{s0 + 50}_n100.tsv", f"t999_x_seed{s0 - 1}_n2.tsv"])
        for bad in (f"t999_x_seed{s0 + 49}_n100.tsv", f"t999_x_seed{s0 - 1}_n4.tsv.part",
                    f"t306_cf858_x_tanuki160000_c03_seed{s0}_n100.tsv",
                    f"t306_cf858_other_coco80000_c03_seed{s0}_n100.tsv",
                    f"t999_x_c03_seed{s0}_n100_fill064.tsv", f"t999_x_c03_seed{s0}_n100_fill064.tsv.part"):
            try:
                fresh_check(lg, [bad])
                raise AssertionError(f"{bad} was not seen")
            except SystemExit as e_:
                assert "T313CF_NOT_FRESH" in str(e_) and "fill" not in str(e_) and ".tsv" not in str(e_)   # Codex cf4/cf5
        try:                                          # Codex cf5 mid: a chunk and its two fills show as one chunk name
            fresh_check(lg, [f"t999_x_c03_seed{s0}_n100.tsv", f"t999_x_c03_seed{s0}_n100_fill064.tsv",
                             f"t999_x_c03_seed{s0}_n100_fill080.tsv.part"])
            raise AssertionError("not seen")
        except SystemExit as e_:
            assert str(e_).endswith(f"['t999_x_c03_seed{s0}_n100']"), str(e_)
        (lg / f"t999_x_seed{s0}_n100.tsv").write_text("")
        try:
            fresh_check(lg, [])
            raise AssertionError("a local TSV was not seen")
        except SystemExit as e_:
            assert "T313CF_NOT_FRESH" in str(e_)
    # Codex round 1 mid: STOP lines hide a fill's number
    assert hide_fill("t313cf_cf858_x_micro44000_c00_seed1_n100_fill064.tsv") == \
        "t313cf_cf858_x_micro44000_c00_seed1_n100_fill###.tsv"
    # Codex round 1 mid: the TSV's header (what was played) must be the command; one other yardstick budget stops it
    import tempfile
    c, t = cand[0]
    a_ = [str(x) for x in c]
    rel = lambda q: os.path.relpath(q, data)  # noqa: E731
    line1 = (f"yane-vs-yane-ex bin_a={xeon_frame.REMOTE}/{ENGINE} eval_dir_a(cand)={xeon_frame.REMOTE}/eval_dirs/{FIN} "
             f"bin_b={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-bin') + 1])} "
             f"eval_dir_b(base)={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-eval') + 1])} seed={a_[a_.index('--seed') + 1]} "
             f"max_games=100 opening_plies=6 max_plies=320 isready_each_game=1")
    line2 = (f"yane_options=USI_OwnBook:false,Threads:1 extra_a=[] extra_b=[] go_a='go nodes 100000' "
             f"go_b='go nodes {a_[a_.index('--b-nodes') + 1]}'")
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "h.tsv")
        open(f, "w").write(line1 + "\n" + line2 + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") is None
        assert header_problem(c, f, t257.ENGINE, f"eval_dirs/{REF}")           # the other side's bin and eval
        open(f, "w").write(line1 + "\n" + line2.replace("go nodes 160000", "go nodes 56000").replace("go nodes 56000'", "go nodes 1'") + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") == ["go"]
        open(f, "w").write(line1.replace("max_games=100", "max_games=50") + "\n" + line2 + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") == ["max_games"]
    # Codex round 2: extra options and fills' headers; the STOP line; the fingerprint check
    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path as _P
        tdp = _P(td)
        f = tdp / "x_cf846_y_tanuki160000_c00_seed1_n100.tsv"
        f.write_text(line1 + "\n" + line2.replace("extra_b=[]", "extra_b=[USI_Hash=64]") + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") == ["extra"]
        f.write_text(line1 + "\n" + line2 + "\n")
        g_ = tdp / f"{f.stem}_fill064.tsv"
        seed0 = int(a_[a_.index("--seed") + 1])
        g_.write_text(line1.replace(f"seed={seed0}", f"seed={seed0 + 32}").replace("max_games=100", "max_games=36")
                      + "\n" + line2 + "\n")
        assert not headers_problem(c, f, ENGINE, f"eval_dirs/{FIN}")
        g_.write_text(line1.replace(f"seed={seed0}", f"seed={seed0 + 32}").replace("max_games=100", "max_games=36")
                      + "\n" + line2.replace("go_a='go nodes 100000'", "go_a='go nodes 1'") + "\n")
        assert headers_problem(c, f, ENGINE, f"eval_dirs/{FIN}")
        rec = tdp / "rec"
        rec.mkdir()
        (rec / (f.name + ".sha256")).write_text(t302.sha_file(f) + "\n")
        check_used_sha(data, [f], rec)
        f.write_text(line1 + "\n" + line2 + "\nchanged\n")
        try:
            check_used_sha(data, [f], rec)
            raise AssertionError("a changed TSV was read")
        except SystemExit as e:
            assert "T313CF_TSV_CHANGED" in str(e)
    # stats r2: the fills' records (fill_problems) and the reading's checks (reading=True skips the frame files)
    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path as _P
        tdp, rec = _P(td), _P(td) / "rec"
        rec.mkdir()
        t0 = tdp / "t302_cf846_a_c00_seed1_n100.tsv"
        t0.write_text("x\n")
        f1 = tdp / "t302_cf846_a_c00_seed1_n100_fill064.tsv"
        f1.write_text("y\n")
        assert fill_problems(t0, rec) == ["a fill of Task 302 is not as it recorded"]
        (rec / (f1.name + ".sha256")).write_text(t302.sha_file(f1) + "\n")
        assert fill_problems(t0, rec) == []
        f1.write_text("z\n")
        assert fill_problems(t0, rec) == ["a fill of Task 302 is not as it recorded"]
        f1.unlink()
        assert fill_problems(t0, rec) == ["a fill Task 302 recorded is missing"]
    real_sha, real_ref = t302.sha_file, ref_chunks
    two = ref[:2]
    globals()["ref_chunks"] = lambda _d: two                  # two chunks keep the test short (the push's 10 s rule)
    t302.sha_file = lambda q: "changed" if "tsuyouraou11" in str(q) else real_sha(q)   # a frame file here changed
    try:
        assert any(x.startswith("frame file") for x in ref_problems(repo, data))
        assert ref_problems(repo, data, reading=True) == []
    finally:
        t302.sha_file = real_sha
        globals()["ref_chunks"] = real_ref
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)        # Codex r3 mid
    assert already_done("decide", "0 x", True) and not already_done("decide", "0 x", False)       # Codex cf4 mid
    assert not already_done("games", "1 x", True) and not already_done("decide", "1 x", True)
    e_ = SystemExit("T313CF: T313CF_FAULT t313cf_cf858_task313_fin_x_micro44000_c03_seed20858300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == "STOP SystemExit T313CF_FAULT t313cf_cf858_task313_fin_x_micro44000_c03_seed20858300_n100"
    assert stop_line(ValueError("rows 0..63 of t313cf_cf858_z_aoba56000_c01_seed1_n100_fill064.tsv")) == \
        "STOP ValueError ? t313cf_cf858_z_aoba56000_c01_seed1_n100"
    # Codex cf3 high: micro's pinned eval_options.txt is the one option file allowed on the Xeon
    mf = f"{xeon_frame.REMOTE}/{t283c.MICRO_DIR}/eval_options.txt"
    assert unexpected_option_files([mf]) == [] and unexpected_option_files([]) == []
    assert unexpected_option_files([mf, f"{xeon_frame.REMOTE}/eval_dirs/{FIN}/eval_options.txt"]) == \
        [f"{xeon_frame.REMOTE}/eval_dirs/{FIN}/eval_options.txt"]
    assert unexpected_option_files([f"{xeon_frame.REMOTE}/{t283c.MICRO_DIR}/engine_options.txt"])
    assert stop_line(SystemExit("T283C: micro differs from its pin: ['Xeon x']")) == "STOP SystemExit T283C -"
    assert stop_line(ValueError("t302_cf858_z_tanuki160000_c01_seed1_n100.tsv")) == \
        "STOP ValueError ? t302_cf858_z_tanuki160000_c01_seed1_n100"
    print(f"T313CF_SELFTEST ok chunks={len(cand)} pairs={N_PAIRS}", flush=True)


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
    elif cmd == "match":
        match()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
