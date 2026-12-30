#!/usr/bin/env python3
"""Task 313 section 17 (reports/task313_sfnn_full.md): a description, no verdict word. The same 1536 net played again
at 61,200 nodes (CAND_NODES: 0.612 x 100k, the multi-thread speed ratio at 28 threads of reports/engine_speed_1536.md
section 8, fixed before the run) on the same frame against the adopted eval at 100k (Task 302's games, not played
again). Copied from t313n_judge.py (section 13, 70k); what changed: names (t313m_, task313_n61_judge,
work/task313/judge_n61, jobs 536/537, T313M), CAND_NODES, the boot seed and the result's predictions.

The head of t313n_judge.py, kept for the record (its 70k words describe that run only; this copy plays CAND_NODES = 61,200):
Task 313 section 13 (reports/task313_sfnn_full.md): a description, no verdict word. The same 1536 net played again
at 70k nodes (CAND_NODES: 0.70, the speed ratio fixed before the run) on the same frame against the adopted eval at
100k (Task 302's games, not played again). Copied from t313_judge.py; what changed: names (t313n_, task313_n70_judge,
work/task313/judge_n70, jobs 532/533, T313N), --a-nodes, the boot seed and the result (no verdict word).

The original head:
Task 313 section 3.1: the yardstick verdict of task313_fin_dk15b-full-sfnn1536-e8
(SFNN 1536, the self-relabelled 3.2 billion rows) against the adopted eval task299_fin_dl15b-k175-x8-e8-fx, in the
frame Task 302 recalibrated (std_frame.NEXT_REF_TASK302): the twelve sets cf846 .. cf857, tanuki- @160k and AobaNNUE @56k,
100k nodes, default hash, --isready-each-game 1, 192 chunks x 100 games, 9,600 opening pairs.

This is the first verdict against the adopted eval pre-registered after Task 302, so it names the twelve sets as its own
and does NOT play the adopted side again: the adopted eval's games are Task 302's frame (t302_ TSVs, with its fills),
read as they are. They may be used only if Task 302's frame job ended with 0, every reference chunk has the sha256
Task 302 recorded, and the frame files (binbo-shogi, the wide build, the yardsticks, the adopted nn.bin and its stamp)
have the fingerprints of Task 302's first start (work/task302/code.json); otherwise T313M_REF_UNUSABLE (the report:
the adopted side is then played again, by a separate reviewed change, not by this tool).

The candidate's 192 commands are the reference's with three arguments changed (this copy: --a-nodes 70k too): --a-bin (Task 309's unmodified 820940e
SFNN 1536 Linux AVX2 build, 1a66797f..., the same one Task 309's equal-node arm used) and --a-eval (this task's
export). Node-fixed games read the same on the rewritten builds (Task 312 section 2.4), so which build plays does not
change the reading; it is described. The Xeon part is t314_deep.xeon's (itself t309's, reviewed and run 12/1-12/3):
the engine and the net copied to the same relative path, checked by sha256 and one clean readyok, then Task 250's
lock, pre_import and remote_run. Chunks the harness's SPRT stopped are filled (t279_confirm.fills_needed / stack:
the same openings and colours from the stopped game on), up to FILL_ROUNDS rounds, as Task 302's frame did.

Sealed (as Task 314): the monitor page hides t313m_ TSVs (sealed_prefixes.txt), the games job's whole output (the fill
rounds' counts tell how many chunks the SPRT stopped) goes to work/task313/judge_n61/games.txt, the queue log gets fixed
marks only (T313M_JOB_DONE task313_n61_judge, T313M_GAMES_DONE, or T313M_GAMES_STOPPED); decide writes the results file
and prints only T313M_RESULT written (or T313M_READ_STOPPED, detail in decide_stop.txt).

Resuming: `games` may be queued again after a stop or a fault; pre_import takes the finished chunks and
fills, a .part is played again from its start; the run goes on only when the watched code, the engine and the net have
the sha256 of the first `start` (work/task313/judge_n61/start_code.json); otherwise T313M_CHANGED. Each finished t313m_ TSV's
sha256 is recorded when first seen; a later start that finds another stops (T313M_TSV_CHANGED).

    python t313m_judge.py selftest       names, commands, the reference's checks, the reading on made-up numbers
    python t313m_judge.py start          once: the watched code, the engine and the net (needs everything committed)
    python t313m_judge.py games          the Xeon: the 192 chunks, then the fills (a queue job)
    python t313m_judge.py decide         once: the description (logs/task313m_judge_results.json)
    python t313m_judge.py enqueue games|decide
    python t313m_judge.py match          MATCH / DIFFER of the t313m_ TSVs here and on the Xeon (no names, no counts)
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
import t302_recalibrate as t302  # noqa: E402  (the adopted side's chunks, its picks, its records; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (the SFNN 1536 build, ready_problem, imported_files; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds, the nonce jobs; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task313"
WORK = "work/task313/judge_n61"
PREFIX = "t313m_"
FIN = "task313_fin_dk15b-full-sfnn1536-e8"
FIN_STAMPS = "work/task313/exports.json"                   # the training run's export record
REF = t302.REF                                             # task299_fin_dl15b-k175-x8-e8-fx, the adopted eval
ENGINE = f"{t309.ENGINE_DIR}/{t309.LINUX['L'][0]}"         # engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2
ENGINE_SHA = t309.LINUX["L"][1]                            # 1a66797f... (820940e, unmodified, Task 309)
SETS = std_frame.NEXT_REF_TASK302["sets"]                          # cf846 .. cf857
ANCHORS = std_frame.NEXT_REF_TASK302["anchors"]                    # tanuki 160k, aoba 56k
ROUTINE = ("tanuki", "aoba")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 192
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 9,600
BOOT_SEED = 31302319
CONV_PRED = -23.5                                          # section 17's prediction (201 log2 r from 100k), fixed before the run
INTERP_PRED = -0.9                                         # section 17: the line through the 100k and 70k results (opened), extrapolated to 0.612, fixed before the run
CAND_NODES = 61_200                                        # 0.612 x 100k: the 28-thread speed ratio, fixed before the run
SIGMA = 7.6                                                # the report's training noise (one seed per side), described
PARALLEL = 19                                              # as Tasks 309 and 314
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop
REF_JOB = "481_t302_frame.sh"                              # Task 302's frame job (the adopted side's games)
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t313m_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
RESULT = "task313m_judge_results.json"
GAMES_JOB = "536_t313m_judge_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("537_t313m_judge_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t314.NONCE_JOBS, "task313_")


def stop(msg):
    raise SystemExit(f"T313M: {msg}")


# ---------------------------------------------------------------- chunks
def picks(data):
    """Task 302's picks (checked against the sha256 it wrote with them); the routine two must be NEXT_REF's anchors."""
    p = data / t302.PICKS
    rec = p.with_name(p.name + ".sha256")
    if not p.exists() or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(p):
        stop("T313M_REF_UNUSABLE Task 302's picks.json is missing or not the file its ladder wrote")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or {k: got["picks"][k] for k in ROUTINE} != ANCHORS or std_frame.ANCHORS_TASK302 != ANCHORS:   # stats r1 low 2
        stop(f"T313M_REF_UNUSABLE Task 302's picks {got['picks']} are not NEXT_REF's anchors {ANCHORS}")
    return got["picks"]


def ref_chunks(data):
    """The adopted eval's 192 routine chunks of Task 302's frame (its cf858 chunks are left out), in its order."""
    if t302.SETS != SETS:
        stop("Task 302's sets are not NEXT_REF's")
    out = [(c, t) for c, t in t302.frame_chunks(picks(data)) if any(t.name.startswith(f"{t302.PREFIX}{s}_") for s in SETS)]
    if len(out) != N_CHUNKS:
        stop(f"{len(out)} reference chunks, expected {N_CHUNKS}")
    return out


def cand_chunks(data):
    """The reference's commands with --a-bin and --a-eval changed, and --a-nodes to CAND_NODES, nothing else (checked); names t313m_<set>_<FIN>_..."""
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
        if a.count("--a-nodes") != 1 or a[a.index("--a-nodes") + 1] != str(std_frame.NODES):
            stop(f"{t.name}: the adopted side is not at {std_frame.NODES} nodes")
        b[b.index("--a-nodes") + 1] = str(CAND_NODES)
        if not t.name.startswith(t302.PREFIX) or t.name.count(REF) != 1:
            stop(f"{t.name} is not a t302_ name with the adopted eval's name once")
        name = PREFIX + t.name[len(t302.PREFIX):].replace(REF, FIN)
        if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != \
                sorted([a.index("--a-bin") + 1, a.index("--a-eval") + 1, a.index("--a-nodes") + 1]) or len(a) != len(b):
            stop(f"{name}: more than the three arguments differ")
        out.append((b, t.with_name(name)))
    names = [t.name for _, t in out]
    if len(set(names)) != N_CHUNKS:
        stop("the candidate's chunk names are not unique")
    return out


CHUNK_KEY = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")


def opening_keys(names):
    """Each pair's opening: (chunk seed, pair in chunk). The two yardsticks' chunks of a set use the same eight seeds, so
    every opening has exactly two pairs, one per yardstick (checked). Codex round 1 high: the bootstrap draws openings."""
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
    hits = [y for y in ROUTINE if f"_{y}{ANCHORS[y]}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one routine anchor")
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
    """Why Task 302's games cannot be named as the adopted side now; [] if they can (report section 3.1). `reading`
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
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t313m_judge.py")]
    files += ["experiments/alphazero/t313m_judge_run.sh", "scripts/env.sh"]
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
        stop(f"T313M_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t309.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T313M_NOT_SEALED add {PREFIX} to {t309.SEALED_PREFIXES} before any game")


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
        stop(f"T313M_REF_UNUSABLE {bad[:5]}")
    cand_chunks(data)
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T313M_START_HEAD {check_code(repo, data)['head']} chunks={N_CHUNKS} anchors={ANCHORS}", flush=True)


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
        print(f"T313M_JOB_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        stop(f"T313M_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{FIN}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{FIN}/nn.bin | cut -c1-64; echo ===; "
                       f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{FIN}\\nsetoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\n"
                       f"isready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; echo \"=== rc=$?\"",
                       check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T313M_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T313M_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, FIN, mine, PARALLEL, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T313M_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T313M_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T313M_[A-Z_]+|T279C|T250_[A-Z_]+|T302_[A-Z_]+)")
CHUNK_NAME = re.compile(r"(t3(?:13m|02)_cf8\d\d_\S+?_n100)")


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
            stop(f"T313M_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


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
        stop(f"T313M_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def cand_rows(c, t):
    """A candidate chunk with its fills: all 100 games, no fault game (t302.frame_stack's rule, with this task's word)."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T313M_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t302.error_games(rows):
        stop(f"T313M_FAULT {t.name}: error games (with its fills)")
    return rows


def games():
    """The 192 chunks in one job, then up to FILL_ROUNDS rounds of fills, then the mark GAMES_DONE. Run again after a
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
                stop(f"T313M_REF_UNUSABLE {bad[:5]}")
            chunks = cand_chunks(data)
            check_done_sha(data, own_tsvs(logs))
            xeon(chunks, "task313_n61_judge", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill (t302's order)
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T313M_FAULT {t.name}: {str(e)[:80]}")
                if t302.error_games(rows):
                    stop(f"T313M_FAULT {t.name}: {t302.error_games(rows)} error games")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T313M_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T313M_FILL_LEFT after {FILL_ROUNDS} rounds; stopped")
                xeon(fills, f"task313_n61_judge_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(cand_rows(c, t)) != GAMES:
                    stop(f"T313M_SHORT {t.name}")
            check_code(repo, data)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)     # the detail (sealed: not the line read after a stop)
            print(stop_line(e), file=f)                           # the last line: the one read after a stop
        stop(f"T313M_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T313M_JOB_DONE task313_n61_judge", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T313M_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the reading (report section 17: a description, no verdict word)
def compare_openings(a, b, names, seed):
    """t260.compare with the opening as the bootstrap unit (Codex round 1 high): each draw takes 4,800 openings with
    replacement and both yardsticks' pairs of each, so the yardsticks weigh half each in every draw and their shared
    openings stay together. The point estimate is t260's (all 9,600 pairs)."""
    groups = np.array(opening_keys(names))                  # (4800, 2) pair positions
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    d, db = t260.delta(a, b, idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(a), dropped=0, openings=len(groups), unit="opening")


def pair_scores(stacks):
    return np.array([p for rows in stacks for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])


def judge(a, b, names):
    """The descriptions (no verdict word) from pair scores in chunk order (50 pairs a chunk)."""
    main = compare_openings(a, b, names, BOOT_SEED)
    lo, hi = main["ci"]
    se = (hi - lo) / (2 * 1.96)                              # no verdict word (section 17: a description)
    res = dict(task=TAG + "_n61", candidate=FIN, ref=REF, sets=list(SETS), anchors=ANCHORS, **main,
               candidate_nodes=CAND_NODES, ref_nodes=std_frame.NODES,
               reading="a description (section 17): no verdict word, not used for section 3.3",
               conversion=dict(predicted=CONV_PRED, gap=main["delta"] - CONV_PRED,
                               note="d_n + 201 log2 r (201 from A03 / Task 224, the old yardsticks) with d_n +118.89 (section 12) and r 0.612; the conversion is not judged"),
               interpolation=dict(predicted=INTERP_PRED, gap=main["delta"] - INTERP_PRED,
                                  note="the line in log2 r through +118.89 at r 1 (section 12) and +31.88 at r 0.70 (section 13.2), extrapolated to r 0.612; not judged"))
    res["with_training_noise"] = dict(se=se, sigma=SIGMA, range=[main["delta"] - 1.96 * (se * se + SIGMA ** 2) ** 0.5,
                                                                 main["delta"] + 1.96 * (se * se + SIGMA ** 2) ** 0.5],
                                      note="a description: one seed on each side, sigma from HalfKP 512 (not measured "
                                           "for SFNN 1536)")
    per = GAMES // 2
    elo = t257.g.t240.elo
    res["per_anchor"] = {}
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) == y])
        r = t260.compare(a[idx], b[idx], BOOT_SEED + 1 + k)
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        res["per_anchor"][y] = r
    return res


def load_pairs(repo, data):
    bad = ref_problems(repo, data, reading=True)
    if bad:
        stop(f"T313M_REF_UNUSABLE {bad[:5]}")
    cand, ref = cand_chunks(data), ref_chunks(data)
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        stop(f"T313M_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for (c, t), (d, u) in zip(cand, ref):
        if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}") or headers_problem(d, u, t257.ENGINE, f"eval_dirs/{REF}"):
            stop(f"T313M_HEADER {t.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand for p in (t, *t.parent.glob(f"{t.stem}_fill*.tsv"))])
    sa = [cand_rows(c, t) for c, t in cand]
    sb = [t302.frame_stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != GAMES]
    if short:
        stop(f"T313M_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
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
            stop(f"T313M_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T313M_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        try:
            a, b, names = load_pairs(repo, data)
            res = judge(a, b, names)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T313M_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_games="Task 302's frame (t302_ TSVs with its fills), not played again", boot_seed=BOOT_SEED,
                   at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T313M_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    """A job whose .rc says 0 is not queued again, except `games` whose mark games_done was removed (Codex r3 mid)."""
    return rc_text.split()[:1] == ["0"] and (key != "games" or marked)


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T313M_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        # Codex r3 mid: a games job that ended with 0 is queued again when its mark was removed (report section 10: after
        # T313M_INCOMPLETE / a moved-aside chunk, remove games_done, then enqueue games)
        if already_done(key, rc_file.read_text(encoding="utf-8"), (data / GAMES_DONE).exists()):
            print(f"T313M_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T313M_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t313m_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T313M_ENQUEUED {job}", flush=True)


def match():
    """The t313m_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    import xeon_frame
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t302.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T313M_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T313M_MATCH {'MATCH' if t302.digest_lines(here) == t302.digest_lines(there) else 'DIFFER'} "
          f"{t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test
def selftest():
    """Stats r2 low 4: the bootstrap runs at 1,000 draws here (the rule's 10,000 is only in decide)."""
    t260.BOOT = 1000
    repo, data, *_ = std_frame.paths()
    assert N_CHUNKS == 192 and N_PAIRS == 9600 and set(SETS) == {f"cf{k}" for k in range(846, 858)}
    assert ANCHORS == {"tanuki": 160_000, "aoba": 56_000} and REF == "task299_fin_dl15b-k175-x8-e8-fx"
    assert ENGINE == "engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2" and ENGINE_SHA.startswith("1a66797f")
    assert "task313_" in NONCE_JOBS and "task314_" in NONCE_JOBS and "task302_" in NONCE_JOBS
    ref, cand = ref_chunks(data), cand_chunks(data)
    for (c, t), (d, u) in zip(ref, cand):
        a, b = [str(x) for x in c], [str(x) for x in d]
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(a) == len(b) and [a[i - 1] for i in diff] == ["--a-bin", "--a-eval", "--a-nodes"], t.name
        assert b[b.index("--a-nodes") + 1] == str(CAND_NODES) == "61200"
        assert b[b.index("--a-bin") + 1] == str(data / ENGINE) and b[b.index("--a-eval") + 1] == str(data / "eval_dirs" / FIN)
        assert a[-2:] == ["--isready-each-game", "1"] and a[a.index("--a-nodes") + 1] == str(std_frame.NODES)
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)]) == str(std_frame.ANCHORS_TASK302[anchor_of(t.name)])
        assert u.name.startswith(PREFIX) and FIN in u.name and REF not in u.name and u.name[len(PREFIX):] == \
            t.name[len(t302.PREFIX):].replace(REF, FIN)
    assert sum(anchor_of(t.name) == "tanuki" for _, t in cand) == N_CHUNKS // 2
    # judge on made-up pair scores: the candidate +0.1 on every pair -> a positive range; equal -> delta 0
    rng = np.random.default_rng(1)
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    a = np.clip(b + 0.1, 0, 1)
    names = [t.name for _, t in cand]
    r = judge(a, b, names)
    assert "verdict" not in r and r["ci"][0] > 0 and r["pairs"] == N_PAIRS and set(r["per_anchor"]) == set(ROUTINE)
    assert abs(r["conversion"]["gap"] - (r["delta"] + 23.5)) < 1e-9 and abs(r["interpolation"]["gap"] - (r["delta"] + 0.9)) < 1e-9 and r["candidate_nodes"] == 61200 and r["ref_nodes"] == 100000 and judge(b, b, names)["delta"] == 0.0
    # stats r1 low 1 (ii): the per-yardstick slices: +0.1 on tanuki's pairs only shows on tanuki only
    tk = np.array([anchor_of(names[i // 50]) == "tanuki" for i in range(N_PAIRS)])
    rt = judge(np.where(tk, np.clip(b + 0.1, 0, 1), b), b, names)["per_anchor"]
    assert rt["tanuki"]["delta"] > 10 and rt["aoba"]["delta"] == 0.0
    w = r["with_training_noise"]["range"]
    assert w[0] < r["ci"][0] and w[1] > r["ci"][1]
    assert pair_scores([[{"score": 1.0}, {"score": 0.0}], [{"score": 0.5}, {"score": 0.5}]]).tolist() == [0.5, 0.5]
    # Codex round 1 high: the bootstrap unit is the opening (both yardsticks' pairs of an opening drawn together)
    g = opening_keys(names)
    assert len(g) == N_PAIRS // 2 and all(anchor_of(names[i // 50]) != anchor_of(names[j // 50]) for i, j in g)
    r2 = compare_openings(a, b, names, 5)
    assert r2["openings"] == N_PAIRS // 2 and abs(r2["delta"] - t260.compare(a, b, 5)["delta"]) < 1e-9
    # made-up scores where an opening's two pairs move together: the opening bootstrap is wider than the flat one
    base = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS // 2)
    bb, aa = np.zeros(N_PAIRS), np.zeros(N_PAIRS)
    for k, (i, j) in enumerate(g):
        aa[i] = aa[j] = base[k]
        bb[i] = bb[j] = 0.5
    w_open = np.diff(compare_openings(aa, bb, names, 7)["ci"])[0]
    w_flat = np.diff(t260.compare(aa, bb, 7)["ci"])[0]
    assert w_open > 1.2 * w_flat, (w_open, w_flat)
    # Codex round 1 mid: STOP lines hide a fill's number
    assert hide_fill("t313m_cf846_x_tanuki160000_c00_seed1_n100_fill064.tsv") == "t313m_cf846_x_tanuki160000_c00_seed1_n100_fill###.tsv"
    # Codex round 1 mid: the TSV's header (what was played) must be the command; one other yardstick budget stops it
    import tempfile
    c, t = cand[0]
    a_ = [str(x) for x in c]
    rel = lambda q: os.path.relpath(q, data)  # noqa: E731
    line1 = (f"yane-vs-yane-ex bin_a={xeon_frame.REMOTE}/{ENGINE} eval_dir_a(cand)={xeon_frame.REMOTE}/eval_dirs/{FIN} "
             f"bin_b={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-bin') + 1])} "
             f"eval_dir_b(base)={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-eval') + 1])} seed={a_[a_.index('--seed') + 1]} "
             f"max_games=100 opening_plies=6 max_plies=320 isready_each_game=1")
    line2 = (f"yane_options=USI_OwnBook:false,Threads:1 extra_a=[] extra_b=[] go_a='go nodes 61200' "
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
                      + "\n" + line2.replace("go_a='go nodes 61200'", "go_a='go nodes 1'") + "\n")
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
            assert "T313M_TSV_CHANGED" in str(e)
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
    globals()["ref_chunks"] = lambda _d: two                  # two chunks keep the test short
    t302.sha_file = lambda q: "changed" if "tsuyouraou11" in str(q) else real_sha(q)   # a frame file here changed
    try:
        assert any(x.startswith("frame file") for x in ref_problems(repo, data))
        assert ref_problems(repo, data, reading=True) == []
    finally:
        t302.sha_file = real_sha
        globals()["ref_chunks"] = real_ref
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)        # Codex r3 mid
    assert already_done("decide", "0 x", False) and not already_done("games", "1 x", True)
    e_ = SystemExit("T313M: T313M_FAULT t313m_cf846_task313_fin_x_tanuki160000_c03_seed20846300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == "STOP SystemExit T313M_FAULT t313m_cf846_task313_fin_x_tanuki160000_c03_seed20846300_n100"
    assert stop_line(ValueError("rows 0..63 of t313m_cf846_z_aoba56000_c01_seed1_n100_fill064.tsv")) == \
        "STOP ValueError ? t313m_cf846_z_aoba56000_c01_seed1_n100"
    print(f"T313M_SELFTEST ok chunks={len(cand)} pairs={N_PAIRS}", flush=True)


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
