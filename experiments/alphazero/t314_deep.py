#!/usr/bin/env python3
"""Task 314 (reports/task314_deep1536.md): how SFNN 1536's lead over DK (HalfKP 512, Task 295) at equal nodes changes
when both sides read 4 times deeper, measured by DIRECT games (Ln against DK, no yardstick; statistics review r2 mid 1:
the yardsticks of Task 309 are near their ceiling, scores 0.84-0.93).

The arms: h_s1 = Task 309's SFNN 1536 net s1 (unmodified Linux build) against Task 295's DK s1 (wide AVX2 build),
h_s2 the same for seed 2; each at 1x (100,000 nodes both) and at X4 (400,000 nodes both). The openings are the frame's
24 distinct opening seeds (the reference arm's tanuki- chunks: each seed is also its AobaNNUE chunk's), 100 games each
(50 openings x both colours): 1,200 pairs an arm and depth. A chunk command is the reference's tanuki- chunk with the
candidate (bin, eval, nodes) and the yardstick (bin, eval, nodes) replaced by Ln and DK at the depth's nodes; seeds,
opening plies, max plies, the hash (engine default) and --isready-each-game stay.

Every pair is played. The harness stops a chunk early when its SPRT line is crossed (a stop that depends on the
games); such a chunk is completed by "pieces": the same command from the first game not kept (the stopped chunk's
games up to an even count are kept), with the seed moved by half that count and the games cut to what is left, so game
i of the chunk is the same opening and colour either way (report section 1).

The reading (a DESCRIPTION, not a verdict: nothing is adopted or stopped on it; report section 3):
    d_x = mean over the seeds of Elo(Ln vs DK) at depth x (the direct games' score, Ln's side),
    D   = d4 - d1, one bootstrap over openings within the three seed sets (an opening's pairs of all four
          (seed, depth) arms drawn together);
    word: D's 95% range above 0 -> GROWS, below 0 -> SHRINKS, else NOT_SHOWN.

    python t314_deep.py selftest
    python t314_deep.py start             once: the code, engines and nets recorded
    python t314_deep.py enqueue <job>     one Xeon queue job (games, or decide)
    python t314_deep.py games             (queue job) the 96 chunks on the Xeon, then the pieces
    python t314_deep.py decide            (queue job) logs/task314_results.json, written once

The Xeon side is Task 309's runner (t309_sfnn1536.xeon) with the chunks, engines and nets of the four nets.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t295_teacher_dl as t295  # noqa: E402
import t309_sfnn1536 as t309  # noqa: E402

TAG = "task314"
WORK = "work/task314"
PREFIX = "t314_"
REF_NODES, REF_B_NODES = "100000", "56000"                  # the reference tanuki- chunk's (checked)
DEPTH_NODES = {"x1": 100_000, "x4": 400_000}
DEPTHS = ("x1", "x4")
SEEDS = ("s1", "s2")
ARMS = [f"h_{s}" for s in SEEDS]                            # Ln_<s> against DK_<s>
ROLES = ["Ln_s1", "Ln_s2", "DK_s1", "DK_s2"]                # the four nets (engines and nets checked on the Xeon)
N_CHUNKS = 24
GAMES = std_frame.CHUNK                                     # 100 games a chunk
N_PAIRS = N_CHUNKS * GAMES // 2
D1_YARDSTICK = 153.81                                       # Task 309's d against the yardsticks (described only)
ELO_PER_DOUBLING = {"x1": 201.0, "x4": 144.0}               # A03 / A03b (described conversion only)
SPEED_R = 0.681                                             # Task 309's rewritten-builds ratio (described only)
BOOT, BOOT_SEED = 10000, 31402314
EPS_ELO = 1e-9
PARALLEL = 19                                               # as Task 309 (the Xeon's free memory is just short for 20)
MAX_ROUNDS = 12                                             # piece rounds (each a short Xeon job); more -> stop
RESULT = "task314_results.json"
START = f"{WORK}/start_code.json"
GAMES_DONE = f"{WORK}/games_done"                           # written by `games` once every chunk has its 100 games
PIECES_OUT = f"{WORK}/pieces.txt"                           # the piece rounds' output and any stop's detail (not under logs/:
                                                            # the monitor page lists every logs/*.log; its counts tell stops)
STOP_OUT = f"{WORK}/decide_stop.txt"                        # decide's stop detail (it may name a piece file)
BAD_REASONS = ("illegal", "engine_fail", "error")           # a game with these: its opening is dropped from all arms
GAMES_JOB = "520_t314_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("521_t314_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"
NONCE_JOBS = (*t309.NONCE_JOBS, "task314_")
CHUNK_RE = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")
SEED_OFFSET = 0x9E3779B97F4A7C15                            # main.rs: opening_seed = seed + game / 2 + this (wrapping)


def stop(msg):
    raise SystemExit(f"T314: {msg}")


# ---------------------------------------------------------------- the nets, the openings and the chunks
def arm_of(role):
    """(engine relative path, eval dir name, engine sha256) of a net: Task 309's equal-node SFNN 1536 or Task 295's DK."""
    import t257_guarded512 as t257
    if role.startswith("Ln_"):
        return f"{t309.ENGINE_DIR}/{t309.LINUX['L'][0]}", t309.NEW["L_" + role[3:]]["fin"], t309.LINUX["L"][1]
    if role.startswith("DK_"):
        return t257.ENGINE, t295.NEW[role]["fin"], t257.SHA[t257.ENGINE]
    stop(f"unknown role {role}")


def net_sha_wanted(data, role):
    """The exporter's recorded sha256 of the net's nn.bin (Task 309's or Task 295's exports.json)."""
    _engine, fin, _ = arm_of(role)
    p = data / (t309.EXPORTS if role.startswith("Ln_") else f"{t295.WORK}/exports.json")
    return json.loads(p.read_text(encoding="utf-8")).get(fin)


def arg(a, k):
    if a.count(k) != 1:
        stop(f"{k} is not once in the command")
    return a.index(k) + 1


def openings():
    """The reference arm's tanuki- chunks, in order: the frame's 24 distinct opening seeds."""
    out = [(c, t) for c, t in t272.ref_chunks() if "_tanuki" in t.name]
    seeds = [CHUNK_RE.search(t.name).group(2) for _, t in out]
    if len(out) != N_CHUNKS or len(set(seeds)) != N_CHUNKS:
        stop(f"{len(out)} reference tanuki- chunks with {len(set(seeds))} seeds, not {N_CHUNKS}")
    return out


def h2h_args(a, ln, dk, nodes):
    """The reference tanuki- command with A = Ln (bin, eval, nodes) and B = DK (bin, eval, nodes); nothing else."""
    a = [str(x) for x in a]
    if a[arg(a, "--a-nodes")] != REF_NODES or a[arg(a, "--b-nodes")] != REF_B_NODES or a[arg(a, "--games")] != str(GAMES):
        stop("not the reference tanuki- command at 100,000 vs 56,000 nodes, 100 games")
    b = list(a)
    keys = {"--a-bin": ln[0], "--a-eval": ln[1], "--a-nodes": str(nodes),
            "--b-bin": dk[0], "--b-eval": dk[1], "--b-nodes": str(nodes)}
    for k, v in keys.items():
        b[arg(a, k)] = v
    if [i for i, (x, y) in enumerate(zip(a, b)) if x != y and a[i - 1] not in keys] or len(a) != len(b):
        stop("more than the two sides changed")
    return b


def chunks(arm, depth):
    """The arm's 24 chunks at the depth: (command, TSV path), named PREFIX + '<depth>_<arm>_' + the reference's name."""
    _repo, data, *_ = std_frame.paths()
    s = arm[2:]
    e_ln, f_ln, _ = arm_of(f"Ln_{s}")
    e_dk, f_dk, _ = arm_of(f"DK_{s}")
    ln = (str(data / e_ln), str(data / "eval_dirs" / f_ln))
    dk = (str(data / e_dk), str(data / "eval_dirs" / f_dk))
    out = [(h2h_args(c, ln, dk, DEPTH_NODES[depth]), t.with_name(f"{PREFIX}{depth}_{arm}_{t.name}"))
           for c, t in openings()]
    if len({t.name for _, t in out}) != N_CHUNKS:
        stop(f"{arm} {depth}: not {N_CHUNKS} distinct files")
    return out


def all_chunks():
    """Every chunk of the task: X4 first (the longer games), each depth's arms in order."""
    return [ch for d in ("x4", "x1") for a in ARMS for ch in chunks(a, d)]


# ---------------------------------------------------------------- pieces: completing a chunk the SPRT stopped
def stopped_at(t):
    """None if the TSV is a whole chunk; else the even number of its games that are kept. Only a harness SPRT stop
    may make a chunk short (as t246.padded_scores); anything else stops."""
    import t106_filter as t106
    rows = t106.load_yane_tsv(t)
    n = len(rows)
    text = t.read_text(encoding="utf-8")
    m = re.search(r"max_games=(\d+)", text)
    if not m:
        stop(f"{t.name} has no max_games in its header")
    want = int(m.group(1))
    if n == want:
        return None
    if n > want or f"games_played={n}" not in text or not re.search(r"verdict=accept_h[01]\b", text):
        stop(f"{t.name} has {n} of {want} games and no SPRT stop")
    return n - n % 2


def piece_of(cmd, t, start):
    """The piece of chunk (cmd, t) from its game `start` (even): the seed moved by start / 2, the games cut to the
    rest, the file named after the chunk's with the start in it."""
    a = [str(x) for x in cmd]
    if start % 2 or not 0 < start < GAMES:
        stop(f"a piece cannot start at game {start}")
    b = list(a)
    b[arg(a, "--seed")] = str(int(a[arg(a, "--seed")]) + start // 2)
    b[arg(a, "--games")] = str(GAMES - start)
    if [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != sorted([arg(a, "--seed"), arg(a, "--games")]):
        stop("a piece changed more than the seed and the games")
    return b, t.with_name(f"{PREFIX}p{start:02d}_{t.name}")


def pieces(cmd, t):
    """The chain of a chunk: [(start, command, path)], the chunk itself first; the last one is either missing (to be
    played) or whole. Each stopped part is followed by a piece from its first game not kept."""
    import t106_filter as t106
    out, start, c, p = [], 0, cmd, t
    while True:
        out.append((start, c, p))
        if not t106.complete(p):
            return out
        k = stopped_at(p)
        if k is None:
            return out
        start += k
        if start >= GAMES:
            stop(f"{t.name}: the pieces reach game {start}")
        c, p = piece_of(cmd, t, start)


def to_play(arm, depth):
    """The (command, path) of every chunk or piece of the arm at the depth that is not there yet."""
    import t106_filter as t106
    out = []
    for c, t in chunks(arm, depth):
        _s, cc, pp = pieces(c, t)[-1]
        if not t106.complete(pp):
            out.append((cc, pp))
    return out


def chunk_rows(cmd, t):
    """The chunk's GAMES rows from its pieces (each piece's kept games), checked: game i has the opening seed
    seed + i / 2 (+ the harness's constant) and colour black for even i, each piece's rows are valid pairs."""
    import t106_filter as t106
    a = [str(x) for x in cmd]
    seed = int(a[arg(a, "--seed")])
    rows = []
    for start, _c, p in pieces(cmd, t):
        if start != len(rows):
            stop(f"{p.name} starts at {start}, after {len(rows)} games")
        if not t106.complete(p):
            stop(f"T314_INCOMPLETE {p.name}")
        k = stopped_at(p)
        got = t106.load_yane_tsv(p)
        got = got if k is None else got[:k]
        t106.validate_h2h(got, p, expected_games=len(got))   # pairs, colours, numbering (raises); errors: bad_pairs
        rows += got
    if len(rows) != GAMES:
        stop(f"{t.name}: {len(rows)} games from its pieces, not {GAMES}")
    for i, r in enumerate(rows):
        if int(r["opening_seed"]) != (seed + i // 2 + SEED_OFFSET) % 2 ** 64 or r["color"] != ("b" if i % 2 == 0 else "w"):
            stop(f"{t.name}: game {i} is not the chunk's opening or colour")
    return rows


def bad_pairs(rows):
    """The pair indices of the chunk with a game that ended in an engine error or an illegal move (report 3)."""
    return {i // 2 for i, r in enumerate(rows) if r["reason"].startswith(BAD_REASONS)}


# ---------------------------------------------------------------- the code, engines and nets stay the same
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t314_deep.py")]
    files += ["experiments/alphazero/t314_run.sh", "scripts/env.sh"]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def engines():
    """{relative path: sha256} of the two engines (Ln's and DK's)."""
    return {arm_of(r)[0]: arm_of(r)[2] for r in ROLES}


def problems(repo, data, start):
    """The start record against now: changed code, engines, nets. A list, empty if fine."""
    now = snapshot(repo)
    bad = [f"code {f}" for f in sorted(set(now) | set(start["files"])) if now.get(f) != start["files"].get(f)]
    for p, s in start["engines"].items():
        if not (data / p).is_file() or t309.sha256(data / p) != s:
            bad.append(f"engine {p}")
    for r in ROLES:
        f = data / "eval_dirs" / arm_of(r)[1] / "nn.bin"
        if not f.is_file() or t309.sha256(f) != start["nets"][r]:
            bad.append(f"net {r}")
    return bad


def check_code(repo, data):
    f = data / START
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, start)
    if bad:
        stop(f"T314_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t309.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T314_NOT_SEALED add {PREFIX} to {t309.SEALED_PREFIXES} before any game")


def mark_start(repo, data):
    """Once: the commit, the watched files, the engines and the nets (each the recorded one)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    if git("status", "--porcelain", "--", *files).strip():
        stop("watched code is not committed")
    odd = t309.not_head(repo, files)
    if odd:
        stop(f"watched files are not HEAD's content: {odd[:5]}")
    sealed_ok(data)
    eng = engines()
    for p, s in eng.items():
        if t309.sha256(data / p) != s:
            stop(f"{p} is not the recorded build")
    nets = {}
    for r in ROLES:
        want = net_sha_wanted(data, r)
        got = t309.sha256(data / "eval_dirs" / arm_of(r)[1] / "nn.bin")
        if not want or got != want:
            stop(f"{r}'s nn.bin is not the exported one")
        nets[r] = got
    all_chunks()
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engines=eng, nets=nets), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T314_START_HEAD {check_code(repo, data)['head']} arms={ARMS} chunks={N_CHUNKS} nodes={DEPTH_NODES}",
          flush=True)


def job_left_sh(root):
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(mine, job, start):
    """t309.xeon for a list of chunks or pieces of the four roles: the engines and nets copied to the same relative
    path on the Xeon and checked to answer one clean readyok first, then one remote job (Task 250's lock)."""
    import signal
    import t106_filter as t106
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, *_ = std_frame.paths()
    if all(t106.complete(t) for _, t in mine):
        print(f"T314_JOB_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        stop(f"T314_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    for role in ROLES:
        engine, fin, _ = arm_of(role)
        for rel in (engine, f"eval_dirs/{fin}"):
            subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
        r = xeon_frame.ssh(f"sha256sum {R}/{engine} {R}/eval_dirs/{fin}/nn.bin | cut -c1-64; echo ===; "
                           f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{fin}\\nsetoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\n"
                           f"isready\\nquit\\n' | timeout 120 {R}/{engine} 2>&1; echo \"=== rc=$?\"",
                           check=False, capture=True)
        why = t309.ready_problem(r.returncode, r.stdout, [start["engines"][engine], start["nets"][role]])
        print(f"T314_XEON_READY {job} {role} {'ok' if why is None else why}", flush=True)
        if why:
            stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T314_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, arm_of(ROLES[0])[1], mine, PARALLEL, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T314_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T314_JOB_DONE {job}", flush=True)


@contextlib.contextmanager
def sealed_fds(path):
    """Within the block, file descriptors 1 and 2 (Python's and the child processes' (ssh, rsync) output) go to path."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for x in (fd, *saved):
            os.close(x)


def games():
    """The 96 chunks in one job (X4 first), then rounds of pieces until every chunk is whole, then the mark
    GAMES_DONE. Run again after a stop: finished files are kept."""
    repo, data, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    # Everything after the start goes to PIECES_OUT (under work/, not a logs/*.log the monitor page lists): the piece
    # rounds print (here and in t250's pre_import / remote_run) how many parts they play, which tells how many chunks
    # the SPRT stopped, and a failure's text may name a piece file. Out goes only a fixed line (code r2/r3 high, stats
    # r2/r3 high, r3 mid; report section 6).
    out = data / PIECES_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            xeon(all_chunks(), "task314_h2h", start)
            for rnd in range(1, MAX_ROUNDS + 2):
                todo = [ch for d in DEPTHS for a in ARMS for ch in to_play(a, d)]
                if not todo:
                    break
                if rnd > MAX_ROUNDS:
                    stop(f"T314_PIECES_LEFT after {MAX_ROUNDS} rounds")
                xeon(todo, f"task314_pieces{rnd}", start)
            for d in DEPTHS:
                for a in ARMS:
                    for c, t in chunks(a, d):
                        chunk_rows(c, t)
    except BaseException as e:   # noqa: B036 (SystemExit, the remote run's errors, a broken TSV: all detail sealed)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(f"STOP {type(e).__name__}: {e}", file=f)
            traceback.print_exc(file=f)
        stop(f"T314_GAMES_STOPPED the games or their check stopped (detail in {PIECES_OUT}, sealed until the reading)")
    print("T314_JOB_DONE task314_h2h", flush=True)
    check_code(repo, data)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T314_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the reading (report section 3)
def word(lo, hi):
    """D's 95% range above 0 -> GROWS, below 0 -> SHRINKS, else NOT_SHOWN (a bound within EPS_ELO of 0 is on it)."""
    return "GROWS" if lo > EPS_ELO else "SHRINKS" if hi < -EPS_ELO else "NOT_SHOWN"


def layout():
    """Per pair (the chunks' order): (seed set, opening) with the opening (seed set, chunk number, seed, pair)."""
    sets, opens = [], []
    for _c, t in openings():
        m = CHUNK_RE.search(t.name)
        setname = t.name[: m.start()].split("_task")[0]
        for j in range(GAMES // 2):
            sets.append(setname)
            opens.append((setname, m.group(1), m.group(2), j))
    return sets, opens


def opening_idx(sets, rng, boot):
    """(boot, pairs) indices: per seed set, its pairs (one per opening) drawn with replacement, as many as it has."""
    import numpy as np
    sets = np.array(sets)
    cols = []
    for s in sorted(set(sets.tolist())):
        g = np.flatnonzero(sets == s)
        cols.append(g[rng.integers(0, len(g), size=(boot, len(g)))])
    return np.concatenate(cols, axis=1)


def reading(p, b):
    """p: {arm@depth: point Elo of Ln vs DK}, b: the same bootstrapped, for the four arms."""
    import numpy as np
    want = sorted(f"{a}@{x}" for a in ARMS for x in DEPTHS)
    if sorted(p) != want or sorted(b) != want:
        stop(f"the reading is on {want} only, not {sorted(p)}")

    def d(x, arms=ARMS):
        ks = [f"{a}@{x}" for a in arms]
        return sum(float(p[k]) for k in ks) / len(ks), np.mean([b[k] for k in ks], axis=0)

    def rng(v, vb):
        lo, hi = (float(np.percentile(vb, c)) for c in (2.5, 97.5))
        return dict(v=round(v, 2), lo=round(lo, 2), hi=round(hi, 2), lo_exact=lo, hi_exact=hi), lo, hi

    (d4, d4b), (d1, d1b) = d("x4"), d("x1")
    D, lo, hi = rng(d4 - d1, d4b - d1b)
    return dict(word=word(lo, hi), D=D, d4=rng(d4, d4b)[0], d1=rng(d1, d1b)[0],
                per_seed={a: dict(d4=round(d("x4", (a,))[0], 2), d1=round(d("x1", (a,))[0], 2)) for a in ARMS},
                elo={k: round(float(v), 2) for k, v in p.items()})


def load_scores():
    """{arm@depth: 1,200 pair scores of Ln} of the four arms, every chunk whole from its pieces; the four arms play
    the same openings chunk by chunk (checked)."""
    import numpy as np
    sc, seen = {}, {}
    keep = np.ones(N_PAIRS, dtype=bool)
    for a in ARMS:
        for x in DEPTHS:
            out = []
            for i, (c, t) in enumerate(chunks(a, x)):
                rows = chunk_rows(c, t)
                key = [(r["opening_seed"], r["opening"], r["color"]) for r in rows]
                if seen.setdefault(i, key) != key:
                    stop(f"chunk {i} of {a} {x} does not play the same openings as the other arms'")
                for j in bad_pairs(rows):
                    keep[i * GAMES // 2 + j] = False
                out.extend(np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1))
            sc[f"{a}@{x}"] = np.array(out)
    if any(len(v) != N_PAIRS for v in sc.values()):
        stop(f"pairs {[len(v) for v in sc.values()]}, expected {N_PAIRS}")
    return sc, keep


def result_from(sc, keep, start, arm_boot):
    """keep: the pairs whose opening has no error game in any arm (report 3: such an opening is dropped from all)."""
    import numpy as np
    sets, _opens = layout()
    if len(sets) != N_PAIRS or len(keep) != N_PAIRS:
        stop(f"the layout has {len(sets)} pairs")
    sets = [v for v, k in zip(sets, keep) if k]
    sc = {k: v[keep] for k, v in sc.items()}
    idx = opening_idx(sets, np.random.default_rng(BOOT_SEED), BOOT)
    read = reading(*arm_boot(sc, idx))
    conv = {x: dict(rate=ELO_PER_DOUBLING[x], r=SPEED_R, loss=round(ELO_PER_DOUBLING[x] * math.log2(SPEED_R), 2))
            for x in DEPTHS}
    for x in DEPTHS:
        conv[x]["d_plus_loss"] = round(read[{"x1": "d1", "x4": "d4"}[x]]["v"] + conv[x]["loss"], 2)
    return dict(task=TAG, word=read["word"], read=read, score={k: round(float(v.mean()), 4) for k, v in sc.items()},
                pairs=int(keep.sum()), dropped_openings=int(N_PAIRS - keep.sum()), d1_yardstick=D1_YARDSTICK, equal_time_conversion=conv, boot=BOOT, boot_seed=BOOT_SEED,
                eps_elo=EPS_ELO, start_head=start["head"], nodes=DEPTH_NODES, at=time.strftime("%F %T"),
                note="A DESCRIPTION, NOT A VERDICT, about these four nets. Direct games Ln vs DK (same seed), both sides "
                     "at 100k (x1) and at 400k (x4) nodes, on the frame's 24 opening seeds. d_x = mean over the seeds "
                     "of Elo(Ln's score); D = d4 - d1. GROWS / SHRINKS: the direct-game gap grows / shrinks with depth. "
                     "Direct games can read larger than the yardstick frame (evaluation_protocol 2): not comparable to "
                     "Task 309's +153.81. One bootstrap over openings within seed sets; the range is the games' only. "
                     "equal_time_conversion.d_plus_loss adds the yardstick frame's speed loss (201 / 144 Elo a doubling) "
                     "to the direct games' d: two scales mixed, a rough description only.")


def decide(logs):
    def body():
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        if not (data / GAMES_DONE).exists():
            stop(f"T314_NOT_DONE {GAMES_DONE} is not there: run `games` again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T314_NOT_DONE {GAMES_JOB} did not end with 0: enqueue games again, then decide")
        try:
            sc, keep = load_scores()
        except BaseException as e:   # noqa: B036 (a stop here may name a piece file: detail sealed, code r3 mid)
            (data / STOP_OUT).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            stop(f"T314_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed until looked at by rule)")
        res = result_from(sc, keep, start, t257.g.t244.arm_boot)
        t272.write_once(logs, RESULT, res)
        print(f"T314_RESULT written to {RESULT}", flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T314_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T314_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T314_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t314_deep.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T314_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- self-test
def _fake_tsv(path, seed, start, n, stop_at=None, games=None):
    """A made-up harness TSV: n games of a chunk from game `start`, optionally an SPRT stop after stop_at games."""
    games = GAMES - start if games is None else games
    lines = [f"yane-vs-yane-ex bin_a=A seed={seed + start // 2} max_games={games}", "x", "y", "game\theader"]
    k = n if stop_at is None else stop_at
    for i in range(k):
        g = start + i
        os_ = (seed + g // 2 + SEED_OFFSET) % 2 ** 64
        f = [str(i + 1), "black" if i % 2 == 0 else "white", str(os_), "win" if g % 3 else "draw", "max_plies", "50",
             *["0"] * 14, f"open{g // 2}"]
        lines.append("\t".join(f))
    verdict = "accept_h1" if stop_at is not None else "continue"
    lines.append(f"games_played={k} verdict={verdict} elapsed_ms=1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_play_one(cmd, t):
    """Selftest helper: the path of the chunk's next missing part, or None."""
    import t106_filter as t106
    _s, _c, p = pieces(cmd, t)[-1]
    return None if t106.complete(p) else p


def selftest():
    import tempfile
    import numpy as np
    # the word's lines
    assert word(0.1, 9) == "GROWS" and word(-9, -0.1) == "SHRINKS" and word(-1, 1) == "NOT_SHOWN"
    assert word(0.0, 9) == "NOT_SHOWN" and word(-9, 0.0) == "NOT_SHOWN"
    # the two sides replaced, nothing else
    a = ["yane-vs-yane-ex", "--a-bin", "W", "--a-eval", "R", "--a-nodes", "100000", "--b-bin", "T", "--b-eval", "TE",
         "--b-nodes", "56000", "--seed", "1000", "--games", "100", "--opening-plies", "6"]
    b = h2h_args(a, ("LB", "LE"), ("DB", "DE"), 400000)
    assert b == ["yane-vs-yane-ex", "--a-bin", "LB", "--a-eval", "LE", "--a-nodes", "400000", "--b-bin", "DB",
                 "--b-eval", "DE", "--b-nodes", "400000", "--seed", "1000", "--games", "100", "--opening-plies", "6"]
    for bad in ([*a[:6], "68100", *a[7:]], [*a[:12], "20000", *a[13:]], [*a, "--a-nodes", "100000"]):
        try:
            h2h_args(bad, ("LB", "LE"), ("DB", "DE"), 400000)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"h2h_args took {bad}")
    # pieces: a chunk stopped at 97 games, its piece from 96 stopped at 3 more (kept 2), the next one whole
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "t_set_c00_seed1000_n100.tsv"
        _fake_tsv(t, 1000, 0, 100, stop_at=97)
        c1, p1 = piece_of(a, t, 96)
        assert c1[c1.index("--seed") + 1] == "1048" and c1[c1.index("--games") + 1] == "4" and p1.name.startswith("t314_p96_")
        assert [s for s, _, _ in pieces(a, t)] == [0, 96] and to_play_one(a, t) == p1
        _fake_tsv(p1, 1000, 96, 4, stop_at=3)
        c2, p2 = piece_of(a, t, 98)
        assert c2[c2.index("--seed") + 1] == "1049" and c2[c2.index("--games") + 1] == "2"
        assert to_play_one(a, t) == p2
        _fake_tsv(p2, 1000, 98, 2)
        assert to_play_one(a, t) is None
        rows = chunk_rows(a, t)
        assert len(rows) == 100 and [r["opening"] for r in rows[94:]] == ["open47", "open47", "open48", "open48",
                                                                          "open49", "open49"]
        bad = Path(d) / "u_c00_seed1_n100.tsv"
        _fake_tsv(bad, 1, 0, 100, stop_at=50)
        bad.write_text(bad.read_text().replace("verdict=accept_h1", "verdict=continue"), encoding="utf-8")
        try:
            stopped_at(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError("a short chunk without an SPRT stop was taken")
    # the sealed block: Python's and a child's output go to the file, nothing to the real stdout / stderr
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sealed.txt"
        with sealed_fds(f):
            print("python line", flush=True)
            subprocess.run(["sh", "-c", "echo child out; echo child err >&2"], check=True)
        assert f.read_text() == "python line\nchild out\nchild err\n", f.read_text()
    # an error game's pair is found; the outputs stay out of logs/*.log (the monitor page lists those)
    rows = [dict(reason="max_plies")] * 6 + [dict(reason="engine_fail_b"), dict(reason="resign")] + [dict(reason="illegal_a")]
    assert bad_pairs(rows) == {3, 4}
    assert not PIECES_OUT.endswith(".log") and PIECES_OUT.startswith(WORK) and STOP_OUT.startswith(WORK)
    # the opening bootstrap keeps each set's count
    sets = ["A"] * 3 + ["B"] * 5
    ix = opening_idx(sets, np.random.default_rng(3), 50)
    assert ix.shape == (50, 8) and all(sorted(sets[i] for i in row) == sets for row in ix)
    # the reading on made-up Elo: +150 at x1, +120 at x4 -> D -30
    p = {f"{a_}@{x}": v for a_ in ARMS for x, v in (("x1", 150.0), ("x4", 120.0))}
    rd = reading(p, {k_: np.full(200, v) + np.linspace(-1, 1, 200) for k_, v in p.items()})
    assert rd["D"]["v"] == -30.0 and rd["word"] == "SHRINKS" and rd["d4"]["v"] == 120.0 and rd["d1"]["v"] == 150.0
    # the jobs and constants
    assert JOBS["games"][0].startswith("520") and JOBS["decide"][0].startswith("521")
    assert PARALLEL == 19 and N_CHUNKS == 24 and N_PAIRS == 1200 and DEPTH_NODES == {"x1": 100000, "x4": 400000}
    assert "task309_" in NONCE_JOBS and "task314_" in NONCE_JOBS
    print("T314_SELFTEST ok", flush=True)


def selftest_data():
    """On this machine's files (no Xeon, no game): the 96 chunks are the reference's 24 tanuki- commands with the two
    sides replaced (Ln's and DK's engine and net of the same seed, the depth's nodes on both sides), the layout has
    1,200 pairs in three sets of 400, and the whole result runs on made-up scores."""
    import numpy as np
    import t257_guarded512 as t257
    _repo, data, *_ = std_frame.paths()
    ref = openings()
    for a in ARMS:
        s = a[2:]
        for x in DEPTHS:
            for (c, t), (cr, tr) in zip(chunks(a, x), ref):
                c, cr = [str(v) for v in c], [str(v) for v in cr]
                assert c[arg(c, "--a-eval")] == str(data / "eval_dirs" / arm_of(f"Ln_{s}")[1])
                assert c[arg(c, "--b-eval")] == str(data / "eval_dirs" / arm_of(f"DK_{s}")[1])
                assert c[arg(c, "--b-bin")] == str(data / arm_of(f"DK_{s}")[0])
                assert c[arg(c, "--a-nodes")] == c[arg(c, "--b-nodes")] == str(DEPTH_NODES[x])
                assert c[arg(c, "--seed")] == cr[arg(cr, "--seed")] and t.name == f"{PREFIX}{x}_{a}_{tr.name}"
    assert len(all_chunks()) == 96 and len({t.name for _, t in all_chunks()}) == 96
    sets, opens = layout()
    assert len(sets) == N_PAIRS and len(set(opens)) == N_PAIRS and sorted(sets.count(v) for v in set(sets)) == [400] * 3
    rng = np.random.default_rng(1)
    base = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS)
    full = np.ones(N_PAIRS, dtype=bool)
    res = result_from({f"{a}@{x}": base.copy() for a in ARMS for x in DEPTHS}, full, dict(head="0" * 40),
                      t257.g.t244.arm_boot)
    assert res["word"] == "NOT_SHOWN" and res["read"]["D"]["v"] == 0.0 and res["dropped_openings"] == 0
    assert res["read"]["D"]["lo_exact"] == res["read"]["D"]["hi_exact"] == 0.0   # the four arms draw the same indices
    part = full.copy()
    part[[0, 1, 650]] = False
    res = result_from({f"{a}@{x}": base.copy() for a in ARMS for x in DEPTHS}, part, dict(head="0" * 40),
                      t257.g.t244.arm_boot)
    assert res["pairs"] == N_PAIRS - 3 and res["dropped_openings"] == 3
    print("T314_SELFTEST_DATA ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
        selftest_data()
    elif cmd == "start":
        mark_start(repo, data)
    elif cmd == "enqueue":
        enqueue(data, sys.argv[2])
    elif cmd == "games":
        games()
    elif cmd == "decide":
        decide(logs)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
