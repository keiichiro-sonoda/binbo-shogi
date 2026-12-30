#!/usr/bin/env python3
"""Task 267: Task 260's adoption candidate against the adopted eval at 8x the judging depth
(reports/task267_x8_t260.md; the same question Task 253 asked of the adopted eval before its adoption).

Only the candidate plays. The adopted eval (task247_fin_c0-31-lrdecay) played this frame on 11/6 as Task 253's
candidate: 800k nodes (8 x the judging 100k) against the yardsticks at 8x on conf253 = spaced_set(20353000), Xeon,
the wide AVX2 build, default hash, --isready-each-game 1. Node-fixed games repeat (docs/evaluation_protocol.md
決め事 3), so its 16 TSVs against the routine two yardsticks (X8conf253_task247_..., tanuki 448k and aoba 160k,
8 chunks x 100 games each) are the reference, and task260_fin_c64x2-lrdecay (the candidate, which never played
conf253) plays the same 16 chunks under t267_ names: 800 opening pairs. (reviewer-stats, 1st round: playing the
reference again on a new set would have doubled the Xeon time for the same pairs and the same power.)

Before the long run `xeon` replays the adopted eval's first 4 games of chunk c00 against each yardstick and stops
with T267_REPRO_MISMATCH unless every game's opening, colour, result, reason and plies and the TSV's header are
the 11/6 record's: the end-to-end check that today's Xeon frame is the one the reference played in.

Verdict on the pooled 800 pairs (Task 230 / 253's rule): HELPS_AT_X8 if the 95% interval's lower end > 0,
HURTS_AT_X8 if its upper end < 0, NOT_SHOWN_AT_X8 otherwise. It is material for the author's adoption decision,
not a gate: the adoption rule (docs/evaluation_protocol.md) was met at 1x (logs/task260_confirm.json).

Every chunk of the candidate counts in full, as in t260_confirm.py: a chunk yane-vs-yane-ex stopped on an SPRT
verdict is filled with the same openings and colours (t260_confirm's rows_of / stack / fills_needed, reviewed
there), and `decide` gives no verdict unless all 100 games of every chunk are there.

    python t267_x8_t260.py preflight [--local]   names, pairs, frames, the stored reference, the set; no games
    python t267_x8_t260.py xeon                  the spot check, then the candidate's 16 chunks on the Xeon
    python t267_x8_t260.py decide                once: the verdict (logs/task267_results.json)
    python t267_x8_t260.py enqueue               the Xeon queue jobs 345 (xeon) and 346 (decide)
    python t267_x8_t260.py selftest              names, pairs, slices, the rule, the pairing on the stored files
    python t267_x8_t260.py power                 P(verdict) for true differences
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t253_x8 as t253  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t260_confirm as c  # noqa: E402
import t260_time2x as t260  # noqa: E402

TAG = "task267"
JOB = "task260_x8"                                 # the Xeon job directories: jobs/task260_x8_<eval>[_repro|_fill<r>]. Every
#                                                    runner's no_job_left (t262's too) knows task260_* ends with
#                                                    DONE_<nonce>; a task267_* directory would stop Task 262's play
PREFIX = "t267_"
CAND, REF = t260.FIN, t260.ADOPTED                 # task260_fin_c64x2-lrdecay, task247_fin_c0-31-lrdecay
MUL = 8
NODES = MUL * std_frame.NODES                      # 800,000 for both evals
X8 = {a: MUL * n for a, n in std_frame.ANCHORS_TASK203.items()}   # tanuki 448k, aoba 160k (chunk order; 8 chunks each)
SET = t253.SET                                     # {"conf253": spaced_set(20353000)}: the adopted eval played it
#                                                    at 8x on 11/6 (Task 253), the candidate never
PER_ANCHOR = 8 * (std_frame.CHUNK // 2)            # 400 opening pairs per yardstick
N_CHUNKS = len(SET) * 8 * len(X8)                  # 16 per arm
N_PAIRS = len(SET) * PER_ANCHOR * len(X8)          # 800 per arm
REPRO_GAMES = 4                                    # the spot check: the reference's first games of chunk c00
REPRO = PREFIX + "repro_"
YANE_OPTIONS = ("yane_options=USI_OwnBook:false,Threads:1,MinimumThinkingTime:0,NetworkDelay:0,NetworkDelay2:0 "
                "extra_a=[] extra_b=[]")           # the header's second line, as the 11/6 TSVs have it
RESULTS = "task267_results.json"
LOCK = "task267_decide.lock"
BOOT_SEED = 20671110                               # t260.compare draws t260.BOOT = 10,000 resamplings
VERDICTS = ("HELPS_AT_X8", "HURTS_AT_X8", "NOT_SHOWN_AT_X8")
X1 = "task260_confirm.json"                        # the 1x confirmation (cf603, 800 pairs), for the description
MAIN = "task260_results.json"                      # the 1x main judgment (4,800 pairs), for the description
T253 = "task253_results.json"                      # Task 253's answer from the reference's files (selftest's oracle)
QUEUE = (("345_t267_x8.sh", "xeon"), ("346_t267_decide.sh", "decide"))


# ---------------------------------------------------------------- chunks
def chunks_of(name):
    """Task 253's frame (conf253 at 8x) for the routine two yardsticks (yardstick outer, 8 chunks each), under
    Task 253's TSV names."""
    _repo, data, *_ = std_frame.paths()
    return [([*cmd, "--isready-each-game", "1"], t)
            for cmd, t in w.chunk_list(name, 1, sets=SET, which=X8, cand_nodes=NODES, prefix_tag=t253.PREFIX,
                                       engine=data / t257.ENGINE)]


def ref_chunks():
    """The adopted eval's chunks: what t253_x8.py built for it (but micro), so the TSVs are the ones it played."""
    out = chunks_of(REF)
    theirs = [(cmd, t) for cmd, t in t253.arm_chunks(REF) if any(f"_{y}{n}_" in t.name for y, n in X8.items())]
    norm = lambda cl: [([str(x) for x in cmd], t.name) for cmd, t in cl]
    if len(out) != N_CHUNKS or norm(out) != norm(theirs):
        raise SystemExit("T267: the reference's chunks are not Task 253's for the routine two yardsticks")
    return out


def own_chunks():
    """The candidate's chunks: the reference's with the candidate's eval, t267_ names."""
    return [(cmd, t.with_name(PREFIX + t.name)) for cmd, t in chunks_of(CAND)]


def repro_chunks():
    """The spot check: the reference's chunk c00 against each yardstick, cut to its first REPRO_GAMES games."""
    ref, out = ref_chunks(), []
    for k in range(len(X8)):
        cmd, t = ref[k * 8]
        s = [str(x) for x in cmd]
        s[s.index("--games") + 1] = str(REPRO_GAMES)
        tail = f"_n{std_frame.CHUNK}.tsv"
        if "_c00_" not in t.name or not t.name.endswith(tail):
            raise SystemExit(f"T267: {t.name} is not a chunk c00")
        out.append((s, t.with_name(REPRO + t.name[:-len(tail)] + f"_n{REPRO_GAMES}.tsv")))
    return out


def check_pairs():
    """The candidate's chunks must be the reference's with only the eval and the file name changed; returns
    (cand, ref)."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = own_chunks(), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T267: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / CAND) or \
                b[i + 1] != str(data / "eval_dirs" / REF) or ta.name != PREFIX + tb.name.replace(REF, CAND):
            raise SystemExit(f"T267: {ta.name} is not {tb.name} with the candidate's eval")
    return mine, theirs


def header(t):
    return t.read_text(encoding="utf-8").splitlines()[:2]


def want_header(cmd):
    """The two header lines yane-vs-yane-ex writes on the Xeon for `cmd`: binaries, eval directories, seed, games,
    plies and the flag; the engine options and both node budgets."""
    import xeon_frame
    _repo, data, *_ = std_frame.paths()
    s = [str(x) for x in cmd]
    v = lambda flag: s[s.index(flag) + 1]
    rp = lambda flag: xeon_frame.remote_path(v(flag), data)
    return [f"yane-vs-yane-ex bin_a={rp('--a-bin')} eval_dir_a(cand)={rp('--a-eval')} bin_b={rp('--b-bin')} "
            f"eval_dir_b(base)={rp('--b-eval')} seed={v('--seed')} max_games={v('--games')} "
            f"opening_plies={v('--opening-plies')} max_plies={v('--max-plies')} "
            f"isready_each_game={v('--isready-each-game')}",
            f"{YANE_OPTIONS} go_a='go nodes {v('--a-nodes')}' go_b='go nodes {v('--b-nodes')}'"]


def ref_rows(ref):
    """The reference's stored games, chunk by chunk: each TSV finished, its header its command's frame (what the
    11/6 run recorded: build, eval, yardstick, nodes, options, seed, the flag), all 100 games, no fills."""
    out = []
    for cmd, t in ref:
        if not t106.complete(t) or "status=ok" not in t.read_text(encoding="utf-8"):
            raise SystemExit(f"T267_REF_MISSING {t.name} (Task 253's games of the adopted eval, 11/6)")
        if header(t) != want_header(cmd):
            raise SystemExit(f"T267: {t.name}'s header is not its command's frame")
        if list(t.parent.glob(f"{t.stem}_fill*.tsv")):
            raise SystemExit(f"T267: {t.name} has fills; Task 253 played none")
        rows = c.stack(cmd, t)
        if len(rows) != c.arg(cmd, "--games"):
            raise SystemExit(f"T267: {t.name} has {len(rows)} games")
        out.append(rows)
    return out


def pair_scores(stacks):
    """Chunks of rows -> one score per opening pair (the mean of its two games), in chunk order."""
    return np.array([p for rows in stacks for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])


def slices():
    """{yardstick: slice of the 800 pairs}; checked against the chunk names."""
    out, cand = {}, own_chunks()
    for k, (y, n) in enumerate(X8.items()):
        for _, t in cand[k * 8:(k + 1) * 8]:
            if f"_{y}{n}_" not in t.name or not t.name.startswith(f"{PREFIX}{t253.PREFIX}conf253_{CAND}_"):
                raise SystemExit(f"T267: {t.name} is not the candidate on conf253 x {y} {n}")
        out[y] = slice(k * PER_ANCHOR, (k + 1) * PER_ANCHOR)
    return out


def fresh_check(logs, remote_names=()):
    """The candidate has not played conf253's openings but in this task's chunks (a chunk with seed s draws
    s .. s + n/2 - 1), and every t267_ TSV here or on the Xeon is one of this task's chunks, their fills or the
    spot check's."""
    own = {t.name for _, t in own_chunks()}
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SET.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T267: conf253's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    names = [p.name for p in logs.glob("*.tsv")] + list(remote_names)
    played = []
    for name in names:
        m = re.search(r"_seed(\d+)_n(\d+)(?:_fill\d+)?\.tsv$", name)
        if m and CAND in name and not name.startswith(PREFIX) and \
                overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            played.append(name)
    if played:
        raise SystemExit(f"T267: the candidate played conf253's openings before: {played[:3]}")
    ok = own | {t.name for _, t in repro_chunks()}
    stray = [n for n in names if n.startswith(PREFIX) and re.sub(r"_fill\d+\.tsv$", ".tsv", n) not in ok]
    if stray:
        raise SystemExit(f"T267: t267_ files that are not this task's chunks, their fills or the spot check: {stray[:3]}")


# ---------------------------------------------------------------- frame
def preflight(xeon=True):
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    cand, ref = check_pairs()
    spot = repro_chunks()
    names = [t.name for _, t in cand + spot]
    if len(set(names)) != N_CHUNKS + len(X8) or not all(n.startswith(PREFIX) for n in names) or \
            any(t.name.startswith(PREFIX) for _, t in ref):
        raise SystemExit("T267: this task's TSVs are not unique t267_ names beside Task 253's")
    for cmd, t in cand + ref + spot:
        s = [str(x) for x in cmd]
        y = next(a for a, n in X8.items() if f"_{a}{n}_" in t.name)
        if any(x in ("--a-opt", "--b-opt") for x in s) or int(s[s.index("--a-nodes") + 1]) != NODES or \
                int(s[s.index("--b-nodes") + 1]) != X8[y] or s[-2:] != ["--isready-each-game", "1"] or \
                s[s.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                int(s[s.index("--games") + 1]) != (REPRO_GAMES if t.name.startswith(REPRO) else std_frame.CHUNK):
            raise SystemExit(f"T267: {t.name} is not Task 253's frame")
    slices()
    if (xeon_frame.PARALLEL, xeon_frame.GB_PER_GAME) != (20, 2.6):
        raise SystemExit("T267: xeon_frame's 20 games x 2.6 GB (Task 253's X8 memory) changed")
    t257.check_frame()                       # binbo-shogi, the wide build, tanuki, aoba, the adopted eval's nn.bin
    t260.check_evals(data, need_fin=True)    # the candidate's nn.bin as Task 260's export stamped it
    ref_rows(ref)                            # the 16 stored TSVs: finished, their frames, 100 games each
    remote = []
    if xeon:
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T267_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()              # the Xeon's sha256 as recorded 11/6 09:09, while the reference played
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in (("cand", cand), ("ref", ref), ("spot", spot))}
    print(f"T267_PREFLIGHT ok chunks={len(cand)} complete={done} (of {N_CHUNKS} / {N_CHUNKS} / {len(spot)}) "
          f"xeon_checked={xeon} local_tsvs={len(list(logs.glob('*.tsv')))} xeon_tsvs={len(remote)}", flush=True)


# ---------------------------------------------------------------- games
def no_job_left(xeon_frame, g):
    """t262_finish_sp.no_job_left's patterns (jobs of these tags end with DONE_<nonce>, the others with DONE)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; "
                        f"*) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T267_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms, suffix=""):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t260_confirm.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX                   # pre_import lists t267_*.tsv (fills too)
    for name, chunks in arms:
        if not chunks:
            continue
        tag = f"{JOB}_{name}{suffix}"
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, tag)
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, tag)
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T267_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T267_ARM_DONE {name}{suffix} {len(chunks)} chunks {time.strftime('%F %T')}", flush=True)


def search_numbers(t, n):
    """Per game: both sides' moves, average depth and average nodes (the columns a repeated node-fixed search
    should repeat; printed, not judged)."""
    lines = t.read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("game\t"))
    head = lines[i].split("\t")
    keep = [head.index(x) for x in ("cand_moves", "cand_avg_depth", "cand_avg_nodes", "base_moves", "base_avg_depth",
                                    "base_avg_nodes") if x in head]
    return [[ln.split("\t")[k] for k in keep] for ln in lines[i + 1:i + 1 + n]]


def repro_pairs():
    ref = ref_chunks()
    return [(spot, ref[k * 8]) for k, spot in enumerate(repro_chunks())]


def repro_compare(pairs):
    """T267_REPRO_MISMATCH unless each replayed game is the record's game (opening, colour, result, reason, plies)
    and the replay's header is the record's but for the number of games."""
    for (cmd4, t4), (cmd, t) in pairs:
        if not t106.complete(t4):
            raise SystemExit(f"T267_REPRO_MISSING {t4.name}: the spot check has not been played")
        n = c.arg(cmd4, "--games")
        got, want = c.stack(cmd4, t4), c.stack(cmd, t)[:n]
        head = [ln.replace(f" max_games={c.arg(cmd, '--games')} ", f" max_games={n} ") for ln in header(t)]
        bad = [g for g, (x, y) in enumerate(zip(got, want)) if x != y]
        if len(got) != n or len(want) != n or bad or header(t4) != head:
            raise SystemExit(f"T267_REPRO_MISMATCH {t4.name}: games {bad} of {len(got)} differ from {t.name} "
                             f"(header equal: {header(t4) == head}); the reference's games are not reused")
        same = search_numbers(t4, n) == search_numbers(t, n)
        print(f"T267_REPRO ok {t4.name}: {n} games are the record's (depth and node columns equal: {same})",
              flush=True)


def xeon():
    preflight()
    cand, _ref = check_pairs()
    play([(REF, repro_chunks())], "_repro")
    repro_compare(repro_pairs())
    play([(CAND, cand)])
    for r in range(c.FILL_ROUNDS):
        fills = c.fills_needed(cand)
        if not fills:
            break
        print(f"T267_FILL round {r}: {[t.name for _, t in fills]}", flush=True)
        play([(CAND, fills)], f"_fill{r}")
    short = [t.name for cmd, t in cand if len(c.stack(cmd, t)) != c.arg(cmd, "--games")]
    if short:
        raise SystemExit(f"T267_SHORT after {c.FILL_ROUNDS} fill rounds: {short[:3]}")
    print("T267_XEON_DONE", flush=True)


def enqueue():
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    for name, cmd in QUEUE:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T267_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t267_x8_t260.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T267_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- verdict
def rule(lo, hi):
    return VERDICTS[0] if lo > 0 else (VERDICTS[1] if hi < 0 else VERDICTS[2])


def judge(a, b):
    """The verdict from the pooled 800 pairs (pair scores in chunk order), and each yardstick as a description."""
    sl = slices()
    if [(s.start, s.stop) for s in sl.values()] != [(0, PER_ANCHOR), (PER_ANCHOR, N_PAIRS)]:
        raise SystemExit("T267: the two yardsticks are not the 800 pairs")
    routine = t260.compare(a, b, BOOT_SEED)
    res = dict(task=TAG, candidate=CAND, ref=REF, sets=SET, nodes=NODES, anchors=X8, routine=routine,
               verdict=rule(*routine["ci"]))
    res["desc"] = {y: t260.compare(a, b, BOOT_SEED + 1 + k, sl[y]) for k, y in enumerate(X8)}
    return res


def x1_note(logs, routine):
    """Description only: 8x minus each 1x answer (the confirmation on cf603, 800 pairs; the main judgment, 4,800
    pairs, which is the value that passed `STRONGER` and so reads high), with the SE of that difference from the
    two bootstrap intervals (width / 3.92, as Task 253's decide)."""
    se = lambda ci: (ci[1] - ci[0]) / 3.92
    out = {}
    for key, name, pick in (("confirm", X1, lambda j: (j.get("candidate"), j["routine"])), ("main", MAIN, lambda j: (j.get("arm"), j))):
        p = logs / name
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        who, r = pick(j)
        if (who, j.get("ref")) != (CAND, REF):
            continue
        out[key] = dict(x1=r["delta"], x1_ci=r["ci"], pairs=r["pairs"], diff=routine["delta"] - r["delta"],
                        diff_se=float(np.hypot(se(routine["ci"]), se(r["ci"]))))
    return out or None


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, _data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T267: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T267: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(logs):
    out = logs / RESULTS
    cand, ref = check_pairs()
    repro_compare(repro_pairs())             # no verdict unless the spot check was played and passed
    missing = [t.name for _, t in cand if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T267_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    sa, sb = [c.stack(cmd, t) for cmd, t in cand], ref_rows(ref)
    short = [t.name for (cmd, t), r in zip(cand, sa) if len(r) != c.arg(cmd, "--games")]
    if short:
        raise SystemExit(f"T267_SHORT {len(short)} chunks without all their games (run `xeon` again): {short[:2]}")
    for (cmd, t), x, y in zip(cand, sa, sb):
        if header(t) != want_header(cmd):
            raise SystemExit(f"T267: {t.name}'s header is not its command's frame")
        if [(r["opening_seed"], r["opening"], r["color"]) for r in x] != \
                [(r["opening_seed"], r["opening"], r["color"]) for r in y]:
            raise SystemExit(f"T267: {t.name} and the reference's chunk do not play the same openings")
    a, b = pair_scores(sa), pair_scores(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        raise SystemExit(f"T267: {len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    res = judge(a, b)
    res["fills"] = sorted(p.name for _, t in cand for p in t.parent.glob(f"{t.stem}_fill*.tsv"))
    res["reference"] = dict(played="Task 253, 2026-11-06 (reused, not replayed)", files=[t.name for _, t in ref],
                            spot_check=[t.name for _, t in repro_chunks()], spot_games=REPRO_GAMES)
    elo = t257.g.t240.elo
    res["elo"] = {k: {y: float(elo(np.nanmean(v[s]))) for y, s in slices().items()} for k, v in (("cand", a), ("ref", b))}
    res["x1"] = x1_note(logs, res["routine"])
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']} dropped={r['dropped']}"
    print(f"T267_ROUTINE {CAND} - {REF} at {NODES} nodes = {f(res['routine'])}", flush=True)
    for k, v in res["desc"].items():
        print(f"T267_DESC {k} {f(v)}", flush=True)
    for k, v in (res["x1"] or {}).items():
        print(f"T267_DESC x8 - x1 {k} ({v['pairs']} pairs, only the sign is read) = {v['diff']:+.1f} "
              f"(SE {v['diff_se']:.1f}; x1 {v['x1']:+.1f})", flush=True)
    print(f"T267_VERDICT {res['verdict']} (interval's lower end > 0: HELPS, upper end < 0: HURTS)", flush=True)


# ---------------------------------------------------------------- checks
def power(ses=(12.3, 12.9)):
    """P(verdict) and P(point < 0) for true 8x differences. SE of the pooled routine two over 800 pairs at 8x:
    12.3 = Task 253's interval width / 3.92 (logs/task253_results.json: the same frame, set and reference, another
    candidate); 12.9 = what these two evals' scores (about 0.72 and 0.74 against the yardsticks) make of it
    (reviewer-stats, 1st round). Task 232's raw data gave 11.3 - 11.6 (reports/task253_x8_candidate.md §2)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    for se in ses:
        print(f"SE {se}\ntrue\tP(HELPS)\tP(HURTS)\tP(NOT_SHOWN)\tP(point<0)\tP(0<=point<10)")
        for true in (-25, -20, -10, 0, 10, 15, 20, 25, 30, 40):
            h, u = cdf(true / se - 1.96), cdf(-true / se - 1.96)
            print(f"{true:+d}\t{h:.3f}\t{u:.3f}\t{1 - h - u:.3f}\t{cdf(-true / se):.3f}\t"
                  f"{cdf((10 - true) / se) - cdf(-true / se):.3f}")


def expect_exit(f, word):
    try:
        f()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"no stop with {word}")


def selftest():
    _repo, data, logs, *_ = std_frame.paths()
    assert (CAND, REF) == ("task260_fin_c64x2-lrdecay", "task247_fin_c0-31-lrdecay") and t253.CAND == REF
    assert NODES == 800_000 == t253.NODES and X8 == {"tanuki": 448_000, "aoba": 160_000} and list(X8) == ["tanuki", "aoba"]
    assert all(t253.X8C[y] == n for y, n in X8.items())               # Task 253's yardstick nodes
    assert SET == {"conf253": tuple(20353000 + 100 * i for i in range(8))} and (N_CHUNKS, N_PAIRS) == (16, 800)
    cand, ref = check_pairs()
    names, rnames = [t.name for _, t in cand], [t.name for _, t in ref]
    assert len(set(names)) == 16 and all(n.startswith("t267_X8conf253_task260_fin_c64x2-lrdecay_") for n in names)
    assert len(set(rnames)) == 16 and all(n.startswith("X8conf253_task247_fin_c0-31-lrdecay_") for n in rnames)
    assert not any(n.startswith((t260.PREFIX, c.PREFIX, t253.PREFIX)) for n in names)   # other tasks' names
    assert sum("_tanuki448000_" in n for n in names) == 8 and sum("_aoba160000_" in n for n in names) == 8
    assert rnames[0] == "X8conf253_task247_fin_c0-31-lrdecay_tanuki448000_c00_seed20353000_n100.tsv"
    assert names[15] == "t267_X8conf253_task260_fin_c64x2-lrdecay_aoba160000_c07_seed20353700_n100.tsv"
    for cmd, _ in cand + ref:
        s = [str(x) for x in cmd]
        assert s[s.index("--a-nodes") + 1] == "800000" and s[s.index("--b-nodes") + 1] in ("448000", "160000")
        assert s[-2:] == ["--isready-each-game", "1"] and "--a-opt" not in s and "--b-opt" not in s
    rd = os.environ.get("BINBO_WORKER_DATA", "")                     # the worker's data directory (xeon_frame.REMOTE)
    assert want_header(ref[0][0]) == [                               # the 11/6 TSV's two lines, letter for letter
        f"yane-vs-yane-ex bin_a={rd}/engines/yaneuraou_wide/wide-avx2 "
        f"eval_dir_a(cand)={rd}/eval_dirs/task247_fin_c0-31-lrdecay "
        f"bin_b={rd}/engines/yaneuraou/source/YaneuraOu-by-gcc "
        f"eval_dir_b(base)={rd}/engines/yaneuraou/eval seed=20353000 max_games=100 "
        "opening_plies=6 max_plies=320 isready_each_game=1",
        "yane_options=USI_OwnBook:false,Threads:1,MinimumThinkingTime:0,NetworkDelay:0,NetworkDelay2:0 extra_a=[] "
        "extra_b=[] go_a='go nodes 800000' go_b='go nodes 448000'"]
    spot = repro_chunks()
    assert [t.name for _, t in spot] == [
        "t267_repro_X8conf253_task247_fin_c0-31-lrdecay_tanuki448000_c00_seed20353000_n4.tsv",
        "t267_repro_X8conf253_task247_fin_c0-31-lrdecay_aoba160000_c00_seed20353000_n4.tsv"]
    for (cmd4, _), (cmd, _) in repro_pairs():                         # the record's command but for --games
        a, b = [str(x) for x in cmd4], [str(x) for x in cmd]
        i = a.index("--games")
        assert a[:i + 1] + a[i + 2:] == b[:i + 1] + b[i + 2:] and (a[i + 1], b[i + 1]) == ("4", "100")
    assert [(s.start, s.stop) for s in slices().values()] == [(0, 400), (400, 800)]
    assert JOB.startswith("task260_") and not JOB.startswith("task260_confirm")
    assert [n for n, _ in QUEUE] == ["345_t267_x8.sh", "346_t267_decide.sh"]
    assert rule(0.1, 9.0) == "HELPS_AT_X8" and rule(-9.0, -0.1) == "HURTS_AT_X8"
    assert rule(-0.1, 0.1) == rule(0.0, 5.0) == rule(-5.0, 0.0) == "NOT_SHOWN_AT_X8"
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    r = judge(x, x)
    assert r["routine"]["delta"] == 0 and r["routine"]["pairs"] == 800 and r["verdict"] == "NOT_SHOWN_AT_X8"
    y = x.copy()
    y[::5] = 0.0                                                      # the reference loses a fifth of the pairs
    r = judge(x, y)
    assert r["routine"]["ci"][0] > 0 and r["verdict"] == "HELPS_AT_X8" and all(v["delta"] > 0 for v in r["desc"].values())
    r2 = judge(y, x)
    assert r2["routine"]["ci"][1] < 0 and r2["verdict"] == "HURTS_AT_X8"
    assert abs(r2["routine"]["delta"] + r["routine"]["delta"]) < 1e-9
    elo = t257.g.t240.elo
    assert abs(r["routine"]["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9
    assert abs(r["desc"]["aoba"]["delta"] - (elo(x[400:].mean()) - elo(y[400:].mean()))) < 1e-9
    z = x.copy()
    z[:400:5] = 0.0                                                   # only tanuki's pairs differ
    r = judge(x, z)
    assert r["desc"]["tanuki"]["delta"] > 0 and r["desc"]["aoba"]["delta"] == 0
    c.selftest_fill()                                                 # the fill code this task reuses
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fresh_check(d, names + [n.replace(".tsv", "_fill036.tsv") for n in names[:2]] + [t.name for _, t in spot]
                    + rnames + ["t260c_cf603_task260_fin_c64x2-lrdecay_aoba20000_c00_seed20603000_n100.tsv"])
        expect_exit(lambda: fresh_check(d, ["X8conf253_task260_fin_c64x2-lrdecay_aoba160000_c03_seed20353300_n100.tsv"]),
                    "played conf253's openings before")
        expect_exit(lambda: fresh_check(d, ["zz_task260_fin_c64x2-lrdecay_micro22000_c0_seed20353749_n2.tsv"]),
                    "played conf253's openings before")
        expect_exit(lambda: fresh_check(d, ["t267_cf670_task260_fin_c64x2-lrdecay_aoba160000_c00_seed20670000_n100.tsv"]),
                    "not this task's chunks")
        expect_exit(lambda: fresh_check(d, [names[0].replace("_n100.tsv", "_n4.tsv")]), "not this task's chunks")
        full, four = d / "X8_full_seed20353000_n100.tsv", d / "t267_repro_X8_full_seed20353000_n4.tsv"
        cmd = ["yane-vs-yane-ex", "--seed", "20353000", "--games", "100", "--isready-each-game", "1"]
        cmd4 = ["yane-vs-yane-ex", "--seed", "20353000", "--games", "4", "--isready-each-game", "1"]
        c.fake_tsv(full, 20353000, 100)
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T267_REPRO_MISSING")
        c.fake_tsv(four, 20353000, 4)
        repro_compare([((cmd4, four), (cmd, full))])                  # the record's first four games: passes
        text = four.read_text(encoding="utf-8")
        four.write_text(text.replace("\tresign\t100\t", "\tresign\t101\t", 1), encoding="utf-8")   # game 0's plies
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T267_REPRO_MISMATCH")
        four.write_text(text.replace("yane-vs-yane-ex (fake)", "yane-vs-yane-ex (other)"), encoding="utf-8")
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T267_REPRO_MISMATCH")
        c.fake_tsv(four, 20353001, 4)                                 # other openings: the stack itself stops
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "is not the chunk's game")
    if all(t106.complete(t) for _, t in ref) and (logs / T253).exists():
        # the stored reference through this task's own reading and pairing: against itself 0, and against Task 253's
        # other arm (F512, the same 16 chunks) Task 253's recorded answer
        b = pair_scores(ref_rows(ref))
        r = judge(b, b)
        assert r["routine"]["delta"] == 0 and r["routine"]["pairs"] == 800 and r["verdict"] == "NOT_SHOWN_AT_X8"
        f512 = [(cmd, t) for cmd, t in t253.arm_chunks(t253.F512) if any(f"_{y}{n}_" in t.name for y, n in X8.items())]
        assert len(f512) == 16 and all(t106.complete(t) for _, t in f512)
        f = pair_scores([c.stack(cmd, t) for cmd, t in f512])
        was = json.loads((logs / T253).read_text(encoding="utf-8"))["routine"]
        r = judge(b, f)
        assert abs(r["routine"]["delta"] - was["pooled"]["delta_elo"]) < 1e-6, (r["routine"], was["pooled"])
        assert all(abs(r["desc"][y]["delta"] - was["per_anchor"][y]["delta_elo"]) < 1e-6 for y in X8)
        print(f"T267_SELFTEST stored reference: 800 pairs, against F512 {r['routine']['delta']:+.3f} "
              f"(Task 253 recorded {was['pooled']['delta_elo']:+.3f}), interval width / 3.92 = "
              f"{(r['routine']['ci'][1] - r['routine']['ci'][0]) / 3.92:.2f}", flush=True)
    else:
        print("T267_SELFTEST the stored reference is not here: its reading and pairing were not tested", flush=True)
    print("T267_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight(xeon="--local" not in sys.argv)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "enqueue":
        enqueue()
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
