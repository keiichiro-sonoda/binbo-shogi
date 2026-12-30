#!/usr/bin/env python3
"""Task 281: the newly adopted eval against the one it replaced, at 8x the judging depth
(reports/task281_x8_t279.md; Task 267's question asked again, a copy of t267_x8_t260.py).

Only the candidate plays. The previous adopted eval (task260_fin_c64x2-lrdecay) played this frame on 11/10 as
Task 267's candidate: 800k nodes (8 x the judging 100k) against the yardsticks at 8x on conf253 = spaced_set(20353000),
Xeon, the wide AVX2 build, default hash, --isready-each-game 1. Node-fixed games repeat (docs/evaluation_protocol.md
決め事 3), so its 16 TSVs (t267_X8conf253_task260_..., tanuki 448k and aoba 160k, 8 chunks x 100 games each) are the
reference, and task279_fin_c64x4-fx (the candidate, adopted 11/19, which never played conf253) plays the same 16
chunks under t281_ names: 800 opening pairs.

Before the long run `xeon` replays the reference's first 4 games of chunk c00 against each yardstick and stops with
T281_REPRO_MISMATCH unless every game's opening, colour, result, reason and plies and the TSV's header are the 11/10
record's.

Verdict on the pooled 800 pairs (Task 230 / 253 / 267's rule): HELPS_AT_X8 if the 95% interval's lower end > 0,
HURTS_AT_X8 if its upper end < 0, NOT_SHOWN_AT_X8 otherwise. Material for the author, not a gate: the candidate was
adopted on 11/19 on the 1x rules (logs/task279_results.json, logs/task279_confirm.json) and floodgate.

Every chunk of the candidate counts in full, as in t267: a chunk stopped on an SPRT verdict is filled with the same
openings and colours (t260_confirm's stack / fills_needed), and `decide` gives no verdict unless all 100 games of
every chunk are there.

    python t281_x8_t279.py preflight [--local]   names, pairs, frames, the stored reference, the set; no games
    python t281_x8_t279.py xeon                  the spot check, then the candidate's 16 chunks on the Xeon
    python t281_x8_t279.py decide                once: the verdict (logs/task281_results.json)
    python t281_x8_t279.py enqueue               the Xeon queue jobs 403 (xeon) and 404 (decide)
    python t281_x8_t279.py selftest              names, pairs, slices, the rule, Task 267's answer from the stored files
    python t281_x8_t279.py power                 P(verdict) for true differences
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
import t242_wide_c32 as t242  # noqa: E402
import t253_x8 as t253  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t260_confirm as c  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t267_x8_t260 as t267  # noqa: E402
import t279_four_epochs_fast as t279  # noqa: E402

TAG = "task281"
JOB = "task279_x8"                                 # the Xeon job directories: jobs/task279_x8_<eval>[_repro|_fill<r>].
#                                                    t279.no_job_left (the latest list, Tasks 250-279) knows task279_*
#                                                    ends with DONE_<nonce>; a task281_* directory would look unfinished
#                                                    to it (as Task 267 used task260_*)
PREFIX = "t281_"
CAND, REF = t279.FIN, t260.FIN                     # task279_fin_c64x4-fx (adopted 11/19), task260_fin_c64x2-lrdecay
CAND_SHA = "b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7"   # its nn.bin as adopted
MUL = 8
NODES = MUL * std_frame.NODES                      # 800,000 for both evals
X8 = {a: MUL * n for a, n in std_frame.ANCHORS_TASK203.items()}   # tanuki 448k, aoba 160k (chunk order; 8 chunks each)
SET = t253.SET                                     # {"conf253": spaced_set(20353000)}: the reference played it at 8x
#                                                    on 11/10 (Task 267), the candidate never
PER_ANCHOR = 8 * (std_frame.CHUNK // 2)            # 400 opening pairs per yardstick
N_CHUNKS = len(SET) * 8 * len(X8)                  # 16 per arm
N_PAIRS = len(SET) * PER_ANCHOR * len(X8)          # 800 per arm
REPRO_GAMES = 4                                    # the spot check: the reference's first games of chunk c00
REPRO = PREFIX + "repro_"
YANE_OPTIONS = t267.YANE_OPTIONS
RESULTS = "task281_results.json"
LOCK = "task281_decide.lock"
BOOT_SEED = 20811119                               # t260.compare draws t260.BOOT = 10,000 resamplings
VERDICTS = ("HELPS_AT_X8", "HURTS_AT_X8", "NOT_SHOWN_AT_X8")
X1 = "task279_confirm.json"                        # the 1x confirmation (cf781, routine two 800 pairs), description
MAIN = "task279_results.json"                      # the 1x main judgment (9,600 pairs), description
T267 = "task267_results.json"                      # Task 267's answer from the reference's files (selftest's oracle)
QUEUE = (("403_t281_x8.sh", "xeon"), ("404_t281_decide.sh", "decide --after 403_t281_x8.sh"))


# ---------------------------------------------------------------- chunks
def chunks_of(name):
    """Task 253's frame (conf253 at 8x) for the routine two yardsticks (yardstick outer, 8 chunks each), under
    Task 253's TSV names."""
    _repo, data, *_ = std_frame.paths()
    return [([*cmd, "--isready-each-game", "1"], t)
            for cmd, t in w.chunk_list(name, 1, sets=SET, which=X8, cand_nodes=NODES, prefix_tag=t253.PREFIX,
                                       engine=data / t257.ENGINE)]


def ref_chunks():
    """The reference's chunks: what t267_x8_t260.py built for its candidate, so the TSVs are the ones it played."""
    out = [(cmd, t.with_name(t267.PREFIX + t.name)) for cmd, t in chunks_of(REF)]
    norm = lambda cl: [([str(x) for x in cmd], t.name) for cmd, t in cl]
    if len(out) != N_CHUNKS or t267.CAND != REF or norm(out) != norm(t267.own_chunks()):
        raise SystemExit("T281: the reference's chunks are not Task 267's candidate's")
    return out


def own_chunks():
    """The candidate's chunks: the reference's with the candidate's eval, t281_ names."""
    return [(cmd, t.with_name(PREFIX + t.name)) for cmd, t in chunks_of(CAND)]


def repro_chunks():
    """The spot check: the reference's chunk c00 against each yardstick, cut to its first REPRO_GAMES games."""
    ref, out = ref_chunks(), []
    for k in range(len(X8)):
        cmd, t = ref[k * 8]
        s = [str(x) for x in cmd]
        s[s.index("--games") + 1] = str(REPRO_GAMES)
        tail = f"_n{std_frame.CHUNK}.tsv"
        if "_c00_" not in t.name or not t.name.endswith(tail) or not t.name.startswith(t267.PREFIX):
            raise SystemExit(f"T281: {t.name} is not a chunk c00 of Task 267")
        out.append((s, t.with_name(REPRO + t.name[len(t267.PREFIX):-len(tail)] + f"_n{REPRO_GAMES}.tsv")))
    return out


def check_pairs():
    """The candidate's chunks must be the reference's with only the eval and the file name changed; returns
    (cand, ref)."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = own_chunks(), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T281: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / CAND) or \
                b[i + 1] != str(data / "eval_dirs" / REF) or \
                ta.name != PREFIX + tb.name[len(t267.PREFIX):].replace(REF, CAND):
            raise SystemExit(f"T281: {ta.name} is not {tb.name} with the candidate's eval")
    return mine, theirs


header = t267.header
want_header = t267.want_header


def finished_ok(t):
    """The TSV ended normally: its summary says status=ok and errors=0 (yane-vs-yane-ex's last lines)."""
    lines = [ln for ln in (t.read_text(encoding="utf-8") if t.exists() else "").splitlines() if ln.strip()]
    # only the last summary decides (gpt-6.2-sol, 3rd and 4th rounds: an earlier ok must not count): the last line is
    # status=ok, and after the status= line before it comes a games_played= line saying errors=0
    st = [i for i, ln in enumerate(lines) if ln.startswith("status=")]
    if not t106.complete(t) or not st or st[-1] != len(lines) - 1 or lines[-1] != "status=ok":
        return False
    block = lines[(st[-2] + 1 if len(st) > 1 else 0):-1]
    summ = [ln for ln in block if "games_played=" in ln]
    return bool(summ) and re.search(r"\berrors=0\b", summ[-1]) is not None


def check_finished(cand, spot):
    """decide uses only TSVs that ended normally: the spot check's, the candidate's chunks and their fills
    (gpt-6.2-sol, 1st round: a chunk without status=ok would otherwise be judged)."""
    used = [t for _, t in spot] + [t for _, t in cand] + \
        [p for _, t in cand for p in sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))]
    bad = [t.name for t in used if not finished_ok(t)]
    if bad:
        raise SystemExit(f"T281_NOT_OK {len(bad)} TSVs without status=ok / errors=0, e.g. {bad[:2]}")


def queue_rc_ok(name):
    """The queue job `name` (in work/queue/xeon/done) ended with rc 0."""
    _repo, data, *_ = std_frame.paths()
    p = data / "work/queue/xeon/done" / f"{name}.rc"
    rc = p.read_text(encoding="utf-8").split()[0] if p.exists() else "missing"
    if rc != "0":
        raise SystemExit(f"T281_XEON_JOB_FAILED {name} rc={rc}: no verdict")


def ref_rows(ref):
    """The reference's stored games, chunk by chunk: each TSV finished, its header its command's frame (what the
    11/10 run recorded), all 100 games, no fills."""
    out = []
    for cmd, t in ref:
        if not finished_ok(t):
            raise SystemExit(f"T281_REF_MISSING {t.name} (Task 267's games of {REF}, 11/10)")
        if header(t) != want_header(cmd):
            raise SystemExit(f"T281: {t.name}'s header is not its command's frame")
        if list(t.parent.glob(f"{t.stem}_fill*.tsv")):
            raise SystemExit(f"T281: {t.name} has fills; Task 267 played none")
        rows = c.stack(cmd, t)
        if len(rows) != c.arg(cmd, "--games"):
            raise SystemExit(f"T281: {t.name} has {len(rows)} games")
        out.append(rows)
    return out


pair_scores = t267.pair_scores


def slices():
    """{yardstick: slice of the 800 pairs}; checked against the chunk names."""
    out, cand = {}, own_chunks()
    for k, (y, n) in enumerate(X8.items()):
        for _, t in cand[k * 8:(k + 1) * 8]:
            if f"_{y}{n}_" not in t.name or not t.name.startswith(f"{PREFIX}{t253.PREFIX}conf253_{CAND}_"):
                raise SystemExit(f"T281: {t.name} is not the candidate on conf253 x {y} {n}")
        out[y] = slice(k * PER_ANCHOR, (k + 1) * PER_ANCHOR)
    return out


def fresh_check(logs, remote_names=()):
    """The candidate has not played conf253's openings but in this task's chunks (a chunk with seed s draws
    s .. s + n/2 - 1), and every t281_ TSV here or on the Xeon is one of this task's chunks, their fills or the
    spot check's."""
    own = {t.name for _, t in own_chunks()}
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SET.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T281: conf253's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    names = [p.name for p in logs.glob("*.tsv")] + list(remote_names)
    played = []
    for name in names:
        m = re.search(r"_seed(\d+)_n(\d+)(?:_fill\d+)?\.tsv$", name)
        if m and CAND in name and not name.startswith(PREFIX) and \
                overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            played.append(name)
    if played:
        raise SystemExit(f"T281: the candidate played conf253's openings before: {played[:3]}")
    ok = own | {t.name for _, t in repro_chunks()}
    stray = [n for n in names if n.startswith(PREFIX) and re.sub(r"_fill\d+\.tsv$", ".tsv", n) not in ok]
    if stray:
        raise SystemExit(f"T281: t281_ files that are not this task's chunks, their fills or the spot check: {stray[:3]}")


# ---------------------------------------------------------------- frame
def check_cand_xeon(xeon_frame):
    """If the Xeon already holds the two evals (Task 279's confirmation copied them), their nn.bin are the local ones
    (remote_run rsyncs the directory before it plays, so a missing copy is fine)."""
    _repo, data, *_ = std_frame.paths()
    want = {f"eval_dirs/{n}/nn.bin": t242.sha256(data / "eval_dirs" / n / "nn.bin") for n in (CAND, REF)}
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE} || exit 3; test -d eval_dirs -a -r eval_dirs -a -x eval_dirs || exit 5; "
                       f"for f in {' '.join(want)}; do d=$(dirname $f); "
                       f"if test -e $f; then sha256sum $f || exit 4; "
                       f"elif test -L $f -o -L $d -o -L eval_dirs; then exit 7; "
                       f"elif test -e $d && ! test -d $d -a -r $d -a -x $d; then exit 6; fi; done; exit 0",
                       check=False, capture=True)
    # only a file whose eval directory is missing or readable and lacks it may be skipped; a check that cannot run
    # stops (gpt-6.2-sol, 1st and 2nd rounds)
    if r.returncode != 0:
        raise SystemExit(f"T281_XEON_UNREACHABLE rc={r.returncode} while checking the evals")
    got = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
    bad = [f for f, h in got.items() if want.get(f) != h]
    if bad:
        raise SystemExit(f"T281: the Xeon's eval differs from the local one: {bad}")
    return sorted(got)


def preflight(xeon=True):
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    cand, ref = check_pairs()
    spot = repro_chunks()
    names = [t.name for _, t in cand + spot]
    if len(set(names)) != N_CHUNKS + len(X8) or not all(n.startswith(PREFIX) for n in names) or \
            any(t.name.startswith(PREFIX) for _, t in ref):
        raise SystemExit("T281: this task's TSVs are not unique t281_ names beside Task 267's")
    for cmd, t in cand + ref + spot:
        s = [str(x) for x in cmd]
        y = next(a for a, n in X8.items() if f"_{a}{n}_" in t.name)
        if any(x in ("--a-opt", "--b-opt") for x in s) or int(s[s.index("--a-nodes") + 1]) != NODES or \
                int(s[s.index("--b-nodes") + 1]) != X8[y] or s[-2:] != ["--isready-each-game", "1"] or \
                s[s.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                int(s[s.index("--games") + 1]) != (REPRO_GAMES if t.name.startswith(REPRO) else std_frame.CHUNK):
            raise SystemExit(f"T281: {t.name} is not Task 253's frame")
    slices()
    if (xeon_frame.PARALLEL, xeon_frame.GB_PER_GAME) != (20, 2.6):
        raise SystemExit("T281: xeon_frame's 20 games x 2.6 GB (Task 253's X8 memory) changed")
    t257.check_frame()                       # binbo-shogi, the wide build, tanuki, aoba (as Task 267)
    t279.check_evals(data, need_fin=True)    # the reference as Task 260's export stamped it, the candidate as Task 279's
    if t242.sha256(data / "eval_dirs" / CAND / "nn.bin") != CAND_SHA:
        raise SystemExit(f"T281: eval_dirs/{CAND}/nn.bin is not the adopted one ({CAND_SHA[:12]})")
    ref_rows(ref)                            # the 16 stored TSVs: finished, their frames, 100 games each
    remote, on_xeon = [], []
    if xeon:
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T281_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()              # the Xeon's binbo-shogi, yardsticks and wide build as recorded
        on_xeon = check_cand_xeon(xeon_frame)
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in (("cand", cand), ("ref", ref), ("spot", spot))}
    print(f"T281_PREFLIGHT ok chunks={len(cand)} complete={done} (of {N_CHUNKS} / {N_CHUNKS} / {len(spot)}) "
          f"xeon_checked={xeon} evals_on_xeon={len(on_xeon)} local_tsvs={len(list(logs.glob('*.tsv')))} "
          f"xeon_tsvs={len(remote)}", flush=True)


# ---------------------------------------------------------------- games
def play(arms, suffix=""):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t267.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX                   # pre_import lists t281_*.tsv (fills too)
    for name, chunks in arms:
        if not chunks:
            continue
        tag = f"{JOB}_{name}{suffix}"
        t279.no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, tag)
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, tag)
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T281_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T281_ARM_DONE {name}{suffix} {len(chunks)} chunks {time.strftime('%F %T')}", flush=True)


search_numbers = t267.search_numbers


def repro_pairs():
    ref = ref_chunks()
    return [(spot, ref[k * 8]) for k, spot in enumerate(repro_chunks())]


def repro_compare(pairs):
    """T281_REPRO_MISMATCH unless each replayed game is the record's game (opening, colour, result, reason, plies)
    and the replay's header is the record's but for the number of games."""
    for (cmd4, t4), (cmd, t) in pairs:
        if not t106.complete(t4):
            raise SystemExit(f"T281_REPRO_MISSING {t4.name}: the spot check has not been played")
        n = c.arg(cmd4, "--games")
        if not finished_ok(t4) or list(t4.parent.glob(f"{t4.stem}_fill*.tsv")) or len(c.rows_of(t4, n)) != n:
            raise SystemExit(f"T281_REPRO_MISMATCH {t4.name}: not one TSV that ended with status=ok, errors=0 and "
                             f"all {n} games (gpt-6.2-sol, 2nd round)")
        got, want = c.stack(cmd4, t4), c.stack(cmd, t)[:n]
        head = [ln.replace(f" max_games={c.arg(cmd, '--games')} ", f" max_games={n} ") for ln in header(t)]
        bad = [g for g, (x, y) in enumerate(zip(got, want)) if x != y]
        if len(got) != n or len(want) != n or bad or header(t4) != head:
            raise SystemExit(f"T281_REPRO_MISMATCH {t4.name}: games {bad} of {len(got)} differ from {t.name} "
                             f"(header equal: {header(t4) == head}); the reference's games are not reused")
        same = search_numbers(t4, n) == search_numbers(t, n)
        print(f"T281_REPRO ok {t4.name}: {n} games are the record's (depth and node columns equal: {same})",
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
        print(f"T281_FILL round {r}: {[t.name for _, t in fills]}", flush=True)
        play([(CAND, fills)], f"_fill{r}")
    short = [t.name for cmd, t in cand if len(c.stack(cmd, t)) != c.arg(cmd, "--games")]
    if short:
        raise SystemExit(f"T281_SHORT after {c.FILL_ROUNDS} fill rounds: {short[:3]}")
    print("T281_XEON_DONE", flush=True)


def enqueue():
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    for name, cmd in QUEUE:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T281_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t281_x8_t279.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T281_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- verdict
def rule(lo, hi):
    return VERDICTS[0] if lo > 0 else (VERDICTS[1] if hi < 0 else VERDICTS[2])


def judge(a, b, seed=BOOT_SEED):
    """The verdict from the pooled 800 pairs (pair scores in chunk order), and each yardstick as a description."""
    sl = slices()
    if [(s.start, s.stop) for s in sl.values()] != [(0, PER_ANCHOR), (PER_ANCHOR, N_PAIRS)]:
        raise SystemExit("T281: the two yardsticks are not the 800 pairs")
    routine = t260.compare(a, b, seed)
    res = dict(task=TAG, candidate=CAND, ref=REF, sets=SET, nodes=NODES, anchors=X8, routine=routine,
               verdict=rule(*routine["ci"]))
    res["desc"] = {y: t260.compare(a, b, seed + 1 + k, sl[y]) for k, y in enumerate(X8)}
    return res


def x1_note(logs, routine):
    """Description only: 8x minus each 1x answer (the confirmation on cf781, routine two 800 pairs; the main
    judgment, 9,600 pairs, which is the value that passed `STRONGER` and so reads high), with the SE of that
    difference from the two bootstrap intervals (width / 3.92, as Task 267's decide)."""
    se = lambda ci: (ci[1] - ci[0]) / 3.92
    out = {}
    for key, name, pick in (("confirm", X1, lambda j: (j.get("candidate"), j["routine"])),
                            ("main", MAIN, lambda j: (j.get("arm"), j))):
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
        raise SystemExit(f"T281: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T281: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        if (logs / RESULTS).exists():        # a run that published and unlocked just before (gpt-6.2-sol, 1st round)
            raise SystemExit(f"T281: {logs / RESULTS} exists; decide runs once")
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
        raise SystemExit(f"T281_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    check_finished(cand, repro_chunks())
    sa, sb = [c.stack(cmd, t) for cmd, t in cand], ref_rows(ref)
    short = [t.name for (cmd, t), r in zip(cand, sa) if len(r) != c.arg(cmd, "--games")]
    if short:
        raise SystemExit(f"T281_SHORT {len(short)} chunks without all their games (run `xeon` again): {short[:2]}")
    for (cmd, t), x, y in zip(cand, sa, sb):
        if header(t) != want_header(cmd):
            raise SystemExit(f"T281: {t.name}'s header is not its command's frame")
        if [(r["opening_seed"], r["opening"], r["color"]) for r in x] != \
                [(r["opening_seed"], r["opening"], r["color"]) for r in y]:
            raise SystemExit(f"T281: {t.name} and the reference's chunk do not play the same openings")
    a, b = pair_scores(sa), pair_scores(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        raise SystemExit(f"T281: {len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    res = judge(a, b)
    res["fills"] = sorted(p.name for _, t in cand for p in t.parent.glob(f"{t.stem}_fill*.tsv"))
    res["reference"] = dict(played="Task 267, 2026-11-10 (reused, not replayed)", files=[t.name for _, t in ref],
                            spot_check=[t.name for _, t in repro_chunks()], spot_games=REPRO_GAMES)
    elo = t257.g.t240.elo
    res["elo"] = {k: {y: float(elo(np.nanmean(v[s]))) for y, s in slices().items()} for k, v in (("cand", a), ("ref", b))}
    res["x1"] = x1_note(logs, res["routine"])
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']} dropped={r['dropped']}"
    print(f"T281_ROUTINE {CAND} - {REF} at {NODES} nodes = {f(res['routine'])}", flush=True)
    for k, v in res["desc"].items():
        print(f"T281_DESC {k} {f(v)}", flush=True)
    for k, v in (res["x1"] or {}).items():
        print(f"T281_DESC x8 - x1 {k} ({v['pairs']} pairs, only the sign is read) = {v['diff']:+.1f} "
              f"(SE {v['diff_se']:.1f}; x1 {v['x1']:+.1f})", flush=True)
    print(f"T281_VERDICT {res['verdict']} (interval's lower end > 0: HELPS, upper end < 0: HURTS)", flush=True)


# ---------------------------------------------------------------- checks
def power(ses=(13.1, 13.5)):
    """P(verdict) and P(point < 0) for true 8x differences. SE of the pooled routine two over 800 pairs at 8x:
    13.1 = Task 267's interval width / 3.92 (logs/task267_results.json: the same frame and set, this reference as
    its candidate); 13.5 = the same with the candidate's score against the yardsticks a little higher (see the
    report §2)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    for se in ses:
        print(f"SE {se}\ntrue\tP(HELPS)\tP(HURTS)\tP(NOT_SHOWN)\tP(point<0)\tP(0<=point<10)")
        for true in (-25, -20, -10, 0, 10, 15, 20, 25, 30, 40):
            h, u = cdf(true / se - 1.96), cdf(-true / se - 1.96)
            print(f"{true:+d}\t{h:.3f}\t{u:.3f}\t{1 - h - u:.3f}\t{cdf(-true / se):.3f}\t"
                  f"{cdf((10 - true) / se) - cdf(-true / se):.3f}")


expect_exit = t267.expect_exit


def selftest():
    _repo, data, logs, *_ = std_frame.paths()
    assert (CAND, REF) == ("task279_fin_c64x4-fx", "task260_fin_c64x2-lrdecay") and t267.CAND == REF
    assert NODES == 800_000 == t267.NODES and X8 == t267.X8 == {"tanuki": 448_000, "aoba": 160_000}
    assert SET == t267.SET == {"conf253": tuple(20353000 + 100 * i for i in range(8))} and (N_CHUNKS, N_PAIRS) == (16, 800)
    cand, ref = check_pairs()
    names, rnames = [t.name for _, t in cand], [t.name for _, t in ref]
    assert len(set(names)) == 16 and all(n.startswith("t281_X8conf253_task279_fin_c64x4-fx_") for n in names)
    assert rnames == [t.name for _, t in t267.own_chunks()]
    assert rnames[0] == "t267_X8conf253_task260_fin_c64x2-lrdecay_tanuki448000_c00_seed20353000_n100.tsv"
    assert names[15] == "t281_X8conf253_task279_fin_c64x4-fx_aoba160000_c07_seed20353700_n100.tsv"
    assert sum("_tanuki448000_" in n for n in names) == 8 and sum("_aoba160000_" in n for n in names) == 8
    for cmd, _ in cand + ref:
        s = [str(x) for x in cmd]
        assert s[s.index("--a-nodes") + 1] == "800000" and s[s.index("--b-nodes") + 1] in ("448000", "160000")
        assert s[-2:] == ["--isready-each-game", "1"] and "--a-opt" not in s and "--b-opt" not in s
    import xeon_frame
    assert want_header(cand[0][0])[0].split()[2] == \
        "eval_dir_a(cand)=" + xeon_frame.REMOTE + "/eval_dirs/task279_fin_c64x4-fx"   # the worker's data directory
    spot = repro_chunks()
    assert [t.name for _, t in spot] == [
        "t281_repro_X8conf253_task260_fin_c64x2-lrdecay_tanuki448000_c00_seed20353000_n4.tsv",
        "t281_repro_X8conf253_task260_fin_c64x2-lrdecay_aoba160000_c00_seed20353000_n4.tsv"]
    for (cmd4, _), (cmd, _) in repro_pairs():                         # the record's command but for --games
        a, b = [str(x) for x in cmd4], [str(x) for x in cmd]
        i = a.index("--games")
        assert a[:i + 1] + a[i + 2:] == b[:i + 1] + b[i + 2:] and (a[i + 1], b[i + 1]) == ("4", "100")
    assert [(s.start, s.stop) for s in slices().values()] == [(0, 400), (400, 800)]
    assert JOB.startswith("task279_") and not JOB.startswith(("task279_confirm", "task279_task279"))
    assert [n for n, _ in QUEUE] == ["403_t281_x8.sh", "404_t281_decide.sh"] and QUEUE[1][1].endswith(QUEUE[0][0])
    assert rule(0.1, 9.0) == "HELPS_AT_X8" and rule(-9.0, -0.1) == "HURTS_AT_X8"
    assert rule(-0.1, 0.1) == rule(0.0, 5.0) == rule(-5.0, 0.0) == "NOT_SHOWN_AT_X8"
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    r = judge(x, x)
    assert r["routine"]["delta"] == 0 and r["routine"]["pairs"] == 800 and r["verdict"] == "NOT_SHOWN_AT_X8"
    y = x.copy()
    y[::5] = 0.0
    r = judge(x, y)
    assert r["routine"]["ci"][0] > 0 and r["verdict"] == "HELPS_AT_X8" and all(v["delta"] > 0 for v in r["desc"].values())
    r2 = judge(y, x)
    assert r2["routine"]["ci"][1] < 0 and r2["verdict"] == "HURTS_AT_X8"
    assert abs(r2["routine"]["delta"] + r["routine"]["delta"]) < 1e-9
    c.selftest_fill()                                                 # the fill code this task reuses
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fresh_check(d, names + [n.replace(".tsv", "_fill036.tsv") for n in names[:2]] + [t.name for _, t in spot]
                    + rnames + ["t279c_cf781_task279_fin_c64x4-fx_aoba20000_c00_seed20781000_n100.tsv"])
        expect_exit(lambda: fresh_check(d, ["X8conf253_task279_fin_c64x4-fx_aoba160000_c03_seed20353300_n100.tsv"]),
                    "played conf253's openings before")
        expect_exit(lambda: fresh_check(d, ["t267_X8conf253_task279_fin_c64x4-fx_aoba160000_c00_seed20353000_n100.tsv"]),
                    "played conf253's openings before")
        expect_exit(lambda: fresh_check(d, [names[0].replace("_n100.tsv", "_n4.tsv")]), "not this task's chunks")
        full, four = d / "X8_full_seed20353000_n100.tsv", d / "t281_repro_X8_full_seed20353000_n4.tsv"
        cmd = ["yane-vs-yane-ex", "--seed", "20353000", "--games", "100", "--isready-each-game", "1"]
        cmd4 = ["yane-vs-yane-ex", "--seed", "20353000", "--games", "4", "--isready-each-game", "1"]
        def fake(path, seed, games, end=True):                        # t260_confirm's fake plus the normal end
            c.fake_tsv(path, seed, games)
            if end:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write("candidate_record(W-L-D)=0-0-0 errors=0 games_played=0\nstatus=ok\n")
        fake(full, 20353000, 100)
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T281_REPRO_MISSING")
        fake(four, 20353000, 4, end=False)                            # no status=ok: stops before the candidate plays
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T281_REPRO_MISMATCH")
        fake(four, 20353000, 4)
        repro_compare([((cmd4, four), (cmd, full))])
        fill = four.with_name(f"{four.stem}_fill002.tsv")
        fill.write_text("x", encoding="utf-8")                        # a fill beside the spot check: stops
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T281_REPRO_MISMATCH")
        fill.unlink()
        text = four.read_text(encoding="utf-8")
        four.write_text(text.replace("\tresign\t100\t", "\tresign\t101\t", 1), encoding="utf-8")
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T281_REPRO_MISMATCH")
        four.write_text(text.replace("yane-vs-yane-ex (fake)", "yane-vs-yane-ex (other)"), encoding="utf-8")
        expect_exit(lambda: repro_compare([((cmd4, four), (cmd, full))]), "T281_REPRO_MISMATCH")
        ok = d / "ok.tsv"
        ok.write_text("game\tx\ncandidate_record(W-L-D)=1-0-0 errors=0 games_played=1\nelapsed_ms=1\nstatus=ok\n",
                      encoding="utf-8")
        assert finished_ok(ok)
        with open(ok, "a", encoding="utf-8") as fh:                  # a later failed summary wins
            fh.write("candidate_record(W-L-D)=1-0-0 errors=1 games_played=1\nstatus=incomplete\n")
        assert not finished_ok(ok)
        with open(ok, "a", encoding="utf-8") as fh:                  # a later summary without errors=: not ok
            fh.write("games_played=1\nstatus=ok\n")
        assert not finished_ok(ok)
        ok.write_text("game\tx\ncandidate_record(W-L-D)=1-0-0 errors=0 games_played=1\nelapsed_ms=1\nstatus=ok\n",
                      encoding="utf-8")
        for bad in ("status=ok\n", "errors=0 ", "elapsed_ms=1\n"):
            ok.write_text(ok.read_text(encoding="utf-8").replace(bad, "x" + bad[1:]), encoding="utf-8")
            assert not finished_ok(ok)
            ok.write_text("game\tx\ncandidate_record(W-L-D)=1-0-0 errors=0 games_played=1\nelapsed_ms=1\nstatus=ok\n",
                          encoding="utf-8")
    assert all(finished_ok(t) for _, t in ref)
    # the stored reference through this task's own reading and pairing: against itself 0, and against Task 267's
    # reference (task247, the same 16 chunks, read by Task 267's own code) Task 267's recorded answer to the bit
    b = pair_scores(ref_rows(ref))
    r = judge(b, b)
    assert r["routine"]["delta"] == 0 and r["routine"]["pairs"] == 800 and r["verdict"] == "NOT_SHOWN_AT_X8"
    old = pair_scores(t267.ref_rows(t267.ref_chunks()))
    was = json.loads((logs / T267).read_text(encoding="utf-8"))
    r = judge(b, old, seed=t267.BOOT_SEED)
    assert abs(r["routine"]["delta"] - was["routine"]["delta"]) < 1e-9, (r["routine"], was["routine"])
    assert np.allclose(r["routine"]["ci"], was["routine"]["ci"], atol=1e-9) and r["verdict"] == was["verdict"]
    assert all(abs(r["desc"][y]["delta"] - was["desc"][y]["delta"]) < 1e-9 for y in X8)
    print(f"T281_SELFTEST stored reference: 800 pairs, against Task 267's reference {r['routine']['delta']:+.4f} "
          f"[{r['routine']['ci'][0]:+.4f}, {r['routine']['ci'][1]:+.4f}] (Task 267 recorded "
          f"{was['routine']['delta']:+.4f}), interval width / 3.92 = "
          f"{(r['routine']['ci'][1] - r['routine']['ci'][0]) / 3.92:.2f}; reference's score "
          f"{b.mean():.4f} (tanuki {b[:400].mean():.4f}, aoba {b[400:].mean():.4f})", flush=True)
    print("T281_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight(xeon="--local" not in sys.argv)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        if "--after" in sys.argv:            # the queue job 404: only after 403 ended with rc 0
            queue_rc_ok(sys.argv[sys.argv.index("--after") + 1])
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
