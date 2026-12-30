#!/usr/bin/env python3
"""Task 299's confirmation before adoption (reports/task299_confirm.md; docs/evaluation_protocol.md), played on this
machine's CPUs (4-11 and 16-27), or wherever another machine is free (only this machine's runner is here).

Task 299's verdict (11/26 09:26): task299_fin_dl15b-k175-x8-e8-fx - task294_fin_full-both-e10-fx (the adopted eval) =
+54.56 [+44.65, +64.76] over 9,600 pairs, STRONGER. The rule before proposing adoption (unchanged): both the candidate
and the adopted eval play one set nobody has played, cf844 = spaced_set(20844000), against tanuki 56k, aoba 20k and
micro 22k, in Task 260's frame (the wide AVX2 build, 100k nodes, default hash, --isready-each-game 1): 3 yardsticks x 8
chunks x 100 games per arm. ADOPT_CANDIDATE if the point estimate of the difference is > 0 both on the routine two
pooled (800 pairs) and on micro (400 pairs); NOT_CONFIRMED otherwise. The author decides adoption.

A copy of t294_confirm.py (ran here on 11/24 to a verdict; itself a copy of t283_confirm.py). Changed: the names
(t299c_, T299C, task299_confirm), the set (cf844), the candidate (Task 299's) and the reference (the adopted eval, Task
294's), the declared sets (t299's list, which ends with Task 294's confirmation cf831, plus Task 299's twelve cf832 ..
cf843), the bootstrap seed, the eval stamps (t299.stamped_sha), and resuming:
`local` may be run again after a stop or a fault and goes on from the next unfinished chunk (finished chunks are
skipped, a .part is played again from its start) only when the code and binbo-shogi, and the frame files (both
nn.bin, the wide build, the yardsticks), have the fingerprints of the first start (work/task299/t299c_code.json,
written once); otherwise it stops with T299C_CODE_CHANGED. Each chunk's sha256 is recorded as it finishes; a finished
TSV without its record or with another sha256 is moved aside and played again. Each start prints
T299C_LOCAL_RESUME or T299C_LOCAL_FIRST, and the counts of finished chunks only.
Fixed nodes on one thread play the same game on any machine with the same files (Tasks 235 and 244 checked it game
by game), so `preflight` checks this machine's files against their pins: the wide AVX2 build, tanuki, aoba, micro and
both nn.bin, and this machine's own pinned binbo-shogi. The Xeon is only asked for its TSV names (the fresh-openings
check). The local runner is t259_fresh512.play_local's (ran on 11/8): an flock on a lock file, a /proc check that
nothing plays these seeds, `setpriv --pdeathsig KILL`, nice 19, taskset, .part renamed when the run exits 0 with its
closing line; finished chunks are skipped on a rerun. PARALLEL 8. The fill rounds (an SPRT-stopped chunk's missing
games played again with the same openings and colours) are t283_confirm.xeon's, played here.

    python t299_confirm.py preflight     names, pairs, frame and pins here, fresh set (here and the Xeon's names)
    python t299_confirm.py local         the adopted eval's then the candidate's 24 chunks here, then the fills
    python t299_confirm.py run           local, then decide once in the same process (its output to DECIDE_OUT)
    python t299_confirm.py decide        once: the verdict (logs/task299_confirm.json)
    python t299_confirm.py selftest      names, pairs, slices, the rule on made-up numbers, fills, the runner
    python t299_confirm.py power         P(ADOPT_CANDIDATE) for true differences
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t283_confirm as t283c  # noqa: E402  (its micro pins and names; never modified)
import t294_thin_full as t294  # noqa: E402  (its prefix; never modified)
import t294_confirm as t294c  # noqa: E402  (its prefix; never modified)
import t299_dl_full as t299  # noqa: E402  (its names, sets and stamps; never modified)

HERE = Path(os.path.dirname(os.path.realpath(__file__)))
# the code this module and what it imports read, fixed at import time (the same list in `local` and in `decide`)
CODE_FILES = sorted({str(Path(m.__file__).resolve()) for m in list(sys.modules.values())
                     if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == HERE})

TAG = "task299_confirm"
PREFIX = "t299c_"
CAND, REF = t299.FIN, t299.REF                     # task299_fin_dl15b-k175-x8-e8-fx, task294_fin_full-both-e10-fx
SETS = {"cf844": std_frame.spaced_set(20844000)}
ROUTINE = dict(std_frame.ANCHORS_TASK203)                  # tanuki 56k, aoba 20k
MICRO = dict(std_frame.CONFIRM_ANCHORS_TASK203)            # micro 22k
ANCHORS = {**ROUTINE, **MICRO}                     # chunk order: tanuki, aoba, micro (8 chunks each)
PER_ANCHOR = 8 * (std_frame.CHUNK // 2)            # 400 opening pairs per yardstick
N_CHUNKS = len(SETS) * 8 * len(ANCHORS)            # 24 per arm
N_PAIRS = len(SETS) * PER_ANCHOR * len(ANCHORS)    # 1,200 per arm
RESULTS = "task299_confirm.json"
LOCK = "task299_confirm.lock"
LOCAL_LOCK = "task299_confirm_local.lock"
DONE_DIR = "work/task299/t299c_done_sha"          # <tsv name>.sha: each finished TSV's sha256, written as it finishes
BOOT, BOOT_SEED = 10000, 20991126
VERDICTS = ("ADOPT_CANDIDATE", "NOT_CONFIRMED")
OPEN_C = 0x9E3779B97F4A7C15                        # src/main.rs: opening_seed = seed + game / 2 + this (wrapping)
FILL_ROUNDS = 4                                    # a fill can itself stop; more rounds than that: stop by hand
MICRO_DIR, MICRO_SHA = t283c.MICRO_DIR, t283c.MICRO_SHA
CPUS = "4-11,16-27"                                # 0-3 free, 12-15 the trainer's
PARALLEL = 8                                       # docs/evaluation_protocol.md: not 12 with the default hash here
CODE_MARK = "work/task299/t299c_code.json"         # `local`'s code fingerprint; a `decide` run by hand compares with it
DECIDE_OUT = "work/task299/t299c_decide.out"       # decide's output under `run` (not logs/*.log: the monitor lists those)


def code_sha():
    """sha256 over CODE_FILES' contents and target/release/binbo-shogi (reviewer-stats, 1st round: `decide` runs
    hours after `local` in a new process, in a checkout that other work commits to)."""
    import hashlib
    repo, *_ = std_frame.paths()
    h = hashlib.sha256()
    for p in [*CODE_FILES, str(repo / "target/release/binbo-shogi")]:
        h.update(p.encode() + b"\0" + bytes.fromhex(t242.sha256(Path(p))) + b"\n")
    return h.hexdigest(), len(CODE_FILES)


# ---------------------------------------------------------------- chunks
def own_chunks(name):
    """Task 260's frame on cf844 with the three yardsticks (set outer, yardstick inner, 8 chunks each), t299c_ names."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ANCHORS, prefix_tag="", engine=data / t257.ENGINE)]


def check_pairs():
    """CAND's chunks must be REF's with only the eval and the file name changed; returns (cand, ref)."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = own_chunks(CAND), own_chunks(REF)
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T299C: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / CAND) or \
                b[i + 1] != str(data / "eval_dirs" / REF) or ta.name.replace(CAND, REF) != tb.name:
            raise SystemExit(f"T299C: {ta.name} is not {tb.name} with the candidate's eval")
    return mine, theirs


def all_names():
    return [t.name for _, t in own_chunks(CAND) + own_chunks(REF)]


def slices():
    """{yardstick: slice of the 1,200 pairs}; checked against the chunk names."""
    out, k = {}, 0
    for y in ANCHORS:
        for _, t in own_chunks(CAND)[k * 8:(k + 1) * 8]:
            if f"_{y}" not in t.name or not t.name.startswith(PREFIX + "cf844_"):
                raise SystemExit(f"T299C: {t.name} is not cf844 x {y}")
        out[y] = slice(k * PER_ANCHOR, (k + 1) * PER_ANCHOR)
        k += 1
    return out


def declared_sets():
    """Every set the repository names for the frames of Tasks 247-299 (played or planned): t299_dl_full's list (... Task
    294's cf819 .. cf830 and its confirmation cf831) plus Task 299's twelve cf832 .. cf843."""
    return [*t299.declared_sets(), t299.SETS]


def fresh_check(logs, remote_names=()):
    """cf844's chunks do not overlap each other or any declared set, and no TSV here or on the Xeon but this task's
    plays its openings (a chunk with seed s draws s .. s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T299C: cf844's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for d in declared_sets() for ss in d.values() for u in ss):
        raise SystemExit("T299C: cf844 overlaps a declared set")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T299C: cf844's openings were played before: {other[:3]}")


# ---------------------------------------------------------------- frame
def check_micro():
    """micro's engine and eval files here as pinned in MICRO_SHA (t283_confirm's pins, checked on 11/10 and 11/20)."""
    _repo, data, *_ = std_frame.paths()
    anchors = std_frame.paths()[5]
    if anchors["micro"][0] != data / list(MICRO_SHA)[0] or anchors["micro"][1] != data / MICRO_DIR:
        raise SystemExit(f"T299C: std_frame's micro is not {MICRO_DIR}")
    bad = [p for p, h in MICRO_SHA.items() if t242.sha256(data / p) != h]
    if bad:
        raise SystemExit(f"T299C: micro differs from its pin: {bad}")


def check_evals(data):
    """The two evals' nn.bin here as their own tasks' exports stamped them (the adopted eval: Task 294's
    exports.json, the candidate: Task 299's)."""
    for name in (REF, CAND):
        if t242.sha256(data / "eval_dirs" / name / "nn.bin") != t299.stamped_sha(data, name):
            raise SystemExit(f"T299C: eval_dirs/{name}/nn.bin is not its task's export")


def remote_tsv_names():
    """The Xeon's TSV names (read only, for the fresh-openings check); no game is played there."""
    import xeon_frame
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T299C_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


def preflight():
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 2 * N_CHUNKS or len(set(names)) != len(names) or not all(n.startswith(PREFIX) for n in names):
        raise SystemExit(f"T299C: chunk names are not {2 * N_CHUNKS} unique t299c_ names")
    cand, ref = check_pairs()
    for c, t in cand + ref:
        c = [str(x) for x in c]
        y = next(a for a in ANCHORS if f"_{a}" in t.name)
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                int(c[c.index("--b-nodes") + 1]) != ANCHORS[y] or c[-2:] != ["--isready-each-game", "1"] or \
                c[c.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                int(c[c.index("--games") + 1]) != std_frame.CHUNK:
            raise SystemExit(f"T299C: {t.name} is not Task 260's frame")
    slices()
    t257.check_frame()                       # binbo-shogi, the wide build, tanuki, aoba as the Xeon's frames pinned them
    check_evals(data)                        # the adopted eval as Task 294's export, the candidate as Task 299's
    check_micro()
    fresh_check(logs, remote_tsv_names())
    done = {k: sum(complete(t) for _, t in f) for k, f in (("cand", cand), ("ref", ref))}
    print(f"T299C_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each)", flush=True)


# ---------------------------------------------------------------- games
def live_chunk_pids():
    """PIDs of yane-vs-yane-ex processes playing one of this set's chunk seeds (t259_fresh512's check; reads
    /proc/<pid>/cmdline and keeps the PID only)."""
    seeds = {str(x) for ss in SETS.values() for x in ss}
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            a = [x.decode(errors="replace") for x in open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")]
        except OSError:
            continue
        if "yane-vs-yane-ex" in a and "--seed" in a and a.index("--seed") + 1 < len(a) and a[a.index("--seed") + 1] in seeds:
            out.append(int(d))
    return out


def run_local(items, lock_fh, label):
    """t259_fresh512.play_local's runner: each (cmd, tsv) not yet complete, PARALLEL at a time on CPUS, nice 19,
    `setpriv --pdeathsig KILL`, the lock's descriptor passed to every game; a .part renamed to the TSV only when the
    run exits 0 with `status=ok` (no game error; t250's import rule) and its closing elapsed_ms= line. Prints counts
    only, never a chunk's name: a fill's name tells which chunk an SPRT bound stopped and after how many games, which
    depends on the results (gpt-6.2-sol, 1st round)."""
    repo, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    import threading
    failed, done, mu = [], [], threading.Lock()

    def one(item):
        cmd, tsv = item
        if complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        rc, ok = None, False
        try:          # any error here is counted, never printed with a name (gpt-6.2-sol, 2nd round)
            with open(part, "w", encoding="utf-8") as fh:
                rc = subprocess.run(["setpriv", "--pdeathsig", "KILL", "nice", "-n", "19", "taskset", "-c", CPUS,
                                     str(binbo), *map(str, cmd)], cwd=repo, stdout=fh, stderr=subprocess.STDOUT,
                                    pass_fds=(lock_fh.fileno(),)).returncode
            if rc == 0 and complete(part) and "status=ok" in part.read_text(encoding="utf-8"):
                record_sha(part, tsv)    # the fingerprint first, then the name (a crash between leaves a .part)
                part.rename(tsv)
                ok = True
        except Exception as e:  # noqa: BLE001
            rc = f"{type(e).__name__}"
        with mu:      # the count and its line together, so the lines come in order (gpt-6.2-sol, 2nd round)
            if ok:
                done.append(tsv.name)
                print(f"T299C_LOCAL {label} {len(done)}/{len(todo)} {time.strftime('%F %T')}", flush=True)
            else:
                failed.append(tsv.name)
                print(f"T299C_LOCAL_FAIL {label} rc={rc} ({len(failed)} so far)", flush=True)

    todo = [(c, t) for c, t in items if not complete(t)]
    print(f"T299C_LOCAL_START {label} chunks={len(todo)} parallel={PARALLEL} cpus={CPUS} {time.strftime('%F %T')}",
          flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, todo))
    print(f"T299C_LOCAL_END {label} done={len(done)} failed={len(failed)} of {len(todo)} {time.strftime('%F %T')}",
          flush=True)
    if failed:
        raise SystemExit(f"T299C_LOCAL_FAILED {label} {len(failed)} chunks (their .tsv.part files stay)")


def arg(cmd, flag):
    c = [str(x) for x in cmd]
    return int(c[c.index(flag) + 1])


def fill_path(t, k):
    return t.with_name(f"{t.stem}_fill{k:03d}.tsv")


def rows_of(t, games):
    """A finished TSV's rows: all `games`, or an SPRT-stopped run's rows cut to whole opening pairs."""
    rows = t106.load_yane_tsv(t)
    n = len(rows)
    if n != games:
        text = t.read_text(encoding="utf-8")
        if n > games or f"games_played={n}" not in text or not re.search(r"verdict=accept_h[01]\b", text):
            raise SystemExit(f"T299C: {t.name} has {n} games of {games} and no SPRT stop")
        rows = rows[: n - n % 2]
    if rows and t106.validate_h2h(rows, t, expected_games=len(rows))["bad_reasons"]:
        raise SystemExit(f"T299C: invalid games in {t.name}")
    return rows


def stack(cmd, t):
    """The chunk's rows, then its fills' (fill_path(t, k) starts at game k), checked game by game against the
    openings and colours the chunk's own 100 games would have played."""
    seed, games = arg(cmd, "--seed"), arg(cmd, "--games")
    rows = [dict(r) for r in rows_of(t, games)]
    while len(rows) < games and complete(fill_path(t, len(rows))):
        k = len(rows)
        rows += [dict(r, game=r["game"] + k) for r in rows_of(fill_path(t, k), games - k)]
        if len(rows) == k:
            raise SystemExit(f"T299C: {fill_path(t, k).name} added no whole pair")
    for g, r in enumerate(rows):
        if r["game"] != g or r["opening_seed"] != str((seed + g // 2 + OPEN_C) % 2 ** 64) or \
                r["color"] != ("b" if g % 2 == 0 else "w"):
            raise SystemExit(f"T299C: {t.name} game {g} (with its fills) is not the chunk's game {g}")
    return rows


def fills_needed(chunks):
    """(command, tsv) for each finished chunk whose rows (with fills) stop short of its games: the same command with
    --seed s + k/2 and --games 100 - k, so it plays the chunk's games k .. 99."""
    out = []
    for c, t in chunks:
        if not complete(t):
            continue
        k, games = len(stack(c, t)), arg(c, "--games")
        if k < games:
            f = [str(x) for x in c]
            f[f.index("--seed") + 1] = str(arg(c, "--seed") + k // 2)
            f[f.index("--games") + 1] = str(games - k)
            out.append((f, fill_path(t, k)))
    return out


def frame_files():
    """The files the games read besides the code: both nn.bin, the wide build, tanuki's, aoba's and micro's engine and
    nn.bin (gpt-6.2-sol, 1st round: a resume must also play with the first start's evals and yardsticks)."""
    import t257_guarded512 as t257
    _repo, data, _logs, _b, _y, anchors = std_frame.paths()
    out = [data / "eval_dirs" / CAND / "nn.bin", data / "eval_dirs" / REF / "nn.bin", data / t257.ENGINE]
    for y in ("tanuki", "aoba"):
        out += [anchors[y][0], anchors[y][1] / "nn.bin"]
    out += [data / p for p in MICRO_SHA]
    return [str(p) for p in out]


def write_json(path, obj):
    """Written whole or not at all (a .tmp, then os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def start_mark(mark, sha, files, frame, finished, total):
    """The first start writes the fingerprint of the code (and binbo-shogi) and of the frame files (`frame`: path ->
    sha256) to `mark`; a later start (after a stop or a fault) goes on only when both are the same
    (the same tools, evals and yardsticks as an unbroken run), else T299C_CODE_CHANGED. With no mark but finished
    chunks (the first mark was lost) it stops too: the first start's code cannot be checked. The line to print says
    which, with the count of finished chunks only."""
    if mark.exists():
        first = json.loads(mark.read_text(encoding="utf-8"))
        if first["sha"] != sha or first["files"] != files or first["frame"] != frame:
            raise SystemExit(f"T299C_CODE_CHANGED {len(files)} files + binbo-shogi or the {len(frame)} frame files "
                             f"differ from the first start; not resumed")
        return (f"T299C_LOCAL_RESUME {time.strftime('%F %T')} code {sha[:16]} as at the first start ({first['at']}); "
                f"{finished} of {total} chunks finished")
    if finished:
        raise SystemExit(f"T299C_NO_MARK {finished} chunks finished but no first-start mark; not resumed; look into it by hand")
    write_json(mark, dict(sha=sha, files=files, frame=frame, at=time.strftime("%F %T")))
    return f"T299C_LOCAL_FIRST {time.strftime('%F %T')} {finished} of {total} chunks finished"


def done_dir():
    return std_frame.paths()[1] / DONE_DIR


def record_sha(src, tsv):
    """The sha256 of a chunk's finished games, recorded under DONE_DIR/<tsv name>.sha (whole or not at all) before the
    .part gets the chunk's name."""
    d = done_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{tsv.name}.sha.tmp"
    tmp.write_text(t242.sha256(src) + "\n", encoding="utf-8")
    os.replace(tmp, d / f"{tsv.name}.sha")


def check_done(tsvs, now):
    moved, _missing = check_done2(tsvs, now)
    return moved


def check_done2(tsvs, now):
    """(moved, missing): as check_done, and the count of recorded TSVs that are gone (not moved aside now).
    At each start: every finished TSV (chunks and fills) must have the sha256 recorded when it was finished; one
    without a record (a fault between the two) or with another sha256 (a fault wrote over it) is moved aside to
    <name>.bad-<now> and played again. Returns how many (the count only: the names of fills tell which chunks an
    SPRT bound stopped)."""
    d = done_dir()
    bad, moved = 0, set()
    for t in tsvs:
        rec = d / f"{t.name}.sha"
        if t.exists() and not readable(t):       # unreadable: moved aside and played again
            pass
        elif not complete(t) and not (t.exists() and rec.exists()):   # recorded but cut short: moved aside too
            continue
        if not readable(t) or not rec.exists() or rec.read_text(encoding="utf-8").strip() != t242.sha256(t):
            os.replace(t, t.with_name(f"{t.name}.bad-{now}"))
            if rec.exists():
                rec.unlink()                     # it is played again and recorded anew
            bad += 1
            moved.add(t.name)
    have = {t.name for t in tsvs if t.exists()} | moved
    logs = std_frame.paths()[2]
    missing = sum(1 for r in d.glob("*.sha") if (n := r.name[:-len(".sha")]) not in have
                  and not (logs / (n + ".part")).exists())   # recorded and gone (not a .part about to be renamed)
    return bad, missing


def complete(t):
    """t106.complete, but a file that cannot be read (bad bytes, a read error) counts as not finished instead of
    stopping the start (gpt-6.2-sol, 3rd round); check_done then moves it aside and it is played again."""
    try:
        return t106.complete(t)
    except (OSError, UnicodeDecodeError):
        return False


def readable(t):
    try:
        t.read_text(encoding="utf-8")
        return True
    except (OSError, UnicodeDecodeError):
        return False


def verify_records(tsvs):
    """Before the verdict: every finished TSV the verdict may read has the sha256 recorded when it finished
    (gpt-6.2-sol, 3rd round: a fault after the last start could change a result into another valid one). Counts only."""
    d = done_dir()
    bad = sum(1 for t in tsvs if complete(t) and (not (d / f"{t.name}.sha").exists() or
                                                   (d / f"{t.name}.sha").read_text(encoding="utf-8").strip()
                                                   != t242.sha256(t)))
    if bad:
        raise SystemExit(f"T299C_RECORD_CHANGED {bad} finished files differ from their records; no verdict "
                         f"(run `local` again: it moves them aside and plays them again)")
    print(f"T299C_RECORDS_SAME {sum(complete(t) for t in tsvs)} finished files as recorded", flush=True)


def own_tsvs(logs):
    return sorted(p for p in logs.glob(f"{PREFIX}*.tsv"))


def local():
    """preflight, then the adopted eval's and the candidate's chunks here, then up to FILL_ROUNDS fill rounds (as
    t283_confirm.xeon), under an flock that a second `local` cannot take."""
    import fcntl
    _repo, _data, logs, *_ = std_frame.paths()
    preflight()
    lock_fh = open(logs / LOCAL_LOCK, "a+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("T299C_LOCAL_RUNNING another `local` holds the lock") from None
    live = live_chunk_pids()
    if live:
        raise SystemExit(f"T299C_LOCAL_LEFT processes still play these seeds: {live[:5]} (stop them by PID first)")
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"{os.getpid()}\n")
    lock_fh.flush()
    sha, n = code_sha()      # written only by the run that holds the lock (gpt-6.2-sol, 2nd round)
    _repo, data, *_ = std_frame.paths()
    mark = data / CODE_MARK
    cand, ref = check_pairs()
    now = time.strftime("%Y%m%d-%H%M%S")
    parts = len(list(logs.glob(f"{PREFIX}*.tsv.part")))    # left by a stopped start: played again from their start
    bad, missing = check_done2(own_tsvs(logs), now)
    print(f"T299C_DONE_CHECK moved={bad} missing={missing}", flush=True)
    finished = sum(complete(t) for _, t in cand + ref)
    frame = {p: t242.sha256(Path(p)) for p in frame_files()}
    print(start_mark(mark, sha, CODE_FILES, frame, finished, len(cand + ref)), flush=True)
    print(f"T299C_CODE {sha[:16]} {n} files + binbo-shogi at the start of local", flush=True)
    print(f"T299C_PARTS {parts} unfinished .part files to play again, {bad} changed finished files moved aside",
          flush=True)
    run_local(ref + cand, lock_fh, "main")   # the adopted eval's 24 first, then the candidate's (the pool takes them in order)
    for r in range(FILL_ROUNDS):
        fills = fills_needed(ref) + fills_needed(cand)
        if not fills:
            break
        # the count only: which chunks an SPRT bound stopped depends on the results
        print(f"T299C_FILL round {r}: {len(fills)} chunks to fill", flush=True)
        run_local(fills, lock_fh, f"fill{r}")
    nfill = sum(1 for t in own_tsvs(logs) if "_fill" in t.name and complete(t))
    print(f"T299C_FILLS_ON_DISK {nfill} finished fill files (all starts together)", flush=True)
    short = [t.name for c, t in cand + ref if len(stack(c, t)) != arg(c, "--games")]
    if short:
        raise SystemExit(f"T299C_SHORT after {FILL_ROUNDS} fill rounds: {len(short)} chunks")
    lock_fh.close()
    print(f"T299C_LOCAL_DONE {time.strftime('%F %T')}", flush=True)


def run():
    """`local`, then `decide` once in the same process (its code is the code `local` started with), its output
    (the verdict) to DECIDE_OUT only; this process's own output gets T299C_DECIDE_DONE or T299C_DECIDE_FAIL."""
    import contextlib
    local()
    _repo, data, *_ = std_frame.paths()
    out = data / DECIDE_OUT
    fh = open(out, "x", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            decide(check_code=False)
    except BaseException as e:  # noqa: BLE001  the reason to DECIDE_OUT, only its type here (both views, 3rd round)
        import traceback
        fh.write(f"T299C_DECIDE_STOPPED {e}\n" if isinstance(e, SystemExit) else traceback.format_exc())
        fh.close()
        print(f"T299C_DECIDE_FAIL {type(e).__name__} (the reason is in {DECIDE_OUT}) {time.strftime('%F %T')}",
              flush=True)
        raise SystemExit(1) from None
    fh.close()
    print(f"T299C_DECIDE_DONE {time.strftime('%F %T')}", flush=True)


# ---------------------------------------------------------------- verdict
def rule(routine_point, micro_point):
    return VERDICTS[0] if routine_point > 0 and micro_point > 0 else VERDICTS[1]


def decide(check_code=True):
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends).
    check_code: compare this process's code with `local`'s start (a `decide` run by hand in a new process); `run`
    calls it in the process that played, whose code was read at the start (reviewer-stats, 2nd round)."""
    _repo, _data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T299C: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T299C: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        if check_code:
            _repo, data, *_ = std_frame.paths()
            start = json.loads((data / CODE_MARK).read_text(encoding="utf-8"))["sha"]
            sha, n = code_sha()
            if sha != start:
                raise SystemExit(f"T299C_CODE_CHANGED {n} files + binbo-shogi differ from `local`'s start; no verdict")
            print(f"T299C_CODE_SAME {sha[:16]} {n} files + binbo-shogi as at the start of local", flush=True)
        verify_records(own_tsvs(logs))
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def results_ok():
    """After a stop right after the results file was made (os.link) but before the verdict lines: the file reads as
    whole JSON with the keys the verdict writes. Prints ok / NOT_OK only (never a value)."""
    _repo, _data, logs, *_ = std_frame.paths()
    try:
        r = json.loads((logs / RESULTS).read_text(encoding="utf-8"))
        ok = all(k in r for k in ("routine", "micro", "verdict"))
    except (OSError, ValueError):
        ok = False
    print(f"T299C_RESULTS_FILE {'ok' if ok else 'NOT_OK'}", flush=True)
    if not ok:
        raise SystemExit("T299C_RESULTS_FILE_NOT_OK")


def judge(a, b):
    """The rule's two point estimates and the descriptions, from pair scores in chunk order."""
    sl = slices()
    routine_sl = slice(sl["tanuki"].start, sl["aoba"].stop)
    if routine_sl.stop - routine_sl.start != 2 * PER_ANCHOR or sl["micro"].start != routine_sl.stop:
        raise SystemExit("T299C: the routine two are not the first 800 pairs")
    routine = t260.compare(a, b, BOOT_SEED, routine_sl)
    micro = t260.compare(a, b, BOOT_SEED + 1, sl["micro"])
    res = dict(task=TAG, candidate=CAND, ref=REF, sets=SETS, anchors=ANCHORS, routine=routine, micro=micro,
               verdict=rule(routine["delta"], micro["delta"]))
    res["desc"] = dict(all_three=t260.compare(a, b, BOOT_SEED + 2),
                       **{y: t260.compare(a, b, BOOT_SEED + 3 + k, sl[y]) for k, y in enumerate(ROUTINE)})
    return res


def _decide(logs):
    out = logs / RESULTS
    cand, ref = check_pairs()
    missing = [t.name for _, t in cand + ref if not complete(t)]
    if missing:
        raise SystemExit(f"T299C_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    sa, sb = [stack(c, t) for c, t in cand], [stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != arg(c, "--games")]
    if short:
        raise SystemExit(f"T299C_SHORT {len(short)} chunks without all their games (run `local` again)")
    for (_, t), x, y in zip(cand, sa, sb):
        if [(r["opening_seed"], r["opening"], r["color"]) for r in x] != \
                [(r["opening_seed"], r["opening"], r["color"]) for r in y]:
            raise SystemExit(f"T299C: {t.name} and the reference's chunk do not play the same openings")
    pairs = lambda st: np.array([p for rows in st for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])
    a, b = pairs(sa), pairs(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        raise SystemExit(f"T299C: {len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    res = judge(a, b)
    res["fills"] = sorted(p.name for _, t in cand + ref for p in t.parent.glob(f"{t.stem}_fill*.tsv"))
    elo = t257.g.t240.elo
    res["elo"] = {k: {y: float(elo(np.nanmean(v[s]))) for y, s in slices().items()} for k, v in (("cand", a), ("ref", b))}
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']} dropped={r['dropped']}"
    print(f"T299C_ROUTINE {CAND} - {REF} = {f(res['routine'])}", flush=True)
    print(f"T299C_MICRO {CAND} - {REF} = {f(res['micro'])}", flush=True)
    for k, v in res["desc"].items():
        print(f"T299C_DESC {k} {f(v)}", flush=True)
    print(f"T299C_VERDICT {res['verdict']} (routine point and micro point both > 0)", flush=True)


# ---------------------------------------------------------------- checks
def power(se_routine=14.6, se_micro=19.4):
    """P(ADOPT_CANDIDATE) = P(routine point > 0) x P(micro point > 0), the two independent (other games; the pair
    differences' correlations on conf247fresh were -0.05 .. +0.01, reviewer-stats). SE: 800 pairs of the routine two
    14.6 (Task 260's raw data, per set 14.4 .. 15.4, reviewer-stats; 13.7 = 5.6 x sqrt(6) at first); micro 400 pairs
    19.4 (Task 245's raw data, reports/task247_factorial.md)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print("true\tP(routine>0)\tP(micro>0)\tP(ADOPT_CANDIDATE)")
    for true in (-10, 0, 5, 10, 15, 20, 25, 30):
        r, m = cdf(true / se_routine), cdf(true / se_micro)
        print(f"{true:+d}\t{r:.3f}\t{m:.3f}\t{r * m:.3f}")


def selftest():
    assert (CAND, REF) == ("task299_fin_dl15b-k175-x8-e8-fx", "task294_fin_full-both-e10-fx")
    assert ANCHORS == {"tanuki": 56_000, "aoba": 20_000, "micro": 22_000} and list(ANCHORS) == ["tanuki", "aoba", "micro"]
    assert SETS == {"cf844": tuple(20844000 + 100 * i for i in range(8))}
    names = all_names()
    assert len(names) == 48 and len(set(names)) == 48 and all(n.startswith(PREFIX + "cf844_") for n in names)
    assert not any(n.startswith(p) for p in (t260.PREFIX, t294.PREFIX, t294c.PREFIX, t299.PREFIX, "t275c_", "t279c_", "t283c_") for n in names)
    check_pairs()
    sl = slices()
    assert [(s.start, s.stop) for s in sl.values()] == [(0, 400), (400, 800), (800, 1200)]
    decl = {k: v for d in declared_sets() for k, v in d.items()}
    assert "cf844" not in decl                                        # cf844 is not declared anywhere else
    for b in [20781000, *range(20782000, 20844000, 1000)]:            # cf781 .. cf843 (Tasks 282, 283, 283c, 287, 294, 294c, 299)
        assert decl[f"cf{b // 1000 % 1000}"] == std_frame.spaced_set(b), b
    for b in (20603000, 20780000, *range(20750000, 20774000, 1000), 20520000, 20521000, 20522000):
        assert decl[f"cf{b // 1000 % 1000}"] == std_frame.spaced_set(b)
    assert decl["conf253"] == std_frame.spaced_set(20353000)
    assert TAG == "task299_confirm" and RESULTS == "task299_confirm.json" and RESULTS != t283c.RESULTS
    assert CPUS == "4-11,16-27" and PARALLEL == 8
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    r = judge(x, x)
    assert r["routine"]["delta"] == 0 and r["micro"]["delta"] == 0 and r["verdict"] == "NOT_CONFIRMED"
    y = x.copy()
    y[::7] = 0.0                                                      # the reference loses some pairs everywhere
    r = judge(x, y)
    assert r["routine"]["delta"] > 0 and r["micro"]["delta"] > 0 and r["verdict"] == "ADOPT_CANDIDATE"
    z = x.copy()
    z[800::7] = 0.0                                                   # only micro's pairs: the candidate loses there
    r = judge(z, x)
    assert r["routine"]["delta"] == 0 and r["micro"]["delta"] < 0 and r["verdict"] == "NOT_CONFIRMED"
    r = judge(x, z)                                                   # micro > 0 but routine == 0
    assert r["micro"]["delta"] > 0 and r["verdict"] == "NOT_CONFIRMED"
    elo = t257.g.t240.elo
    assert abs(judge(x, y)["routine"]["delta"] - (elo(x[:800].mean()) - elo(y[:800].mean()))) < 1e-9
    assert rule(0.1, 0.1) == "ADOPT_CANDIDATE" and rule(0.1, -0.1) == rule(-0.1, 0.1) == rule(0, 5) == "NOT_CONFIRMED"
    # the same judge as t283_confirm on the same numbers (only the bootstrap seed differs)
    a283 = t283c.judge(x, y)
    assert a283["verdict"] == judge(x, y)["verdict"] and abs(a283["routine"]["delta"] - judge(x, y)["routine"]["delta"]) < 1e-12
    selftest_fill()
    selftest_local()
    selftest_run_fail()
    # the run script keeps decide's output out of $LOGS_DIR/*.log (the monitor page lists those; reviewer-stats 1st round)
    run_sh = [ln for ln in (HERE / "t299c_run.sh").read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    assert any(ln.endswith("t299_confirm.py run") for ln in run_sh) and not any("decide" in ln for ln in run_sh)
    assert DECIDE_OUT.startswith("work/") and not DECIDE_OUT.endswith(".log")
    assert len(CODE_FILES) >= 8 and str(HERE / "t299_confirm.py") in CODE_FILES and str(HERE / "t283_confirm.py") in CODE_FILES
    with tempfile.TemporaryDirectory() as d:                          # resuming
        mark = Path(d) / "w" / "code.json"
        fr = {"a/nn.bin": "11" * 32}
        try:
            start_mark(mark, "ab" * 32, ["x.py"], fr, 3, 48)          # finished chunks but no first mark
            raise AssertionError("a start without the first mark resumed")
        except SystemExit as e:
            assert "T299C_NO_MARK" in str(e) and not mark.exists()
        assert start_mark(mark, "ab" * 32, ["x.py"], fr, 0, 48).startswith("T299C_LOCAL_FIRST")
        assert not mark.with_suffix(".json.tmp").exists()
        r = start_mark(mark, "ab" * 32, ["x.py"], fr, 20, 48)
        assert r.startswith("T299C_LOCAL_RESUME") and "20 of 48" in r
        for sha, files, f2 in (("cd" * 32, ["x.py"], fr), ("ab" * 32, ["x.py", "y.py"], fr),
                               ("ab" * 32, ["x.py"], {"a/nn.bin": "22" * 32})):
            try:
                start_mark(mark, sha, files, f2, 20, 48)
                raise AssertionError("a changed code or frame resumed")
            except SystemExit as e:
                assert "T299C_CODE_CHANGED" in str(e)
        # record_sha / check_done: recorded and unchanged stays; changed or unrecorded is moved aside
        real_paths = std_frame.paths
        std_frame.paths = lambda: (Path(d), Path(d), Path(d), None, None, {})
        try:
            t1, t2, t3 = (Path(d) / f"t299c_{x}.tsv" for x in "abc")
            for t in (t1, t2, t3):
                t.write_text("game\nelapsed_ms=1\n")
            record_sha(t1, t1)
            record_sha(t2, t2)                                         # t3 has no record (a fault between)
            t2.write_text("game\nchanged\nelapsed_ms=1\n")
            assert check_done([t1, t2, t3], "x") == 2 and t1.exists() and not t2.exists() and not t3.exists()
            assert (Path(d) / "t299c_b.tsv.bad-x").exists() and (Path(d) / "t299c_c.tsv.bad-x").exists()
            assert not list(done_dir().glob("*.tmp"))
            record_sha(t1, t1)
            t1.unlink()                                                # recorded, then gone
            assert check_done2([t1], "y") == (0, 1)
        finally:
            std_frame.paths = real_paths
    with tempfile.TemporaryDirectory() as d:                          # 3rd round: unreadable, records, results file
        real_paths = std_frame.paths
        std_frame.paths = lambda: (Path(d), Path(d), Path(d), None, None, {})
        try:
            u = Path(d) / "t299c_u.tsv"
            u.write_bytes(b"game\n\xff\xfe elapsed_ms=1\n")
            assert not complete(u) and check_done([u], "z") == 1 and (Path(d) / "t299c_u.tsv.bad-z").exists()
            g = Path(d) / "t299c_g.tsv"
            g.write_text("game\nelapsed_ms=1\n")
            record_sha(g, g)
            verify_records([g])
            g.write_text("game\nother\nelapsed_ms=1\n")
            try:
                verify_records([g])
                raise AssertionError("a changed record reached the verdict")
            except SystemExit as e:
                assert "T299C_RECORD_CHANGED 1" in str(e)
            p_ = Path(d) / "t299c_p.tsv"                              # its .sha written, still a .part
            p_.with_suffix(".tsv.part").write_text("x")
            (done_dir() / "t299c_p.tsv.sha").write_text("0\n")
            assert check_done2([g], "w")[1] == 0                      # not counted as gone
            cut = Path(d) / "t299c_cut.tsv"                            # finished and recorded, then cut short
            cut.write_text("game\nelapsed_ms=1\n")
            record_sha(cut, cut)
            cut.write_text("game\n")
            assert check_done([cut], "v") == 1 and (Path(d) / "t299c_cut.tsv.bad-v").exists()
            for text, want in (('{"routine": 1, "micro": 1, "verdict": "x"}', True), ('{"routine": 1', False)):
                (Path(d) / RESULTS).write_text(text)
                try:
                    results_ok()
                    assert want
                except SystemExit:
                    assert not want
        finally:
            std_frame.paths = real_paths
    assert len(frame_files()) == 3 + 4 + len(MICRO_SHA) and all(Path(p).exists() for p in frame_files())
    print("T299C_SELFTEST ok", flush=True)


def fake_tsv(path, seed, games, stop_at=None, k0=0):
    """A yane-vs-yane-ex TSV of `games` games from game k0 of a chunk with seed `seed` (the fill's own --seed is
    seed + k0/2); stop_at: an SPRT stop after that many games."""
    n = games if stop_at is None else stop_at
    lines = ["yane-vs-yane-ex (fake)", "yane_options=", "sprt (fake)", "game\tcand_color\topening_seed"]
    for g in range(n):
        gg = k0 + g
        f = [str(g + 1), "black" if g % 2 == 0 else "white", str((seed + gg // 2 + OPEN_C) % 2 ** 64),
             "win" if gg % 3 else "loss", "resign", "100", "1.0"] + ["0"] * 13 + [f"op{gg // 2}"]
        lines.append("\t".join(f))
    verdict = "continue" if stop_at is None else "accept_h1"
    lines.append(f"games_played={n} elapsed_ms=1 verdict={verdict}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def selftest_fill():
    """An SPRT stop at game 37 (36 kept), a fill from 36 that stops at 21 (20 kept), a fill from 56 to the end."""
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "t299c_cf844_x_tanuki56000_c00_seed20844000_n100.tsv"
        cmd = ["yane-vs-yane-ex", "--seed", "20844000", "--games", "100", "--isready-each-game", "1"]
        fake_tsv(t, 20844000, 100, stop_at=37)
        assert len(stack(cmd, t)) == 36
        (f1c, f1t), = fills_needed([(cmd, t)])
        assert f1t == fill_path(t, 36) and arg(f1c, "--seed") == 20844018 and arg(f1c, "--games") == 64
        fake_tsv(f1t, 20844000, 64, stop_at=21, k0=36)
        assert len(stack(cmd, t)) == 56
        (f2c, f2t), = fills_needed([(cmd, t)])
        assert f2t == fill_path(t, 56) and arg(f2c, "--seed") == 20844028 and arg(f2c, "--games") == 44
        fake_tsv(f2t, 20844000, 44, k0=56)
        rows = stack(cmd, t)
        assert len(rows) == 100 and [r["game"] for r in rows] == list(range(100)) and not fills_needed([(cmd, t)])
        assert [r["opening"] for r in rows[::2]] == [f"op{i}" for i in range(50)]
        fake_tsv(f2t, 20844001, 44, k0=56)        # a fill with the wrong openings stops the stack
        try:
            stack(cmd, t)
            raise AssertionError("a wrong fill passed")
        except SystemExit:
            pass
        u = Path(d) / "t299c_short_seed20844100_n100.tsv"
        fake_tsv(u, 20844100, 100)
        u.write_text(u.read_text(encoding="utf-8").replace("games_played=100", "games_played=99"), encoding="utf-8")
        lines = u.read_text(encoding="utf-8").splitlines()
        u.write_text("\n".join(lines[:4 + 99] + lines[-1:]) + "\n", encoding="utf-8")   # 99 games, no SPRT stop
        try:
            rows_of(u, 100)
            raise AssertionError("a short chunk without an SPRT stop passed")
        except SystemExit:
            pass


def selftest_local():
    """run_local on made-up commands (a shell stand-in for binbo-shogi): a run that exits 0 with its closing line
    is renamed from .part, one that fails or lacks the line stays a .part and raises T299C_LOCAL_FAILED."""
    import types
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "target/release").mkdir(parents=True)
        fake = root / "target/release/binbo-shogi"
        fake.write_text("#!/bin/sh\ncase \"$1\" in ok) echo 'game'; echo 'status=ok'; echo 'elapsed_ms=1.0';; "
                        "noline) echo 'game';; err) echo 'status=incomplete'; echo 'elapsed_ms=1.0';; *) exit 3;; esac\n", encoding="utf-8")
        fake.chmod(0o755)
        lock = open(root / "l", "a+")
        import contextlib
        import io
        sink = io.StringIO()
        try:
            std_frame.paths = lambda: (root, root, root, None, None, {})
            good, bad, noline, err = root / "a.tsv", root / "b.tsv", root / "c.tsv", root / "d.tsv"
            with contextlib.redirect_stdout(sink):
                run_local([(["ok"], good)], lock, "test")
            assert t106.complete(good) and not good.with_suffix(".tsv.part").exists()
            with contextlib.redirect_stdout(sink):
                run_local([(["ok"], good)], lock, "test")                    # a finished chunk is skipped
            for cmd, t in ((["fail"], bad), (["noline"], noline), (["err"], err)):   # err: a game error, rc 0
                try:
                    with contextlib.redirect_stdout(sink):
                        run_local([(cmd, t)], lock, "test")
                    raise AssertionError(f"{cmd} passed")
                except SystemExit as e:
                    assert "T299C_LOCAL_FAILED" in str(e) and not t.exists() and t.with_suffix(".tsv.part").exists()
            # a file error (here: its directory is missing) is a counted failure, and no line names the chunk
            odd = root / "missing_dir" / "t299c_x_fill070.tsv"
            sink2 = io.StringIO()
            try:
                with contextlib.redirect_stdout(sink2):
                    run_local([(["ok"], odd)], lock, "fill0")
                raise AssertionError("a failed rename passed")
            except SystemExit as e:
                assert "T299C_LOCAL_FAILED" in str(e) and "fill070" not in str(e)
            assert "fill070" not in sink2.getvalue() and "T299C_LOCAL_FAIL fill0 rc=" in sink2.getvalue()
            # the closing count line, after every worker
            many = [(["ok"], root / f"m{i}.tsv") for i in range(12)]
            sink3 = io.StringIO()
            with contextlib.redirect_stdout(sink3):
                run_local(many, lock, "main")
            lines = sink3.getvalue().splitlines()
            assert lines[-1].startswith("T299C_LOCAL_END main done=12 failed=0 of 12")
            assert [ln.split()[2] for ln in lines if ln.startswith("T299C_LOCAL main ")] == [f"{k}/12" for k in range(1, 13)]
        finally:
            std_frame.paths = real_paths
            lock.close()
    _ = types


def selftest_run_fail():
    """run(): a decide that stops (SystemExit with a chunk's name) or raises writes its reason to DECIDE_OUT and
    prints only T299C_DECIDE_FAIL <type> (no name, no reason) to this process's output."""
    import contextlib
    import io
    g = globals()
    real = (g["local"], g["decide"], std_frame.paths)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "work/task299").mkdir(parents=True)
        try:
            std_frame.paths = lambda: (root, root, root, None, None, {})
            g["local"] = lambda: None
            for err in (SystemExit("T299C_SHORT 1 chunks t299c_x_fill070.tsv"), RuntimeError("bad t299c_x_fill070.tsv")):
                (root / DECIDE_OUT).unlink(missing_ok=True)

                def boom(check_code=True, err=err):
                    print("T299C_ROUTINE something")
                    raise err
                g["decide"] = boom
                sink = io.StringIO()
                try:
                    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                        run()
                    raise AssertionError("a failed decide passed")
                except SystemExit as e:
                    assert e.code == 1
                said, kept = sink.getvalue(), (root / DECIDE_OUT).read_text(encoding="utf-8")
                assert said.startswith("T299C_DECIDE_FAIL " + type(err).__name__) and said.count("\n") == 1
                assert "fill070" not in said and "ROUTINE" not in said and "fill070" in kept and "ROUTINE" in kept
        finally:
            g["local"], g["decide"], std_frame.paths = real


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "local":
        local()
    elif cmd == "run":
        run()
    elif cmd == "decide":
        decide()
    elif cmd == "results-ok":
        results_ok()
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
