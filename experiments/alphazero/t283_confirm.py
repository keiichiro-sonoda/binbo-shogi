#!/usr/bin/env python3
"""Task 283's confirmation before adoption (reports/task283_all_data_four_epochs.md §5 and §10;
docs/evaluation_protocol.md).

Task 283's verdict (11/20 18:25): task283_fin_c0-124x4-fx - task279_fin_c64x4-fx (the adopted eval) =
+27.5 [+18.7, +36.3] over 9,600 pairs, STRONGER. The rule before proposing adoption: both play one set nobody has
played, cf806 = spaced_set(20806000), against tanuki 56k, aoba 20k and micro 22k, in Task 260's frame (Xeon, the
wide AVX2 build, 100k nodes, default hash, --isready-each-game 1): 3 yardsticks x 8 chunks x 100 games per arm.
ADOPT_CANDIDATE if the point estimate of the difference is > 0 both on the routine two pooled (800 pairs) and on
micro (400 pairs); NOT_CONFIRMED otherwise. The author decides adoption.

A copy of t279_confirm.py (the version that ran on 11/18; itself a copy of t275_confirm.py and t260_confirm.py).
Changed: the names, the set, the candidate, the reference (the adopted eval is now Task 279's), the export check of
the two evals, the declared sets (cf781, Task 282's cf782 .. cf793, Task 283's cf794 .. cf805, and conf253 and
cf520 .. cf522, which the list never had), the names in the Xeon's left-job check (task281_ .. task286_), the queue
job numbers and the bootstrap seed. Two more changes:
- neither eval is sent to the Xeon; the Xeon's nn.bin is checked against its export's sha256 in preflight and
  again inside the shared lock before any game (guarded_remote_run: t283_all_data_x4.py's, which ran on 11/20, with
  the tag passed in and no eval ever sent, since Task 283 played both evals there);
- the progress lines T283C_FILL and T283C_SHORT give counts, not the names of the chunks an SPRT bound stopped
  (which chunks stop depends on the results; the lines are read before the verdict).
Failures (a killed job, a record that cannot be read, two runs at once) are not guarded against here beyond what
t279_confirm.py did: the report's section 10 lists what to check in the logs before the verdict is used.

Every chunk counts in full (gpt-6.1-sol, 1st round): yane-vs-yane-ex stops a chunk on an SPRT verdict although its
header says "recorded only", and dropping the missing pairs would let a stop that depends on the results move the
verdict. So `xeon` plays the missing games of a stopped chunk as a fill chunk with the same openings and colours
(game g of a chunk with seed s plays opening seed s + g/2, the candidate black on even g: a fill from game k uses
--seed s + k/2 --games 100 - k), and `decide` gives no verdict unless all 100 games of every chunk are there.

    python t283_confirm.py preflight [--local]   names, pairs, frames (micro too), fresh set; no games
    python t283_confirm.py xeon                  the adopted eval's then the candidate's 24 chunks on the Xeon
    python t283_confirm.py decide                once: the verdict (logs/task283_confirm.json)
    python t283_confirm.py enqueue               the Xeon queue jobs 411 (xeon) and 412 (decide)
    python t283_confirm.py selftest              names, pairs, slices, the rule on made-up numbers
    python t283_confirm.py power                 P(ADOPT_CANDIDATE) for true differences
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
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t259_fresh512 as t259  # noqa: E402
import t260_time2x as t260  # noqa: E402
import t275_three_epochs_full as t275  # noqa: E402
import t279_four_epochs_fast as t279  # noqa: E402
import t282_all_data as t282  # noqa: E402
import t283_all_data_x4 as t283  # noqa: E402

TAG = "task283_confirm"
PREFIX = "t283c_"
CAND, REF = t283.FIN, t283.ADOPTED                 # task283_fin_c0-124x4-fx, task279_fin_c64x4-fx
SETS = {"cf806": std_frame.spaced_set(20806000)}
ROUTINE = dict(std_frame.ANCHORS_TASK203)                  # tanuki 56k, aoba 20k
MICRO = dict(std_frame.CONFIRM_ANCHORS_TASK203)            # micro 22k
ANCHORS = {**ROUTINE, **MICRO}                     # chunk order: tanuki, aoba, micro (8 chunks each)
PER_ANCHOR = 8 * (std_frame.CHUNK // 2)            # 400 opening pairs per yardstick
N_CHUNKS = len(SETS) * 8 * len(ANCHORS)            # 24 per arm
N_PAIRS = len(SETS) * PER_ANCHOR * len(ANCHORS)    # 1,200 per arm
RESULTS = "task283_confirm.json"
LOCK = "task283_confirm.lock"
BOOT, BOOT_SEED = 10000, 20831220
VERDICTS = ("ADOPT_CANDIDATE", "NOT_CONFIRMED")
OPEN_C = 0x9E3779B97F4A7C15                        # src/main.rs: opening_seed = seed + game / 2 + this (wrapping)
FILL_ROUNDS = 4                                    # a fill can itself stop; more rounds than that: stop by hand
# micro (つようら王11micro on YaneuraOu 32165a8, std_frame.paths()): the files as they are here and on the Xeon on 11/10
MICRO_DIR = "public/tsuyouraou11/TuyouraOu11micro-SFNN_ka2_2048_8_64_progress8-epoch0010-20261001"
MICRO_SHA = {
    "engines/yaneuraou980/source/YaneuraOu-SFNN_ka2_2048_8_64_progress8":
        "680dc8d4e7121df6b1bceb33291dca7bf839911e165e7d37aac7e74fa06721b9",
    f"{MICRO_DIR}/nn.bin": "7f9545dbf73b87acf312146daabf59c4f17d0845c87d587fa19caed51707dddb",
    f"{MICRO_DIR}/progress.bin": "a2d18f0564639c945b5d6469e9b437cd64a526ad4fbcef02ab1d8f547d08e5f1",
    f"{MICRO_DIR}/eval_options.txt": "7c34b2222d30e2dae828d583dce5973b4a96dc4af427ec2ff174e1df63a57ed7",
}


# ---------------------------------------------------------------- chunks
def own_chunks(name):
    """Task 260's frame on cf806 with the three yardsticks (set outer, yardstick inner, 8 chunks each), t283c_ names."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ANCHORS, prefix_tag="", engine=data / t257.ENGINE)]


def check_pairs():
    """CAND's chunks must be REF's with only the eval and the file name changed; returns (cand, ref)."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = own_chunks(CAND), own_chunks(REF)
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T283C: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / CAND) or \
                b[i + 1] != str(data / "eval_dirs" / REF) or ta.name.replace(CAND, REF) != tb.name:
            raise SystemExit(f"T283C: {ta.name} is not {tb.name} with the candidate's eval")
    return mine, theirs


def all_names():
    return [t.name for _, t in own_chunks(CAND) + own_chunks(REF)]


def slices():
    """{yardstick: slice of the 1,200 pairs}; checked against the chunk names."""
    out, k = {}, 0
    for y in ANCHORS:
        for _, t in own_chunks(CAND)[k * 8:(k + 1) * 8]:
            if f"_{y}" not in t.name or not t.name.startswith(PREFIX + "cf806_"):
                raise SystemExit(f"T283C: {t.name} is not cf806 x {y}")
        out[y] = slice(k * PER_ANCHOR, (k + 1) * PER_ANCHOR)
        k += 1
    return out


def declared_sets():
    """Every set the repository names for the frames of Tasks 247-283 (played or planned): t279_confirm's list
    (... cf603, cf750 .. cf761, cf780, cf762 .. cf773), its own cf781, Task 282's twelve cf782 .. cf793 (these come
    through t283.declared_sets), Task 283's twelve cf794 .. cf805, and two that list never had: Task 253's conf253
    and Task 256's cf520 .. cf522."""
    return [*t283.declared_sets(), t283.SETS, {"conf253": std_frame.spaced_set(20353000)},
            {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20520000, 20521000, 20522000)}]


def fresh_check(logs, remote_names=()):
    """cf806's chunks do not overlap each other or any declared set, and no TSV here or on the Xeon but this task's
    plays its openings (a chunk with seed s draws s .. s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T283C: cf806's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for d in declared_sets() for ss in d.values() for u in ss):
        raise SystemExit("T283C: cf806 overlaps a declared set")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T283C: cf806's openings were played before: {other[:3]}")


# ---------------------------------------------------------------- frame
def check_micro(xeon):
    """micro's engine and eval files here (and on the Xeon) as pinned in MICRO_SHA."""
    _repo, data, *_ = std_frame.paths()
    anchors = std_frame.paths()[5]
    if anchors["micro"][0] != data / list(MICRO_SHA)[0] or anchors["micro"][1] != data / MICRO_DIR:
        raise SystemExit(f"T283C: std_frame's micro is not {MICRO_DIR}")
    bad = [p for p, h in MICRO_SHA.items() if t242.sha256(data / p) != h]
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE} && sha256sum {' '.join(MICRO_SHA)}", check=False, capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T283C_XEON_UNREACHABLE rc={r.returncode} while checking micro")
        got = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
        bad += [f"Xeon {p}" for p, h in MICRO_SHA.items() if got.get(p) != h]
    if bad:
        raise SystemExit(f"T283C: micro differs from its pin: {bad}")


def check_evals(data, xeon):
    """The two evals' nn.bin here as their own tasks' exports stamped them (the adopted eval: Task 279's
    exports.json, the candidate: Task 283's), and with `xeon` the Xeon's copies too (read only: sha256sum)."""
    for name in (REF, CAND):
        if t242.sha256(data / "eval_dirs" / name / "nn.bin") != t283.stamped_sha(data, name):
            raise SystemExit(f"T283C: eval_dirs/{name}/nn.bin is not its task's export")
    if xeon:
        import xeon_frame
        for name in (REF, CAND):
            try:
                t283.check_xeon_eval(xeon_frame, data, name)
            except RuntimeError as e:
                raise SystemExit(f"T283C: {e}")


def preflight(xeon=True):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 2 * N_CHUNKS or len(set(names)) != len(names) or not all(n.startswith(PREFIX) for n in names):
        raise SystemExit(f"T283C: chunk names are not {2 * N_CHUNKS} unique t283c_ names")
    cand, ref = check_pairs()
    for c, t in cand + ref:
        c = [str(x) for x in c]
        y = next(a for a in ANCHORS if f"_{a}" in t.name)
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                int(c[c.index("--b-nodes") + 1]) != ANCHORS[y] or c[-2:] != ["--isready-each-game", "1"] or \
                c[c.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                int(c[c.index("--games") + 1]) != std_frame.CHUNK:
            raise SystemExit(f"T283C: {t.name} is not Task 260's frame")
    slices()
    t257.check_frame()                       # binbo-shogi, the wide build, tanuki, aoba, the adopted eval's nn.bin
    check_evals(data, xeon)                  # the adopted eval as Task 279's export, the candidate as Task 283's
    check_micro(xeon)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T283C_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in (("cand", cand), ("ref", ref))}
    print(f"T283C_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}",
          flush=True)


# ---------------------------------------------------------------- games
def no_job_left(xeon_frame, g):
    """t283.no_job_left's text with task285_ and task286_ added to its names: the two tasks queued behind this
    confirmation (t285_resume_x2p2.py, t286_all_data_x8.py) play with t283's text, so their jobs too end with
    DONE_<nonce>, not DONE; without their names a finished job of theirs would stop a 411 queued again."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task286_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T283C_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def guarded_remote_run(xeon_frame, g, data, name, chunks, tag):
    """t250.remote_run with its one transfer of the eval (rsync -a --relative eval_dirs/<name>, made while it holds
    the shared lock, before any game) replaced by a check: t283_all_data_x4.py's guarded_remote_run (reviewed for
    Task 283 and run on 11/20) with the tag passed in and no eval ever sent. Both evals are on the Xeon since Task
    283 played them there; the Xeon's nn.bin must have the sha256 its task's export stamped (t283.check_xeon_eval).
    subprocess.run is wrapped only for the duration of the call; every other command passes through. A failed
    check raises inside remote_run's try, which cancels the unstarted run and frees the lock."""
    import subprocess
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T283C_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
            seen.append(name)
            t283.check_xeon_eval(xeon_frame, data, name)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    todo = not all(t106.complete(t) for _, t in chunks)
    subprocess.run = run
    try:
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, tag)
    finally:
        subprocess.run = real
    if todo and seen != [name]:
        raise SystemExit(f"T283C_XEON_EVAL {name}: games were sent without the eval check ({seen})")


def play(arms, suffix=""):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t260.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX                   # pre_import lists t283c_*.tsv (fills too)
    for name, chunks in arms:
        if not chunks:
            continue
        tag = f"{TAG}_{name}{suffix}"
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, tag)
        guarded_remote_run(xeon_frame, g, std_frame.paths()[1], name, chunks, tag)
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T283C_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T283C_ARM_DONE {name}{suffix} {len(chunks)} chunks {time.strftime('%F %T')}", flush=True)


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
            raise SystemExit(f"T283C: {t.name} has {n} games of {games} and no SPRT stop")
        rows = rows[: n - n % 2]
    if rows and t106.validate_h2h(rows, t, expected_games=len(rows))["bad_reasons"]:
        raise SystemExit(f"T283C: invalid games in {t.name}")
    return rows


def stack(cmd, t):
    """The chunk's rows, then its fills' (fill_path(t, k) starts at game k), checked game by game against the
    openings and colours the chunk's own 100 games would have played."""
    seed, games = arg(cmd, "--seed"), arg(cmd, "--games")
    rows = [dict(r) for r in rows_of(t, games)]
    while len(rows) < games and t106.complete(fill_path(t, len(rows))):
        k = len(rows)
        rows += [dict(r, game=r["game"] + k) for r in rows_of(fill_path(t, k), games - k)]
        if len(rows) == k:
            raise SystemExit(f"T283C: {fill_path(t, k).name} added no whole pair")
    for g, r in enumerate(rows):
        if r["game"] != g or r["opening_seed"] != str((seed + g // 2 + OPEN_C) % 2 ** 64) or \
                r["color"] != ("b" if g % 2 == 0 else "w"):
            raise SystemExit(f"T283C: {t.name} game {g} (with its fills) is not the chunk's game {g}")
    return rows


def fills_needed(chunks):
    """(command, tsv) for each finished chunk whose rows (with fills) stop short of its games: the same command with
    --seed s + k/2 and --games 100 - k, so it plays the chunk's games k .. 99."""
    out = []
    for c, t in chunks:
        if not t106.complete(t):
            continue
        k, games = len(stack(c, t)), arg(c, "--games")
        if k < games:
            f = [str(x) for x in c]
            f[f.index("--seed") + 1] = str(arg(c, "--seed") + k // 2)
            f[f.index("--games") + 1] = str(games - k)
            out.append((f, fill_path(t, k)))
    return out


def xeon():
    preflight()
    cand, ref = check_pairs()
    play([(REF, ref), (CAND, cand)])
    for r in range(FILL_ROUNDS):
        fills = [(REF, fills_needed(ref)), (CAND, fills_needed(cand))]
        if not any(f for _, f in fills):
            break
        # the count only: which chunks an SPRT bound stopped depends on the results
        print(f"T283C_FILL round {r}: {sum(len(f) for _, f in fills)} chunks to fill", flush=True)
        play(fills, f"_fill{r}")
    short = [t.name for c, t in cand + ref if len(stack(c, t)) != arg(c, "--games")]
    if short:
        raise SystemExit(f"T283C_SHORT after {FILL_ROUNDS} fill rounds: {len(short)} chunks")
    print("T283C_XEON_DONE", flush=True)


def enqueue():
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    for name, cmd in (("411_t283_confirm.sh", "xeon"), ("412_t283_confirm_decide.sh", "decide")):
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T283C_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t283_confirm.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T283C_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- verdict
def rule(routine_point, micro_point):
    return VERDICTS[0] if routine_point > 0 and micro_point > 0 else VERDICTS[1]


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, _data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T283C: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T283C: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def judge(a, b):
    """The rule's two point estimates and the descriptions, from pair scores in chunk order."""
    sl = slices()
    routine_sl = slice(sl["tanuki"].start, sl["aoba"].stop)
    if routine_sl.stop - routine_sl.start != 2 * PER_ANCHOR or sl["micro"].start != routine_sl.stop:
        raise SystemExit("T283C: the routine two are not the first 800 pairs")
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
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T283C_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    sa, sb = [stack(c, t) for c, t in cand], [stack(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != arg(c, "--games")]
    if short:
        raise SystemExit(f"T283C_SHORT {len(short)} chunks without all their games (run `xeon` again)")
    for (_, t), x, y in zip(cand, sa, sb):
        if [(r["opening_seed"], r["opening"], r["color"]) for r in x] != \
                [(r["opening_seed"], r["opening"], r["color"]) for r in y]:
            raise SystemExit(f"T283C: {t.name} and the reference's chunk do not play the same openings")
    pairs = lambda st: np.array([p for rows in st for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])
    a, b = pairs(sa), pairs(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        raise SystemExit(f"T283C: {len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    res = judge(a, b)
    res["fills"] = sorted(p.name for _, t in cand + ref for p in t.parent.glob(f"{t.stem}_fill*.tsv"))
    elo = t257.g.t240.elo
    res["elo"] = {k: {y: float(elo(np.nanmean(v[s]))) for y, s in slices().items()} for k, v in (("cand", a), ("ref", b))}
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']} dropped={r['dropped']}"
    print(f"T283C_ROUTINE {CAND} - {REF} = {f(res['routine'])}", flush=True)
    print(f"T283C_MICRO {CAND} - {REF} = {f(res['micro'])}", flush=True)
    for k, v in res["desc"].items():
        print(f"T283C_DESC {k} {f(v)}", flush=True)
    print(f"T283C_VERDICT {res['verdict']} (routine point and micro point both > 0)", flush=True)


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
    assert (CAND, REF) == ("task283_fin_c0-124x4-fx", "task279_fin_c64x4-fx")
    assert ANCHORS == {"tanuki": 56_000, "aoba": 20_000, "micro": 22_000} and list(ANCHORS) == ["tanuki", "aoba", "micro"]
    assert SETS == {"cf806": tuple(20806000 + 100 * i for i in range(8))}
    names = all_names()
    assert len(names) == 48 and len(set(names)) == 48 and all(n.startswith(PREFIX + "cf806_") for n in names)
    assert not any(n.startswith(p) for p in (t260.PREFIX, t275.PREFIX, t279.PREFIX, t282.PREFIX, t283.PREFIX, "t275c_", "t279c_")
                   for n in names)                                    # their globs never take these
    check_pairs()
    sl = slices()
    assert [(s.start, s.stop) for s in sl.values()] == [(0, 400), (400, 800), (800, 1200)]
    decl = {k: v for d in declared_sets() for k, v in d.items()}
    assert "cf806" not in decl                                        # cf806 is not declared anywhere else
    for b in [20781000, *range(20782000, 20806000, 1000)]:            # cf781, Task 282's and Task 283's twelve are
        assert decl[f"cf{b // 1000 % 1000}"] == std_frame.spaced_set(b)
    for b in (20603000, 20780000, *range(20750000, 20774000, 1000), 20520000, 20521000, 20522000):
        assert decl[f"cf{b // 1000 % 1000}"] == std_frame.spaced_set(b)   # the list t279_confirm had, and cf520-522
    assert decl["conf253"] == std_frame.spaced_set(20353000)
    assert (t283.ADOPTED, t283.FIN) == (REF, CAND)
    assert TAG == "task283_confirm" and RESULTS == "task283_confirm.json"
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
    v = x.copy()
    v[:10] = np.nan                                                   # an SPRT-stopped chunk's missing pairs drop
    assert judge(v, y)["routine"]["pairs"] == 790 and judge(v, y)["micro"]["dropped"] == 0
    assert rule(0.1, 0.1) == "ADOPT_CANDIDATE" and rule(0.1, -0.1) == rule(-0.1, 0.1) == rule(0, 5) == "NOT_CONFIRMED"
    selftest_fill()
    selftest_xeon()
    print("T283C_SELFTEST ok", flush=True)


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
        t = Path(d) / "t283c_cf806_x_tanuki56000_c00_seed20806000_n100.tsv"
        cmd = ["yane-vs-yane-ex", "--seed", "20806000", "--games", "100", "--isready-each-game", "1"]
        fake_tsv(t, 20806000, 100, stop_at=37)
        assert len(stack(cmd, t)) == 36
        (f1c, f1t), = fills_needed([(cmd, t)])
        assert f1t == fill_path(t, 36) and arg(f1c, "--seed") == 20806018 and arg(f1c, "--games") == 64
        fake_tsv(f1t, 20806000, 64, stop_at=21, k0=36)
        assert len(stack(cmd, t)) == 56
        (f2c, f2t), = fills_needed([(cmd, t)])
        assert f2t == fill_path(t, 56) and arg(f2c, "--seed") == 20806028 and arg(f2c, "--games") == 44
        fake_tsv(f2t, 20806000, 44, k0=56)
        rows = stack(cmd, t)
        assert len(rows) == 100 and [r["game"] for r in rows] == list(range(100)) and not fills_needed([(cmd, t)])
        assert [r["opening"] for r in rows[::2]] == [f"op{i}" for i in range(50)]
        fake_tsv(f2t, 20806001, 44, k0=56)        # a fill with the wrong openings stops the stack
        try:
            stack(cmd, t)
            raise AssertionError("a wrong fill passed")
        except SystemExit:
            pass
        u = Path(d) / "t283c_short_seed20806100_n100.tsv"
        fake_tsv(u, 20806100, 100)
        u.write_text(u.read_text(encoding="utf-8").replace("games_played=100", "games_played=99"), encoding="utf-8")
        lines = u.read_text(encoding="utf-8").splitlines()
        u.write_text("\n".join(lines[:4 + 99] + lines[-1:]) + "\n", encoding="utf-8")   # 99 games, no SPRT stop
        try:
            rows_of(u, 100)
            raise AssertionError("a short chunk without an SPRT stop passed")
        except SystemExit:
            pass


def selftest_xeon():
    """no_job_left on made-up job directories (bash, no ssh); the eval check in place of the transfer on a made-up
    remote_run (no ssh, no game)."""
    import subprocess
    import types
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        jobs = root / "jobs"
        made = lambda name, *files: [(jobs / name).mkdir(parents=True, exist_ok=True)] + [
            (jobs / name / f).mkdir() if f.endswith(".d") else (jobs / name / f).write_text("", encoding="utf-8")
            for f in files]
        xj = types.SimpleNamespace(REMOTE=str(root), ssh=lambda cmd, check=False, capture=True: subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True))

        def left():
            try:
                no_job_left(xj, t257.g)
                return False
            except SystemExit:
                return True

        made("task285_fin_done", "chunks.sh", "START_a.d", "DONE_a")  # ended: DONE_<n> only
        made("task286_fin_done", "chunks.sh", "START_e.d", "DONE_e")
        made("task283_confirm_x", "chunks.sh", "START_b.d", "DONE_b")
        made("old_done", "chunks.sh", "DONE")
        assert not left()
        made("task286_fin_running", "chunks.sh", "START_c.d")
        assert left()
        (jobs / "task286_fin_running" / "DONE_c").write_text("", encoding="utf-8")
        assert not left()
        made("other_left", "chunks.sh")                               # not on the list: the old reading
        assert left()
        calls = []
        xf = types.SimpleNamespace(HOST="h", REMOTE="/r", PARALLEL=20)

        def remote_run(xf_, name, cl, parallel, tag):                 # as t250.remote_run: the eval, then another command
            calls.append(("run", name, parallel, tag))
            subprocess.run(["rsync", "-a", "--relative", f"{root}/./eval_dirs/{name}", "h:/r/"], check=True)
            assert subprocess.run(["true"]).returncode == 0           # other commands pass through

        g = types.SimpleNamespace(t250=types.SimpleNamespace(remote_run=remote_run))
        missing = [(["x"], root / "none.tsv")] * 3
        real, real_check = subprocess.run, t283.check_xeon_eval
        try:
            t283.check_xeon_eval = lambda _xf, _data, name: calls.append(("checked", name))
            guarded_remote_run(xf, g, root, REF, missing, "tag_fill0")
            assert calls == [("run", REF, 20, "tag_fill0"), ("checked", REF)] and subprocess.run is real

            def bad(_xf, _data, name):
                raise RuntimeError("T283_XEON_EVAL differs")
            t283.check_xeon_eval = bad
            try:
                guarded_remote_run(xf, g, root, CAND, missing, "tag")
                raise AssertionError("an eval that differs passed")
            except RuntimeError:
                assert calls[-1] == ("run", CAND, 20, "tag") and subprocess.run is real
            g.t250.remote_run = lambda *a: calls.append("no transfer")
            try:
                guarded_remote_run(xf, g, root, CAND, missing, "tag")  # games sent without the check
                raise AssertionError("a run without the eval check passed")
            except SystemExit:
                assert subprocess.run is real
        finally:
            t283.check_xeon_eval = real_check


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
