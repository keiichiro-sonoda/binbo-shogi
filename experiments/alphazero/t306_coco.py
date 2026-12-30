#!/usr/bin/env python3
"""Task 306: calibrate COCO v1.10.2 (HalfKP 256, MIT, FV_SCALE 14) as a yardstick candidate for the adopted eval
task299_fin_dl15b-k175-x8-e8-fx (reports/task306_coco_calibrate.md). A copy of Task 302's reviewed tool
(t302_recalibrate.py, played 11/27) with one yardstick, COCO, in place of the three.

COCO runs on the same 820940e 256 build as tanuki- (engines/yaneuraou/source/YaneuraOu-by-gcc), with the eval dir
engines/coco_v1.10.2/eval = the distributed nn.bin + eval_options.txt ("FV_SCALE 14"; the build reads it at every isready).
No --b-opt (the frame check rejects it). COCO's own engine (rshogi) is never run.

  ladder  COCO on six rungs a factor sqrt(2) apart, 40k .. 224k, 208 games per rung = 8 chunks x 26 games, chunk seeds
          20858750 + 13i (cf858 ends at 20858749, cf859 starts at 20859000), the same 104 openings on every rung.
          Pick as Task 302: among rungs with 0 error games and all 208 games, inside 0.55 <= score <= 0.75, the closest
          to 0.65, the smaller budget on a tie. None inside: OUT_OF_BAND_coco. A pick of 160k or more: NO_GAIN_coco
          (COCO is not cheaper than tanuki- 160k there; 1 thread on the Xeon COCO is ~3% slower per node). Either flag
          stops the frame stage (ask before going on). The picks are written once (work/task306/picks.json).
  frame   the adopted eval against COCO at the pick on cf846 .. cf857 (96 chunks x 100 games) and cf858 (8 chunks): the
          openings of Task 302's reference games, so a later verdict that adds COCO pairs on the same openings.
          Sealed as Task 302's: the scores go to logs/task306_results.json only.

Resuming: as Task 302 (work/task306/code.json once, starts.tsv, done_sha).

    python t306_coco.py preflight [--local]   names, counts, fresh seeds, pins (no games)
    python t306_coco.py ladder               the ladder on the Xeon, then the picks (a queue job)
    python t306_coco.py frame                the reference games at the pick on the Xeon (a queue job)
    python t306_coco.py enqueue              the two queue jobs (482 ladder, 483 frame)
    python t306_coco.py faults               names of finished chunks that fail their checks (nothing else)
    python t306_coco.py match                MATCH / DIFFER of all t306_ TSVs here and on the Xeon
    python t306_coco.py selftest             names, counts, seeds, the pick rule on made-up numbers
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: stack, rows_of, fills_needed; never modified)
import t299_dl_full as t299  # noqa: E402  (the adopted eval's name and export stamp; never modified)
import t299_confirm as t299c  # noqa: E402  (the declared sets up to cf844; never modified)
import t302_recalibrate as t302  # noqa: E402  (cf846 .. cf858; never modified)

TAG = "task306"
PREFIX = "t306_"
WORK = "work/task306"
REF = t299.FIN                                             # task299_fin_dl15b-k175-x8-e8-fx, the adopted eval
LADDER = {"coco": (40_000, 56_000, 80_000, 112_000, 160_000, 224_000)}
LADDER_REF = ("tanuki", 160_000)                           # the yardstick COCO would replace, on the same openings, for
                                                           # the time ratio and the paired score gap only (never picked)
NO_GAIN_AT = 160_000                                       # tanuki- 160k is the routine yardstick it would replace
COCO_DIR = "engines/coco_v1.10.2/eval"                     # under DATA_ROOT, here and on the Xeon
COCO_SHA = {f"{COCO_DIR}/nn.bin": "0e577d0098c619a716170e6965fbfb2894a2884c275d948e7e5777ff19223b96",
            f"{COCO_DIR}/eval_options.txt": "55a8b6d21c4122bc66f910a67dd9f060bd46f182c3cbb95f25bebf323c34594f"}
COCO_OPTIONS = "FV_SCALE 14\n"
# 8 chunks of 13 openings, 13 seeds apart, in 20858750 .. 20858853: a cf set k uses 20,000,000 + 1000k + [0, 750), so
# no cf number covers these; Task 302's ladder used 20859800 .. 20859903
LADDER_SEEDS, LADDER_GAMES = tuple(20858750 + 13 * i for i in range(8)), 26
TARGET, BAND = 0.65, (0.55, 0.75)
SETS = t302.SETS                                           # cf846 .. cf857, Task 302's reference openings
CONF = t302.CONF                                           # cf858
PICKS = f"{WORK}/picks.json"
CODE = f"{WORK}/code.json"
RESULTS = "task306_results.json"
JOBS = dict(ladder="482_t306_ladder.sh", frame="483_t306_frame.sh")
SCRIPT = os.path.realpath(__file__)
STARTS = f"{WORK}/starts.tsv"                              # one line per start: time, stage, FIRST / RESUME
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
SEALED_PREFIXES = "work/monitor/sealed_prefixes.txt"       # the monitor page hides TSVs with these prefixes
SEALED_OUT = "t306_frame_sealed.txt"                       # logs/: the frame stage's full output (not a .log)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished TSV, written when first seen
# 19 games at once, not xeon_frame.PARALLEL's 20 (decided 11/29): t250.remote_run waits for
# parallel x 2.6 + 4 GiB free, and the Xeon's free memory was ~10 MB short of that at 20. The parallel
# count only sets xargs -P on the Xeon: the chunks, their commands, seeds, node budgets and names do not depend on it.
PARALLEL = 19
N_LADDER, N_FRAME = 56, 104                                # 6 COCO rungs + tanuki- 160k, x 8 chunks


def check_option_files(chunks, xeon=True):
    """The only engine_options.txt / eval_options.txt the engines can read at isready (here and on the Xeon: next to
    each binary, the engines' working directory, and in each eval dir; Codex round 1 mid: yane-vs-yane-ex starts an
    engine in its binary's directory, and a FV_SCALE fixed there wins over the eval dir's file) is COCO's
    eval_options.txt. Called by preflight (every start of both stages) and after each stage's games."""
    import xeon_frame
    data = std_frame.paths()[1]
    want_local = {str(data / COCO_DIR / "eval_options.txt")}
    got = set(xeon_frame.local_option_files(chunks))
    bad = sorted(got - want_local)
    if xeon:
        want_remote = {f"{xeon_frame.REMOTE}/{COCO_DIR}/eval_options.txt"}
        bad += [f"xeon:{x}" for x in sorted(set(xeon_frame.remote_option_files(chunks)) - want_remote)]
    if bad:
        raise SystemExit(f"T306_OPTION_FILES other option files the engines would read: {bad}")


def coco_anchor():
    """(binary, eval dir) of COCO: tanuki-'s 256 build with COCO's eval dir."""
    _r, data, _l, _b, yane, _a = std_frame.paths()
    return yane, data / COCO_DIR


def check_coco(xeon=True):
    """COCO's two files as pinned, here and (xeon) on the Xeon; the eval_options.txt is the one line FV_SCALE 14."""
    data = std_frame.paths()[1]
    bad = [f for f, h in COCO_SHA.items() if not (data / f).is_file() or sha_file(data / f) != h]  # missing too (r5 mid)
    opt = data / COCO_DIR / "eval_options.txt"
    try:
        text = opt.read_text(encoding="utf-8") if opt.is_file() else None
    except (OSError, UnicodeDecodeError):              # a broken file is a changed file (Codex round 6 mid)
        text = None
    if text != COCO_OPTIONS:
        bad.append("eval_options.txt text")
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh("cd " + xeon_frame.REMOTE + " && sha256sum " + " ".join(COCO_SHA), check=False, capture=True)
        if r.returncode == 255:                       # ssh's own failure; sha256sum of a missing file exits 1
            raise SystemExit(f"T306_XEON_UNREACHABLE rc={r.returncode} while checking COCO")
        got = {ln.split()[1]: ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}
        bad += [f"xeon:{f}" for f, h in COCO_SHA.items() if got.get(f) != h]
    if bad:
        raise SystemExit(f"T306_COCO_FILES differ from their pins: {bad}")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- chunks
def ladder_name(logs, anchor, nodes, i, s):
    return logs / f"{PREFIX}ladder_{REF}_{anchor}{nodes}_c{i:02d}_seed{s}_n{LADDER_GAMES}.tsv"


def ladder_chunks():
    _repo, data, logs, *_ = std_frame.paths()
    out = []
    rungs = [("coco", n) for n in LADDER["coco"]] + [LADDER_REF]
    # chunk index outermost (Codex round 2 high): the 7 rungs' chunks alternate in the queue, so every rung, the
    # reference tanuki- 160k too, is spread over the whole job and sees the same parallel load (and the tail)
    for i, s in enumerate(LADDER_SEEDS):
        for anchor, nodes in rungs:
            bin_b, eval_b = coco_anchor() if anchor == "coco" else std_frame.paths()[5][anchor]
            out.append((["yane-vs-yane-ex", "--a-bin", data / t257.ENGINE, "--a-eval", data / "eval_dirs" / REF,
                         "--a-nodes", std_frame.NODES, "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes,
                         "--seed", s, "--games", LADDER_GAMES, "--opening-plies", "6", "--max-plies", "320",
                         "--isready-each-game", "1"], ladder_name(logs, anchor, nodes, i, s)))
    return out


def set_chunks(sets, anchor, nodes, bin_b, eval_b, prefix=PREFIX):
    """t219_wide.chunk_list's command and name for one yardstick (div 1, the wide AVX2 build), + --isready-each-game 1
    as Task 302's frame_chunks; COCO is not in std_frame.paths()'s anchors, so the pair is passed in (the selftest
    checks this builds Task 302's tanuki chunks exactly)."""
    _repo, data, logs, *_ = std_frame.paths()
    out = []
    for set_name, seeds in sets.items():
        for s, tsv in zip(seeds, std_frame.tsv_names(logs, REF, anchor, std_frame.FV_DEFAULT, seeds, set_name, nodes)):
            out.append((["yane-vs-yane-ex", "--a-bin", data / t257.ENGINE, "--a-eval", data / "eval_dirs" / REF,
                         "--a-nodes", std_frame.NODES, "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes,
                         "--seed", s, "--games", std_frame.CHUNK, "--opening-plies", "6", "--max-plies", "320",
                         "--isready-each-game", "1"], tsv.with_name(prefix + tsv.name)))
    return out


def frame_chunks(picks):
    bin_b, eval_b = coco_anchor()
    return set_chunks(SETS, "coco", picks["coco"], bin_b, eval_b) + set_chunks(CONF, "coco", picks["coco"], bin_b, eval_b)


def all_seeds():
    return [*LADDER_SEEDS, *(s for d in (SETS, CONF) for ss in d.values() for s in ss)]


def fresh_check(logs, remote_names=()):
    """No chunk of this task overlaps another of its chunks or a set declared by Tasks 247-299 (cf844 too) or cf845, and
    no TSV here or on the Xeon but this task's plays the ladder's openings (a chunk with seed s and n games draws
    s .. s + n/2 - 1). As Task 302's, except that the frame's openings are Task 302's reference sets cf846 .. cf858 on
    purpose: Task 302's t302_ chunks (and a verdict's chunks on those sets) play them too, so only the ladder must be fresh."""
    lad = sorted((s, s + LADDER_GAMES // 2) for s in LADDER_SEEDS)
    mine = sorted(lad + [(s, s + std_frame.CHUNK // 2) for d in (SETS, CONF) for ss in d.values() for s in ss])
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T306: this task's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    on_ladder = lambda lo, hi: any(lo < b and a < hi for a, b in lad)  # noqa: E731
    declared = [u for d in t299c.declared_sets() for ss in d.values() for u in ss] + list(t299c.SETS["cf844"]) + \
        list(std_frame.spaced_set(20845000))
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in declared):
        raise SystemExit("T306: a chunk of this task overlaps a declared set (or cf845)")
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv", name)       # .tsv, .tsv.part, .tsv.bad-... (Codex round 2)
        if m and not name.startswith(PREFIX) and on_ladder(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T306: this task's openings were played before: {other[:3]}")


def stamped_sha(data):
    return json.loads((data / t299.WORK / "exports.json").read_text(encoding="utf-8"))[REF]


def loaded_code(repo):
    """The repo's Python files this process has loaded (this tool and every module it imports), as t299_fill."""
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(str(repo) + os.sep) and f.endswith(".py"):
            out.add(os.path.relpath(os.path.realpath(f), repo))
    return sorted(out)


def fingerprints(repo, data):
    """The loaded code, binbo-shogi, and the adopted eval's nn.bin with its export stamp (Codex round 1: a resume must
    also stop when the weights and their stamp were replaced together)."""
    fp = {f: sha_file(repo / f) for f in loaded_code(repo)}
    fp["target/release/binbo-shogi"] = sha_file(repo / "target/release/binbo-shogi")
    fp[f"eval_dirs/{REF}/nn.bin"] = sha_file(data / "eval_dirs" / REF / "nn.bin")
    fp["stamp"] = stamped_sha(data)
    _r, _d, logs, _b, _y, anchors = std_frame.paths()
    files = [data / t257.ENGINE, logs / "task252_models.json", anchors["tanuki"][0], anchors["tanuki"][1] / "nn.bin"]
    files += [data / f for f in COCO_SHA]
    for f in files:
        fp[str(f.relative_to(data)) if str(f).startswith(str(data)) else str(f)] = sha_file(f)
    return fp


def check_code(repo, data, stage):
    """The ladder's first start writes the fingerprints (code.json, once); every start must match them. Each start
    appends one line to starts.tsv; FIRST is the first line of its stage, RESUME every later one (Codex round 1: the
    frame's first start is FIRST, not RESUME)."""
    p = data / CODE
    now = fingerprints(repo, data)
    if not p.exists():
        if stage != "ladder":
            raise SystemExit("T306_CODE_CHANGED no first-start record; the ladder job writes it")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": time.strftime("%F %T"), "files": now}, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    old = json.loads(p.read_text(encoding="utf-8"))["files"]
    bad = [k for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]
    if bad:
        raise SystemExit(f"T306_CODE_CHANGED {bad}")
    log = data / STARTS
    seen = [ln.split("\t")[1] for ln in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    mode = "RESUME" if stage in seen else "FIRST"
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')}\t{stage}\t{mode}\n")
    return mode


def preflight(xeon=True, picks=None):
    _repo, data, logs, *_ = std_frame.paths()
    lad = ladder_chunks()
    fr = frame_chunks(picks) if picks else []
    names = [t.name for _, t in lad + fr]
    if len(lad) != N_LADDER or (picks and len(fr) != N_FRAME) or len(set(names)) != len(names):
        raise SystemExit(f"T306: chunk names are not {N_LADDER} (+{N_FRAME}) unique names")
    for c, t in lad + fr:
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                not t.name.startswith(PREFIX):
            raise SystemExit(f"T306: {t.name} is not Task 279's frame")
    t257.check_frame()
    check_coco(xeon)
    check_option_files(lad + fr, xeon)
    yane = std_frame.paths()[4]
    tanuki_eval = std_frame.paths()[5]["tanuki"][1]
    if any(str(c[c.index("--b-bin") + 1]) != str(yane) or
           str(c[c.index("--b-eval") + 1]) != str(data / COCO_DIR if "_coco" in t.name else tanuki_eval)
           or ("_coco" not in t.name and f"_tanuki{LADDER_REF[1]}_" not in t.name) for c, t in lad + fr):
        raise SystemExit("T306: a chunk's yardstick is not COCO on tanuki-'s build")
    if t242.sha256(data / "eval_dirs" / REF / "nn.bin") != stamped_sha(data):
        raise SystemExit(f"T306: eval_dirs/{REF}/nn.bin is not Task 299's export")
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T306_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = sum(t106.complete(t) for _, t in lad), sum(t106.complete(t) for _, t in fr)
    print(f"T306_PREFLIGHT ok ladder={done[0]}/{len(lad)} frame={done[1]}/{len(fr)} xeon_checked={xeon}", flush=True)


# ---------------------------------------------------------------- the Xeon (t299.play's pattern)
def no_job_left(xeon_frame, g):
    """t302's patterns with task306_ added."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task287_*|*/task294_*|"
                        f"*/task299_*|*/task302_*|*/task305_*|*/task306_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T306_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def check_xeon_eval(xeon_frame, data):
    want = stamped_sha(data)
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{REF}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T306_XEON_EVAL the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T306_XEON_EVAL ok {want[:12]}", flush=True)


def play(chunks, stage):
    """t250.remote_run (the shared lock, START/DONE nonce, import) with its eval transfer replaced by a check: the
    adopted eval is already on the Xeon (Task 299 played it) and is not sent again."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    data = std_frame.paths()[1]
    no_job_left(xeon_frame, g)
    g.t250.pre_import(xeon_frame, chunks, f"{TAG}_{stage}")
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{REF}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T306_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
            seen.append(REF)
            check_xeon_eval(xeon_frame, data)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    todo = not all(t106.complete(t) for _, t in chunks)
    subprocess.run = run
    try:
        g.t250.remote_run(xeon_frame, REF, chunks, PARALLEL, f"{TAG}_{stage}")
    finally:
        subprocess.run = real
    if todo and seen != [REF]:
        raise SystemExit(f"T306_XEON_EVAL games were sent without the eval check ({seen})")
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T306_MISSING {stage}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T306_STAGE_DONE {stage} {time.strftime('%F %T')}", flush=True)


def own_tsvs(logs):
    """Every finished-looking t306_ TSV here: chunks and fills (not .part, not moved-aside .bad-*)."""
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
    """Each finished TSV's sha256 is recorded when this task first sees it finished; a later start that finds another
    sha256 stops (T306_TSV_CHANGED; Codex round 2). A TSV that changed on the Xeon before its import is not seen here
    (its first record is the import)."""
    d = data / DONE_SHA
    d.mkdir(parents=True, exist_ok=True)
    bad = []
    for t in tsvs:
        if not t106.complete(t):
            continue
        rec, h = d / (t.name + ".sha256"), sha_file(t)
        if rec.exists():
            if rec.read_text(encoding="utf-8").strip() != h:
                bad.append(t.name)
        else:
            tmp = rec.with_suffix(".tmp")
            tmp.write_text(h + "\n", encoding="utf-8")
            os.replace(tmp, rec)
    if bad:
        raise SystemExit(f"T306_TSV_CHANGED {len(bad)} finished TSVs differ from their first record, e.g. {bad[:1]}")


# ---------------------------------------------------------------- reading
def ladder_rows(tsvs):
    """A rung's rows: every chunk exactly its 26 games, each game valid (t279c.rows_of: a short chunk without an SPRT
    stop raises). An SPRT stop cannot come within 26 games (Codex round 1, computed for every result), so a short
    chunk is a fault: T306_LADDER_SHORT, no pick is written; move the chunk aside and play it again."""
    rows = []
    for t in tsvs:
        try:
            part = t279c.rows_of(t, LADDER_GAMES)
        except (ValueError, SystemExit) as e:             # "error" result (ValueError); fault games, short (T279C)
            raise SystemExit(f"T306_LADDER_FAULT {t.name}: {str(e)[:80]}") from None
        if len(part) != LADDER_GAMES:
            raise SystemExit(f"T306_LADDER_SHORT {t.name}: {len(part)} games of {LADDER_GAMES}")
        if error_games(part):
            raise SystemExit(f"T306_LADDER_FAULT {t.name}: {error_games(part)} error games")
        rows += part
    return rows


def error_games(rows):
    """Games that ended by a fault (an illegal move, an engine failure, an error): never counted, the chunk is a fault
    (reviewer-stats round 1): it is moved aside and played again (report §3)."""
    return sum(r["reason"].startswith(("illegal", "engine_fail", "error")) for r in rows)


def frame_stack_or_short(c, t):
    """A finished chunk's rows (without fills; short if SPRT-stopped); faults raise T306_FRAME_FAULT (Codex round 2:
    before the fills, so a fault never surfaces as a ValueError inside fills_needed)."""
    try:
        rows = t279c.rows_of(t, std_frame.CHUNK)
    except (ValueError, SystemExit) as e:
        raise SystemExit(f"T306_FRAME_FAULT {t.name}: {str(e)[:80]}") from None
    if error_games(rows):
        raise SystemExit(f"T306_FRAME_FAULT {t.name}: {error_games(rows)} error games")
    return rows


def frame_stack(c, t):
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        raise SystemExit(f"T306_FRAME_FAULT {t.name}: {str(e)[:80]}") from None
    if error_games(rows):
        raise SystemExit(f"T306_FRAME_FAULT {t.name}: {error_games(rows)} error games (with its fills)")
    return rows


def pick(rungs):
    """rungs: {nodes: {"score", "games", "errors"}} -> (nodes or None, flag or None)."""
    ok = [(n, v["score"]) for n, v in rungs.items() if v["errors"] == 0 and v["games"] == 8 * LADDER_GAMES]
    inband = [x for x in ok if BAND[0] <= x[1] <= BAND[1]]
    if not inband:
        return None, "OUT_OF_BAND"
    return min(inband, key=lambda x: (abs(x[1] - TARGET), x[0]))[0], None


def timing(tsvs):
    """Per game: the whole game's ms per ply, and the yardstick side's (base_) ms per move, summed over the chunks
    (columns plies, elapsed_ms, base_moves, base_avg_ms of yane-vs-yane-ex; no result is read here)."""
    plies = ms = moves = base_ms = games = cmoves = cand_ms = 0.0
    for t in tsvs:
        for line in t.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if len(f) == 21 and f[0].isdigit():
                games += 1
                plies += int(f[5])
                ms += float(f[6])
                moves += int(f[11])
                base_ms += int(f[11]) * float(f[14])
                cmoves += int(f[7])
                cand_ms += int(f[7]) * float(f[10])
    return dict(game_ms=ms / games, game_ms_per_ply=ms / plies, base_ms_per_move=base_ms / moves, plies_per_game=plies / games,
                cand_ms_per_move=cand_ms / cmoves)


T_NOW, S_TANUKI, BOOT, BOOT_SEED = 8.0, 0.567, 2000, 20261129   # report §5
WIDEN = 2.3646 / 1.96 * (8 / 7) ** 0.5    # ~1.29: t(7, 0.975) / z, x sqrt(8/7); 8 chunks are few (stats round 6 high)


def game_units(tsvs, normalise=True):
    """Per game, in file order: the game's time with its share of the chunk's per-game preparation (isready etc.),
    in units of the adopted eval's ms per move in the same chunk. The adopted eval plays 100k nodes in every chunk, so
    its ms per move measures the load the chunk ran under; dividing by it cancels the load (Codex round 3 high: the
    jobs' tail is lighter), and the chunk's closing elapsed_ms= (wall time of all its games) includes each game's
    isready, which the per-game elapsed_ms does not (Codex round 3 high). No result is read here."""
    out = []
    for t in tsvs:
        lines = t.read_text(encoding="utf-8").splitlines()
        games = [ln.split("\t") for ln in lines if len(ln.split("\t")) == 21 and ln.split("\t")[0].isdigit()]
        cand = [ln for ln in lines if ln.startswith("cand_moves=")]
        wall = [ln for ln in lines if ln.startswith("elapsed_ms=")]
        if len(cand) != 1 or len(wall) != 1 or not games:
            raise SystemExit(f"T306_LADDER_FAULT {t.name}: no closing time lines")
        try:                                          # a broken value names its TSV (Codex round 5 mid)
            c_ms = float(re.search(r"cand_avg_time_ms=([0-9.]+)", cand[0])[1])
            extra = (float(wall[0].split("=", 1)[1]) - sum(float(f[6]) for f in games)) / len(games)
        except (TypeError, ValueError):
            raise SystemExit(f"T306_LADDER_FAULT {t.name}: unreadable closing time lines") from None
        import math
        vals = [c_ms, float(wall[0].split("=", 1)[1]), *(float(f[6]) for f in games)]
        if not all(math.isfinite(v) for v in vals) or c_ms <= 0 or extra < 0:   # nan, 0, a wall below its games
            raise SystemExit(f"T306_LADDER_FAULT {t.name}: closing time lines out of range")   # (Codex round 6 mid)
        out += [(float(f[6]) + extra) / (c_ms if normalise else 1.0) for f in games]
    return out


def paired_gap(rows_a, rows_b):
    """Mean and SE over the 104 opening pairs of (a's pair score - b's pair score); a and b play the same openings and
    colours game by game (report §5: information only, it picks nothing)."""
    assert [r["opening_seed"] for r in rows_a] == [r["opening_seed"] for r in rows_b]
    d = [(rows_a[i]["score"] + rows_a[i + 1]["score"] - rows_b[i]["score"] - rows_b[i + 1]["score"]) / 2
         for i in range(0, len(rows_a), 2)]
    m = sum(d) / len(d)
    return dict(gap=m, se=(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5, pairs=len(d))


def equal_strength(per, ref):
    """COCO's budget where its score equals tanuki- 160k's, log-interpolated between the two adjacent rungs that bracket
    it (scores fall with nodes), and the game-time ratio there (load-normalised units, interpolated the same way); None
    if no pair brackets it (stats round 2: the time at equal strength, information only)."""
    import math
    ns = sorted(per)
    for a, b in zip(ns, ns[1:]):
        sa, sb = per[a]["score"], per[b]["score"]
        if sa >= ref["score"] >= sb and sa != sb:
            w = (sa - ref["score"]) / (sa - sb)
            n = math.exp(math.log(a) + w * (math.log(b) - math.log(a)))
            g = math.exp(math.log(per[a]["units"]) + w * (math.log(per[b]["units"]) - math.log(per[a]["units"])))
            return dict(nodes=round(n), game_ratio=g / ref["units"])
    return None


def boot(series, ref, pick_n):
    """95% intervals by resampling the 8 chunk indices (each 26 games = 13 openings x colours, the same openings in all
    seven rungs), the same draw for all seven rungs, BOOT draws with a fixed seed. A chunk is the unit because its games
    share the chunk's load and preparation time (Codex round 5 high: resampling single pairs misses that shared noise).
    series/ref: {"score": [...], "units": [...]} per game in chunk order. Returns intervals of r and T_new (pick_n
    given) and of the equal-strength point, the draws with no bracketing pair, and the visible flags of report §5: a
    gain is visible when at most 2.5% of the draws fail to show it (r >= 1; for the equal-strength point no bracket or
    a time ratio >= 1, counted together; Codex round 5 high)."""
    import random
    rnd = random.Random(BOOT_SEED)
    g = LADDER_GAMES
    nchunk = len(ref["score"]) // g
    pm = lambda xs, idx: sum(sum(xs[g * k:g * (k + 1)]) for k in idx) / (g * len(idx))  # noqa: E731
    import math
    full = list(range(nchunk))
    p_per = {n: dict(score=pm(v["score"], full), units=pm(v["units"], full)) for n, v in series.items()}
    p_ref = dict(score=pm(ref["score"], full), units=pm(ref["units"], full))
    p_r = p_per[pick_n]["units"] / p_ref["units"] if pick_n else None
    p_e = equal_strength(p_per, p_ref)
    # each draw's log distance from the point value, widened by WIDEN (stats round 6 high: a percentile bootstrap over 8
    # chunks is about 1/1.29 too narrow and would show a gain twice as often as the 2.5% the report states)
    wd = lambda v, pt: math.exp(math.log(pt) + WIDEN * (math.log(v) - math.log(pt))) if pt else v  # noqa: E731
    rs, ts, en, eg, none, r_fail, e_fail = [], [], [], [], 0, 0, 0
    for _ in range(BOOT):
        idx = [rnd.randrange(nchunk) for _ in range(nchunk)]
        per = {n: dict(score=pm(v["score"], idx), units=pm(v["units"], idx)) for n, v in series.items()}
        rf = dict(score=pm(ref["score"], idx), units=pm(ref["units"], idx))
        if pick_n:
            r = wd(per[pick_n]["units"] / rf["units"], p_r)
            rs.append(r)
            ts.append(T_NOW * (1 - S_TANUKI * (1 - r)))
            r_fail += r >= 1
        e = equal_strength(per, rf)
        if e is None:
            none += 1
            e_fail += 1
        else:
            ratio = wd(e["game_ratio"], p_e["game_ratio"] if p_e else None)
            en.append(wd(e["nodes"], p_e["nodes"] if p_e else None))
            eg.append(ratio)
            e_fail += ratio >= 1
    ci = lambda xs: [sorted(xs)[int(0.025 * len(xs))], sorted(xs)[int(0.975 * len(xs)) - 1]] if xs else None  # noqa: E731
    lim = 0.025 * BOOT
    return dict(r=ci(rs), t_new=ci(ts), es_nodes=ci(en), es_ratio=ci(eg), es_none=none, draws=BOOT,
                r_fail=r_fail if pick_n else None, es_fail=e_fail,
                r_visible=(r_fail <= lim) if pick_n else None, es_visible=e_fail <= lim)


def ladder_summary(logs):
    out, picks, flags = {}, {}, []
    ra, rn = LADDER_REF
    ref_tsvs = [ladder_name(logs, ra, rn, i, s) for i, s in enumerate(LADDER_SEEDS)]
    ref_rows = ladder_rows(ref_tsvs)
    ref_units = game_units(ref_tsvs)
    ref_wall = game_units(ref_tsvs, normalise=False)       # ms per game with its preparation (Codex round 4 high)
    assert len(ref_units) == len(ref_rows) == len(ref_wall)
    out[f"{ra}@{rn}"] = dict(score=sum(r["score"] for r in ref_rows) / len(ref_rows), games=len(ref_rows),
                             errors=error_games(ref_rows), units=sum(ref_units) / len(ref_units),
                             wall=sum(ref_wall) / len(ref_wall), **timing(ref_tsvs))
    series, series_wall = {}, {}
    for anchor, rungs in LADDER.items():
        per = {}
        for nodes in rungs:
            tsvs = [ladder_name(logs, anchor, nodes, i, s) for i, s in enumerate(LADDER_SEEDS)]
            rows = ladder_rows(tsvs)
            units = game_units(tsvs)
            wall = game_units(tsvs, normalise=False)
            assert len(units) == len(rows) == len(wall)
            series[nodes] = dict(score=[r["score"] for r in rows], units=units)
            series_wall[nodes] = dict(score=[r["score"] for r in rows], units=wall)
            per[nodes] = dict(score=sum(r["score"] for r in rows) / len(rows), games=len(rows), errors=error_games(rows),
                              units=sum(units) / len(units), wall=sum(wall) / len(wall), **timing(tsvs),
                              vs_ref=paired_gap(rows, ref_rows))
        n, flag = pick(per)
        out[anchor] = {str(k): v for k, v in per.items()}
        ref = out[f"{ra}@{rn}"]
        # two measures of the game time (report §5): wall = ms per game with its preparation, the rungs interleaved in
        # the queue; units = the same over the chunk's adopted-side ms per move (cancels load, but also any change in
        # the adopted side's own moves). A gain is read only when both show it.
        wall_per = {k: dict(v, units=v["wall"]) for k, v in per.items()}
        wall_ref = dict(ref, units=ref["wall"])
        out["equal_strength"] = dict(wall=equal_strength(wall_per, wall_ref),       # also when out of band
                                     units=equal_strength(per, ref))
        sc = [r["score"] for r in ref_rows]
        out["boot"] = dict(wall=boot(series_wall, dict(score=sc, units=ref_wall), n),
                           units=boot(series, dict(score=sc, units=ref_units), n))
        if n:
            r = per[n]["wall"] / ref["wall"]
            ru = per[n]["units"] / ref["units"]
            out["time_ratio"] = dict(r=r, t_new=T_NOW * (1 - S_TANUKI * (1 - r)),   # the report's formula, both measures
                                     r_units=ru, t_new_units=T_NOW * (1 - S_TANUKI * (1 - ru)),
                                     game=per[n]["game_ms"] / ref["game_ms"],
                                     per_ply=per[n]["game_ms_per_ply"] / ref["game_ms_per_ply"],
                                     side=per[n]["base_ms_per_move"] / ref["base_ms_per_move"],
                                     # the adopted eval plays 100k nodes in every chunk: its ms per move is the load
                                     side_load=(per[n]["base_ms_per_move"] / per[n]["cand_ms_per_move"]) /
                                     (ref["base_ms_per_move"] / ref["cand_ms_per_move"]))
        if flag:
            flags.append(f"{flag}_{anchor}")
        else:
            picks[anchor] = n
            if n >= NO_GAIN_AT:                       # recorded, but the frame does not start (report §1)
                flags.append(f"NO_GAIN_{anchor}")
    return out, picks, flags


def write_once(p, obj):
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if {k: old[k] for k in ("picks", "flags")} != {k: obj[k] for k in ("picks", "flags")}:
            raise SystemExit(f"T306_PICKS_DIFFER {p} holds other picks; it is never rewritten")
        return
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    rec = p.with_name(p.name + ".sha256")                 # the frame checks picks.json against it (Codex round 3)
    tmp = rec.with_suffix(".tmp")
    tmp.write_text(sha_file(p) + "\n", encoding="utf-8")
    os.replace(tmp, rec)


# ---------------------------------------------------------------- stages
def ladder():
    repo, data, logs, *_ = std_frame.paths()
    preflight()
    mode = check_code(repo, data, "ladder")
    chunks = ladder_chunks()
    print(f"T306_{mode} ladder finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "ladder")
    check_option_files(chunks)
    check_coco()                                     # the pinned files after the games too (Codex round 3 mid)
    check_done_sha(data, own_tsvs(logs))
    lad, picks, flags = ladder_summary(logs)        # every rung read and checked; nothing printed before the save
    write_once(data / PICKS, dict(at=time.strftime("%F %T"), ladder=lad, picks=picks, flags=flags))
    for anchor, per in lad["coco"].items():
        print(f"T306_LADDER coco@{anchor} score={per['score']:.3f} games={per['games']} errors={per['errors']} "
              f"game_ms={per['game_ms']:.0f} ms_per_ply={per['game_ms_per_ply']:.1f} side_ms={per['base_ms_per_move']:.1f} "
              f"vs_tanuki160k={per['vs_ref']['gap']:+.3f}+-{per['vs_ref']['se']:.3f}", flush=True)
    ref = lad[f"{LADDER_REF[0]}@{LADDER_REF[1]}"]
    print(f"T306_LADDER_REF {LADDER_REF[0]}@{LADDER_REF[1]} score={ref['score']:.3f} games={ref['games']} "
          f"errors={ref['errors']} game_ms={ref['game_ms']:.0f} ms_per_ply={ref['game_ms_per_ply']:.1f} side_ms={ref['base_ms_per_move']:.1f}", flush=True)
    print(f"T306_TIME_RATIO {lad.get('time_ratio')}", flush=True)
    print(f"T306_EQUAL_STRENGTH {lad.get('equal_strength')} boot={lad.get('boot')}", flush=True)
    print(f"T306_PICKS {picks} flags={flags}", flush=True)


def sealed_ok(data):
    """The monitor page hides t306_ TSVs (no per-set score shown while they are written; Codex round 1)."""
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        raise SystemExit(f"T306_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before the frame")


@contextlib.contextmanager
def sealed(path):
    """As t299_fill.sealed: everything written to fd 1 and 2 inside (prints, t250's lines, rsync, ssh) goes to `path`."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    s1, s2 = os.dup(1), os.dup(2)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(s1, 1)
        os.dup2(s2, 2)
        for x in (s1, s2, fd):
            os.close(x)


FAULT_WORDS = ("T306_FRAME_FAULT", "T306_TSV_CHANGED", "T306_CODE_CHANGED", "T306_FILL_LEFT", "T306_SHORT",
               "T306_MISSING", "T306_NOT_SEALED", "T306_XEON_EVAL", "T306_XEON_JOB_LEFT", "T306_XEON_UNREACHABLE",
               "T306_NOT_STARTED", "T306_NO_PICKS", "T306_COCO_FILES", "T306_OPTION_FILES", "T250_")


def faults():
    """Names of the frame's (and the ladder's) finished chunks that fail their checks (fault games, unreadable rows,
    rows that are not the chunk's games, a TSV that differs from its record), and nothing else: no score, no game
    count, no fill. For moving them aside (report §3) without opening the sealed output."""
    _repo, data, logs, *_ = std_frame.paths()
    bad = []
    for t in ladder_chunks():
        if t106.complete(t[1]):
            try:
                ladder_rows([t[1]])
                game_units([t[1]])                       # the closing time lines too (Codex round 4 mid)
            except SystemExit:
                bad.append(t[1].name)
    p = data / PICKS
    if p.exists() and not json.loads(p.read_text(encoding="utf-8"))["flags"]:
        for c, t in frame_chunks(json.loads(p.read_text(encoding="utf-8"))["picks"]):
            if t106.complete(t):
                try:
                    frame_stack_or_short(c, t)
                    t279c.stack(c, t)
                except (ValueError, SystemExit, RuntimeError):
                    bad.append(t.name)
    d = data / DONE_SHA
    for t in own_tsvs(logs):
        rec = d / (t.name + ".sha256")
        if rec.exists() and rec.read_text(encoding="utf-8").strip() != sha_file(t):
            bad.append(t.name)
    for n in sorted(set(bad)):
        print(f"T306_FAULT_CHUNK {n}", flush=True)
    print(f"T306_FAULTS {len(set(bad))}", flush=True)


def digest_lines(lines):
    """sha256 over sorted "name sha256" lines (no name is printed)."""
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def match():
    """§6 3: the t306_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256. Prints MATCH or
    DIFFER and the count of the 160 main chunks finished here only: no name, no fill count (reviewer-stats round 3)."""
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    here = [f"{t.name} {sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)       # none yet: rc 0, empty
    if r.returncode != 0:
        raise SystemExit(f"T306_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    p = data / PICKS
    picks = json.loads(p.read_text(encoding="utf-8"))["picks"] if p.exists() else None
    main = [t for _, t in ladder_chunks() + (frame_chunks(picks) if picks and set(picks) == set(LADDER) else [])]
    n = sum(t106.complete(t) for t in main)
    print(f"T306_MATCH {'MATCH' if digest_lines(here) == digest_lines(there) else 'DIFFER'} main_chunks={n}",
          flush=True)


def frame_sealed():
    """The queue job: frame() with all its output in logs/t306_frame_sealed.txt (opened with the results, §2), so the
    fill rounds' counts do not tell the queue log anything about the scores (Codex round 2). The queue log gets
    T306_FRAME_START, then T306_FRAME_DONE, or T306_FRAME_FAILED with the stop's first word only."""
    import traceback
    logs = std_frame.paths()[2]
    print(f"T306_FRAME_START {time.strftime('%F %T')}", flush=True)
    try:
        with sealed(logs / SEALED_OUT):
            try:
                frame()
            except BaseException as e:                 # noqa: BLE001
                traceback.print_exception(e)
                raise
    except BaseException as e:                         # noqa: BLE001
        word = str(e).split()[0] if str(e).split() else "?"
        word = word if word.startswith(FAULT_WORDS) else "?"
        raise SystemExit(f"T306_FRAME_FAILED {type(e).__name__} {word} (details in logs/{SEALED_OUT})") from None
    # frame() returns only when all 104 chunks stack to 100 games with 0 error games, so these numbers are fixed
    # (reviewer-stats round 3: the check after the run reads this line, not the sealed output)
    print(f"T306_FRAME_DONE {time.strftime('%F %T')} chunks={N_FRAME} games={100 * N_FRAME} errors=0", flush=True)


def frame():
    """The reference games, then up to FILL_ROUNDS rounds of fills for SPRT-stopped chunks (t279c's reviewed fill:
    the same openings and colours from the stopped game on), until every chunk stacks to its 100 games, checked game by
    game (Codex round 1: a short chunk is never accepted). Prints no score (the scores go to the results file only, sealed)."""
    repo, data, logs, *_ = std_frame.paths()
    p = data / PICKS
    if not p.exists():
        raise SystemExit("T306_NO_PICKS run the ladder first")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or set(got["picks"]) != set(LADDER):
        raise SystemExit(f"T306_NOT_STARTED {got['flags']}: the frame does not start; ask before going on")
    picks = got["picks"]
    rec = p.with_name(p.name + ".sha256")
    if not rec.exists() or rec.read_text(encoding="utf-8").strip() != sha_file(p):
        raise SystemExit("T306_PICKS_CHANGED picks.json is not the file the ladder wrote")
    sealed_ok(data)
    preflight(picks=picks)
    mode = check_code(repo, data, "frame")
    chunks = frame_chunks(picks)
    print(f"T306_{mode} frame finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "frame")
    check_option_files(chunks)
    check_coco()
    check_done_sha(data, own_tsvs(logs))
    for c, t in chunks:
        frame_stack_or_short(c, t)                    # a fault chunk stops as T306_FRAME_FAULT before any fill
    for r in range(1, FILL_ROUNDS + 1):
        fills = t279c.fills_needed(chunks)
        print(f"T306_FILL round {r} chunks={len(fills)}", flush=True)
        if not fills:
            break
        play(fills, f"frame_fill{r}")
        check_done_sha(data, own_tsvs(logs))
    else:
        if t279c.fills_needed(chunks):
            raise SystemExit(f"T306_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
    check_option_files(chunks)                       # after the last fill too (Codex round 2 mid)
    check_coco()
    stacked = {t.name: frame_stack(c, t) for c, t in chunks}
    if any(len(v) != std_frame.CHUNK for v in stacked.values()):
        raise SystemExit("T306_SHORT a chunk does not stack to its 100 games")
    res = dict(at=time.strftime("%F %T"), ref=REF, picks=picks, frame={})
    for label, sets in (("routine12", SETS), ("cf858", CONF)):
        rows = [r for c, t in set_chunks(sets, "coco", picks["coco"], *coco_anchor()) for r in stacked[t.name]]
        res["frame"][f"{label}/coco@{picks['coco']}"] = dict(score=sum(r["score"] for r in rows) / len(rows),
                                                            games=len(rows), errors=error_games(rows))
    (logs / RESULTS).write_text(json.dumps(res, indent=1), encoding="utf-8")
    # the scores stay in the results file, sealed until the next verdict that uses these sets is opened (report §2)
    print(f"T306_FRAME_DONE chunks={len(stacked)} games={sum(len(v) for v in stacked.values())} errors=0", flush=True)


def enqueue():
    """As t299.enqueue: a job pending or running is left alone, a done one with rc 0 too; a failed record is moved
    aside and the job queued again (Codex round 1: a resume after a fault must be possible)."""
    data = std_frame.paths()[1]
    q = data / "work/queue/xeon"
    for stage, name in JOBS.items():
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T306_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T306_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T306_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T306: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {stage}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T306_ENQUEUED {job}", flush=True)


def selftest():
    lad = ladder_chunks()
    assert len(lad) == N_LADDER and len({t.name for _, t in lad}) == N_LADDER
    picks = {"coco": 112_000}
    fr = frame_chunks(picks)
    assert len(fr) == N_FRAME and len({t.name for _, t in fr} | {t.name for _, t in lad}) == N_LADDER + N_FRAME
    assert all(t.name.startswith(PREFIX) for _, t in lad + fr) and all("_coco" in t.name for _, t in fr)
    assert sum("_coco" in t.name for _, t in lad) == 48 and sum("_tanuki160000_" in t.name for _, t in lad) == 8
    assert [("_tanuki160000_" in t.name) for _, t in lad][6::7] == [True] * 8   # the rungs alternate chunk by chunk
    assert sum("_cf858_" in t.name for _, t in fr) == 8 and all("coco112000" in t.name for _, t in fr)
    yane, coco = coco_anchor()
    assert all(c[c.index("--b-bin") + 1] == yane and "--b-opt" not in c for c, _ in lad + fr)
    assert all(c[c.index("--b-eval") + 1] == (coco if "_coco" in t.name else std_frame.paths()[5]["tanuki"][1])
               for c, t in lad + fr)
    # the builder makes Task 302's own tanuki chunks, command and name (prefix t302_), exactly
    anchors = std_frame.paths()[5]
    t302_tanuki = [x for x in t302.frame_chunks({"tanuki": 160_000, "aoba": 56_000, "micro": 44_000})
                   if "_tanuki160000_" in x[1].name]
    mine = set_chunks(SETS, "tanuki", 160_000, *anchors["tanuki"], prefix="t302_") + \
        set_chunks(CONF, "tanuki", 160_000, *anchors["tanuki"], prefix="t302_")
    assert [([str(x) for x in c], t) for c, t in mine] == [([str(x) for x in c], t) for c, t in t302_tanuki]
    assert SETS == std_frame.NEXT_REF_TASK302["sets"] and CONF == std_frame.NEXT_REF_TASK302["confirm"]
    rungs = LADDER["coco"]
    assert len(rungs) == 6 and all(1.35 < b / a < 1.48 for a, b in zip(rungs, rungs[1:]))
    assert len(set(all_seeds())) == len(all_seeds()) == 8 + 13 * 8
    assert not set(LADDER_SEEDS) & set(t302.LADDER_SEEDS)
    used = {u for d in t299c.declared_sets() for ss in d.values() for u in ss} | set(t299c.SETS["cf844"])
    assert not set(all_seeds()) & used and 20845000 not in all_seeds()
    assert all(20858750 <= s and s + 13 <= 20859000 for s in LADDER_SEEDS)
    r = lambda s, g=208, e=0: dict(score=s, games=g, errors=e)  # noqa: E731
    assert pick({1: r(0.80), 2: r(0.70), 3: r(0.62), 4: r(0.50)}) == (3, None)
    assert pick({1: r(0.80), 2: r(0.70), 3: r(0.60)}) == (2, None)          # tie 0.05 / 0.05 -> smaller budget
    assert pick({1: r(0.80), 2: r(0.66, e=1), 3: r(0.58)}) == (3, None)     # an error game drops the rung
    assert pick({1: r(0.80), 2: r(0.66, g=180), 3: r(0.45)}) == (None, "OUT_OF_BAND")
    assert pick({1: r(0.90), 2: r(0.76), 3: r(0.54)}) == (None, "OUT_OF_BAND")
    assert pick({1: r(0.55), 2: r(0.75)}) == (1, None)                       # both ends are inside the band
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:                                              # a TSV whose openings overlap the ladder by range
            fresh_check(d, ["t999_x_seed20858740_n30.tsv"])
            raise AssertionError("an overlapping range passed fresh_check")
        except SystemExit as e:
            assert "played before" in str(e)
        # Task 302's reference chunks and a verdict's chunks on cf846 .. cf858 play the frame's openings on purpose
        fresh_check(d, ["t302_cf846_x_tanuki160000_c00_seed20846000_n100.tsv", "t307_cf858_x_seed20858700_n100.tsv",
                        "t999_x_seed20858730_n40.tsv", "t306_ladder_x_seed20858750_n26.tsv"])   # ends at 20858750
        for bad in ("t999_x_seed20858730_n41.tsv", "t999_x_seed20858850_n10.tsv.part", "t302_x_seed20858800_n2.tsv"):
            try:                                          # odd counts round up; .part counts; any other prefix
                fresh_check(d, [bad])
                raise AssertionError(f"{bad} passed fresh_check")
            except SystemExit as e:
                assert "played before" in str(e), e
        t = d / "t306_ladder_x_coco40000_c00_seed20858750_n26.tsv"
        t279c.fake_tsv(t, 20858750, LADDER_GAMES)
        assert len(ladder_rows([t])) == LADDER_GAMES
        for bad, word in (("resign", "engine_fail"), ("win\tresign", "error\tresign")):
            t.write_text(t.read_text(encoding="utf-8").replace(bad, word, 1), encoding="utf-8")
            try:
                ladder_rows([t])
                raise AssertionError("a fault game passed ladder_rows")
            except SystemExit as e:
                assert "T306_LADDER_FAULT" in str(e), e
            t279c.fake_tsv(t, 20858750, LADDER_GAMES)
        t279c.fake_tsv(t, 20858750, LADDER_GAMES, stop_at=20)
        try:
            ladder_rows([t])
            raise AssertionError("a short ladder chunk passed")
        except SystemExit as e:
            assert "T306_LADDER_" in str(e), e
        data = d / "data"
        t279c.fake_tsv(t, 20858750, LADDER_GAMES)
        check_done_sha(data, [t])
        check_done_sha(data, [t])
        t.write_text(t.read_text(encoding="utf-8").replace("\twin\t", "\tloss\t", 1), encoding="utf-8")
        try:
            check_done_sha(data, [t])
            raise AssertionError("a changed finished TSV passed")
        except SystemExit as e:
            assert "T306_TSV_CHANGED" in str(e), e
        f = d / "t306_cf846_x_coco112000_c00_seed20846000_n100_fill020.tsv"
        t279c.fake_tsv(f, 20846000, 80, k0=20)
        assert f in own_tsvs(d)
        check_done_sha(data, [f])
        f.write_text(f.read_text(encoding="utf-8").replace("\twin\t", "\tloss\t", 1), encoding="utf-8")
        try:
            check_done_sha(data, [f])
            raise AssertionError("a changed fill passed")
        except SystemExit as e:
            assert "T306_TSV_CHANGED" in str(e), e
    # an engine_options.txt next to a binary (the engines' working directory) stops the run (Codex round 1 mid)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for x in ("a", "b", "ea", "eb"):
            (d / x).mkdir()
        cmd = ["yane-vs-yane-ex", "--a-bin", d / "a/eng", "--a-eval", d / "ea", "--b-bin", d / "b/eng", "--b-eval", d / "eb"]
        check_option_files([(cmd, None)], xeon=False)
        (d / "b/engine_options.txt").write_text("FV_SCALE 16\n", encoding="utf-8")
        try:
            check_option_files([(cmd, None)], xeon=False)
            raise AssertionError("an engine_options.txt passed")
        except SystemExit as e:
            assert "T306_OPTION_FILES" in str(e), e
    # the parallel count enters play() only (11/29): the chunk lists never read it
    import inspect
    assert PARALLEL == 19 and "PARALLEL" not in inspect.getsource(ladder_chunks) + inspect.getsource(set_chunks) + \
        inspect.getsource(frame_chunks) and "PARALLEL, f\"{TAG}_{stage}\"" in inspect.getsource(play) and \
        "xeon_frame.PARALLEL" not in inspect.getsource(play)
    # no_job_left knows the Task 305 jobs that share the queue (code view round 7 mid): a finished task305_ job left on
    # the Xeon must not stop this task
    import types
    sent = []
    fx = types.SimpleNamespace(REMOTE="/r", ssh=lambda cmd, **k: sent.append(cmd) or types.SimpleNamespace(returncode=0, stdout=""))
    fg = types.SimpleNamespace(t250=types.SimpleNamespace(RUNNING_SH="cat {job}/R"))
    no_job_left(fx, fg)
    assert "*/task305_*" in sent[0] and "*/task306_*" in sent[0] and "*/task302_*" in sent[0]
    # a missing COCO file is T306_COCO_FILES, not an unreadable-file error (Codex round 5 mid)
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        std_frame.paths = lambda: (real_paths()[0], Path(d), *real_paths()[2:])
        (Path(d) / COCO_DIR).mkdir(parents=True)
        (Path(d) / COCO_DIR / "eval_options.txt").write_bytes(b"\xff\xfe")   # not UTF-8
        try:
            check_coco(xeon=False)
            raise AssertionError("missing COCO files passed")
        except SystemExit as e:
            assert "T306_COCO_FILES" in str(e), e
        finally:
            std_frame.paths = real_paths
    # the no-gain flag: a pick at 160k or more is recorded and stops the frame
    r = lambda s, g=208, e=0: dict(score=s, games=g, errors=e)  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        real, real_t, real_u = ladder_rows, timing, game_units
        try:
            for scores, want in (((0.6, 0.9, 0.85, 0.80, 0.70, 0.64, 0.5), ({"coco": 160_000}, ["NO_GAIN_coco"])),
                                 ((0.6, 0.9, 0.80, 0.66, 0.6, 0.5, 0.4), ({"coco": 80_000}, [])),
                                 ((0.6, 0.9, 0.9, 0.9, 0.9, 0.8, 0.77), ({}, ["OUT_OF_BAND_coco"]))):
                it = iter(scores)
                globals()["ladder_rows"] = lambda _t, it=it: (lambda v: [dict(score=v, reason="resign",
                                                                             opening_seed=str(g // 2))
                                                                        for g in range(208)])(next(it))
                globals()["timing"] = lambda tsvs: dict(game_ms=2e4 if "coco" in tsvs[0].name else 2.5e4, cand_ms_per_move=200.0,
                                                        game_ms_per_ply=200.0 if "coco" in tsvs[0].name else 200.0,
                                                        base_ms_per_move=100.0 if "coco" in tsvs[0].name else 150.0)
                globals()["game_units"] = lambda tsvs, normalise=True: [(90.0 if normalise else 9e3) if "coco" in tsvs[0].name
                                                                        else (120.0 if normalise else 1e4)] * 208
                lad, got, flags = ladder_summary(Path(d))
                assert (got, flags) == want, (got, flags)
                if got:
                    assert lad["time_ratio"] == dict(r=0.9, t_new=T_NOW * (1 - S_TANUKI * 0.1), r_units=0.75,
                                                     t_new_units=T_NOW * (1 - S_TANUKI * 0.25), game=0.8, per_ply=1.0,
                                                     side=100 / 150, side_load=100 / 150), lad["time_ratio"]
                    assert lad["boot"]["units"]["r"] == [0.75, 0.75] and lad["boot"]["wall"]["r"] == [0.9, 0.9]
                    assert abs(lad["coco"][str(got["coco"])]["vs_ref"]["gap"] - (0.66 - 0.6 if got["coco"] == 80_000
                                                                              else 0.64 - 0.6)) < 1e-9
                else:
                    assert "time_ratio" not in lad and lad["boot"]["wall"]["r"] is None
                assert "equal_strength" in lad and "boot" in lad
        finally:
            globals()["ladder_rows"], globals()["timing"], globals()["game_units"] = real, real_t, real_u
    import math
    e = equal_strength({40_000: dict(score=0.8, units=1e4), 80_000: dict(score=0.6, units=2e4)},
                       dict(score=0.7, units=4e4))
    assert e["nodes"] == round(math.sqrt(40_000 * 80_000)) and abs(e["game_ratio"] - math.sqrt(2e8) / 4e4) < 1e-9
    assert equal_strength({40_000: dict(score=0.6, units=1.0)}, dict(score=0.7, units=1.0)) is None
    # boot: a noisy made-up ladder gives intervals that contain the point values, and counts draws with no bracket
    import random
    rnd = random.Random(1)
    ser = {n: dict(score=[float(rnd.random() < p) for _ in range(208)], units=[u * (0.9 + 0.2 * rnd.random()) for _ in range(208)])
           for n, p, u in ((40_000, 0.8, 80.0), (80_000, 0.6, 100.0), (160_000, 0.4, 130.0))}
    rf = dict(score=[float(rnd.random() < 0.62) for _ in range(208)], units=[130.0 * (0.9 + 0.2 * rnd.random()) for _ in range(208)])
    b = boot(ser, rf, 80_000)
    pt = (sum(ser[80_000]["units"]) / 208) / (sum(rf["units"]) / 208)
    assert b["r"][0] < pt < b["r"][1] and b["t_new"][0] < b["t_new"][1] and b["draws"] == BOOT
    assert b["es_none"] + (0 if b["es_nodes"] is None else 1) >= 1 and b["es_fail"] >= b["es_none"]
    assert b["r_visible"] == (b["r_fail"] <= 0.025 * BOOT) and isinstance(b["es_visible"], bool)
    # the fail count adds no-bracket draws and ratio >= 1 draws; visible at exactly 50, not at 51 (Codex round 6 low)
    lim = 0.025 * BOOT
    assert (50 <= lim) and not (51 <= lim)
    # widening: a fixed 8-chunk input visible by the plain percentile but not once widened (stats round 6 high)
    lo8 = [0.93, 0.97, 1.0, 0.95, 0.99, 0.94, 0.98, 1.02]
    sw = {80_000: dict(score=[0.6] * 208, units=[90.0 * lo8[i // 26] for i in range(208)])}
    swr = dict(score=[0.6] * 208, units=[90.0 * 0.9725 / 0.975] * 208)        # point r = 0.975
    bw = boot(sw, swr, 80_000)
    real_w = WIDEN
    try:
        globals()["WIDEN"] = 1.0
        bn = boot(sw, swr, 80_000)
    finally:
        globals()["WIDEN"] = real_w
    assert bn["r_visible"] and not bw["r_visible"], (bn["r_fail"], bw["r_fail"])
    # chunk-level shared noise: the 8 chunks carry a common load factor; resampling chunks widens r's interval
    lo = [1.0 + 0.3 * (k % 2) for k in range(8)]
    sh = {80_000: dict(score=[0.6] * 208, units=[90.0 * lo[i // 26] for i in range(208)])}
    shr = dict(score=[0.6] * 208, units=[100.0 * lo[(i // 26 + 1) % 8] for i in range(208)])
    bs = boot(sh, shr, 80_000)
    assert bs["r"][1] - bs["r"][0] > 0.1, bs["r"]
    # game_units: the closing elapsed_ms (games + preparation) over the chunk's adopted-side ms per move
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "u.tsv"
        g = lambda k, ms: "\t".join([str(k), "black", "1", "win", "resign", "100", str(ms)] + ["0"] * 13 + ["op"])  # noqa: E731
        t.write_text("h\nh\nh\ngame\n" + g(1, 1000.0) + "\n" + g(2, 3000.0) + "\ncand_moves=100 cand_avg_time_ms=20.0\n"
                     "elapsed_ms=5000.0\nstatus=ok\n", encoding="utf-8")
        assert game_units([t]) == [(1000 + 500) / 20, (3000 + 500) / 20]
        t.write_text(t.read_text(encoding="utf-8").replace("elapsed_ms=5000.0\n", ""), encoding="utf-8")
        try:
            game_units([t])
            raise AssertionError("a chunk without its closing time passed")
        except SystemExit as e:
            assert "T306_LADDER_FAULT" in str(e), e
        for bad in ("elapsed_ms=nan\n", "elapsed_ms=1.0\n"):         # nan; a wall below its games
            t.write_text(t.read_text(encoding="utf-8").replace("status=ok", bad + "status=ok"), encoding="utf-8")
            try:
                game_units([t])
                raise AssertionError(f"{bad!r} passed")
            except SystemExit as e:
                assert "T306_LADDER_FAULT" in str(e), e
            t.write_text(t.read_text(encoding="utf-8").replace(bad, ""), encoding="utf-8")
        t.write_text(t.read_text(encoding="utf-8").replace("status=ok", "elapsed_ms=5000.0\nstatus=ok").replace(
            "cand_avg_time_ms=20.0", "cand_avg_time_ms=0.0"), encoding="utf-8")
        try:
            game_units([t])
            raise AssertionError("a zero adopted-side time passed")
        except SystemExit as e:
            assert "T306_LADDER_FAULT" in str(e), e
    # timing reads the columns of a real record's line (Task 302's ladder header and first game, column for column)
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "x.tsv"
        t.write_text("h\nh\nh\ngame\n" + "\t".join(["1", "black", "1", "loss", "no_legal_moves", "116", "28055.4", "55",
                     "14.20", "93023.13", "223.33", "55", "14.87", "146803.73", "286.70", "0", "0", "1", "-0.036",
                     "continue", "7i7h"]) + "\nstatus=ok\n", encoding="utf-8")
        tm = timing([t])
        assert abs(tm["cand_ms_per_move"] - 223.33) < 1e-9 and abs(tm["game_ms"] - 28055.4) < 1e-9 and abs(tm["game_ms_per_ply"] - 28055.4 / 116) < 1e-9 and abs(tm["base_ms_per_move"] - 286.70) < 1e-9
    selftest_sealed()
    print("T306_SELFTEST ok", flush=True)


def selftest_sealed():
    """frame_sealed: frame()'s prints, stderr and a child's output go to the sealed file; the queue log gets only START
    and the fixed DONE line, or FAILED <type> <first word> (reviewer-stats round 3, low 1)."""
    import io
    import tempfile
    global frame
    real_frame, real_paths = frame, std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        out = d / "queue.log"

        def run(fake):
            global frame
            frame = fake
            fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            s1 = os.dup(1)
            os.dup2(fd, 1)
            try:
                try:
                    frame_sealed()
                    rc = 0
                except SystemExit as e:
                    print(e, flush=True)
                    rc = 1
            finally:
                sys.stdout.flush()
                os.dup2(s1, 1)
                os.close(s1)
                os.close(fd)
            return rc, out.read_text(encoding="utf-8")

        def ok():
            print("T306_FILL round 1 chunks=1 t306_cf846_x_n100_fill092.tsv", flush=True)
            print("score=0.640", file=sys.stderr, flush=True)
            subprocess.run(["echo", "child t306_cf846_fill"], check=True)

        def bad():
            print("T306_FILL round 1 chunks=2", flush=True)
            raise SystemExit("T306_FRAME_FAULT t306_cf846_x.tsv: 1 error games")

        std_frame.paths = lambda: (real_paths()[0], d, d, *real_paths()[3:])
        try:
            rc, text = run(ok)
            assert rc == 0 and "fill" not in text.lower() and "score" not in text and f"chunks={N_FRAME} games={100 * N_FRAME}" in text, text
            rc, text = run(bad)
            assert rc == 1 and "T306_FRAME_FAILED SystemExit T306_FRAME_FAULT" in text and "cf846" not in text, text
            sealed_text = (d / SEALED_OUT).read_text(encoding="utf-8")
            assert "fill092" in sealed_text and "score=0.640" in sealed_text and "child" in sealed_text
        finally:
            frame, std_frame.paths = real_frame, real_paths


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        p = std_frame.paths()[1] / PICKS
        preflight(xeon="--local" not in sys.argv,
                  picks=(lambda g: None if g["flags"] else g["picks"])(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None)
    elif cmd == "frame":
        frame_sealed()
    elif cmd in ("ladder", "enqueue", "selftest", "faults", "match"):
        globals()[cmd]()
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
