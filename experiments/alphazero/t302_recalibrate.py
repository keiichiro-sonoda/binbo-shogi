#!/usr/bin/env python3
"""Task 302: recalibrate the three yardsticks for the adopted eval task299_fin_dl15b-k175-x8-e8-fx
(docs/evaluation_protocol.md 7; reports/task302_recalibrate.md).

The adopted eval scores ~0.89-0.91 against tanuki 56k / aoba 20k / micro 22k (Task 299's verdict and confirmation),
past the 0.8 rule. Same rule as Tasks 108 / 127 / 186 / 203: the adopted eval @100,000 nodes, the yardsticks on a node
ladder, the rung closest to 0.65 inside 0.55 .. 0.75 is the new yardstick, then the adopted eval plays its new
reference games there. The frame is Task 279's (the Xeon, the wide AVX2 build t257.ENGINE, 100k nodes, default hash,
--isready-each-game 1), the one every verdict since 11/19 used.

  ladder  per yardstick six rungs a factor sqrt(2) apart above the present budget (x1.41 .. x8, rounded), 208 games per
          rung = 8 chunks x 26 games, chunk seeds 20859800 + 13i (no cf set covers them), the same 104 openings on every rung.
          Pick per yardstick, among rungs with 0 error games and all 208 games (a short chunk is a fault):
          inside 0.55 <= score <= 0.75, the closest to 0.65, the smaller budget on a tie. None inside: the flag
          OUT_OF_BAND_<name> and the frame stage does not start (the maintainer decides). The picks are written once
          (work/task302/picks.json) and never changed by a later run.
  frame   the adopted eval on twelve sets nobody has played, cf846 .. cf857 (spaced_set(20846000) ..), against the
          picked tanuki and aoba (192 chunks x 100 games), and on cf858 against the picked tanuki, aoba and micro
          (24 chunks). cf845 is left alone (Task 299's confirmation names it as its replay set).
          These are the adopted eval's reference games under the new yardstick; a later verdict may use the twelve
          sets as its own (its candidate plays them; the adopted eval's games are not played again).

Resuming: every job may be started again after a stop or a fault. Finished
chunks are kept (t250.pre_import fetches the Xeon's finished ones, a .part is played again from its start); the run goes
on only when the code files and the binbo-shogi binary have the fingerprints of the first start (work/task302/code.json,
written once) and the frame files pass their pins (t257.check_frame / check_frame_xeon, t283_confirm.check_micro, the
adopted eval's export stamp here and on the Xeon); otherwise T302_CODE_CHANGED. Each start prints T302_FIRST or
T302_RESUME and the count of finished chunks only.

    python t302_recalibrate.py preflight [--local]   names, counts, fresh seeds, pins (no games)
    python t302_recalibrate.py ladder               the ladder on the Xeon, then the picks (a queue job)
    python t302_recalibrate.py frame                the reference games at the picks on the Xeon (a queue job)
    python t302_recalibrate.py enqueue              the two queue jobs (480 ladder, 481 frame)
    python t302_recalibrate.py faults               names of finished chunks that fail their checks (nothing else)
    python t302_recalibrate.py match                §6 3: MATCH / DIFFER of all t302_ TSVs here and on the Xeon
    python t302_recalibrate.py selftest             names, counts, seeds, the pick rule on made-up numbers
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
import t283_confirm as t283c  # noqa: E402  (micro's pins; never modified)
import t299_dl_full as t299  # noqa: E402  (the adopted eval's name and export stamp; never modified)
import t299_confirm as t299c  # noqa: E402  (the declared sets up to cf844; never modified)

TAG = "task302"
PREFIX = "t302_"
WORK = "work/task302"
REF = t299.FIN                                             # task299_fin_dl15b-k175-x8-e8-fx, the adopted eval
OLD = {"tanuki": 56_000, "aoba": 20_000, "micro": 22_000}   # Task 203b (std_frame until this task switches it)
LADDER = {"tanuki": (80_000, 112_000, 160_000, 224_000, 320_000, 448_000),
          "aoba": (28_000, 40_000, 56_000, 80_000, 112_000, 160_000),
          "micro": (31_000, 44_000, 62_000, 88_000, 124_000, 176_000)}
# 8 chunks of 13 openings, 13 seeds apart, in 20859800 .. 20859903: a cf set k uses 20,000,000 + 1000k + [0, 750), so
# no cf number ever covers these (reviewer-stats round 2: spaced_set(20870000) was cf870's first seeds)
LADDER_SEEDS, LADDER_GAMES = tuple(20859800 + 13 * i for i in range(8)), 26
TARGET, BAND = 0.65, (0.55, 0.75)
SETS = {f"cf{k}": std_frame.spaced_set(20_000_000 + 1000 * k) for k in range(846, 858)}   # cf846 .. cf857
CONF = {"cf858": std_frame.spaced_set(20858000)}
PICKS = f"{WORK}/picks.json"
CODE = f"{WORK}/code.json"
RESULTS = "task302_results.json"
JOBS = dict(ladder="480_t302_ladder.sh", frame="481_t302_frame.sh")
SCRIPT = os.path.realpath(__file__)
STARTS = f"{WORK}/starts.tsv"                              # one line per start: time, stage, FIRST / RESUME
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
SEALED_PREFIXES = "work/monitor/sealed_prefixes.txt"       # the monitor page hides TSVs with these prefixes
SEALED_OUT = "t302_frame_sealed.txt"                       # logs/: the frame stage's full output (not a .log)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished TSV, written when first seen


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
    _repo, data, logs, _b, _y, anchors = std_frame.paths()
    out = []
    for anchor, rungs in LADDER.items():
        bin_b, eval_b = anchors[anchor]
        for nodes in rungs:
            for i, s in enumerate(LADDER_SEEDS):
                out.append((["yane-vs-yane-ex", "--a-bin", data / t257.ENGINE, "--a-eval", data / "eval_dirs" / REF,
                             "--a-nodes", std_frame.NODES, "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes,
                             "--seed", s, "--games", LADDER_GAMES, "--opening-plies", "6", "--max-plies", "320",
                             "--isready-each-game", "1"], ladder_name(logs, anchor, nodes, i, s)))
    return out


def frame_chunks(picks):
    data = std_frame.paths()[1]
    routine = {k: picks[k] for k in ("tanuki", "aoba")}
    out = []
    for sets, which in ((SETS, routine), (CONF, {**routine, "micro": picks["micro"]})):
        out += [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
                for c, t in w.chunk_list(REF, 1, sets=sets, which=which, prefix_tag="", engine=data / t257.ENGINE)]
    return out


def all_seeds():
    return [*LADDER_SEEDS, *(s for d in (SETS, CONF) for ss in d.values() for s in ss)]


def fresh_check(logs, remote_names=()):
    """No chunk of this task overlaps another of its chunks, a set declared by Tasks 247-299 (cf844 too), cf845, or the
    openings of any TSV here or on the Xeon but this task's (a chunk with seed s and n games draws s .. s + n/2 - 1).
    As t299_confirm.fresh_check (ranges, not seeds; Codex round 1)."""
    mine = sorted([(s, s + LADDER_GAMES // 2) for s in LADDER_SEEDS] +
                  [(s, s + std_frame.CHUNK // 2) for d in (SETS, CONF) for ss in d.values() for s in ss])
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T302: this task's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    declared = [u for d in t299c.declared_sets() for ss in d.values() for u in ss] + list(t299c.SETS["cf844"]) + \
        list(std_frame.spaced_set(20845000))
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in declared):
        raise SystemExit("T302: a chunk of this task overlaps a declared set (or cf845)")
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv", name)       # .tsv, .tsv.part, .tsv.bad-... (Codex round 2)
        if m and not name.startswith(PREFIX) and overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T302: this task's openings were played before: {other[:3]}")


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
    files = [data / t257.ENGINE, logs / "task252_models.json"]           # the yardsticks' expected sha256 (Codex r2)
    for a in ("tanuki", "aoba"):
        files += [anchors[a][0], anchors[a][1] / "nn.bin"]
    files += [data / f for f in t283c.MICRO_SHA]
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
            raise SystemExit("T302_CODE_CHANGED no first-start record; the ladder job writes it")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": time.strftime("%F %T"), "files": now}, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    old = json.loads(p.read_text(encoding="utf-8"))["files"]
    bad = [k for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]
    if bad:
        raise SystemExit(f"T302_CODE_CHANGED {bad}")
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
    if len(lad) != 144 or (picks and len(fr) != 216) or len(set(names)) != len(names):
        raise SystemExit("T302: chunk names are not 144 (+216) unique names")
    for c, t in lad + fr:
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                not t.name.startswith(PREFIX):
            raise SystemExit(f"T302: {t.name} is not Task 279's frame")
    t257.check_frame()
    t283c.check_micro(xeon)
    if t242.sha256(data / "eval_dirs" / REF / "nn.bin") != stamped_sha(data):
        raise SystemExit(f"T302: eval_dirs/{REF}/nn.bin is not Task 299's export")
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T302_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = sum(t106.complete(t) for _, t in lad), sum(t106.complete(t) for _, t in fr)
    print(f"T302_PREFLIGHT ok ladder={done[0]}/{len(lad)} frame={done[1]}/{len(fr)} xeon_checked={xeon}", flush=True)


# ---------------------------------------------------------------- the Xeon (t299.play's pattern)
def no_job_left(xeon_frame, g):
    """t299's patterns with task302_ added."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*|*/task283_*|*/task285_*|*/task287_*|*/task294_*|"
                        f"*/task299_*|*/task302_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T302_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def check_xeon_eval(xeon_frame, data):
    want = stamped_sha(data)
    r = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/eval_dirs/{REF}/nn.bin", check=False, capture=True)
    got = r.stdout.split()[0] if r.returncode == 0 and r.stdout.split() else None
    if got != want:
        raise RuntimeError(f"T302_XEON_EVAL the Xeon's nn.bin is {str(got)[:12]} (rc={r.returncode}), "
                           f"the export's stamp is {want[:12]}; no game played")
    print(f"T302_XEON_EVAL ok {want[:12]}", flush=True)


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
                raise RuntimeError(f"T302_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
            seen.append(REF)
            check_xeon_eval(xeon_frame, data)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    todo = not all(t106.complete(t) for _, t in chunks)
    subprocess.run = run
    try:
        g.t250.remote_run(xeon_frame, REF, chunks, xeon_frame.PARALLEL, f"{TAG}_{stage}")
    finally:
        subprocess.run = real
    if todo and seen != [REF]:
        raise SystemExit(f"T302_XEON_EVAL games were sent without the eval check ({seen})")
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T302_MISSING {stage}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T302_STAGE_DONE {stage} {time.strftime('%F %T')}", flush=True)


def own_tsvs(logs):
    """Every finished-looking t302_ TSV here: chunks and fills (not .part, not moved-aside .bad-*)."""
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
    """Each finished TSV's sha256 is recorded when this task first sees it finished; a later start that finds another
    sha256 stops (T302_TSV_CHANGED; Codex round 2). A TSV that changed on the Xeon before its import is not seen here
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
        raise SystemExit(f"T302_TSV_CHANGED {len(bad)} finished TSVs differ from their first record, e.g. {bad[:1]}")


# ---------------------------------------------------------------- reading
def ladder_rows(tsvs):
    """A rung's rows: every chunk exactly its 26 games, each game valid (t279c.rows_of: a short chunk without an SPRT
    stop raises). An SPRT stop cannot come within 26 games (Codex round 1, computed for every result), so a short
    chunk is a fault: T302_LADDER_SHORT, no pick is written; move the chunk aside and play it again."""
    rows = []
    for t in tsvs:
        try:
            part = t279c.rows_of(t, LADDER_GAMES)
        except (ValueError, SystemExit) as e:             # "error" result (ValueError); fault games, short (T279C)
            raise SystemExit(f"T302_LADDER_FAULT {t.name}: {str(e)[:80]}") from None
        if len(part) != LADDER_GAMES:
            raise SystemExit(f"T302_LADDER_SHORT {t.name}: {len(part)} games of {LADDER_GAMES}")
        if error_games(part):
            raise SystemExit(f"T302_LADDER_FAULT {t.name}: {error_games(part)} error games")
        rows += part
    return rows


def error_games(rows):
    """Games that ended by a fault (an illegal move, an engine failure, an error): never counted, the chunk is a fault
    (reviewer-stats round 1): it is moved aside and played again (report §3)."""
    return sum(r["reason"].startswith(("illegal", "engine_fail", "error")) for r in rows)


def frame_stack_or_short(c, t):
    """A finished chunk's rows (without fills; short if SPRT-stopped); faults raise T302_FRAME_FAULT (Codex round 2:
    before the fills, so a fault never surfaces as a ValueError inside fills_needed)."""
    try:
        rows = t279c.rows_of(t, std_frame.CHUNK)
    except (ValueError, SystemExit) as e:
        raise SystemExit(f"T302_FRAME_FAULT {t.name}: {str(e)[:80]}") from None
    if error_games(rows):
        raise SystemExit(f"T302_FRAME_FAULT {t.name}: {error_games(rows)} error games")
    return rows


def frame_stack(c, t):
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        raise SystemExit(f"T302_FRAME_FAULT {t.name}: {str(e)[:80]}") from None
    if error_games(rows):
        raise SystemExit(f"T302_FRAME_FAULT {t.name}: {error_games(rows)} error games (with its fills)")
    return rows


def pick(rungs):
    """rungs: {nodes: {"score", "games", "errors"}} -> (nodes or None, flag or None)."""
    ok = [(n, v["score"]) for n, v in rungs.items() if v["errors"] == 0 and v["games"] == 8 * LADDER_GAMES]
    inband = [x for x in ok if BAND[0] <= x[1] <= BAND[1]]
    if not inband:
        return None, "OUT_OF_BAND"
    return min(inband, key=lambda x: (abs(x[1] - TARGET), x[0]))[0], None


def ladder_summary(logs):
    out, picks, flags = {}, {}, []
    for anchor, rungs in LADDER.items():
        per = {}
        for nodes in rungs:
            rows = ladder_rows([ladder_name(logs, anchor, nodes, i, s) for i, s in enumerate(LADDER_SEEDS)])
            per[nodes] = dict(score=sum(r["score"] for r in rows) / len(rows), games=len(rows), errors=error_games(rows))
        n, flag = pick(per)
        out[anchor] = {str(k): v for k, v in per.items()}
        if flag:
            flags.append(f"{flag}_{anchor}")
        else:
            picks[anchor] = n
    return out, picks, flags


def write_once(p, obj):
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if {k: old[k] for k in ("picks", "flags")} != {k: obj[k] for k in ("picks", "flags")}:
            raise SystemExit(f"T302_PICKS_DIFFER {p} holds other picks; it is never rewritten")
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
    print(f"T302_{mode} ladder finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "ladder")
    check_done_sha(data, own_tsvs(logs))
    lad, picks, flags = ladder_summary(logs)        # every rung read and checked; nothing printed before the save
    write_once(data / PICKS, dict(at=time.strftime("%F %T"), ladder=lad, picks=picks, flags=flags))
    for anchor, per in lad.items():
        for nodes, v in per.items():
            print(f"T302_LADDER {anchor}@{nodes} score={v['score']:.3f} games={v['games']} errors={v['errors']}",
                  flush=True)
    print(f"T302_PICKS {picks} flags={flags}", flush=True)


def sealed_ok(data):
    """The monitor page hides t302_ TSVs (no per-set score shown while they are written; Codex round 1)."""
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        raise SystemExit(f"T302_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before the frame")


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


FAULT_WORDS = ("T302_FRAME_FAULT", "T302_TSV_CHANGED", "T302_CODE_CHANGED", "T302_FILL_LEFT", "T302_SHORT",
               "T302_MISSING", "T302_NOT_SEALED", "T302_XEON_EVAL", "T302_XEON_JOB_LEFT", "T302_XEON_UNREACHABLE",
               "T302_OUT_OF_BAND", "T302_NO_PICKS", "T250_")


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
        print(f"T302_FAULT_CHUNK {n}", flush=True)
    print(f"T302_FAULTS {len(set(bad))}", flush=True)


def digest_lines(lines):
    """sha256 over sorted "name sha256" lines (no name is printed)."""
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def match():
    """§6 3: the t302_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256. Prints MATCH or
    DIFFER and the count of the 360 main chunks finished here only: no name, no fill count (reviewer-stats round 3)."""
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    here = [f"{t.name} {sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)       # none yet: rc 0, empty
    if r.returncode != 0:
        raise SystemExit(f"T302_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    p = data / PICKS
    picks = json.loads(p.read_text(encoding="utf-8"))["picks"] if p.exists() else None
    main = [t for _, t in ladder_chunks() + (frame_chunks(picks) if picks and len(picks) == 3 else [])]
    n = sum(t106.complete(t) for t in main)
    print(f"T302_MATCH {'MATCH' if digest_lines(here) == digest_lines(there) else 'DIFFER'} main_chunks={n}",
          flush=True)


def frame_sealed():
    """The queue job: frame() with all its output in logs/t302_frame_sealed.txt (opened with the results, §2), so the
    fill rounds' counts do not tell the queue log anything about the scores (Codex round 2). The queue log gets
    T302_FRAME_START, then T302_FRAME_DONE, or T302_FRAME_FAILED with the stop's first word only."""
    import traceback
    logs = std_frame.paths()[2]
    print(f"T302_FRAME_START {time.strftime('%F %T')}", flush=True)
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
        raise SystemExit(f"T302_FRAME_FAILED {type(e).__name__} {word} (details in logs/{SEALED_OUT})") from None
    # frame() returns only when all 216 chunks stack to 100 games with 0 error games, so these numbers are fixed
    # (reviewer-stats round 3: the check after the run reads this line, not the sealed output)
    print(f"T302_FRAME_DONE {time.strftime('%F %T')} chunks=216 games=21600 errors=0", flush=True)


def frame():
    """The reference games, then up to FILL_ROUNDS rounds of fills for SPRT-stopped chunks (t279c's reviewed fill:
    the same openings and colours from the stopped game on), until every chunk stacks to its 100 games, checked game by
    game (Codex round 1: a short chunk is never accepted). Prints no score (the scores go to the results file only, sealed)."""
    repo, data, logs, *_ = std_frame.paths()
    p = data / PICKS
    if not p.exists():
        raise SystemExit("T302_NO_PICKS run the ladder first")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or set(got["picks"]) != set(LADDER):
        raise SystemExit(f"T302_OUT_OF_BAND {got['flags']}: the frame does not start; ask the maintainer")
    picks = got["picks"]
    rec = p.with_name(p.name + ".sha256")
    if not rec.exists() or rec.read_text(encoding="utf-8").strip() != sha_file(p):
        raise SystemExit("T302_PICKS_CHANGED picks.json is not the file the ladder wrote")
    sealed_ok(data)
    preflight(picks=picks)
    mode = check_code(repo, data, "frame")
    chunks = frame_chunks(picks)
    print(f"T302_{mode} frame finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "frame")
    check_done_sha(data, own_tsvs(logs))
    for c, t in chunks:
        frame_stack_or_short(c, t)                    # a fault chunk stops as T302_FRAME_FAULT before any fill
    for r in range(1, FILL_ROUNDS + 1):
        fills = t279c.fills_needed(chunks)
        print(f"T302_FILL round {r} chunks={len(fills)}", flush=True)
        if not fills:
            break
        play(fills, f"frame_fill{r}")
        check_done_sha(data, own_tsvs(logs))
    else:
        if t279c.fills_needed(chunks):
            raise SystemExit(f"T302_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
    stacked = {t.name: frame_stack(c, t) for c, t in chunks}
    if any(len(v) != std_frame.CHUNK for v in stacked.values()):
        raise SystemExit("T302_SHORT a chunk does not stack to its 100 games")
    res = dict(at=time.strftime("%F %T"), ref=REF, picks=picks, old=OLD, frame={})
    for label, sets, names in (("routine12", SETS, ("tanuki", "aoba")), ("cf858", CONF, ("tanuki", "aoba", "micro"))):
        for anchor in names:
            rows = [r for s, seeds in sets.items()
                    for t in std_frame.tsv_names(logs, REF, anchor, seeds=seeds, prefix=PREFIX + s, nodes=picks[anchor])
                    for r in stacked[t.name]]
            res["frame"][f"{label}/{anchor}@{picks[anchor]}"] = dict(score=sum(r["score"] for r in rows) / len(rows),
                                                                    games=len(rows), errors=error_games(rows))
    (logs / RESULTS).write_text(json.dumps(res, indent=1), encoding="utf-8")
    # the scores stay in the results file, sealed until the next verdict that uses these sets is opened (report §2)
    print(f"T302_FRAME_DONE chunks={len(stacked)} games={sum(len(v) for v in stacked.values())} errors=0", flush=True)


def enqueue():
    """As t299.enqueue: a job pending or running is left alone, a done one with rc 0 too; a failed record is moved
    aside and the job queued again (Codex round 1: a resume after a fault must be possible)."""
    data = std_frame.paths()[1]
    q = data / "work/queue/xeon"
    for stage, name in JOBS.items():
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T302_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T302_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T302_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T302: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY {SCRIPT} {stage}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T302_ENQUEUED {job}", flush=True)


def selftest():
    lad = ladder_chunks()
    assert len(lad) == 144 and len({t.name for _, t in lad}) == 144
    picks = {"tanuki": 160_000, "aoba": 56_000, "micro": 62_000}
    fr = frame_chunks(picks)
    assert len(fr) == 216 and len({t.name for _, t in fr} | {t.name for _, t in lad}) == 360
    assert all(t.name.startswith(PREFIX) for _, t in lad + fr)
    assert sum("micro62000" in t.name for _, t in fr) == 8 and sum("_cf858_" in t.name for _, t in fr) == 24
    for anchor, rungs in LADDER.items():
        assert OLD[anchor] < rungs[0] and all(1.35 < b / a < 1.48 for a, b in zip((OLD[anchor], *rungs), rungs))
    assert len(set(all_seeds())) == len(all_seeds()) == 8 + 13 * 8
    used = {u for d in t299c.declared_sets() for ss in d.values() for u in ss} | set(t299c.SETS["cf844"])
    assert not set(all_seeds()) & used and 20845000 not in all_seeds()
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
        try:                                              # a TSV whose openings overlap cf846 by range, not by seed
            fresh_check(d, ["t999_x_seed20846010_n100.tsv"])
            raise AssertionError("an overlapping range passed fresh_check")
        except SystemExit as e:
            assert "played before" in str(e)
        fresh_check(d, ["t999_x_seed20845950_n100.tsv", "t302_ladder_x_seed20846010_n26.tsv"])   # ends at 20846000
        for bad in ("t999_x_seed20845950_n101.tsv", "t999_x_seed20846010_n100.tsv.part", "t999_seed20859850_n10.tsv"):
            try:                                          # odd counts round up; .part counts (Codex round 2)
                fresh_check(d, [bad])
                raise AssertionError(f"{bad} passed fresh_check")
            except SystemExit as e:
                assert "played before" in str(e), e
        t = d / "t302_ladder_x_tanuki80000_c00_seed20859800_n26.tsv"
        t279c.fake_tsv(t, 20859800, LADDER_GAMES)
        assert len(ladder_rows([t])) == LADDER_GAMES
        for bad, word in (("resign", "engine_fail"), ("win\tresign", "error\tresign")):
            t.write_text(t.read_text(encoding="utf-8").replace(bad, word, 1), encoding="utf-8")
            try:
                ladder_rows([t])
                raise AssertionError("a fault game passed ladder_rows")
            except SystemExit as e:
                assert "T302_LADDER_FAULT" in str(e), e
            t279c.fake_tsv(t, 20859800, LADDER_GAMES)
        t279c.fake_tsv(t, 20859800, LADDER_GAMES, stop_at=20)
        try:
            ladder_rows([t])
            raise AssertionError("a short ladder chunk passed")
        except SystemExit as e:
            assert "T302_LADDER_" in str(e), e
        data = d / "data"
        t279c.fake_tsv(t, 20859800, LADDER_GAMES)
        check_done_sha(data, [t])
        check_done_sha(data, [t])
        t.write_text(t.read_text(encoding="utf-8").replace("\twin\t", "\tloss\t", 1), encoding="utf-8")
        try:
            check_done_sha(data, [t])
            raise AssertionError("a changed finished TSV passed")
        except SystemExit as e:
            assert "T302_TSV_CHANGED" in str(e), e
        f = d / "t302_cf846_x_tanuki56000_c00_seed20846000_n100_fill020.tsv"
        t279c.fake_tsv(f, 20846000, 80, k0=20)
        assert f in own_tsvs(d)
        check_done_sha(data, [f])
        f.write_text(f.read_text(encoding="utf-8").replace("\twin\t", "\tloss\t", 1), encoding="utf-8")
        try:
            check_done_sha(data, [f])
            raise AssertionError("a changed fill passed")
        except SystemExit as e:
            assert "T302_TSV_CHANGED" in str(e), e
    # the switch commit (11/27): std_frame's yardstick is this task's picks, and NEXT_REF names this task's games
    nr = std_frame.NEXT_REF_TASK302
    assert std_frame.ANCHORS_TASK302 == {"tanuki": 160_000, "aoba": 56_000} and std_frame.CONFIRM_ANCHORS_TASK302 == {"micro": 44_000}
    assert std_frame.ANCHORS_TASK203 == {k: OLD[k] for k in ("tanuki", "aoba")} and \
        std_frame.CONFIRM_ANCHORS_TASK203 == {"micro": OLD["micro"]}
    assert nr["sets"] == SETS and nr["confirm"] == CONF and nr["prefix"] == PREFIX and nr["ref"] == REF
    assert nr["anchors"] == std_frame.ANCHORS_TASK302 and nr["confirm_anchors"] == {**std_frame.ANCHORS_TASK302, **std_frame.CONFIRM_ANCHORS_TASK302}
    selftest_sealed()
    print("T302_SELFTEST ok", flush=True)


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
            print("T302_FILL round 1 chunks=1 t302_cf846_x_n100_fill092.tsv", flush=True)
            print("score=0.640", file=sys.stderr, flush=True)
            subprocess.run(["echo", "child t302_cf846_fill"], check=True)

        def bad():
            print("T302_FILL round 1 chunks=2", flush=True)
            raise SystemExit("T302_FRAME_FAULT t302_cf846_x.tsv: 1 error games")

        std_frame.paths = lambda: (real_paths()[0], d, d, *real_paths()[3:])
        try:
            rc, text = run(ok)
            assert rc == 0 and "fill" not in text.lower() and "score" not in text and "chunks=216 games=21600" in text, text
            rc, text = run(bad)
            assert rc == 1 and "T302_FRAME_FAILED SystemExit T302_FRAME_FAULT" in text and "cf846" not in text, text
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
