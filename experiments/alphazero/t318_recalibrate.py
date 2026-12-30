#!/usr/bin/env python3
"""Task 318: recalibrate the yardsticks for the SFNN 1536 eval task313_fin_dk15b-full-sfnn1536-e8, the adoption
candidate (reports/task318_recalibrate_sfnn.md; docs/evaluation_protocol.md 7). Prepared before the author decides on
the adoption: the result is used only if that eval is adopted (otherwise the frame stage stays sealed).

A copy of Task 302's reviewed tool (t302_recalibrate.py, played 11/27) with:
  - the A side: the SFNN 1536 eval @100,000 nodes on Task 309's unmodified 820940e SFNN 1536 Linux AVX2 build
    (engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2, 1a66797f...), as Task 313's verdict (section 10) and
    confirmation (section 15) played it. The Xeon part (copy engine and net, one clean readyok, one remote job) is
    t313cf_confirm.xeon's.
  - the yardsticks (the author's decision of 11/29): tanuki- is replaced by COCO v1.10.2 (Task 306's files: tanuki-'s
    256 build with engines/coco_v1.10.2/eval = nn.bin + eval_options.txt "FV_SCALE 14"); AobaNNUE and micro stay.
    The routine two become COCO and AobaNNUE, the confirmation's third micro.
  - the option files the engines may read at isready: COCO's and micro's pinned eval_options.txt only (here and on the
    Xeon), checked before and after each stage's games (Task 306's T306_OPTION_FILES, Task 313's allowed_option_files).
  - each finished chunk's (and fill's) header must be its command (t313cf_confirm.headers_problem): T318_HEADER.

  ladder  per yardstick four rungs a factor sqrt(2) apart from the present budget up (x1 .. x2.83, rounded; COCO from
          Task 306's pick 80k), 208 games per rung = 8 chunks x 26 games, chunk seeds 20884800 + 13i (after cf884's
          20884000 .. 20884749; no cf set covers them), the same 104 openings on every rung.
          Pick per yardstick as Task 302: among rungs with 0 error games and all 208 games, inside 0.55 <= score <= 0.75,
          the closest to 0.65, the smaller budget on a tie. None inside: OUT_OF_BAND_<name>, the frame does not start.
          The picks are written once (work/task318/picks.json).
  frame   the SFNN 1536 eval on twelve sets nobody has played, cf872 .. cf883 (spaced_set(20872000) ..), against the
          picked COCO and AobaNNUE (192 chunks x 100 games), and on cf884 against the picked COCO, AobaNNUE and micro
          (24 chunks). Sealed as Task 302's: the scores go to logs/task318_results.json only, the whole output to
          logs/t318_frame_sealed.txt, the queue log gets T318_FRAME_START / the fixed T318_FRAME_DONE line /
          T318_FRAME_FAILED <type> <first word>. cf859 .. cf871 (Tasks 315 / 316) are not used.

Resuming: as Task 302 (work/task318/code_<stage>.json once per stage, starts.tsv, done_sha, picks.json.sha256).

    python t318_recalibrate.py preflight [--local]   names, counts, fresh seeds, pins (no games)
    python t318_recalibrate.py ladder               the ladder on the Xeon, then the picks (a queue job)
    python t318_recalibrate.py frame                the reference games at the picks on the Xeon (a queue job)
    python t318_recalibrate.py enqueue [ladder|frame]   the queue jobs (552 ladder, 553 frame; both when none named)
    python t318_recalibrate.py faults               names of finished chunks that fail their checks (nothing else)
    python t318_recalibrate.py match                MATCH / DIFFER of all t318_ TSVs here and on the Xeon
    python t318_recalibrate.py selftest             names, counts, seeds, commands, the pick rule on made-up numbers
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
import t257_guarded512 as t257  # noqa: E402
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: stack, rows_of, fills_needed; never modified)
import t283_confirm as t283c  # noqa: E402  (micro's pins; never modified)
import t299_confirm as t299c  # noqa: E402  (the declared sets up to cf844; never modified)
import t302_recalibrate as t302  # noqa: E402  (the reviewed pick rule and helpers; never modified)
import t306_coco as t306  # noqa: E402  (COCO's pins and check; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, sha256; never modified)
import t313cf_confirm as t313cf  # noqa: E402  (FIN, ENGINE, header checks, nonce jobs; never modified)
import t316_judge as t316j  # noqa: E402  (the latest nonce job list; never modified)

TAG = "task318"
PREFIX = "t318_"
WORK = "work/task318"
FIN = t313cf.FIN                                           # task313_fin_dk15b-full-sfnn1536-e8, the adoption candidate
FIN_STAMPS = t313cf.FIN_STAMPS                             # work/task313/exports.json
ENGINE = t313cf.ENGINE                                     # engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2
ENGINE_SHA = t313cf.ENGINE_SHA                             # 1a66797f... (820940e, unmodified, Task 309)
OLD = {"coco": 80_000, "aoba": 56_000, "micro": 44_000}    # Task 306's COCO pick; Task 302's AobaNNUE and micro
# x1 .. x2.83 (reviewer-stats r1 mid 2: the x4 and x5.66 rungs are expected at 0.25 .. 0.40, ~45% of the ladder's time)
LADDER = {"coco": (80_000, 112_000, 160_000, 224_000),
          "aoba": (56_000, 80_000, 112_000, 160_000),
          "micro": (44_000, 62_000, 88_000, 124_000)}
ROUTINE = ("coco", "aoba")
CONFIRM3 = ("coco", "aoba", "micro")
COCO_DIR = t306.COCO_DIR                                   # engines/coco_v1.10.2/eval
# 8 chunks of 13 openings, 13 seeds apart, in 20884800 .. 20884903: a cf set k uses 20,000,000 + 1000k + [0, 750), so no
# cf number covers these; Task 302's ladder used 20859800 .. 20859903, Task 306's 20858750 .. 20858853
LADDER_SEEDS, LADDER_GAMES = tuple(20884800 + 13 * i for i in range(8)), 26
TARGET, BAND = t302.TARGET, t302.BAND                      # 0.65, (0.55, 0.75)
SETS = {f"cf{k}": std_frame.spaced_set(20_000_000 + 1000 * k) for k in range(872, 884)}   # cf872 .. cf883
CONF = {"cf884": std_frame.spaced_set(20884000)}
NOT_MINE = range(859, 872)                                 # cf859 .. cf871: Tasks 315 / 316 (never named here)
PICKS = f"{WORK}/picks.json"
CODE = WORK + "/code_{stage}.json"                  # one per stage (reviewer-stats r1 mid 1)
RESULTS = "task318_results.json"
JOBS = dict(ladder="552_t318_ladder.sh", frame="553_t318_frame.sh")
SCRIPT = os.path.realpath(__file__)
STARTS = f"{WORK}/starts.tsv"                              # one line per start: time, stage, FIRST / RESUME
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
SEALED_PREFIXES = "work/monitor/sealed_prefixes.txt"       # the monitor page hides TSVs with these prefixes
SEALED_OUT = "t318_frame_sealed.txt"                       # logs/: the frame stage's full output (not a .log)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished TSV, written when first seen
PARALLEL = 19                                              # as Tasks 306, 309, 313-316 (the Xeon's memory)
N_LADDER, N_FRAME = 96, 216
NONCE_JOBS = (*t316j.NONCE_JOBS, "task318_")               # the job names task318_* end with DONE_<nonce>
# the queue job's pin: Task 317 (a timing comparison) holds CPUs 4-27 of this machine; the job only polls the Xeon
PIN = "taskset -c 0-3 nice -n 19"
# the code that builds the commands, the names, the checks and the reading: the frame's first start must find it as the
# ladder's (reviewer-stats r2 mid 1)
CORE_CODE = tuple(f"experiments/alphazero/{n}.py" for n in (
    "t318_recalibrate", "std_frame", "t279_confirm", "t219_wide", "t313cf_confirm", "t302_recalibrate", "t306_coco",
    "t283_confirm", "t106_filter", "t257_guarded512", "t309_sfnn1536", "xeon_frame"))

sha_file = t302.sha_file


def stop(msg):
    raise SystemExit(msg)


# ---------------------------------------------------------------- yardsticks and chunks
def anchor_pair(anchor):
    """(binary, eval dir) of a yardstick: COCO on tanuki-'s 256 build with COCO's eval dir; AobaNNUE and micro as
    std_frame.paths() has them."""
    _r, data, _l, _b, yane, anchors = std_frame.paths()
    if anchor == "coco":
        return yane, data / COCO_DIR
    return anchors[anchor]


def cmd(bin_b, eval_b, nodes, seed, games):
    data = std_frame.paths()[1]
    return ["yane-vs-yane-ex", "--a-bin", data / ENGINE, "--a-eval", data / "eval_dirs" / FIN,
            "--a-nodes", std_frame.NODES, "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes,
            "--seed", seed, "--games", games, "--opening-plies", "6", "--max-plies", "320", "--isready-each-game", "1"]


def ladder_name(logs, anchor, nodes, i, s):
    return logs / f"{PREFIX}ladder_{FIN}_{anchor}{nodes}_c{i:02d}_seed{s}_n{LADDER_GAMES}.tsv"


def ladder_chunks():
    logs = std_frame.paths()[2]
    out = []
    for anchor, rungs in LADDER.items():
        bin_b, eval_b = anchor_pair(anchor)
        for nodes in rungs:
            for i, s in enumerate(LADDER_SEEDS):
                out.append((cmd(bin_b, eval_b, nodes, s, LADDER_GAMES), ladder_name(logs, anchor, nodes, i, s)))
    return out


def frame_chunks(picks):
    """As t219_wide.chunk_list (per set, per yardstick, per seed; std_frame.tsv_names) with the SFNN build and this
    eval as the A side, + --isready-each-game 1, names t318_<set>_<FIN>_<anchor><nodes>_c.._seed.._n100.tsv (the
    selftest checks AobaNNUE's and micro's against chunk_list)."""
    logs = std_frame.paths()[2]
    out = []
    for sets, names in ((SETS, ROUTINE), (CONF, CONFIRM3)):
        for set_name, seeds in sets.items():
            for anchor in names:
                bin_b, eval_b = anchor_pair(anchor)
                for s, tsv in zip(seeds, std_frame.tsv_names(logs, FIN, anchor, std_frame.FV_DEFAULT, seeds, set_name,
                                                             picks[anchor])):
                    out.append((cmd(bin_b, eval_b, picks[anchor], s, std_frame.CHUNK), tsv.with_name(PREFIX + tsv.name)))
    return out


def all_seeds():
    return [*LADDER_SEEDS, *(s for d in (SETS, CONF) for ss in d.values() for s in ss)]


def mine_ranges():
    return sorted([(s, s + LADDER_GAMES // 2) for s in LADDER_SEEDS] +
                  [(s, s + std_frame.CHUNK // 2) for d in (SETS, CONF) for ss in d.values() for s in ss])


SEED_TSV = t313cf.SEED_TSV                                 # _seed<s>_n<n>[_fill<k>].tsv (fills draw inside their chunk)


def fresh_check(logs, remote_names=()):
    """No chunk of this task overlaps another of its chunks, a set declared by Tasks 247-299 (cf844 too), cf845, the
    sets of Task 302 (cf846 .. cf858) and Tasks 315 / 316 (cf859 .. cf871), or the openings of any TSV here or on the
    Xeon but this task's (.tsv, .tsv.part, .tsv.bad-..., fills; a chunk with seed s and n games draws s .. s + n/2 - 1).
    As Task 302's (ranges, not seeds). Names only, no result."""
    mine = mine_ranges()
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        stop("T318: this task's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    declared = [u for d in t299c.declared_sets() for ss in d.values() for u in ss] + list(t299c.SETS["cf844"]) + \
        list(std_frame.spaced_set(20845000)) + \
        [u for k in [*range(846, 859), *NOT_MINE] for u in std_frame.spaced_set(20_000_000 + 1000 * k)]
    if any(overlaps(u, u + std_frame.CHUNK // 2) for u in declared):
        stop("T318: a chunk of this task overlaps a declared set (cf844 .. cf871)")
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        m = SEED_TSV.search(name)
        if m and not name.startswith(PREFIX) and overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2)):
            other.append(name)
    if other:
        chunks = sorted({re.sub(r"(_fill\d+)?\.tsv.*$", "", x) for x in other})   # chunk names only (no fill number)
        stop(f"T318_NOT_FRESH this task's openings were played before: {chunks[:3]}")


def fin_stamp(data):
    return t313cf.fin_stamp(data)


def loaded_code(repo):
    return t302.loaded_code(repo)


def frame_files(data):
    """The files the games depend on besides the code: binbo-shogi (checked by t257.check_frame), the SFNN build, this
    eval's nn.bin and its export stamp, the yardsticks' engines and nets (tanuki-'s build for COCO, COCO's two files,
    AobaNNUE, micro's pinned files), task252_models.json."""
    _r, _d, logs, _b, yane, anchors = std_frame.paths()
    files = [data / ENGINE, data / "eval_dirs" / FIN / "nn.bin", logs / "task252_models.json", yane,
             anchors["aoba"][0], anchors["aoba"][1] / "nn.bin"]
    files += [data / f for f in t306.COCO_SHA] + [data / f for f in t283c.MICRO_SHA]
    return files


def fingerprints(repo, data):
    fp = {f: sha_file(repo / f) for f in loaded_code(repo)}
    fp["target/release/binbo-shogi"] = sha_file(repo / "target/release/binbo-shogi")
    fp["stamp"] = fin_stamp(data)
    for f in frame_files(data):
        fp[str(f.relative_to(data)) if str(f).startswith(str(data)) else str(f)] = sha_file(f)
    return fp


def check_code(repo, data, stage):
    """As Task 302's, per stage (reviewer-stats r1 mid 1: the frame may start days after the ladder, after a shared file
    changed): each stage's first start writes its fingerprints (code_<stage>.json, once); every later start of that stage
    must match them. The frame files the games depend on are pinned by check_pins / check_frame / check_option_files at
    every start of both stages. Each start appends one line to starts.tsv (FIRST for its stage's first, RESUME after)."""
    p = data / CODE.format(stage=stage)
    now = fingerprints(repo, data)
    if not p.exists() and stage == "frame":
        lad = data / CODE.format(stage="ladder")
        if not lad.exists():
            stop("T318_CODE_CHANGED no ladder start record (code_ladder.json); the ladder runs first")
        old = json.loads(lad.read_text(encoding="utf-8"))["files"]
        # Codex r2 mid 3: the frame files (this eval's net and stamp, the engines, the yardsticks, binbo-shogi) are the
        # ladder's; reviewer-stats r2 mid 1: so is the code that builds and reads the commands. Other shared code may
        # differ (listed in code_frame.json, section 6 2).
        must = [k for k in sorted(set(old) | set(now)) if (not k.endswith(".py") or k in CORE_CODE) and old.get(k) != now.get(k)]
        if must:
            stop(f"T318_CODE_CHANGED since the ladder: {must}")
        extra = {"differs_from_ladder": [k for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]}
    else:
        extra = {}
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": time.strftime("%F %T"), "files": now, **extra}, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    old = json.loads(p.read_text(encoding="utf-8"))["files"]
    bad = [k for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]
    if bad:
        stop(f"T318_CODE_CHANGED {bad}")
    log = data / STARTS
    seen = [ln.split("\t")[1] for ln in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    mode = "RESUME" if stage in seen else "FIRST"
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')}\t{stage}\t{mode}\n")
    return mode


def allowed_option_files(root):
    """COCO's and micro's pinned eval_options.txt under `root` (the data root here, or the Xeon's REMOTE)."""
    return {f"{root}/{COCO_DIR}/eval_options.txt", f"{root}/{t283c.MICRO_DIR}/eval_options.txt"}


def check_option_files(chunks, xeon=True, word="T318_OPTION_FILES"):
    """The only engine_options.txt / eval_options.txt the engines can read at isready (next to each binary, the working
    directory, each eval dir; here and on the Xeon) are COCO's and micro's pinned ones (Task 306 code r1 mid; Task 313
    Codex cf3 high). Called by preflight (every start) and after each stage's games."""
    import xeon_frame
    data = std_frame.paths()[1]
    bad = sorted(set(xeon_frame.local_option_files(chunks)) - allowed_option_files(str(data)))
    if xeon:
        bad += [f"xeon:{x}" for x in sorted(set(xeon_frame.remote_option_files(chunks)) -
                                             allowed_option_files(xeon_frame.REMOTE))]
    if bad:
        stop(f"{word} other option files the engines would read: {bad}")


def check_pins(xeon=True, word="T318_PINS"):
    """COCO (t306.check_coco: its two files and the one line FV_SCALE 14), micro (t283c.check_micro), the SFNN build,
    this eval's nn.bin = its export stamp; here and (xeon) on the Xeon (Codex r1 mid 1: the SFNN build and the net on
    the Xeon by sha256 too). Stops with `word` (a differing file) or T318_XEON_UNREACHABLE (no answer; Codex r1 mid 2)."""
    data = std_frame.paths()[1]
    try:
        t306.check_coco(xeon)
        t283c.check_micro(xeon)
    except SystemExit as e:
        stop(f"{unreachable_or(e, word)} {str(e)[:160]}")
    if not (data / ENGINE).is_file() or sha_file(data / ENGINE) != ENGINE_SHA:
        stop(f"{word} {ENGINE} is not Task 309's build")
    net = data / "eval_dirs" / FIN / "nn.bin"
    if not net.is_file() or not fin_stamp(data) or sha_file(net) != fin_stamp(data):
        stop(f"{word} {FIN}'s nn.bin is not the exported one")
    if xeon:
        import xeon_frame
        R = xeon_frame.REMOTE
        r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{FIN}/nn.bin", check=False, capture=True)
        if r.returncode == 255:
            stop(f"T318_XEON_UNREACHABLE rc={r.returncode} while checking the SFNN build and the net")
        got = [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]
        if got != [ENGINE_SHA, fin_stamp(data)]:
            stop(f"{word} the SFNN build or {FIN}'s nn.bin on the Xeon is not as pinned")


def unreachable_or(e, word):
    """Codex r2 mid 1: only ssh's own failure (rc=255) is T318_XEON_UNREACHABLE; a missing or differing file on the Xeon
    (sha256sum rc=1, reported by t257 / t283c as UNREACHABLE too) is `word`."""
    return "T318_XEON_UNREACHABLE" if "UNREACHABLE" in str(e) and "rc=255" in str(e) else word


def after_games(chunks):
    """Codex r1 mid 1-2: after a stage's games the frame (t257), the pins (here and on the Xeon) and the option files
    are checked again; a stop names the after-games check (T318_PINS_AFTER / T318_OPTION_FILES_AFTER: the stage's
    finished chunks are moved aside and played again, report section 3) or T318_XEON_UNREACHABLE (no answer: enqueue
    again, nothing is discarded)."""
    try:
        t257.check_frame()
        t257.check_frame_xeon()
    except SystemExit as e:
        stop(f"{unreachable_or(e, 'T318_PINS_AFTER')} {str(e)[:160]}")
    check_pins(True, word="T318_PINS_AFTER")
    try:
        check_option_files(chunks, True, word="T318_OPTION_FILES_AFTER")
    except (RuntimeError, subprocess.CalledProcessError) as e:
        stop(f"T318_XEON_UNREACHABLE while listing the option files after the games: {type(e).__name__}")


def remote_tsv_names():
    import xeon_frame
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T318_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


def preflight(xeon=True, picks=None):
    _repo, data, logs, *_ = std_frame.paths()
    lad = ladder_chunks()
    fr = frame_chunks(picks) if picks else []
    names = [t.name for _, t in lad + fr]
    if len(lad) != N_LADDER or (picks and len(fr) != N_FRAME) or len(set(names)) != len(names):
        stop(f"T318: chunk names are not {N_LADDER} (+{N_FRAME}) unique names")
    for c, t in lad + fr:
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != 100_000 or std_frame.NODES != 100_000 or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / ENGINE) or \
                c[c.index("--a-eval") + 1] != str(data / "eval_dirs" / FIN) or not t.name.startswith(PREFIX) or \
                t.name.count(FIN) != 1:
            stop(f"T318: {t.name} is not the SFNN 1536 eval in Task 313's frame")
        anchor = next((a for a in CONFIRM3 if re.search(rf"_{a}\d+_c\d\d_", t.name)), None)
        if anchor is None or [c[c.index("--b-bin") + 1], c[c.index("--b-eval") + 1]] != [str(x) for x in anchor_pair(anchor)]:
            stop(f"T318: {t.name}'s yardstick is not its named one")
    t257.check_frame()
    check_pins(xeon)
    check_option_files(lad + fr, xeon)
    remote = []
    if xeon:
        remote = remote_tsv_names()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = sum(t106.complete(t) for _, t in lad), sum(t106.complete(t) for _, t in fr)
    print(f"T318_PREFLIGHT ok ladder={done[0]}/{len(lad)} frame={done[1]}/{len(fr)} xeon_checked={xeon}", flush=True)


# ---------------------------------------------------------------- the Xeon (t313cf_confirm.xeon's pattern)
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def play(chunks, stage):
    """Copy the SFNN build and this eval to the same relative paths on the Xeon, check one clean readyok with their
    sha256, then one remote job (Task 250's lock, START/DONE nonce, import), as t313cf_confirm.xeon."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    job = f"{TAG}_{stage}"
    if all(t106.complete(t) for _, t in chunks):
        print(f"T318_STAGE_DONE {stage} nothing to play", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    check_pins(True)
    check_option_files(chunks, True)
    R = xeon_frame.REMOTE
    for rel in (ENGINE, f"eval_dirs/{FIN}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{FIN}/nn.bin | cut -c1-64; echo ===; "
                       f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{FIN}\\nsetoption name FV_SCALE value 16\\n"
                       f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
                       f"echo \"=== rc=$?\"", check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [ENGINE_SHA, fin_stamp(data)])
    print(f"T318_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"T318_XEON_READY the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T318_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, chunks, job)
    try:
        g.t250.remote_run(xeon_frame, FIN, chunks, PARALLEL, job)
    except BaseException:
        # Codex r2 mid 2: remote_run imports the finished chunks before a T250_ stop; check the frame now, so a stop
        # with chunks kept is also one whose files were as pinned after its games (a failed check names itself)
        after_games(chunks)
        raise
    after_games(chunks)                                  # after the games too (Task 306 code r2 mid; Codex r1 mid 1)
    missing = [t.name for _, t in chunks if not t106.complete(t)]
    if missing:
        stop(f"T318_MISSING {stage}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T318_STAGE_DONE {stage} {time.strftime('%F %T')}", flush=True)


def own_tsvs(logs):
    """Every finished-looking t318_ TSV here: chunks and fills (not .part, not moved-aside .bad-*)."""
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
    """As Task 302's: each finished TSV's sha256 is recorded when first seen; another one later stops."""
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
        stop(f"T318_TSV_CHANGED {len(bad)} finished TSVs differ from their first record, e.g. {bad[:1]}")


# ---------------------------------------------------------------- reading
error_games = t302.error_games


def header_ok(c, t):
    """The chunk's and its fills' headers are its command (bins, evals, seed, games, nodes, no engine option)."""
    return not t313cf.headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}")


def ladder_rows(chunks):
    """A rung's rows (Task 302's rule): every chunk exactly its 26 games, each valid; a short chunk or an error game is a
    fault (T318_LADDER_SHORT / T318_LADDER_FAULT); a header that is not the command is T318_HEADER."""
    rows = []
    for c, t in chunks:
        try:
            part = t279c.rows_of(t, LADDER_GAMES)
        except (ValueError, SystemExit) as e:
            stop(f"T318_LADDER_FAULT {t.name}: {str(e)[:80]}")
        if len(part) != LADDER_GAMES:
            stop(f"T318_LADDER_SHORT {t.name}: {len(part)} games of {LADDER_GAMES}")
        if error_games(part):
            stop(f"T318_LADDER_FAULT {t.name}: {error_games(part)} error games")
        if not header_ok(c, t):
            stop(f"T318_HEADER {t.name}: the header is not the command")
        rows += part
    return rows


def frame_stack_or_short(c, t):
    try:
        rows = t279c.rows_of(t, std_frame.CHUNK)
    except (ValueError, SystemExit) as e:
        stop(f"T318_FRAME_FAULT {t.name}: {str(e)[:80]}")
    if error_games(rows):
        stop(f"T318_FRAME_FAULT {t.name}: {error_games(rows)} error games")
    if not header_ok(c, t):
        stop(f"T318_HEADER {t.name}: the header is not the command")
    return rows


def frame_stack(c, t):
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T318_FRAME_FAULT {t.name}: {str(e)[:80]}")
    if error_games(rows):
        stop(f"T318_FRAME_FAULT {t.name}: {error_games(rows)} error games (with its fills)")
    if not header_ok(c, t):
        stop(f"T318_HEADER {t.name}: a header (the chunk's or a fill's) is not the command")
    return rows


pick = t302.pick                                          # the reviewed rule (selftest checks it on this task's band)


def ladder_groups():
    """{(anchor, nodes): its 8 ladder chunks}, by the names ladder_name builds (not parsed back)."""
    logs = std_frame.paths()[2]
    chunks = {t.name: (c, t) for c, t in ladder_chunks()}
    return {(a, n): [chunks[ladder_name(logs, a, n, i, s).name] for i, s in enumerate(LADDER_SEEDS)]
            for a, rungs in LADDER.items() for n in rungs}


def ladder_summary():
    by = ladder_groups()
    out, picks, flags = {}, {}, []
    for anchor, rungs in LADDER.items():
        per = {}
        for nodes in rungs:
            rows = ladder_rows(by[(anchor, nodes)])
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
            stop(f"T318_PICKS_DIFFER {p} holds other picks; it is never rewritten")
        return
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    rec = p.with_name(p.name + ".sha256")
    tmp = rec.with_suffix(".tmp")
    tmp.write_text(sha_file(p) + "\n", encoding="utf-8")
    os.replace(tmp, rec)


# ---------------------------------------------------------------- stages
def ladder():
    repo, data, logs, *_ = std_frame.paths()
    preflight()
    mode = check_code(repo, data, "ladder")
    chunks = ladder_chunks()
    print(f"T318_{mode} ladder finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "ladder")
    check_done_sha(data, own_tsvs(logs))
    lad, picks, flags = ladder_summary()            # every rung read and checked; nothing printed before the save
    write_once(data / PICKS, dict(at=time.strftime("%F %T"), ladder=lad, picks=picks, flags=flags))
    for anchor, per in lad.items():
        for nodes, v in per.items():
            print(f"T318_LADDER {anchor}@{nodes} score={v['score']:.3f} games={v['games']} errors={v['errors']}",
                  flush=True)
    print(f"T318_PICKS {picks} flags={flags}", flush=True)


def sealed_ok(data):
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T318_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before the frame")


sealed = t302.sealed                                       # fd 1 and 2 (children too) into a file

FAULT_WORDS = ("T318_FRAME_FAULT", "T318_TSV_CHANGED", "T318_CODE_CHANGED", "T318_FILL_LEFT", "T318_SHORT",
               "T318_MISSING", "T318_NOT_SEALED", "T318_XEON_READY", "T318_XEON_JOB_LEFT", "T318_XEON_UNREACHABLE",
               "T318_OUT_OF_BAND", "T318_NO_PICKS", "T318_PICKS_CHANGED", "T318_HEADER", "T318_PINS",
               "T318_OPTION_FILES", "T318_NOT_FRESH", "T250_", "T257")


def faults():
    """Names of finished chunks (ladder and frame) that fail their checks (fault games, unreadable rows, rows that are
    not the chunk's games, a header that is not the command, a TSV that differs from its record), and nothing else:
    no score, no game count, no fill."""
    _repo, data, logs, *_ = std_frame.paths()
    bad = []
    for c, t in ladder_chunks():
        if t106.complete(t):
            try:
                ladder_rows([(c, t)])
            except SystemExit:
                bad.append(t.name)
    p = data / PICKS
    if p.exists() and not json.loads(p.read_text(encoding="utf-8"))["flags"]:
        for c, t in frame_chunks(json.loads(p.read_text(encoding="utf-8"))["picks"]):
            if t106.complete(t):
                try:
                    frame_stack_or_short(c, t)
                    frame_stack(c, t)
                except (ValueError, SystemExit, RuntimeError):
                    bad.append(t.name)
    d = data / DONE_SHA
    for t in own_tsvs(logs):
        rec = d / (t.name + ".sha256")
        if rec.exists() and rec.read_text(encoding="utf-8").strip() != sha_file(t):
            bad.append(re.sub(r"_fill\d+", "", t.name))
    for n in sorted(set(bad)):
        print(f"T318_FAULT_CHUNK {n}", flush=True)
    print(f"T318_FAULTS {len(set(bad))}", flush=True)


def match():
    """The t318_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256. Prints MATCH or DIFFER and
    the count of the 312 main chunks finished here only."""
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    here = [f"{t.name} {sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T318_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    p = data / PICKS
    picks = json.loads(p.read_text(encoding="utf-8"))["picks"] if p.exists() else None
    main = [t for _, t in ladder_chunks() + (frame_chunks(picks) if picks and len(picks) == 3 else [])]
    n = sum(t106.complete(t) for t in main)
    print(f"T318_MATCH {'MATCH' if t302.digest_lines(here) == t302.digest_lines(there) else 'DIFFER'} main_chunks={n}",
          flush=True)


def frame_sealed():
    """The queue job: frame() with all its output in logs/t318_frame_sealed.txt; the queue log gets T318_FRAME_START,
    then the fixed T318_FRAME_DONE line, or T318_FRAME_FAILED with the stop's first word only."""
    import traceback
    logs = std_frame.paths()[2]
    print(f"T318_FRAME_START {time.strftime('%F %T')}", flush=True)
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
        raise SystemExit(f"T318_FRAME_FAILED {type(e).__name__} {word} (details in logs/{SEALED_OUT})") from None
    # frame() returns only when all 216 chunks stack to 100 games with 0 error games, so these numbers are fixed
    print(f"T318_FRAME_DONE {time.strftime('%F %T')} chunks={N_FRAME} games={N_FRAME * std_frame.CHUNK} errors=0",
          flush=True)


def frame():
    repo, data, logs, *_ = std_frame.paths()
    p = data / PICKS
    if not p.exists():
        stop("T318_NO_PICKS run the ladder first")
    got = json.loads(p.read_text(encoding="utf-8"))
    if got["flags"] or set(got["picks"]) != set(LADDER):
        stop(f"T318_OUT_OF_BAND {got['flags']}: the frame does not start; ask before going on")
    picks = got["picks"]
    rec = p.with_name(p.name + ".sha256")
    if not rec.exists() or rec.read_text(encoding="utf-8").strip() != sha_file(p):
        stop("T318_PICKS_CHANGED picks.json is not the file the ladder wrote")
    sealed_ok(data)
    preflight(picks=picks)
    mode = check_code(repo, data, "frame")
    chunks = frame_chunks(picks)
    print(f"T318_{mode} frame finished={sum(t106.complete(t) for _, t in chunks)}/{len(chunks)}", flush=True)
    check_done_sha(data, own_tsvs(logs))
    play(chunks, "frame")
    check_done_sha(data, own_tsvs(logs))
    for c, t in chunks:
        frame_stack_or_short(c, t)                    # a fault chunk stops as T318_FRAME_FAULT before any fill
    for r in range(1, FILL_ROUNDS + 1):
        fills = t279c.fills_needed(chunks)
        print(f"T318_FILL round {r} chunks={len(fills)}", flush=True)
        if not fills:
            break
        play(fills, f"frame_fill{r}")
        check_done_sha(data, own_tsvs(logs))
    else:
        if t279c.fills_needed(chunks):
            stop(f"T318_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
    stacked = {t.name: frame_stack(c, t) for c, t in chunks}
    if any(len(v) != std_frame.CHUNK for v in stacked.values()):
        stop("T318_SHORT a chunk does not stack to its 100 games")
    res = dict(at=time.strftime("%F %T"), ref=FIN, picks=picks, old=OLD, frame={})
    for label, sets, names in (("routine12", SETS, ROUTINE), ("cf884", CONF, CONFIRM3)):
        for anchor in names:
            rows = [r for s, seeds in sets.items()
                    for t in std_frame.tsv_names(logs, FIN, anchor, seeds=seeds, prefix=PREFIX + s, nodes=picks[anchor])
                    for r in stacked[t.name]]
            res["frame"][f"{label}/{anchor}@{picks[anchor]}"] = dict(score=sum(r["score"] for r in rows) / len(rows),
                                                                    games=len(rows), errors=error_games(rows))
    (logs / RESULTS).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T318_FRAME_DONE chunks={len(stacked)} games={sum(len(v) for v in stacked.values())} errors=0", flush=True)


def enqueue(stages=("ladder", "frame")):
    """As Task 302's: a job pending or running is left alone, a done one with rc 0 too; a failed record is moved aside
    and the job queued again. The job line is pinned to CPUs 0-3, nice 19 (it polls the Xeon; Task 317 holds 4-27)."""
    data = std_frame.paths()[1]
    q = data / "work/queue/xeon"
    for stage in stages:
        name = JOBS[stage]
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T318_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T318_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T318_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            stop(f"T318: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n{PIN} $VENV_PY {SCRIPT} {stage}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T318_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- selftest
def expect_stop(fn, word):
    try:
        fn()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"no stop with {word}")


def selftest():
    import tempfile
    data = std_frame.paths()[1]
    lad = ladder_chunks()
    assert len(lad) == N_LADDER and len({t.name for _, t in lad}) == N_LADDER
    groups = ladder_groups()
    assert len(groups) == 12 and all(len(v) == 8 for v in groups.values())
    assert all(f"_{a}{n}_c" in t.name for (a, n), v in groups.items() for _, t in v)
    assert sorted(t.name for v in groups.values() for _, t in v) == sorted(t.name for _, t in lad)
    picks = {"coco": 112_000, "aoba": 80_000, "micro": 62_000}
    fr = frame_chunks(picks)
    assert len(fr) == N_FRAME and len({t.name for _, t in fr} | {t.name for _, t in lad}) == N_LADDER + N_FRAME
    assert all(t.name.startswith(PREFIX) and t.name.count(FIN) == 1 for _, t in lad + fr)
    assert sum("_cf884_" in t.name for _, t in fr) == 24 and sum("micro62000" in t.name for _, t in fr) == 8
    assert sum("coco112000" in t.name for _, t in fr) == 104 and sum("aoba80000" in t.name for _, t in fr) == 104
    assert not any(re.search(r"_cf8(59|6\d|7[01])_", t.name) for _, t in fr)          # cf859 .. cf871 never named
    assert "tanuki" not in "".join(t.name for _, t in lad + fr)
    for anchor, rungs in LADDER.items():
        assert rungs[0] == OLD[anchor] and len(rungs) == 4 and all(1.35 < b / a < 1.48 for a, b in zip(rungs, rungs[1:]))
    assert CODE.format(stage="ladder") != CODE.format(stage="frame")
    assert len(set(all_seeds())) == len(all_seeds()) == 8 + 13 * 8
    used = {u for d in t299c.declared_sets() for ss in d.values() for u in ss} | set(t299c.SETS["cf844"])
    assert not set(all_seeds()) & used
    assert min(s for s, _ in mine_ranges()) == 20872000 and max(e for _, e in mine_ranges()) == 20884800 + 13 * 7 + 13
    assert t302.LADDER_SEEDS[0] > 20859749 and max(t302.LADDER_SEEDS) + 13 < 20872000          # Task 302's ladder apart
    assert max(t306.LADDER_SEEDS) + 13 < 20859000
    # commands: the A side is Task 313's frame (SFNN build, this eval, 100k), the B side the named yardstick
    for c, t in lad + fr:
        a = [str(x) for x in c]
        assert a[a.index("--a-bin") + 1] == str(data / ENGINE) and a[a.index("--a-eval") + 1] == str(data / "eval_dirs" / FIN)
        assert int(a[a.index("--a-nodes") + 1]) == 100_000 and a[-2:] == ["--isready-each-game", "1"]
    coco = [c for c, t in lad if "_coco80000_" in t.name][0]
    assert [str(x) for x in coco[coco.index("--b-bin") + 1:coco.index("--b-eval") + 2]] == \
        [str(std_frame.paths()[4]), "--b-eval", str(data / COCO_DIR)]
    # AobaNNUE's and micro's frame chunks are t219_wide.chunk_list's (Task 302's frame builder) with the A side changed
    ref = [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name)) for sets, which in
           ((SETS, {"aoba": 80_000}), (CONF, {"aoba": 80_000, "micro": 62_000}))
           for c, t in w.chunk_list(FIN, 1, sets=sets, which=which, prefix_tag="", engine=data / ENGINE)]
    mine = {t.name: [str(x) for x in c] for c, t in fr}
    assert len(ref) == 96 + 16 and all(mine[t.name] == [str(x) for x in c] for c, t in ref)
    # the queue order is chunk_list's: per set, per yardstick
    assert [t.name for _, t in fr[:16]] == [t.name for _, t in frame_chunks(picks) if "_cf872_" in t.name]
    # the pick rule on this band
    r = lambda s, g=208, e=0: dict(score=s, games=g, errors=e)  # noqa: E731
    assert pick({1: r(0.80), 2: r(0.70), 3: r(0.62), 4: r(0.50)}) == (3, None)
    assert pick({1: r(0.80), 2: r(0.70), 3: r(0.60)}) == (2, None)
    assert pick({1: r(0.80), 2: r(0.66, e=1), 3: r(0.58)}) == (3, None)
    assert pick({1: r(0.90), 2: r(0.76), 3: r(0.54)}) == (None, "OUT_OF_BAND")
    assert pick({1: r(0.68), 2: r(0.55)}) == (1, None)                     # x1 can be the pick (no change needed)
    # nonce jobs and the queue job's pin
    assert "task318_" in NONCE_JOBS and "task316_" in NONCE_JOBS and "task306_" in NONCE_JOBS and "task302_" in NONCE_JOBS
    assert PARALLEL == 19 and PIN.startswith("taskset -c 0-3 ")
    assert allowed_option_files("/r") == {f"/r/{COCO_DIR}/eval_options.txt", f"/r/{t283c.MICRO_DIR}/eval_options.txt"}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # fresh_check: ranges, .part, fills, odd counts; this task's own names pass
        fresh_check(d, ["t999_x_seed20871950_n100.tsv", "t318_cf872_x_seed20872000_n100.tsv",
                        "t999_x_seed20884904_n26.tsv"])
        for bad in ("t999_x_seed20871960_n100.tsv", "t999_x_seed20872010_n100.tsv.part",
                    "t999_x_seed20884010_n100_fill020.tsv", "t999_x_seed20871951_n101.tsv",
                    "t999_x_seed20884850_n10.tsv.bad-20261207"):
            expect_stop(lambda: fresh_check(d, [bad]), "T318_NOT_FRESH")
        # ladder reading: a full chunk passes the rows (header checked separately), faults stop
        c, t = lad[0]
        t = d / t.name
        t279c.fake_tsv(t, LADDER_SEEDS[0], LADDER_GAMES)
        write_header(t, c)
        assert len(ladder_rows([(c, t)])) == LADDER_GAMES
        for bad, word in (("resign", "engine_fail"), ("win\tresign", "error\tresign")):
            t.write_text(t.read_text(encoding="utf-8").replace(bad, word, 1), encoding="utf-8")
            expect_stop(lambda: ladder_rows([(c, t)]), "T318_LADDER_FAULT")
            t279c.fake_tsv(t, LADDER_SEEDS[0], LADDER_GAMES)
            write_header(t, c)
        t279c.fake_tsv(t, LADDER_SEEDS[0], LADDER_GAMES, stop_at=20)
        write_header(t, c)
        expect_stop(lambda: ladder_rows([(c, t)]), "T318_LADDER_")
        # a header that is not the command (another A-side binary; another yardstick's nodes) stops
        t279c.fake_tsv(t, LADDER_SEEDS[0], LADDER_GAMES)
        write_header(t, c, a_bin=t257.ENGINE)
        expect_stop(lambda: ladder_rows([(c, t)]), "T318_HEADER")
        write_header(t, c, b_nodes=56_000)
        expect_stop(lambda: ladder_rows([(c, t)]), "T318_HEADER")
        # done_sha: a changed finished TSV stops
        write_header(t, c)
        dd = d / "data"
        check_done_sha(dd, [t])
        check_done_sha(dd, [t])
        t.write_text(t.read_text(encoding="utf-8").replace("\twin\t", "\tloss\t", 1), encoding="utf-8")
        expect_stop(lambda: check_done_sha(dd, [t]), "T318_TSV_CHANGED")
    selftest_switch(picks, fr)
    selftest_code_and_words()
    selftest_sealed()
    print("T318_SELFTEST ok", flush=True)


def selftest_switch(picks, fr):
    """The switch commit (12/8, report §7, after the author adopted FIN): std_frame's yardstick is this task's ladder
    picks (report §8), the Task 302 values stay under *_TASK302, and NEXT_REF names this task's frame stage (sets,
    confirmation set, prefix, adopted eval, engine, nodes) so that the first verdict finds these very TSV names."""
    assert std_frame.ANCHORS_TASK318 == {a: picks[a] for a in ROUTINE} and list(std_frame.ANCHORS_TASK318) == list(ROUTINE)
    assert std_frame.CONFIRM_ANCHORS_TASK318 == {"micro": picks["micro"]}
    assert std_frame.ANCHORS_TASK302 == {"tanuki": 160_000, "aoba": OLD["aoba"]} and \
        std_frame.CONFIRM_ANCHORS_TASK302 == {"micro": OLD["micro"]}
    nr, old = std_frame.NEXT_REF_TASK318, std_frame.NEXT_REF_TASK302
    assert (nr["task"], nr["ref"], nr["prefix"], nr["engine"], nr["nodes"]) == (TAG, FIN, PREFIX, ENGINE, 100_000)
    assert nr["sets"] == SETS and nr["confirm"] == CONF
    assert nr["anchors"] == std_frame.ANCHORS_TASK318 and \
        nr["confirm_anchors"] == {**std_frame.ANCHORS_TASK318, **std_frame.CONFIRM_ANCHORS_TASK318} and list(nr["confirm_anchors"]) == list(CONFIRM3)
    assert old["prefix"] == "t302_" and old["ref"] == "task299_fin_dl15b-k175-x8-e8-fx" and \
        set(old["sets"]) == {f"cf{k}" for k in range(846, 858)} and set(old["confirm"]) == {"cf858"}
    assert std_frame.paths()[5]["coco"] == anchor_pair("coco")
    logs = std_frame.paths()[2]
    names = {t.name for sets, which in ((nr["sets"], nr["anchors"]), (nr["confirm"], nr["confirm_anchors"]))
             for s, seeds in sets.items() for a, n in which.items()
             for t in std_frame.tsv_names(logs, nr["ref"], a, seeds=seeds, prefix=nr["prefix"] + s, nodes=n)}
    assert names == {t.name for _, t in fr} and len(names) == N_FRAME
    assert all(c[c.index("--a-bin") + 1] == std_frame.paths()[1] / nr["engine"] for c, _ in fr)
    assert nr.get("frame_pins") in (None, CODE.format(stage="frame"))   # the first verdict's commit removes the key
    import importlib.util                                         # the pre-push watch reads the same key (stats r2 low 2)
    spec = importlib.util.spec_from_file_location("yardstick_drift", Path(SCRIPT).parents[2] / "tools/yardstick_drift.py")
    drift = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drift)
    src = (Path(SCRIPT).parents[2] / drift.FRAME).read_text(encoding="utf-8")
    assert drift.frame_pin_record(src) == nr.get("frame_pins"), (drift.frame_pin_record(src), nr.get("frame_pins"))
    assert drift.frame_pin_record(src, "frame_pins_extra") == nr.get("frame_pins_extra")
    assert nr.get("frame_pins_extra") in (None, {t257.ENGINE: t257.SHA[t257.ENGINE]})   # the wide build (Codex r2 mid 2)
    assert ("frame_pins" in nr) == ("frame_pins_extra" in nr)      # both go together (Codex r3 mid 3)
    # a tool copied from an older one that still reads NEXT_REF_TASK302, or names the previous adopted eval, stops
    std_frame.check_next_ref(FIN, nr, FIN, PREFIX, current=std_frame.NEXT_REF_TASK318)
    for args in ((FIN, old, FIN, PREFIX), (old["ref"], nr, FIN, PREFIX), (FIN, nr, old["ref"], PREFIX),
                 (FIN, nr, FIN, old["prefix"]), (FIN, dict(nr), FIN, PREFIX),
                 (old["ref"], old, old["ref"], old["prefix"])):          # a whole Task 302 copy too (stats r2 mid 2)
        expect_stop(lambda: std_frame.check_next_ref(*args, current=std_frame.NEXT_REF_TASK318), "STD_FRAME_NEXT_REF_STALE")
    try:
        std_frame.check_next_ref(FIN, current=std_frame.NEXT_REF_TASK318)   # no default for the dict it reads
        raise AssertionError("check_next_ref ran without the dict, ref and prefix")
    except TypeError:
        pass
    # the switch of 2026-12-30: no reference games at the present yardstick, so a tool reading NEXT_REF stops
    for args in ((FIN, std_frame.NEXT_REF, FIN, PREFIX), (None, std_frame.NEXT_REF, None, None), (FIN, nr, FIN, PREFIX)):
        expect_stop(lambda: std_frame.check_next_ref(*args), "STD_FRAME_NO_NEXT_REF")


def selftest_code_and_words():
    """reviewer-stats r1 mid 1: the frame's first start writes its own fingerprints (a shared file changed after the
    ladder does not stop it), a later frame start with other code stops. Codex r1 mid 2: the after-games checks stop
    with their own words, an ssh failure as T318_XEON_UNREACHABLE."""
    import tempfile
    global fingerprints, check_option_files
    real_fp, real_opt = fingerprints, check_option_files
    real = (t306.check_coco, t283c.check_micro, t257.check_frame, t257.check_frame_xeon)
    fp = {"x.py": "1"}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            fingerprints = lambda repo, data: dict(fp)  # noqa: E731
            assert check_code(d, d, "ladder") == "FIRST" and check_code(d, d, "ladder") == "RESUME"
            fp["x.py"] = "2"                                   # a shared file changed between the stages
            expect_stop(lambda: check_code(d, d, "ladder"), "T318_CODE_CHANGED")
            fp["experiments/alphazero/t318_recalibrate.py"] = "9"       # the tool changed between the stages: stops
            expect_stop(lambda: check_code(d, d, "frame"), "T318_CODE_CHANGED since the ladder")
            del fp["experiments/alphazero/t318_recalibrate.py"]
            fp["stamp"] = "other"                                        # another net / stamp: stops
            expect_stop(lambda: check_code(d, d, "frame"), "T318_CODE_CHANGED since the ladder")
            del fp["stamp"]
            assert check_code(d, d, "frame") == "FIRST" and check_code(d, d, "frame") == "RESUME"
            assert json.loads((d / CODE.format(stage="frame")).read_text(encoding="utf-8"))["differs_from_ladder"] == ["x.py"]
            fp["x.py"] = "3"
            expect_stop(lambda: check_code(d, d, "frame"), "T318_CODE_CHANGED")
            lines = (d / STARTS).read_text(encoding="utf-8").split("\n")
            assert [ln.split("\t")[1:] for ln in lines if ln] == [["ladder", "FIRST"], ["ladder", "RESUME"],
                                                                 ["frame", "FIRST"], ["frame", "RESUME"]]
            # after the games: the words
            t257.check_frame = lambda: None
            t257.check_frame_xeon = lambda: None
            t283c.check_micro = lambda xeon: None

            def coco_bad(xeon):
                raise SystemExit("T306_COCO_FILES differ from their pins: ['xeon:x']")

            def coco_down(xeon):
                raise SystemExit("T306_XEON_UNREACHABLE rc=255 while checking COCO")

            def micro_missing(xeon):
                raise SystemExit("T283C_XEON_UNREACHABLE rc=1 while checking micro")
            t306.check_coco = lambda xeon: None
            t283c.check_micro = micro_missing
            expect_stop(lambda: after_games([]), "T318_PINS_AFTER")
            t283c.check_micro = lambda xeon: None
            t306.check_coco = coco_bad
            expect_stop(lambda: after_games([]), "T318_PINS_AFTER")
            expect_stop(lambda: check_pins(False), "T318_PINS ")
            t306.check_coco = coco_down
            expect_stop(lambda: after_games([]), "T318_XEON_UNREACHABLE")

            def frame_down():
                raise SystemExit("T257_XEON_UNREACHABLE rc=255 while checking the frame")
            t257.check_frame_xeon = frame_down
            expect_stop(lambda: after_games([]), "T318_XEON_UNREACHABLE")

            def frame_missing():
                raise SystemExit("T257_XEON_UNREACHABLE rc=1 while checking the frame")
            t257.check_frame_xeon = frame_missing
            expect_stop(lambda: after_games([]), "T318_PINS_AFTER")
        finally:
            fingerprints, check_option_files = real_fp, real_opt
            t306.check_coco, t283c.check_micro, t257.check_frame, t257.check_frame_xeon = real


def write_header(t, c, a_bin=None, b_nodes=None):
    """Replace a fake TSV's first two lines with the harness's header for command c (as the Xeon writes it)."""
    import xeon_frame
    data = std_frame.paths()[1]
    a = [str(x) for x in c]
    rel = lambda p: os.path.relpath(p, data)  # noqa: E731
    R = xeon_frame.REMOTE
    h0 = (f"yane-vs-yane-ex bin_a={R}/{a_bin or ENGINE} eval_dir_a(cand)={R}/eval_dirs/{FIN} "
          f"bin_b={R}/{rel(a[a.index('--b-bin') + 1])} eval_dir_b(base)={R}/{rel(a[a.index('--b-eval') + 1])} "
          f"seed={a[a.index('--seed') + 1]} max_games={a[a.index('--games') + 1]} opening_plies=6 max_plies=320 "
          f"isready_each_game=1")
    h1 = (f"yane_options=USI_OwnBook:false,Threads:1 extra_a=[] extra_b=[] go_a='go nodes 100000' "
          f"go_b='go nodes {b_nodes or a[a.index('--b-nodes') + 1]}'")
    lines = t.read_text(encoding="utf-8").splitlines()
    t.write_text("\n".join([h0, h1, *lines[2:]]) + "\n", encoding="utf-8")


def selftest_sealed():
    """frame_sealed: frame()'s prints, stderr and a child's output go to the sealed file; the queue log gets only START
    and the fixed DONE line, or FAILED <type> <first word> (as Task 302's)."""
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
            print("T318_FILL round 1 chunks=1 t318_cf872_x_n100_fill092.tsv", flush=True)
            print("score=0.640", file=sys.stderr, flush=True)
            subprocess.run(["echo", "child t318_cf872_fill"], check=True)

        def bad():
            print("T318_FILL round 1 chunks=2", flush=True)
            raise SystemExit("T318_FRAME_FAULT t318_cf872_x.tsv: 1 error games")

        std_frame.paths = lambda: (real_paths()[0], d, d, *real_paths()[3:])
        try:
            rc, text = run(ok)
            assert rc == 0 and "fill" not in text.lower() and "score" not in text and "chunks=216 games=21600" in text, text
            rc, text = run(bad)
            assert rc == 1 and "T318_FRAME_FAILED SystemExit T318_FRAME_FAULT" in text and "cf872" not in text, text
            sealed_text = (d / SEALED_OUT).read_text(encoding="utf-8")
            assert "fill092" in sealed_text and "score=0.640" in sealed_text and "child" in sealed_text
        finally:
            frame, std_frame.paths = real_frame, real_paths


def main():
    cmd_ = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd_ == "preflight":
        p = std_frame.paths()[1] / PICKS
        preflight(xeon="--local" not in sys.argv,
                  picks=(lambda g: None if g["flags"] else g["picks"])(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None)
    elif cmd_ == "frame":
        frame_sealed()
    elif cmd_ == "enqueue":
        stages = [s for s in sys.argv[2:] if s in JOBS] or list(JOBS)
        if any(s not in JOBS for s in sys.argv[2:]):
            stop(f"T318: enqueue takes ladder and / or frame, not {sys.argv[2:]}")
        enqueue(tuple(stages))
    elif cmd_ in ("ladder", "selftest", "faults", "match"):
        globals()[cmd_]()
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
