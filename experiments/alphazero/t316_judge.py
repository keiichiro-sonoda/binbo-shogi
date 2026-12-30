#!/usr/bin/env python3
"""Task 316 section 3.1 (reports/task316_half512.md): the data's worth d_data = Elo(Task 315's eval) - Elo(this eval),
this eval being task316_fin_dk15b-half-hkp512-e16 (HalfKP 512, half of Task 315's rows for 16 epochs, the same updates).

  games  ONLY this eval is played here, on Task 315's verdict's sets cf859 .. cf870 with the same openings (each set's
         chunk seeds 20,000,000 + 1000k + 100i), tanuki- @160k and AobaNNUE @56k (fixed), 100k nodes, the wide AVX2
         build (t257.ENGINE), --isready-each-game 1: Task 315's candidate commands with --a-eval changed (checked),
         192 chunks x 100 games, 9,600 opening pairs. The adopted eval is not played.
  side   Task 315's side is its verdict's candidate games (t315_ chunks and fills) read as they are, never played again:
         540 and 541 ended with 0, its frame_records start / xeon / decide same and no differ, each file the sha256 its
         games job recorded, 100 games a chunk, the per-yardstick Elo equal to its results file's (1e-9), the openings
         the same as this eval's, chunk by chunk (seed, opening, colour).
  read   d_data = t260.delta(Task 315's pair scores, this eval's) (Elo of the mean pair score of each); the interval is
         the 2.5 / 97.5 percentiles of 10,000 draws of the 4,800 openings, both evals' pairs of both yardsticks of an
         opening drawn together, seed 31603316. DATA_GAIN if lo > 0, DATA_LOSS if hi < 0, else DATA_NOT_SHOWN (an end
         within 1e-9 of 0 counts as 0). No word (a description only) unless (1) the fixed records
         (logs/task252_models.json sha256 42ab2984..., t257.SHA's json.dumps(sort_keys=True) sha256 4b765590...) were
         the same at this tool's start, before each of its Xeon jobs and at the reading, and Task 315's frame_records
         are all same, and (2) the yardstick side of both sides' TSV headers (bin_b, eval_dir_b, go_b, yane_options,
         extra_b) is one and the same per yardstick.
  described  the range d_data +- 1.96 sqrt(SE^2 + 7.6^2) (SE = the interval's width / 3.92), d_data per yardstick
         (pair draws, seeds 31603326 tanuki, 31603327 aoba), both evals' Elo per yardstick, d_data of the first six and
         the last six sets (points), the correlation of the two evals' per-opening scores.

A copy of t315_judge.py (reviewed j1-j5, running since 12/6 12:19; imported here, never modified). Changed: one side
only (cand_chunks checked against t315_judge's candidate commands), Task 315's side read (load_315) instead of played,
the fresh check (names and seed ranges of cf859 .. cf870 other than t315_ and t316_), the reading, the names (t316_,
T316J_, task316_judge, work/task316/judge, 550 / 551), the light local work on CPU 0-3 (the main machine's 4-27 may be
in a clock match).

Task 315's side may be read only after its verdict was opened (report section 3.1): start, preflight and decide stop
with T316J_T315_NOT_OPENED unless section 10 of HEAD's reports/task315_full512.md has the opening's line in the fixed
form "- `T315_OPENED` YYYY-MM-DD HH:MM:SS 主の語 `WORD` ..." (opened_in).

Sealed (as t315_judge): the monitor page hides t316_ TSVs (sealed_prefixes.txt), the games job's whole output goes to
work/task316/judge/games.txt, the queue log gets fixed marks only (T316J_JOB_DONE task316_judge, T316J_GAMES_DONE, or
T316J_GAMES_STOPPED); decide writes the results file and prints only T316J_RECORDS decide, T316J_RESULT written (or
T316J_READ_STOPPED).

    python t316_judge.py selftest       names, commands, the rules on made-up numbers (no network, no real games)
    python t316_judge.py preflight      Task 315's opening, names, fresh check here and on the Xeon, frame pins,
                                        Task 315's side (no game)
    python t316_judge.py start          once: the watched code, the engine and the net (needs everything committed)
    python t316_judge.py games          the Xeon: the 192 chunks, then the fills (a queue job)
    python t316_judge.py decide         once: the verdict (logs/task316_judge_results.json)
    python t316_judge.py enqueue games|decide
    python t316_judge.py match          MATCH / DIFFER of the t316_ TSVs here and on the Xeon (no names, no counts)
"""

from __future__ import annotations

import os
import sys


def pin_light():
    """Every command runs on CPU 0-3 at nice 19, however it is called, before any heavy import (Codex j1 high, j2 high:
    preflight and match by hand must not land on 4-27, where a clock match may run)."""
    os.sched_setaffinity(0, {0, 1, 2, 3})
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))


if __name__ == "__main__":
    pin_light()

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np  # noqa: E402

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402  (chunk_list: the frame's commands; never modified)
import t257_guarded512 as t257  # noqa: E402
import t260_time2x as t260  # noqa: E402  (delta / compare: BOOT 10,000)
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: rows_of, stack, fills_needed; never modified)
import t302_recalibrate as t302  # noqa: E402  (sha_file, error_games; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, imported_files, not_head, sha256; never modified)
import t315_judge as t315j  # noqa: E402  (Task 315's verdict tool: its side, read as it is; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task316"
WORK = "work/task316/judge"
PREFIX = "t316_"
FIN = "task316_fin_dk15b-half-hkp512-e16"
FIN_STAMPS = "work/task316/exports.json"                   # the training run's export record
ENGINE = t315j.ENGINE                                      # engines/yaneuraou_wide/wide-avx2 (the frame's build)
ENGINE_SHA = t315j.ENGINE_SHA                              # d18183f6...
SETS = t315j.SETS                                          # cf859 .. cf870, Task 315's verdict's sets
ANCHORS = {"tanuki": 160_000, "aoba": 56_000}             # fixed (section 3.1), whatever std_frame.ANCHORS_TASK302 is
ROUTINE = ("tanuki", "aoba")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 192
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 9,600
BOOT_SEED = 31603316
ANCHOR_SEEDS = {"tanuki": 31603326, "aoba": 31603327}
SIGMA = 7.6                                                # SD of two seeds' difference (Task 290's estimate), described
EPS_ELO = 1e-9
WORDS = ("DATA_GAIN", "DATA_LOSS", "DATA_NOT_SHOWN")
PARALLEL = 19                                              # 1 GB hash: at most 19 games at once on the Xeon
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
RECORDS_SHA = t315j.RECORDS_SHA                            # section 3.1 (1): the same fixed records as Task 315's
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t316_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
RECORDS = f"{WORK}/frame_records"                         # marks of the fixed records' checks (no count, no result)
RECORDS_JOBS = f"{WORK}/records_by_job"                    # sealed: one file per Xeon job's check (fills too)
RESULT = "task316_judge_results.json"
T315_REPORT = "reports/task315_full512.md"
GAMES_JOB = "550_t316_judge_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("551_t316_judge_decide.sh", ("decide",))}
T315_JOBS = (t315j.GAMES_JOB, t315j.JOBS["decide"][0])     # 540, 541: both must have ended with 0
PIN = "taskset -c 0-3 nice -n 19"                          # light work (ssh, rsync, the reading); 4-27 may be a clock match
NONCE_JOBS = (*t315j.NONCE_JOBS, "task316_")


def stop(msg):
    raise SystemExit(f"T316J: {msg}")


# ---------------------------------------------------------------- chunks
def cand_chunks(_data=None):
    """This eval's 192 chunks: Task 315's verdict's candidate commands (t315_judge.cand_chunks, the same sets, seeds,
    yardsticks, engine and options) with --a-eval changed, nothing else (checked), named t316_<set>_<FIN>_..."""
    data = std_frame.paths()[1]
    if std_frame.ANCHORS_TASK302 != ANCHORS:
        stop(f"std_frame.ANCHORS_TASK302 {std_frame.ANCHORS_TASK302} is not section 3.1's {ANCHORS}")
    out = []
    mine = [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(FIN, 1, sets=SETS, which=ANCHORS, prefix_tag="", engine=data / ENGINE)]
    theirs = t315j.cand_chunks()
    if len(mine) != len(theirs) or len(mine) != N_CHUNKS or len({t.name for _, t in mine}) != N_CHUNKS:
        stop(f"{len(mine)} chunks, expected {N_CHUNKS} unique and as many as Task 315's")
    for (c, t), (d, u) in zip(mine, theirs):
        a, b = [str(x) for x in c], [str(x) for x in d]
        if len(a) != len(b) or [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [b.index("--a-eval") + 1] or \
                a[a.index("--a-eval") + 1] != str(data / "eval_dirs" / FIN) or \
                t.name != PREFIX + u.name[len(t315j.PREFIX):].replace(t315j.FIN, FIN) or u.name.count(t315j.FIN) != 1:
            stop(f"{t.name}: not Task 315's candidate command with --a-eval changed")
        out.append((c, t))
    return out


CHUNK_KEY = t315j.CHUNK_KEY
opening_keys = t315j.opening_keys          # (seed, pair) groups: each opening once per yardstick (checked there)
header = t315j.header
header_problem = t315j.header_problem
fill_cmd = t315j.fill_cmd
fills_of = t315j.fills_of
headers_problem = t315j.headers_problem
own_side_problem = t315j.own_side_problem  # the header but the yardstick side (that goes to settings_problem, Codex j1 mid)
anchor_of = t315j.anchor_of
yardstick_sides = t315j.yardstick_sides


# ---------------------------------------------------------------- the fresh check (section 3.1)
SEED_TSV = t315j.SEED_TSV
SET_NAME = t315j.SET_NAME
OWNERS = (t315j.PREFIX, PREFIX)            # Task 315's verdict and this one share cf859 .. cf870 (section 3.1)


def fresh_check(logs, remote_names=()):
    """cf859 .. cf870's openings are Task 315's verdict's and this one's: no TSV here or on the Xeon (.tsv, .tsv.part,
    .tsv.bad-...) but t315_ and t316_ names one of these sets or draws an opening of the chunks they use (a TSV with
    seed s and n games draws s .. s + ceil(n/2) - 1; each chunk draws its own 50). cf871 (Task 315's reserved
    confirmation set) is not this tool's and is not checked here. Names only, no result."""
    mine = sorted((s, s + GAMES // 2) for ss in SETS.values() for s in ss)
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        if name.startswith(OWNERS):
            continue
        m, k = SEED_TSV.search(name), set(SET_NAME.findall(name))
        if (m and overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2))) or (k & set(SETS)):
            other.append(name)
    if other:
        chunks = sorted({re.sub(r"(_fill\d+)?\.tsv.*$", "", x) for x in other})
        stop(f"T316J_NOT_FRESH cf859 .. cf870 were named or drawn by another task: {chunks[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T316J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the fixed records (section 3.1 (1))
records_now = t315j.records_now


def note_records(data, where, job=None):
    """As t315_judge.note_records (no line per Xeon job in what may be read; a differ is never overwritten), in WORK."""
    same = records_now() == RECORDS_SHA
    word = "same\n" if same else "differ\n"
    if where == "xeon":
        d = data / RECORDS_JOBS
        d.mkdir(parents=True, exist_ok=True)
        (d / job).write_text(word, encoding="utf-8")
        if not same:
            (d / "differ").write_text("differ\n", encoding="utf-8")
    elif where in ("start", "decide"):
        d = data / RECORDS
        d.mkdir(parents=True, exist_ok=True)
        (d / where).write_text(word, encoding="utf-8")
        if not same:
            (d / "differ").write_text("differ\n", encoding="utf-8")
    else:
        stop(f"note_records: {where}")
    print(f"T316J_RECORDS {where} {'same' if same else 'differ'}", flush=True)
    return same


def xeon_marks(data):
    """At the games job's end: frame_records/xeon = same if every Xeon job's check was same, else differ (+ differ)."""
    jobs = sorted((data / RECORDS_JOBS).glob("task316_judge*"))
    same = bool(jobs) and all(f.read_text(encoding="utf-8").strip() == "same" for f in jobs) and \
        not (data / RECORDS_JOBS / "differ").exists()
    d = data / RECORDS
    d.mkdir(parents=True, exist_ok=True)
    (d / "xeon").write_text("same\n" if same else "differ\n", encoding="utf-8")
    if not same:
        (d / "differ").write_text("differ\n", encoding="utf-8")
    return same


def records_all_same(data, records=RECORDS):
    """True when the start, the Xeon jobs and the reading were checked, each same, and no differ mark."""
    d = data / records
    read = lambda n: (d / n).read_text(encoding="utf-8").strip() if (d / n).is_file() else None  # noqa: E731
    return all(read(n) == "same" for n in ("start", "xeon", "decide")) and not (d / "differ").exists()


# ---------------------------------------------------------------- Task 315's verdict must be open (section 3.1)
OPENED_LINE = re.compile(r"^- `T315_OPENED` \d{4}-\d\d-\d\d \d\d:\d\d:\d\d 主の語 `(STRONGER|NOT_SHOWN|WEAKER)`",
                         re.MULTILINE)


def opened_in(text):
    """Section 10 of Task 315's report has its opening's line, in the fixed form (a bullet starting the line):
        - `T315_OPENED` YYYY-MM-DD HH:MM:SS 主の語 `WORD` ...
    (Codex j1 mid: a main word alone is not the opening's record; Codex j2 mid: nor a plan sentence naming the mark.)"""
    text = re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL)   # Codex j3/j4 mid: fenced code blocks
    i = text.find("\n## 10.")                                                # (examples, headings in them) are not read
    if i < 0:
        return False
    j = text.find("\n## ", i + 1)
    return bool(OPENED_LINE.search(text[i:j if j > 0 else None]))


def check_t315_opened(repo):
    r = subprocess.run(["git", "show", f"HEAD:{T315_REPORT}"], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0 or not opened_in(r.stdout):
        stop(f"T316J_T315_NOT_OPENED HEAD's {T315_REPORT} has no `T315_OPENED` line with its main word in section 10: Task 315's side is "
             f"read only after its verdict was opened and recorded")


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t316_judge.py")]
    files += ["experiments/alphazero/t316_judge_run.sh", "scripts/env.sh"]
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
        stop(f"T316J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t309.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T316J_NOT_SEALED add {PREFIX} to {t309.SEALED_PREFIXES} before any game")


def preflight():
    """No game: Task 315's opening, the names, the commands, the fresh check here and on the Xeon, the frame pins here
    and on the Xeon, Task 315's side (strict: its records all same), the fixed records (printed, not logged)."""
    repo, data, logs, *_ = std_frame.paths()
    check_t315_opened(repo)
    chunks = cand_chunks()
    t257.check_frame()
    t257.check_frame_xeon()
    if t309.sha256(data / ENGINE) != ENGINE_SHA:
        stop(f"{ENGINE} is not the frame's build")
    left = xeon_frame.remote_option_files(chunks)
    if left:
        stop(f"T316J_OPTION_FILES on the Xeon: {left}")
    fresh_check(logs, remote_tsv_names())
    load_315(data, strict=True)
    done = sum(t106.complete(t) for _, t in chunks)
    print(f"T316J_PREFLIGHT ok chunks={len(chunks)} finished={done} records_same={records_now() == RECORDS_SHA}",
          flush=True)


def mark_start(repo, data):
    """Once: Task 315's opening, the commit, the watched files, the engine and the net (the recorded one), Task 315's
    side read before any game (strict), the fresh check."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    check_t315_opened(repo)
    files = watched(repo)
    if git("status", "--porcelain", "--", *files).strip():
        stop("watched code is not committed")
    odd = t309.not_head(repo, files)
    if odd:
        stop(f"watched files are not HEAD's content: {odd[:5]}")
    sealed_ok(data)
    if t309.sha256(data / ENGINE) != ENGINE_SHA:
        stop(f"{ENGINE} is not the frame's build")
    net = t309.sha256(data / "eval_dirs" / FIN / "nn.bin")
    if not fin_stamp(data) or net != fin_stamp(data):
        stop(f"{FIN}'s nn.bin is not the exported one")
    cand_chunks()
    load_315(data, strict=True)                 # section 3.1: Task 315's side is usable before any game
    fresh_check(std_frame.paths()[2], remote_tsv_names())
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        note_records(data, "start")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T316J_START_HEAD {check_code(repo, data)['head']} chunks={N_CHUNKS} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(mine, job, start):
    """One remote job: the frame pins here and on the Xeon, the records noted, this eval's net copied and answering one
    clean readyok with the wide build (both sha256 as recorded), then Task 250's lock, pre_import and remote_run."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T316J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    note_records(data, "xeon", job)
    left = xeon_frame.remote_option_files(mine)
    if left:
        stop(f"T316J_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{FIN}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(t315j.ready_sh(FIN), check=False, capture=True)
    why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], start["net"]])
    print(f"T316J_XEON_READY {job} cand {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T316J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, FIN, mine, PARALLEL, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T316J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T316J_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T316J_[A-Z0-9_]+|T315J_[A-Z0-9_]+|T313J_[A-Z_]+|T279C|T250_[A-Z_]+|T302_[A-Z_]+|T257)")
CHUNK_NAME = re.compile(r"(t31[56]_cf8\d\d_\S+?_n100)")


def stop_line(e):
    """The one line a person may read after a stop: a fixed code and the chunk's name only, no number from the text."""
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


hide_fill = t315j.hide_fill


def check_used_sha(data, tsvs, records=None):
    for t in tsvs:
        rec = (records or data / DONE_SHA) / (t.name + ".sha256")
        if not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(t):
            stop(f"T316J_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


def own_tsvs(logs):
    return sorted(logs.glob(f"{PREFIX}*.tsv"))


def check_done_sha(data, tsvs):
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
        stop(f"T316J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def chunk_rows(c, t):
    """A chunk with its fills: all 100 games, no fault game (t302.frame_stack's rule, with this task's word)."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T316J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t302.error_games(rows):
        stop(f"T316J_FAULT {t.name}: error games (with its fills)")
    return rows


def games():
    """The 192 chunks in one job, then up to FILL_ROUNDS rounds of fills, then GAMES_DONE."""
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    out = data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with t315j.t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            fresh_check(logs, remote_tsv_names())
            chunks = cand_chunks()
            check_done_sha(data, own_tsvs(logs))
            xeon(chunks, "task316_judge", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill (t302's order)
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T316J_FAULT {t.name}: {str(e)[:80]}")
                if t302.error_games(rows):
                    stop(f"T316J_FAULT {t.name}: {t302.error_games(rows)} error games")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T316J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T316J_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
                xeon(fills, f"task316_judge_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(chunk_rows(c, t)) != GAMES:
                    stop(f"T316J_SHORT {t.name}")
            check_code(repo, data)
            xeon_marks(data)                            # once, at the end (no time per fill job)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T316J_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T316J_JOB_DONE task316_judge", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T316J_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- Task 315's side (section 3.1, read as it is)
def opening_rows_key(rows):
    return [(r["opening_seed"], r["opening"], r["color"]) for r in rows]


def per_anchor_elo(scores, names):
    elo = t257.g.t240.elo
    per = GAMES // 2
    out = {}
    for y in ROUTINE:
        i = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) == y])
        out[y] = float(elo(np.mean(scores[i])))
    return out


def t315_elos(path):
    """Task 315's verdict's per-yardstick Elo of its candidate, finite."""
    try:
        got = json.loads(path.read_text(encoding="utf-8"))["per_anchor"]
        want = {y: float(got[y]["elo"]["candidate"]) for y in ROUTINE}
    except (OSError, ValueError, KeyError, TypeError):
        stop("T316J_T315_RESULT_UNREADABLE")
    if not all(np.isfinite(v) for v in want.values()):
        stop("T316J_T315_RESULT_NONFINITE")
    return want


def elos_problem(scores, names, want):
    got = per_anchor_elo(scores, names)
    return [y for y in ROUTINE if not abs(got[y] - want[y]) <= 1e-9]


def t315_records_ok(data):
    """Task 315's frame_records all same; an unreadable mark counts as not same (Codex j3 mid: a description at the
    reading, a stop before any game), never an exception."""
    try:
        return t315j.records_all_same(data)
    except (OSError, ValueError):
        return False


def load_315(data, strict=False, keys=None):
    """Task 315's candidate side as its verdict read it: 540 and 541 ended with 0, each file the sha256 its games job
    recorded, the headers the commands, 100 games a chunk, 9,600 pairs, the per-yardstick Elo its results file's
    (1e-9). strict (before any game): its frame_records must be all same, else stop. keys (at the reading): this
    eval's per-chunk (seed, opening, colour) lists, which Task 315's must equal. Returns (scores, names, chunks,
    its records all same)."""
    done = data / "work/queue/xeon/done"
    for job in T315_JOBS:
        rc = done / (job + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T316J_T315_RC {job} did not end with 0")
    rec_ok = t315_records_ok(data)
    if strict and not rec_ok:
        stop("T316J_T315_RECORDS Task 315's frame_records are not all same (or a differ)")
    cand = t315j.cand_chunks()
    if [t for _, t in cand if not t106.complete(t)]:
        stop("T316J_T315_INCOMPLETE a Task 315 chunk is not complete")
    for c, t in cand:
        if any(own_side_problem(c, f, ENGINE, f"eval_dirs/{t315j.FIN}") for f in (t, *fills_of(t))):
            stop(f"T316J_T315_HEADER {t.name}")
    t315j.check_used_sha(data, [p for _, t in cand for p in (t, *fills_of(t))])
    rows = [t315j.chunk_rows(c, t) for c, t in cand]
    if any(len(r) != GAMES for r in rows):
        stop("T316J_T315_SHORT a Task 315 chunk does not stack to its 100 games")
    if keys is not None and [opening_rows_key(r) for r in rows] != keys:
        stop("T316J_T315_OPENINGS Task 315's candidate games do not play this eval's openings, chunk by chunk")
    a = t315j.pair_scores(rows)
    if len(a) != N_PAIRS or np.isnan(a).any():
        stop("T316J_T315_PAIRS Task 315's pairs are not 9,600")
    names = [t.name for _, t in cand]
    if elos_problem(a, names, t315_elos(std_frame.paths()[2] / t315j.RESULT)):
        stop("T316J_T315_ELO_DIFFERS Task 315's side does not read as its verdict did")
    return a, names, cand, rec_ok


def load_own(data):
    cand = cand_chunks()
    missing = [t.name for _, t in cand if not t106.complete(t)]
    if missing:
        stop(f"T316J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for c, t in cand:
        if any(own_side_problem(c, f, ENGINE, f"eval_dirs/{FIN}") for f in (t, *fills_of(t))):
            stop(f"T316J_HEADER {t.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand for p in (t, *fills_of(t))])
    rows = [chunk_rows(c, t) for c, t in cand]
    short = [t.name for (c, t), r in zip(cand, rows) if len(r) != GAMES]
    if short:
        stop(f"T316J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
    a = t315j.pair_scores(rows)
    if len(a) != N_PAIRS or np.isnan(a).any():
        stop(f"{len(a)} pairs, expected {N_PAIRS} with none missing")
    return a, [t.name for _, t in cand], cand, [opening_rows_key(r) for r in rows]


def settings_problem(c315, c316):
    """None if the two sides' yardstick settings (headers of chunks and fills) are one and the same per yardstick."""
    a, b = yardstick_sides(c315, anchor_of), yardstick_sides(c316, anchor_of)
    if a != b or len(a) != len(ROUTINE):
        return "the yardstick side of the TSV headers differs between Task 315 and this task"
    return None


# ---------------------------------------------------------------- the verdict (section 3.1)
def verdict(lo, hi):
    return WORDS[0] if lo > EPS_ELO else (WORDS[1] if hi < -EPS_ELO else WORDS[2])


def judge(a315, a316, names, word_ok, why):
    """d_data = Elo(Task 315) - Elo(this), the opening bootstrap (t315_judge.compare_openings: both yardsticks' pairs of
    an opening drawn together, one draw for both evals), the word (None unless word_ok) and the descriptions."""
    main = t315j.compare_openings(a315, a316, names, BOOT_SEED)
    lo, hi = main["ci"]
    res = dict(task=TAG, candidate=FIN, compared=t315j.FIN, sets=list(SETS), anchors=ANCHORS,
               d_data=main["delta"], ci=main["ci"], pairs=main["pairs"], openings=main["openings"], unit=main["unit"])
    res["verdict"] = verdict(lo, hi) if word_ok else None
    res["described_only"] = None if word_ok else why
    se = (hi - lo) / (2 * 1.96)
    half = 1.96 * (se * se + SIGMA ** 2) ** 0.5
    res["with_training_noise"] = dict(se=se, sigma=SIGMA, range=[main["delta"] - half, main["delta"] + half],
                                      note="a description: one seed on each side; sigma 7.6 is the SD of two seeds' "
                                           "difference (Task 290), not checked for two runs from the same seed")
    per = GAMES // 2
    elo = t257.g.t240.elo
    res["per_anchor"] = {}
    for y in ROUTINE:
        idx = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) == y])
        r = t260.compare(a315[idx], a316[idx], ANCHOR_SEEDS[y])
        r["elo"] = {"task315": float(elo(np.mean(a315[idx]))), "task316": float(elo(np.mean(a316[idx])))}
        res["per_anchor"][y] = r
    res["elo"] = {"task315": float(elo(np.mean(a315))), "task316": float(elo(np.mean(a316)))}
    halves = {}
    for label, part in (("first_six", list(SETS)[:6]), ("last_six", list(SETS)[6:])):
        idx = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names)
                              if SET_NAME.findall(n)[0] in part])
        halves[label] = dict(sets=part, d_data=float(elo(np.mean(a315[idx])) - elo(np.mean(a316[idx]))))
    res["halves"] = halves
    groups = np.array(opening_keys(names))
    s315, s316 = a315[groups].mean(axis=1), a316[groups].mean(axis=1)
    res["opening_score_correlation"] = float(np.corrcoef(s315, s316)[0, 1])
    return res


def decide():
    """Once (results file written with os.link; an O_EXCL lock stops two at once). Only fixed lines go out."""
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
        check_t315_opened(repo)
        if not (data / GAMES_DONE).exists():
            stop(f"T316J_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T316J_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        note_records(data, "decide")
        rec_ok = records_all_same(data)
        try:
            a316, names, cand, keys = load_own(data)
            a315, _names315, c315, rec315 = load_315(data, keys=keys)
            settings = settings_problem(c315, cand)
            why = [x for x in (None if rec_ok else f"this tool's fixed records differ ({RECORDS})",
                               None if rec315 else "Task 315's frame_records are not all same",
                               settings) if x]
            res = judge(a315, a316, names, not why, "; ".join(why) or None)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T316J_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   records_all_same=rec_ok, t315_records_all_same=rec315, settings_problem=settings,
                   boot_seed=BOOT_SEED, anchor_seeds=ANCHOR_SEEDS, boot=t260.BOOT, eps_elo=EPS_ELO,
                   at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T316J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


already_done = t315j.already_done


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T316J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        mark = (data / GAMES_DONE) if key == "games" else (std_frame.paths()[2] / RESULT)
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark.exists()):
            print(f"T316J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T316J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t316_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T316J_ENQUEUED {job}", flush=True)


def match():
    """The t316_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t302.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T316J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T316J_MATCH {'MATCH' if t302.digest_lines(here) == t302.digest_lines(there) else 'DIFFER'} "
          f"{t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test
def selftest():
    """No network, no game, no real TSV or result read (Task 315's are not opened by this test). The bootstrap runs at
    200 draws here (10,000 only in decide)."""
    import tempfile
    from pathlib import Path
    t260.BOOT = 200
    repo, data, logs, *_ = std_frame.paths()
    assert os.sched_getaffinity(0) == {0, 1, 2, 3} and os.nice(0) == 19      # pin_light (Codex j1/j2 high)
    assert N_CHUNKS == 192 and N_PAIRS == 9600 and list(SETS) == [f"cf{k}" for k in range(859, 871)]
    assert all(SETS[f"cf{k}"] == tuple(20_000_000 + 1000 * k + 100 * i for i in range(8)) for k in range(859, 871))
    assert ANCHORS == t315j.ANCHORS == std_frame.ANCHORS_TASK302 and ROUTINE == t315j.ROUTINE
    assert ENGINE == "engines/yaneuraou_wide/wide-avx2" and ENGINE_SHA.startswith("d18183f6")
    assert RECORDS_SHA["logs/task252_models.json"].startswith("42ab2984") and RECORDS_SHA["t257.SHA"].startswith("4b765590")
    assert "task316_" in NONCE_JOBS and "task315_" in NONCE_JOBS
    assert all(n.startswith(("550_", "551_")) for n, _ in JOBS.values()) and T315_JOBS == (
        "540_t315_judge_games.sh", "541_t315_judge_decide.sh")
    assert BOOT_SEED == 31603316 and ANCHOR_SEEDS == {"tanuki": 31603326, "aoba": 31603327} and SIGMA == 7.6
    cand, theirs = cand_chunks(), t315j.cand_chunks()
    for (c, t), (d, u) in zip(cand, theirs):
        a, b = [str(x) for x in c], [str(x) for x in d]
        assert [i for i, (p, q) in enumerate(zip(a, b)) if p != q] == [a.index("--a-eval") + 1], t.name
        assert a[a.index("--a-eval") + 1] == str(data / "eval_dirs" / FIN) and a[-2:] == ["--isready-each-game", "1"]
        assert a[a.index("--a-bin") + 1] == str(data / ENGINE) and a[a.index("--a-nodes") + 1] == str(std_frame.NODES)
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)])
        assert t.name.startswith(PREFIX) and FIN in t.name and t315j.FIN not in t.name
        assert CHUNK_KEY.search(t.name).groups() == CHUNK_KEY.search(u.name).groups()
    assert sum(anchor_of(t.name) == "tanuki" for _, t in cand) == N_CHUNKS // 2
    # the verdict rules on made-up numbers
    assert verdict(0.5, 9) == "DATA_GAIN" and verdict(-9, -0.5) == "DATA_LOSS" and verdict(-1, 1) == "DATA_NOT_SHOWN"
    assert verdict(1e-10, 5) == "DATA_NOT_SHOWN" and verdict(-5, -1e-10) == "DATA_NOT_SHOWN"
    rng = np.random.default_rng(1)
    names = [t.name for _, t in cand]
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    a = np.clip(b + 0.1, 0, 1)
    elo_ = t257.g.t240.elo
    r = judge(a, b, names, True, None)
    assert r["verdict"] == "DATA_GAIN" and r["pairs"] == N_PAIRS and r["openings"] == N_PAIRS // 2 and r["ci"][0] > 0
    assert abs(r["d_data"] - (float(elo_(np.mean(a))) - float(elo_(np.mean(b))))) < 1e-9
    assert judge(b, a, names, True, None)["verdict"] == "DATA_LOSS"
    r0 = judge(b, b, names, True, None)
    assert r0["verdict"] == "DATA_NOT_SHOWN" and r0["d_data"] == 0.0 and r0["ci"] == [0.0, 0.0]   # one draw, both evals
    assert judge(a, b, names, False, "why")["verdict"] is None and judge(a, b, names, False, "why")["described_only"] == "why"
    nt = r["with_training_noise"]
    assert abs(nt["se"] - (r["ci"][1] - r["ci"][0]) / 3.92) < 1e-12
    assert abs(nt["range"][1] - r["d_data"] - 1.96 * (nt["se"] ** 2 + 7.6 ** 2) ** 0.5) < 1e-9
    tk = np.array([anchor_of(names[i // 50]) == "tanuki" for i in range(N_PAIRS)])
    rt = judge(np.where(tk, np.clip(b + 0.1, 0, 1), b), b, names, True, None)
    assert rt["per_anchor"]["tanuki"]["delta"] > 10 and rt["per_anchor"]["aoba"]["delta"] == 0.0
    first = np.array([SET_NAME.findall(names[i // 50])[0] in list(SETS)[:6] for i in range(N_PAIRS)])
    rh = judge(np.where(first, np.clip(b + 0.1, 0, 1), b), b, names, True, None)["halves"]
    assert rh["first_six"]["d_data"] > 10 and rh["last_six"]["d_data"] == 0.0
    assert abs(r0["opening_score_correlation"] - 1.0) < 1e-12
    assert abs(r["opening_score_correlation"]) <= 1.0
    # the opening is the bootstrap unit: a shift in only one yardstick's pair of an opening moves both draws together
    g = opening_keys(names)
    assert len(g) == N_PAIRS // 2 and all(anchor_of(names[i // 50]) != anchor_of(names[j // 50]) for i, j in g)
    # Task 315's opening (section 10 of its report, a main word)
    assert opened_in("x\n## 9. a\n`STRONGER` in 3.3\n## 10. run\n- `T315_OPENED` 2026-12-07 08:01:02 主の語 `NOT_SHOWN` Δ\n## 11. y\n")
    assert not opened_in("\n## 10. run\n- 開封後に `T315_OPENED` と主の語 (例 `STRONGER`) を記す\n")       # Codex j2 mid
    assert not opened_in("\n## 10. run\n- `T315_OPENED` 12/7 主の語 `NOT_SHOWN`\n")                          # no time
    assert not opened_in("\n## 10. run\n- 開いたら `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` と書く\n")
    assert not opened_in("x\n## 10. run\n- 主の語 `NOT_SHOWN` Δ\n- 主の語が `STRONGER` なら cf871\n## 11. y\n")
    assert not opened_in("x\n## 3. a\n`STRONGER`\n## 10. run\n- 止まった印 `T315J_GAMES_STOPPED`\n## 11. y `WEAKER`\n")
    assert not opened_in("x\n## 9. `T315_OPENED` `WEAKER`\n## 10. run\n- `T315_OPENED` を書く\n- `WEAKER`\n")
    assert not opened_in("no section ten `T315_OPENED` `WEAKER`")
    assert opened_in("\n## 10. run\n- `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` x")
    assert not opened_in("\n## 10. run\n```\n- `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` x\n```\n- y\n")
    assert opened_in("\n## 10. run\n```\nexample\n```\n- `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` x\n")
    ex = "\n## 10. run\n```\n- `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` x\n## 11. 例\n```\n- y\n"
    assert not opened_in(ex) and opened_in(ex + "- `T315_OPENED` 2026-12-07 08:01:02 主の語 `WEAKER` x\n")
    # the fresh check: names and seed ranges of cf859 .. cf870 (odd games rounded up; fills too); t315_ / t316_ allowed
    with tempfile.TemporaryDirectory() as td:
        lg = Path(td)
        s0, s870 = SETS["cf859"][0], SETS["cf870"][7]
        fresh_check(lg, [f"{PREFIX}cf859_x_seed{s0}_n100.tsv", f"t315_cf859_x_seed{s0}_n100.tsv",
                         f"t315_cf860_x_c00_seed{s0}_n100_fill064.tsv", "t302_ladder_x_c00_seed20859800_n26.tsv",
                         f"t999_x_seed{s0 - 1}_n2.tsv", f"t999_x_seed{s0 + 50}_n100.tsv",
                         "t315cf_cf871_x_seed20871000_n100.tsv", f"t999_x_seed{s870 + 50}_n100.tsv"])
        for bad in ("other_seed20858999_n3.tsv.part", f"t999_x_seed{s0 + 49}_n100.tsv", f"t999_x_seed{s870}_n100.tsv",
                    f"t999_x_c03_seed{s0}_n100_fill064.tsv", "t302_cf860_x_tanuki160000_c00_seed1_n100.tsv",
                    "cf870_x_seed1_n100.tsv.bad-1", "other_cf858_cf859_seed1_n100.tsv", "t315cf_cf870_x.tsv",
                    "t3160_cf859_x.tsv", "othercf865.tsv"):
            try:
                fresh_check(lg, [bad])
                raise AssertionError(f"{bad} was not seen")
            except SystemExit as e_:
                assert "T316J_NOT_FRESH" in str(e_) and "fill" not in str(e_) and ".tsv" not in str(e_), str(e_)
        (lg / f"t999_x_seed{s0}_n100.tsv").write_text("")
        try:
            fresh_check(lg, [])
            raise AssertionError("a local TSV was not seen")
        except SystemExit as e_:
            assert "T316J_NOT_FRESH" in str(e_)
    # the header checks for this side; the yardstick side of both sides' headers (section 3.1 (2))
    c, t = cand[0]
    c5, t5 = theirs[0]
    a_ = [str(x) for x in c]
    rel = lambda q: os.path.relpath(q, data)  # noqa: E731
    line1 = (f"yane-vs-yane-ex bin_a={xeon_frame.REMOTE}/{ENGINE} eval_dir_a(cand)={xeon_frame.REMOTE}/eval_dirs/{FIN} "
             f"bin_b={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-bin') + 1])} "
             f"eval_dir_b(base)={xeon_frame.REMOTE}/{rel(a_[a_.index('--b-eval') + 1])} seed={a_[a_.index('--seed') + 1]} "
             f"max_games=100 opening_plies=6 max_plies=320 isready_each_game=1")
    line2 = (f"yane_options=USI_OwnBook:false,Threads:1 extra_a=[] extra_b=[] go_a='go nodes 100000' "
             f"go_b='go nodes {a_[a_.index('--b-nodes') + 1]}'")
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        f, f5 = tdp / t.name, tdp / t5.name
        f.write_text(line1 + "\n" + line2 + "\n")
        f5.write_text(line1.replace(f"eval_dirs/{FIN}", f"eval_dirs/{t315j.FIN}") + "\n" + line2 + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") is None
        assert header_problem(c, f, ENGINE, f"eval_dirs/{t315j.FIN}") == ["eval_dir_a(cand)"]
        assert header_problem(c5, f5, ENGINE, f"eval_dirs/{t315j.FIN}") is None
        assert settings_problem([(c5, f5)], [(c, f)]) is not None                 # one yardstick only: not two
        assert yardstick_sides([(c5, f5)], anchor_of) == yardstick_sides([(c, f)], anchor_of)
        g_ = tdp / f"{f.stem}_fill064.tsv"
        g_.write_text(line1 + "\n" + line2.replace("extra_b=[]", "extra_b=[USI_Hash=64]") + "\n")
        assert yardstick_sides([(c5, f5)], anchor_of) != yardstick_sides([(c, f)], anchor_of)   # a fill differs
        # Codex j1 mid: a fill whose yardstick side alone differs passes the own-side check (it reaches settings_problem
        # and makes the word None) instead of stopping the reading
        seed0 = int(a_[a_.index("--seed") + 1])
        g_.write_text(line1.replace(f"seed={seed0}", f"seed={seed0 + 32}").replace("max_games=100", "max_games=36")
                      + "\n" + line2.replace("extra_b=[]", "extra_b=[USI_Hash=64]") + "\n")
        assert headers_problem(c, f, ENGINE, f"eval_dirs/{FIN}") and \
            not any(own_side_problem(c, x, ENGINE, f"eval_dirs/{FIN}") for x in (f, g_))
        assert yardstick_sides([(c5, f5)], anchor_of) != yardstick_sides([(c, f)], anchor_of)
        g_.write_text(line1.replace(f"seed={seed0}", f"seed={seed0 + 32}").replace("max_games=100", "max_games=36")
                      + "\n" + line2.replace("go_a='go nodes 100000'", "go_a='go nodes 1'") + "\n")
        assert own_side_problem(c, g_, ENGINE, f"eval_dirs/{FIN}") == ["go_a"]          # this eval's side still stops
        g_.unlink()
        rec = tdp / "rec"
        rec.mkdir()
        (rec / (f.name + ".sha256")).write_text(t302.sha_file(f) + "\n")
        check_used_sha(data, [f], rec)
        f.write_text(line1 + "\n" + line2 + "\nchanged\n")
        try:
            check_used_sha(data, [f], rec)
            raise AssertionError("a changed TSV was read")
        except SystemExit as e:
            assert "T316J_TSV_CHANGED" in str(e)
    real = globals()["yardstick_sides"]
    try:
        sides = {("tanuki", ("b1", "e1", "go nodes 160000", "o", "[]")), ("aoba", ("b2", "e2", "go nodes 56000", "o", "[]"))}
        globals()["yardstick_sides"] = lambda ch, an: set(sides)
        assert settings_problem([], []) is None
        seq = iter([set(sides), {*sides, ("aoba", ("b2", "e2", "go nodes 1", "o", "[]"))}])
        globals()["yardstick_sides"] = lambda ch, an: next(seq)
        assert settings_problem([], []) is not None
    finally:
        globals()["yardstick_sides"] = real
    # Task 315's per-yardstick Elo against its results file (made-up file and scores)
    with tempfile.TemporaryDirectory() as td:
        fr = Path(td) / "r.json"
        want = per_anchor_elo(a, names)
        fr.write_text(json.dumps({"per_anchor": {y: {"elo": {"candidate": want[y]}} for y in ROUTINE}}))
        assert t315_elos(fr) == want and elos_problem(a, names, t315_elos(fr)) == []
        assert elos_problem(b, names, t315_elos(fr)) == list(ROUTINE)
        fr.write_text('{"per_anchor": {"tanuki": {"elo": {"candidate": NaN}}, "aoba": {"elo": {"candidate": 2.5}}}}')
        for txt, code in (('{"per_anchor": {"tanuki": {"elo": {"candidate": NaN}}, "aoba": {"elo": {"candidate": 2.5}}}}',
                           "T316J_T315_RESULT_NONFINITE"), ("{}", "T316J_T315_RESULT_UNREADABLE")):
            fr.write_text(txt)
            try:
                t315_elos(fr)
                raise AssertionError("a bad results file was taken")
            except SystemExit as e_:
                assert code in str(e_) and stop_line(e_).split()[2] == code
    # the records: this tool's (start, xeon at the games' end, decide) and Task 315's frame_records read the same way
    with tempfile.TemporaryDirectory() as td:
        d_ = Path(td)
        for n in ("start", "xeon", "decide"):
            assert records_all_same(d_) is False
            (d_ / RECORDS).mkdir(parents=True, exist_ok=True)
            (d_ / RECORDS / n).write_text("same\n")
        assert records_all_same(d_) is True
        (d_ / RECORDS / "differ").write_text("differ\n")
        assert records_all_same(d_) is False
        (d_ / RECORDS / "differ").unlink()
        (d_ / RECORDS / "xeon").unlink()
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):        # no made-up mark in the start log
            assert note_records(d_, "xeon", "task316_judge") is True and not (d_ / RECORDS / "xeon").exists()
            assert xeon_marks(d_) is True and records_all_same(d_) is True
            real_now = globals()["records_now"]
            try:
                globals()["records_now"] = lambda: {"x": "y"}
                assert note_records(d_, "xeon", "task316_judge_fill1") is False
            finally:
                globals()["records_now"] = real_now
            note_records(d_, "xeon", "task316_judge_fill1")          # a rerun of the same name cannot hide the differ
            assert xeon_marks(d_) is False and records_all_same(d_) is False
        t5d = d_ / "t315"
        for n in ("start", "xeon", "decide"):
            (t5d / t315j.RECORDS).mkdir(parents=True, exist_ok=True)
            (t5d / t315j.RECORDS / n).write_text("same\n")
        assert t315j.records_all_same(t5d) is True and t315_records_ok(t5d) is True
        (t5d / t315j.RECORDS / "xeon").write_bytes(b"\xff\xfe")             # Codex j3 mid: not UTF-8
        assert t315_records_ok(t5d) is False
    assert stop_line(SystemExit(f"T316J: T316J_FAULT t316_cf859_{FIN}_tanuki160000_c03_seed20859300_n100.tsv: x 0..57")) \
        == f"STOP SystemExit T316J_FAULT t316_cf859_{FIN}_tanuki160000_c03_seed20859300_n100"
    assert stop_line(SystemExit("T315J: T315J_FAULT t315_cf860_z_aoba56000_c01_seed1_n100_fill064.tsv: 3")) == \
        "STOP SystemExit T315J_FAULT t315_cf860_z_aoba56000_c01_seed1_n100"
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    w_ = watched(repo)
    assert "experiments/alphazero/t315_judge.py" in w_ and "experiments/alphazero/t316_judge_run.sh" in w_
    print(f"T316J_SELFTEST ok chunks={len(cand)} pairs={N_PAIRS}", flush=True)


def main():
    pin_light()                                # again (cheap): already done before the imports when run as a script
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    repo, data, *_ = std_frame.paths()
    if cmd == "selftest":
        selftest()
    elif cmd == "preflight":
        preflight()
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
