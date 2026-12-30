#!/usr/bin/env python3
"""Task 315 sections 3.1 and 3.2 (reports/task315_full512.md): the yardstick verdicts of task315_fin_dk15b-full-hkp512-e8
(HalfKP 512, the self-relabelled 3.2 billion rows, 8 epochs).

  main (3.1)  this eval - the adopted eval task299_fin_dl15b-k175-x8-e8-fx, BOTH played here on the twelve new sets
              cf859 .. cf870 (spaced_set(20,000,000 + 1000k)), tanuki- @160k and AobaNNUE @56k, 100k nodes, the wide
              AVX2 build (t257.ENGINE) on both sides, default hash, --isready-each-game 1: 2 x 192 chunks x 100 games,
              9,600 opening pairs. Delta = t260.delta (Elo of the mean pair score); the interval is the 2.5 / 97.5
              percentiles of 10,000 draws of the 4,800 openings (both yardsticks' pairs of an opening together), seed
              31502315. STRONGER if lo > 0, WEAKER if hi < 0, else NOT_SHOWN (an end within 1e-9 of 0 counts as 0).
  shape (3.2) d_shape = Elo(Task 313's eval vs the yardsticks on cf846 .. cf857, its t313_ games as they are)
              - Elo(this eval vs the yardsticks on cf859 .. cf870); each side's 4,800 openings drawn separately,
              10,000 times, seed 31502316 (Task 313's draws first, then this eval's). SHAPE_GAIN / SHAPE_LOSS /
              SHAPE_NOT_SHOWN as above, but only if (1) the fixed records the frame checks read are Task 313's
              (logs/task252_models.json sha256 42ab2984..., t257.SHA's json.dumps(sort_keys=True) sha256 4b765590...)
              at the start, before every Xeon job and at the reading, and (2) the yardstick side of both sides' TSV
              headers (bin_b, eval_dir_b, go_b, yane_options, extra_b) is one and the same per yardstick; otherwise the
              word is None and d_shape is a description.

The adopted side is played again here on purpose (section 3.1: cf846 .. cf858 are Task 302's first verdict's and first
confirmation's and are not used). Each set's chunk seeds are std_frame.NEXT_REF_TASK302's formula. The two sides' chunks are
interleaved in one Xeon job (adopted c, this c, ...) so both play under the same conditions over time. A copy of
t313_judge.py (reviewed j1-j3, run 12/4) and t313cf_confirm.py (reviewed cf1-cf6, run 12/6); changed: both sides
played (side_chunks), the new sets and their fresh check (names and seed ranges of cf859 .. cf871, cf871 being this
task's reserved confirmation set), the engine (the wide AVX2 build on both sides, checked on the Xeon with each net),
the reading (main + shape), the records check, the names (t315_, T315J_, task315_judge, work/task315/judge, 540 / 541).

Sealed (as t313_judge): the monitor page hides t315_ TSVs (sealed_prefixes.txt), the games job's whole output goes to
work/task315/judge/games.txt, the queue log gets fixed marks only (T315J_JOB_DONE task315_judge, T315J_GAMES_DONE, or
T315J_GAMES_STOPPED); decide writes the results file and prints only T315J_RESULT written (or T315J_READ_STOPPED).

Resuming: as t313_judge (start_code.json under work/task315/judge; T315J_CHANGED, T315J_TSV_CHANGED).

    python t315_judge.py selftest       names, commands, the rules on made-up numbers (no network)
    python t315_judge.py preflight      names, fresh check here and on the Xeon, frame pins, records (no games, no net)
    python t315_judge.py start          once: the watched code, the engine and both nets (needs everything committed)
    python t315_judge.py games          the Xeon: the 384 chunks, then the fills (a queue job)
    python t315_judge.py decide         once: the verdicts (logs/task315_judge_results.json)
    python t315_judge.py enqueue games|decide
    python t315_judge.py match          MATCH / DIFFER of the t315_ TSVs here and on the Xeon (no names, no counts)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np  # noqa: E402

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402  (chunk_list: the frame's commands; never modified)
import t257_guarded512 as t257  # noqa: E402
import t260_time2x as t260  # noqa: E402  (delta / compare: BOOT 10,000)
import t279_confirm as t279c  # noqa: E402  (the reviewed fill code: rows_of, stack, fills_needed; never modified)
import t302_recalibrate as t302  # noqa: E402  (sha_file, error_games, the adopted eval's stamp; never modified)
import t309_sfnn1536 as t309  # noqa: E402  (ready_problem, imported_files, not_head, sha256; never modified)
import t313_judge as t313j  # noqa: E402  (Task 313's side of the shape question, read as it is; never modified)
import t314_deep as t314  # noqa: E402  (sealed_fds, the nonce jobs; never modified)
import xeon_frame  # noqa: E402  (REMOTE: the data root the Xeon's TSV headers name)

TAG = "task315"
WORK = "work/task315/judge"
PREFIX = "t315_"
FIN = "task315_fin_dk15b-full-hkp512-e8"
FIN_STAMPS = "work/task315/exports.json"                   # the training run's export record
REF = t302.REF                                             # task299_fin_dl15b-k175-x8-e8-fx, the adopted eval
ENGINE = t257.ENGINE                                       # engines/yaneuraou_wide/wide-avx2 (the frame's build)
ENGINE_SHA = t257.SHA[ENGINE]                              # d18183f6...
SETS = {f"cf{k}": std_frame.spaced_set(20_000_000 + 1000 * k) for k in range(859, 871)}   # cf859 .. cf870
RESERVED = {f"cf{k}": std_frame.spaced_set(20_000_000 + 1000 * k) for k in range(859, 872)}   # + cf871 (confirmation)
ANCHORS = {"tanuki": 160_000, "aoba": 56_000}             # fixed (section 3.2), whatever std_frame.ANCHORS_TASK302 is
ROUTINE = ("tanuki", "aoba")
N_CHUNKS = len(SETS) * len(ANCHORS) * 8                    # 192 a side
GAMES = std_frame.CHUNK
N_PAIRS = N_CHUNKS * GAMES // 2                            # 9,600
BOOT_SEED = 31502315
SHAPE_SEED = 31502316
SIGMA = 7.6                                                # the report's training noise (one seed per side), described
EPS_ELO = 1e-9
PARALLEL = 19                                              # 1 GB hash: at most 19 games at once on the Xeon
FILL_ROUNDS = t279c.FILL_ROUNDS                            # 4; more than that: stop and ask
# section 3.2 (1): the fixed records the frame checks read, as when Task 313's verdict ran (12/4)
RECORDS_SHA = {"logs/task252_models.json": "42ab298454408d08cd04ac96a46816c7b507eab077542c81bbc0d7e1c3d4c521",
               "t257.SHA": "4b7655907cc5da59e9f90f896961d4578881a75bc0c7145f577f8765b09cfba2"}
START = f"{WORK}/start_code.json"
OUT = f"{WORK}/games.txt"                                  # the games job's output (sealed, not under logs/)
STOP_OUT = f"{WORK}/decide_stop.txt"                       # decide's stop: one fixed line (code and chunk name)
STOP_DETAIL = f"{WORK}/decide_stop_detail.txt"             # decide's stop detail (sealed until the reading)
DONE_SHA = f"{WORK}/done_sha"                              # one sha256 per finished t315_ TSV, written when first seen
GAMES_DONE = f"{WORK}/games_done"
RECORDS = f"{WORK}/frame_records"                         # marks of the fixed records' checks (no count, no result)
RECORDS_JOBS = f"{WORK}/records_by_job"                    # sealed: one file per Xeon job's check (fills too)
T313_RESULT = "task313_judge_results.json"                 # logs/: Task 313's verdict (opened 12/4), its final reading
RESULT = "task315_judge_results.json"
GAMES_JOB = "540_t315_judge_games.sh"
JOBS = {"games": (GAMES_JOB, ("games",)), "decide": ("541_t315_judge_decide.sh", ("decide",))}
PIN = "taskset -c 16-27 nice -n 19"                        # light work (ssh, rsync, the reading); 0-3 left free
NONCE_JOBS = (*t314.NONCE_JOBS, "task313_", "task315_")


def stop(msg):
    raise SystemExit(f"T315J: {msg}")


# ---------------------------------------------------------------- chunks
def side_chunks(name):
    """One side's 192 chunks: std_frame's frame on SETS against ANCHORS with the wide AVX2 build (w.chunk_list, as Task
    302's frame_chunks), --isready-each-game 1, names t315_<set>_<name>_<anchor><nodes>_cNN_seedS_n100.tsv."""
    data = std_frame.paths()[1]
    if std_frame.ANCHORS_TASK302 != ANCHORS:
        stop(f"std_frame.ANCHORS_TASK302 {std_frame.ANCHORS_TASK302} is not section 3.1's {ANCHORS}")
    out = [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
           for c, t in w.chunk_list(name, 1, sets=SETS, which=ANCHORS, prefix_tag="", engine=data / ENGINE)]
    if len(out) != N_CHUNKS or len({t.name for _, t in out}) != N_CHUNKS:
        stop(f"{name}: {len(out)} chunks, expected {N_CHUNKS} unique")
    return out


def ref_chunks(_data=None):
    return side_chunks(REF)


def cand_chunks(_data=None):
    """This eval's chunks: the adopted side's commands with --a-eval changed, nothing else (checked)."""
    data = std_frame.paths()[1]
    out = []
    for (c, t), (d, u) in zip(side_chunks(REF), side_chunks(FIN)):
        a, b = [str(x) for x in c], [str(x) for x in d]
        if len(a) != len(b) or [i for i, (x, y) in enumerate(zip(a, b)) if x != y] != [a.index("--a-eval") + 1] or \
                b[b.index("--a-eval") + 1] != str(data / "eval_dirs" / FIN) or u.name != t.name.replace(REF, FIN) or \
                t.name.count(REF) != 1:
            stop(f"{u.name}: not the adopted side's command with --a-eval changed")
        out.append((d, u))
    return out


def all_chunks():
    """Both sides interleaved (adopted c, this c, ...), so both play under the same conditions over the job's hours."""
    return [x for pair in zip(ref_chunks(), cand_chunks()) for x in pair]


CHUNK_KEY = re.compile(r"_c(\d\d)_seed(\d+)_n\d+\.tsv$")


def opening_keys(names):
    """Each pair's opening: (chunk seed, pair in chunk). The two yardsticks' chunks of a set use the same eight seeds, so
    every opening has exactly two pairs, one per yardstick (checked)."""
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
    """The first two lines of a finished TSV: what the harness played. Conditions only, no result."""
    with open(t, encoding="utf-8") as f:
        return [f.readline().rstrip("\n") for _ in range(2)]


def header_problem(c, t, bin_a, eval_a):
    """Why the TSV's header is not the command; None if it is (t313_judge's, unchanged)."""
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
        bad.append("extra")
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


def fills_of(t):
    return sorted(t.parent.glob(f"{t.stem}_fill*.tsv"))


def headers_problem(c, t, bin_a, eval_a):
    if header_problem(c, t, bin_a, eval_a):
        return True
    return any(header_problem(fill_cmd(c, f), f, bin_a, eval_a) for f in fills_of(t))


def anchor_of(name):
    hits = [y for y in ROUTINE if f"_{y}{ANCHORS[y]}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one routine anchor")
    return hits[0]


def side_of(name):
    """'ref' or 'cand' from a t315_ chunk name (the eval's name is in it once)."""
    hits = [s for s, n in (("ref", REF), ("cand", FIN)) if f"_{n}_" in name]
    if len(hits) != 1:
        stop(f"{name}: not one side")
    return hits[0]


# ---------------------------------------------------------------- the fresh check (section 3.1)
SEED_TSV = re.compile(r"_seed(\d+)_n(\d+)(?:_fill\d+)?\.tsv")   # fills too (they draw inside the chunk's range)
SET_NAME = re.compile(r"(cf\d+)(?!\d)")   # every cfNNN anywhere in the name (Codex j1/j2 mid; stats j3 low 2)


def fresh_check(logs, remote_names=()):
    """cf859 .. cf871 are this task's: no TSV here or on the Xeon (.tsv, .tsv.part,
    .tsv.bad-...) but this tool's (t315_) names one of these sets or draws an opening of the chunks they use (a TSV with
    seed s and n games draws s .. s + ceil(n/2) - 1; each chunk of a set draws its own 50, not one span: Task 302's
    ladder seeds 20,859,800 .. lie between cf859's chunks and are not hit). Names only, no result."""
    mine = sorted((s, s + GAMES // 2) for ss in RESERVED.values() for s in ss)
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)  # noqa: E731
    other = []
    for name in [p.name for p in logs.glob("*.tsv*")] + list(remote_names):
        if name.startswith(PREFIX):
            continue
        m, k = SEED_TSV.search(name), set(SET_NAME.findall(name))
        if (m and overlaps(int(m[1]), int(m[1]) + max(1, (int(m[2]) + 1) // 2))) or (k & set(RESERVED)):
            other.append(name)
    if other:
        chunks = sorted({re.sub(r"(_fill\d+)?\.tsv.*$", "", x) for x in other})   # chunk names only (t313cf's cf5 mid)
        stop(f"T315J_NOT_FRESH cf859 .. cf871 were named or drawn by another task: {chunks[:3]}")


def remote_tsv_names():
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv*' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        stop(f"T315J_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    return r.stdout.split()


# ---------------------------------------------------------------- the fixed records (section 3.2 (1))
def records_now():
    logs = std_frame.paths()[2]
    return {"logs/task252_models.json": t302.sha_file(logs / "task252_models.json"),
            "t257.SHA": hashlib.sha256(json.dumps(t257.SHA, sort_keys=True).encode()).hexdigest()}


def note_records(data, where, job=None):
    """Section 3.2 (1). Codex j1 high: no line per job in what may be read (a fill job's line tells that the SPRT stopped
    chunks); Codex j2 high: nor a file rewritten at each job (its time tells it). `start` and `decide` write the mark
    frame_records/<where>; a Xeon job writes records_by_job/<job> (sealed), and xeon_marks() turns those into the mark
    frame_records/xeon once, when the games job ends. A differ leaves frame_records/differ (start, decide, or at the
    games job's end). A differ anywhere makes d_shape a description."""
    same = records_now() == RECORDS_SHA
    word = "same\n" if same else "differ\n"
    if where == "xeon":
        d = data / RECORDS_JOBS
        d.mkdir(parents=True, exist_ok=True)
        (d / job).write_text(word, encoding="utf-8")
        if not same:                     # stats j3 mid N1: a rerun of the same job name cannot hide it (sealed)
            (d / "differ").write_text("differ\n", encoding="utf-8")
    elif where in ("start", "decide"):
        d = data / RECORDS
        d.mkdir(parents=True, exist_ok=True)
        (d / where).write_text(word, encoding="utf-8")
        if not same:
            (d / "differ").write_text("differ\n", encoding="utf-8")
    else:
        stop(f"note_records: {where}")
    print(f"T315J_RECORDS {where} {'same' if same else 'differ'}", flush=True)
    return same


def xeon_marks(data):
    """At the games job's end: frame_records/xeon = same if every Xeon job's check was same, else differ (+ differ)."""
    jobs = sorted((data / RECORDS_JOBS).glob("task315_judge*"))
    same = bool(jobs) and all(f.read_text(encoding="utf-8").strip() == "same" for f in jobs) and \
        not (data / RECORDS_JOBS / "differ").exists()
    d = data / RECORDS
    d.mkdir(parents=True, exist_ok=True)
    (d / "xeon").write_text("same\n" if same else "differ\n", encoding="utf-8")
    if not same:
        (d / "differ").write_text("differ\n", encoding="utf-8")
    return same


def records_all_same(data):
    """True when the start, the Xeon jobs and the reading were checked, each same, and no differ mark."""
    d = data / RECORDS
    read = lambda n: (d / n).read_text(encoding="utf-8").strip() if (d / n).is_file() else None  # noqa: E731
    return all(read(n) == "same" for n in ("start", "xeon", "decide")) and not (d / "differ").exists()


# ---------------------------------------------------------------- start record
def watched(repo):
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in t309.imported_files(here, "t315_judge.py")]
    files += ["experiments/alphazero/t315_judge_run.sh", "scripts/env.sh"]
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
    f = data / "eval_dirs" / REF / "nn.bin"
    if not f.is_file() or t309.sha256(f) != start["ref_net"] or t302.stamped_sha(data) != start["ref_net"]:
        bad.append(f"net {REF}")
    return bad


def check_code(repo, data):
    f = data / START
    if not f.exists():
        stop(f"{f} is missing (run `start` first)")
    start = json.loads(f.read_text(encoding="utf-8"))
    bad = problems(repo, data, start)
    if bad:
        stop(f"T315J_CHANGED since the start ({start['head'][:7]}): {bad[:5]}")
    return start


def sealed_ok(data):
    try:
        lines = (data / t309.SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T315J_NOT_SEALED add {PREFIX} to {t309.SEALED_PREFIXES} before any game")


def preflight():
    """No game, no net needed: the names, the commands, the fresh check here and on the Xeon, the frame pins here and on
    the Xeon, the adopted nn.bin here and on the Xeon, the fixed records (printed, not logged)."""
    _repo, data, logs, *_ = std_frame.paths()
    chunks = all_chunks()
    t257.check_frame()
    t257.check_frame_xeon()
    if t309.sha256(data / ENGINE) != ENGINE_SHA:
        stop(f"{ENGINE} is not the frame's build")
    if t309.sha256(data / "eval_dirs" / REF / "nn.bin") != t302.stamped_sha(data):
        stop(f"eval_dirs/{REF}/nn.bin is not Task 299's export")
    t302.check_xeon_eval(xeon_frame, data)
    left = xeon_frame.remote_option_files(chunks)
    if left:
        stop(f"T315J_OPTION_FILES on the Xeon: {left}")
    fresh_check(logs, remote_tsv_names())
    load_313(data)
    done = sum(t106.complete(t) for _, t in chunks)
    print(f"T315J_PREFLIGHT ok chunks={len(chunks)} finished={done} records_same={records_now() == RECORDS_SHA}",
          flush=True)


def mark_start(repo, data):
    """Once: the commit, the watched files, the engine and both nets (each the recorded one), the fresh check."""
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
        stop(f"{ENGINE} is not the frame's build")
    net = t309.sha256(data / "eval_dirs" / FIN / "nn.bin")
    if not fin_stamp(data) or net != fin_stamp(data):
        stop(f"{FIN}'s nn.bin is not the exported one")
    ref_net = t309.sha256(data / "eval_dirs" / REF / "nn.bin")
    if ref_net != t302.stamped_sha(data):
        stop(f"{REF}'s nn.bin is not Task 299's export")
    all_chunks()
    load_313(data)                              # stats j1 mid 1 (a): Task 313's side is read before any game
    fresh_check(std_frame.paths()[2], remote_tsv_names())
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        note_records(data, "start")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"),
                                       files=snapshot(repo), engine=ENGINE_SHA, net=net, ref_net=ref_net), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    print(f"T315J_START_HEAD {check_code(repo, data)['head']} chunks={2 * N_CHUNKS} anchors={ANCHORS}", flush=True)


# ---------------------------------------------------------------- the Xeon
def job_left_sh(root):
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def ready_sh(net):
    R = xeon_frame.REMOTE
    return (f"sha256sum {R}/{ENGINE} {R}/eval_dirs/{net}/nn.bin | cut -c1-64; echo ===; "
            f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{net}\\nsetoption name FV_SCALE value 16\\n"
            f"setoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 {R}/{ENGINE} 2>&1; "
            f"echo \"=== rc=$?\"")


def xeon(mine, job, start):
    """One remote job for both sides: the frame pins here and on the Xeon, the records noted, this eval's net copied
    (the adopted one is already there: Task 302 played it), each net answering one clean readyok with the wide build
    and both sha256 as recorded, then Task 250's lock, pre_import and remote_run."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    data = std_frame.paths()[1]
    if all(t106.complete(t) for _, t in mine):
        print(f"T315J_JOB_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    note_records(data, "xeon", job)
    left = xeon_frame.remote_option_files(mine)
    if left:
        stop(f"T315J_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{FIN}", f"{xeon_frame.HOST}:{R}/"], check=True)
    for side, net, sha in (("cand", FIN, start["net"]), ("ref", REF, start["ref_net"])):
        r = xeon_frame.ssh(ready_sh(net), check=False, capture=True)
        why = t309.ready_problem(r.returncode, r.stdout, [start["engine"], sha])
        print(f"T315J_XEON_READY {job} {side} {'ok' if why is None else why}", flush=True)
        if why:
            stop(f"the engine or the {side} net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T315J_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, FIN, mine, PARALLEL, job)    # rsyncs eval_dirs/FIN again (the same file)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T315J_MISSING {len(missing)} files after the Xeon job, e.g. {missing[:2]}")
    print(f"T315J_JOB_DONE {job}", flush=True)


STOP_CODE = re.compile(r"\b(T315J_[A-Z0-9_]+|T313J_[A-Z_]+|T279C|T250_[A-Z_]+|T302_[A-Z_]+|T257)")
CHUNK_NAME = re.compile(r"(t3(?:15|13)_cf8\d\d_\S+?_n100)")


def stop_line(e):
    """The one line a person may read after a stop: a fixed code and the chunk's name only, no number from the text."""
    text = str(e)
    code = STOP_CODE.search(text)
    name = CHUNK_NAME.search(text)
    return f"STOP {type(e).__name__} {code[1] if code else '?'} {name[1] if name else '-'}"


def hide_fill(text):
    return re.sub(r"_fill\d+", "_fill###", str(text))


def check_used_sha(data, tsvs, records=None):
    for t in tsvs:
        rec = (records or data / DONE_SHA) / (t.name + ".sha256")
        if not rec.exists() or rec.read_text(encoding="utf-8").strip() != t302.sha_file(t):
            stop(f"T315J_TSV_CHANGED {hide_fill(t.name)} is not as the games job recorded it")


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
        stop(f"T315J_TSV_CHANGED finished TSVs differ from their first record, e.g. {hide_fill(bad[0])}")


def chunk_rows(c, t):
    """A chunk with its fills: all 100 games, no fault game (t302.frame_stack's rule, with this task's word)."""
    try:
        rows = t279c.stack(c, t)
    except (ValueError, SystemExit) as e:
        stop(f"T315J_FAULT {t.name}: {hide_fill(str(e)[:80])}")
    if t302.error_games(rows):
        stop(f"T315J_FAULT {t.name}: error games (with its fills)")
    return rows


def games():
    """The 384 chunks (both sides interleaved) in one job, then up to FILL_ROUNDS rounds of fills, then GAMES_DONE."""
    repo, data, logs, *_ = std_frame.paths()
    start = check_code(repo, data)
    sealed_ok(data)
    out = data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with t314.sealed_fds(out):
            print(f"=== {time.strftime('%F %T')}", flush=True)
            fresh_check(logs, remote_tsv_names())
            chunks = all_chunks()
            check_done_sha(data, own_tsvs(logs))
            xeon(chunks, "task315_judge", start)
            check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:                             # a fault chunk stops before any fill (t302's order)
                try:
                    rows = t279c.rows_of(t, GAMES)
                except (ValueError, SystemExit) as e:
                    stop(f"T315J_FAULT {t.name}: {str(e)[:80]}")
                if t302.error_games(rows):
                    stop(f"T315J_FAULT {t.name}: {t302.error_games(rows)} error games")
            for rnd in range(1, FILL_ROUNDS + 2):
                fills = t279c.fills_needed(chunks)
                print(f"T315J_FILL round {rnd} chunks={len(fills)}", flush=True)
                if not fills:
                    break
                if rnd > FILL_ROUNDS:
                    stop(f"T315J_FILL_LEFT after {FILL_ROUNDS} rounds; stop and ask")
                xeon(fills, f"task315_judge_fill{rnd}", start)
                check_done_sha(data, own_tsvs(logs))
            for c, t in chunks:
                if len(chunk_rows(c, t)) != GAMES:
                    stop(f"T315J_SHORT {t.name}")
            check_code(repo, data)
            xeon_marks(data)                            # once, at the end (Codex j2 high: no time per fill job)
    except BaseException as e:   # noqa: B036 (every stop's detail sealed; the queue log gets one fixed line)
        with open(out, "a", encoding="utf-8") as f:
            import traceback
            print(hide_fill(traceback.format_exc()), file=f)
            print(stop_line(e), file=f)
        stop(f"T315J_GAMES_STOPPED the games or their check stopped (detail in {OUT}, sealed until the reading)")
    print("T315J_JOB_DONE task315_judge", flush=True)
    (data / GAMES_DONE).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    print("T315J_GAMES_DONE", flush=True)


# ---------------------------------------------------------------- the verdicts (report sections 3.1, 3.2)
def verdict(lo, hi, words=("STRONGER", "WEAKER", "NOT_SHOWN")):
    """words[0] if the lower end is above 0, words[1] if the upper end is below 0, else words[2] (an end within EPS_ELO
    of 0 counts as 0: the words[2] side)."""
    return words[0] if lo > EPS_ELO else (words[1] if hi < -EPS_ELO else words[2])


SHAPE_WORDS = ("SHAPE_GAIN", "SHAPE_LOSS", "SHAPE_NOT_SHOWN")


def compare_openings(a, b, names, seed):
    """t313_judge's: the opening as the bootstrap unit (both yardsticks' pairs of an opening drawn together)."""
    groups = np.array(opening_keys(names))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), size=(t260.BOOT, len(groups)))
    idx = groups[pick].reshape(t260.BOOT, -1)
    d, db = t260.delta(a, b, idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=len(a), dropped=0, openings=len(groups), unit="opening")


def boot_elo(scores, groups, pick, batch=1000):
    """Elo of the mean pair score for each draw (pick: draws x openings), in batches (memory)."""
    elo = t257.g.t240.elo
    out = []
    for i in range(0, len(pick), batch):
        idx = groups[pick[i:i + batch]].reshape(len(pick[i:i + batch]), -1)
        out.append(elo(scores[idx].mean(axis=1)))
    return np.concatenate(out)


def compare_shape(a313, names313, a315, names315, seed):
    """d_shape = Elo(Task 313's eval) - Elo(this eval), each the Elo of its mean pair score over its own 9,600 pairs;
    the interval draws each side's 4,800 openings separately (Task 313's draws first), 2.5 / 97.5 percentiles."""
    elo = t257.g.t240.elo
    g313, g315 = np.array(t313j.opening_keys(names313)), np.array(opening_keys(names315))
    rng = np.random.default_rng(seed)
    p313 = rng.integers(0, len(g313), size=(t260.BOOT, len(g313)))
    p315 = rng.integers(0, len(g315), size=(t260.BOOT, len(g315)))
    e313, e315 = float(elo(np.mean(a313))), float(elo(np.mean(a315)))
    db = boot_elo(a313, g313, p313) - boot_elo(a315, g315, p315)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(d_shape=e313 - e315, ci=[lo, hi], elo={"task313": e313, "task315": e315}, pairs=[len(a313), len(a315)],
                openings=[len(g313), len(g315)], unit="opening, each side drawn separately")


def pair_scores(stacks):
    return np.array([p for rows in stacks for p in np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)])


def noise(res_ci, delta, note):
    se = (res_ci[1] - res_ci[0]) / (2 * 1.96)
    half = 1.96 * (se * se + SIGMA ** 2) ** 0.5
    return dict(se=se, sigma=SIGMA, range=[delta - half, delta + half], note=note)


def judge(a, b, names, a313, names313, shape_ok, shape_why):
    """The main verdict, the shape word (None when section 3.2's conditions do not hold) and the descriptions."""
    main = compare_openings(a, b, names, BOOT_SEED)
    lo, hi = main["ci"]
    res = dict(task=TAG, candidate=FIN, ref=REF, sets=list(SETS), anchors=ANCHORS, **main, verdict=verdict(lo, hi))
    res["with_training_noise"] = noise(main["ci"], main["delta"], "a description: one seed on each side, sigma from "
                                                                  "HalfKP 512")
    per = GAMES // 2
    elo = t257.g.t240.elo
    res["per_anchor"] = {}
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) == y])
        r = t260.compare(a[idx], b[idx], BOOT_SEED + 11 + k)   # stats j1 low 4: not SHAPE_SEED
        r["elo"] = {"candidate": float(elo(np.mean(a[idx]))), "ref": float(elo(np.mean(b[idx])))}
        res["per_anchor"][y] = r
    if a313 is None:
        res["shape"] = dict(word=None, d_shape=None, described_only=shape_why)
        return res
    sh = compare_shape(a313, names313, a, names, SHAPE_SEED)
    sh["word"] = verdict(*sh["ci"], words=SHAPE_WORDS) if shape_ok else None
    sh["described_only"] = None if shape_ok else shape_why
    sh["task313_candidate"] = t313j.FIN
    sh["with_training_noise"] = noise(sh["ci"], sh["d_shape"], "a description: sigma from HalfKP 512, not measured for "
                                                               "SFNN 1536")
    sh["per_anchor_elo"] = {}
    for y in ROUTINE:
        i313 = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names313) if t313j.anchor_of(n) == y])
        i315 = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if anchor_of(n) == y])
        sh["per_anchor_elo"][y] = {"task313": float(elo(np.mean(a313[i313]))), "task315": float(elo(np.mean(a[i315])))}
    res["shape"] = sh
    return res


def yardstick_side(t):
    """The yardstick side of a TSV's header (section 3.2 (2)): bin_b, eval_dir_b, go_b, yane_options, extra_b."""
    h = header(t)
    got = dict(x.split("=", 1) for x in h[0].split()[1:] if "=" in x)
    go_b = re.search(r"go_b='([^']*)'", h[1])
    two = dict(x.split("=", 1) for x in h[1].split() if "=" in x and x.split("=", 1)[0] in ("yane_options", "extra_b"))
    return (got.get("bin_b"), got.get("eval_dir_b(base)"), go_b[1] if go_b else None, two.get("yane_options"),
            two.get("extra_b"))


def yardstick_sides(chunks, anchor):
    out = set()
    for _, t in chunks:
        for f in (t, *fills_of(t)):
            out.add((anchor(t.name), yardstick_side(f)))
    return out


def settings_problem(c313, c315):
    """None if the two sides' yardstick settings are one and the same per yardstick; else a short reason."""
    a, b = yardstick_sides(c313, t313j.anchor_of), yardstick_sides(c315, anchor_of)
    if a != b or len(a) != len(ROUTINE):
        return "the yardstick side of the TSV headers differs between Task 313 and this task"
    return None


def load_pairs(repo, data):
    cand, ref = cand_chunks(), ref_chunks()
    missing = [t.name for _, t in cand + ref if not t106.complete(t)]
    if missing:
        stop(f"T315J_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for (c, t), (d, u) in zip(cand, ref):
        if headers_problem(c, t, ENGINE, f"eval_dirs/{FIN}") or headers_problem(d, u, ENGINE, f"eval_dirs/{REF}"):
            stop(f"T315J_HEADER {t.name}: the games played are not the commands")
    check_used_sha(data, [p for _, t in cand + ref for p in (t, *fills_of(t))])
    sa = [chunk_rows(c, t) for c, t in cand]
    sb = [chunk_rows(c, t) for c, t in ref]
    short = [t.name for (c, t), r in zip(cand + ref, sa + sb) if len(r) != GAMES]
    if short:
        stop(f"T315J_SHORT {len(short)} chunks without all their games, e.g. {short[:2]}")
    key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows]  # noqa: E731
    for (_, t), x, y in zip(cand, sa, sb):
        if key(x) != key(y):
            stop(f"{t.name} and the adopted side's chunk do not play the same openings")
    a, b = pair_scores(sa), pair_scores(sb)
    if not len(a) == len(b) == N_PAIRS or np.isnan(a).any() or np.isnan(b).any():
        stop(f"{len(a)} / {len(b)} pairs, expected {N_PAIRS} with none missing")
    return a, b, [t.name for _, t in cand], cand


YARDSTICK_KEYS = ("bin_b", "eval_dir_b(base)", "go_b", "extra_b")


def own_side_problem(c, t, bin_a, eval_a):
    """header_problem without the yardstick side (Codex j1 mid: Task 313's headers are read against today's commands;
    a yardstick path or budget that differs must reach settings_problem and make d_shape a description, not stop the
    reading). The candidate's side, the seed, the games, the plies and go_a are still checked (fills with fill_cmd)."""
    if FILL_K.search(t.name):
        c = fill_cmd(c, t)
    bad = header_problem(c, t, bin_a, eval_a) or []
    a = [str(x) for x in c]
    h = header(t)
    if "go" in bad:
        bad = [x for x in bad if x != "go"] + ([] if f"go_a='go nodes {a[a.index('--a-nodes') + 1]}'" in h[1] else ["go_a"])
    if "extra" in bad:
        bad = [x for x in bad if x != "extra"] + ([] if "extra_a=[]" in h[1].split() else ["extra_a"])
    return [x for x in bad if x not in YARDSTICK_KEYS] or None


def t313_elos(path):
    """Task 313's verdict's per-yardstick Elo of its eval, finite (Codex j3 mid: a NaN would pass the comparison)."""
    try:
        got = json.loads(path.read_text(encoding="utf-8"))["per_anchor"]
        want = {y: float(got[y]["elo"]["candidate"]) for y in ROUTINE}
    except (OSError, ValueError, KeyError, TypeError):
        stop(f"T315J_T313_RESULT_UNREADABLE {T313_RESULT}")
    if not all(np.isfinite(v) for v in want.values()):
        stop(f"T315J_T313_RESULT_NONFINITE {T313_RESULT}")
    return want


def load_313(data):
    """Task 313's side of the shape question: its t313_ chunks and fills as Task 313's verdict read them (530 ended
    with 0, each file has the sha256 its games job recorded, the headers are the commands, 100 games a chunk)."""
    rc = data / "work/queue/xeon/done" / (t313j.GAMES_JOB + ".rc")
    if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
        stop(f"T315J_T313_RC {t313j.GAMES_JOB} did not end with 0")
    cand = t313j.cand_chunks(data)
    if [t for _, t in cand if not t106.complete(t)]:
        stop("T315J_T313_INCOMPLETE a Task 313 chunk is not complete")
    for c, t in cand:
        if any(own_side_problem(c, f, t313j.ENGINE, f"eval_dirs/{t313j.FIN}") for f in (t, *fills_of(t))):
            stop(f"T315J_T313_HEADER {t.name}")
    t313j.check_used_sha(data, [p for _, t in cand for p in (t, *fills_of(t))])
    rows = [t313j.cand_rows(c, t) for c, t in cand]
    if any(len(r) != GAMES for r in rows):
        stop("T315J_T313_SHORT a Task 313 chunk does not stack to its 100 games")
    a = pair_scores(rows)
    if len(a) != N_PAIRS or np.isnan(a).any():
        stop("T315J_T313_PAIRS Task 313's pairs are not 9,600")
    names = [t.name for _, t in cand]
    elo = t257.g.t240.elo
    per = GAMES // 2
    # stats j1 mid 1 (b): read as Task 313's verdict read them. Codex j2 mid: against its results file (the final
    # reading: §3.2 uses Task 313's last games if they were played again), not a constant (12/4: 201.135... / 238.066...)
    logs = std_frame.paths()[2]
    want_elo = t313_elos(logs / T313_RESULT)
    for y, want in want_elo.items():
        i = np.concatenate([np.arange(j * per, (j + 1) * per) for j, n in enumerate(names) if t313j.anchor_of(n) == y])
        if not abs(float(elo(np.mean(a[i]))) - want) <= 1e-9:
            stop(f"T315J_T313_ELO_DIFFERS Task 313's side does not read as its verdict did ({y})")
    return a, names, cand


def read_313(data, cand):
    """Task 313's side for the shape: (a313, names313, why). Unreadable for any reason (stats j1 mid 1 (c), Codex j2 mid):
    (None, None, reason), and the main verdict is still written. The mark frame_records/t313 (readable before opening:
    no number, no result of this task) is `read`, or `unusable` + the fixed stop line (stats j3 mid N2)."""
    try:
        a313, names313, c313 = load_313(data)
        why = settings_problem(c313, cand + ref_chunks())
        mark = "read"
    except (SystemExit, Exception) as e:
        a313 = names313 = None
        why = f"Task 313's side could not be read: {stop_line(e)}"
        mark = f"unusable {stop_line(e)}"
    (data / RECORDS).mkdir(parents=True, exist_ok=True)
    (data / RECORDS / "t313").write_text(mark + "\n", encoding="utf-8")
    print(f"T315J_T313_READ {mark}", flush=True)
    return a313, names313, why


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
            stop(f"T315J_NOT_DONE {GAMES_DONE} is not there: queue games again (it takes what finished)")
        rc = data / "work/queue/xeon/done" / (GAMES_JOB + ".rc")
        if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            stop(f"T315J_NOT_DONE {GAMES_JOB} did not end with 0: queue games again, then decide")
        note_records(data, "decide")
        rec_ok = records_all_same(data)
        try:
            a, b, names, cand = load_pairs(repo, data)
            a313, names313, why = read_313(data, cand)
            shape_ok = rec_ok and why is None
            shape_why = None if shape_ok else (why or f"the fixed records differ from Task 313's ({RECORDS})")
            res = judge(a, b, names, a313, names313, shape_ok, shape_why)
        except BaseException as e:   # noqa: B036 (a stop here may name a chunk or a fill: detail sealed)
            (data / STOP_DETAIL).write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")   # sealed
            (data / STOP_OUT).write_text(stop_line(e) + "\n", encoding="utf-8")                 # the one line read
            stop(f"T315J_READ_STOPPED the reading's check stopped (detail in {STOP_OUT}, sealed)")
        res.update(start_head=start["head"], engine=ENGINE, engine_sha=ENGINE_SHA, net_sha=start["net"],
                   ref_net_sha=start["ref_net"], ref_games="played here on cf859 .. cf870 (not Task 302's)",
                   records_all_same=rec_ok, boot_seed=BOOT_SEED, shape_seed=SHAPE_SEED,
                   boot=t260.BOOT, eps_elo=EPS_ELO, at=time.strftime("%F %T"))
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.link(tmp, out)            # fails if a results file appeared meanwhile
        os.unlink(tmp)
        print(f"T315J_RESULT written to {RESULT}", flush=True)
    finally:
        os.close(fd)
        os.unlink(lock)


def already_done(key, rc_text, marked):
    """A job whose .rc says 0 is not queued again, except when its mark is gone: `games` without games_done, `decide`
    without the results file (t313cf_confirm's)."""
    return rc_text.split()[:1] == ["0"] and marked


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T315J_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        mark = (data / GAMES_DONE) if key == "games" else (std_frame.paths()[2] / RESULT)
        if already_done(key, rc_file.read_text(encoding="utf-8"), mark.exists()):
            print(f"T315J_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T315J_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t315_judge.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T315J_ENQUEUED {job}", flush=True)


def match():
    """The t315_ TSVs here and on the Xeon (chunks and fills) have the same names and sha256: MATCH / DIFFER only."""
    logs = std_frame.paths()[2]
    here = [f"{t.name} {t302.sha_file(t)}" for t in own_tsvs(logs)]
    r = xeon_frame.ssh(f"cd {xeon_frame.REMOTE}/logs && find . -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\0' | "
                       f"xargs -0 -r sha256sum", check=False, capture=True)
    if r.returncode != 0:
        stop(f"T315J_XEON_UNREACHABLE rc={r.returncode}")
    there = [f"{ln.split()[1]} {ln.split()[0]}" for ln in r.stdout.splitlines() if ln.strip()]
    print(f"T315J_MATCH {'MATCH' if t302.digest_lines(here) == t302.digest_lines(there) else 'DIFFER'} "
          f"{t302.digest_lines(here)[:16]}", flush=True)


# ---------------------------------------------------------------- self-test
def selftest():
    """No network, no game, no net needed. The bootstrap runs at 200 draws here (10,000 only in decide)."""
    import tempfile
    from pathlib import Path
    t260.BOOT = 200
    repo, data, logs, *_ = std_frame.paths()
    assert N_CHUNKS == 192 and N_PAIRS == 9600 and list(SETS) == [f"cf{k}" for k in range(859, 871)]
    assert all(SETS[f"cf{k}"] == tuple(20_000_000 + 1000 * k + 100 * i for i in range(8)) for k in range(859, 871))
    assert list(RESERVED) == [*SETS, "cf871"] and RESERVED["cf871"][0] == 20_871_000
    assert not set(SETS) & set(t302.SETS) and not set(SETS) & set(t302.CONF)
    assert ANCHORS == std_frame.NEXT_REF_TASK302["anchors"] == std_frame.ANCHORS_TASK302 and REF == "task299_fin_dl15b-k175-x8-e8-fx"
    assert ENGINE == "engines/yaneuraou_wide/wide-avx2" and ENGINE_SHA.startswith("d18183f6")
    assert "task315_" in NONCE_JOBS and "task313_" in NONCE_JOBS and "task302_" in NONCE_JOBS
    assert all(n.startswith(("540_", "541_")) for n, _ in JOBS.values()) and t313j.GAMES_JOB == "530_t313_judge_games.sh"
    ref, cand, both = ref_chunks(), cand_chunks(), all_chunks()
    assert len(both) == 2 * N_CHUNKS and [side_of(t.name) for _, t in both[:4]] == ["ref", "cand", "ref", "cand"]
    # the adopted side's commands are Task 302's frame commands (same builder) with the seeds of the new sets
    t302_cmd = [str(x) for x in t302.frame_chunks(t313j.picks(data))[0][0]]       # Codex j1 low: Task 302's own builder
    for (c, t), (d, u) in zip(ref, cand):
        a, b = [str(x) for x in c], [str(x) for x in d]
        x = list(t302_cmd)
        x[x.index("--seed") + 1] = a[a.index("--seed") + 1]
        x[x.index("--b-bin") + 1], x[x.index("--b-eval") + 1], x[x.index("--b-nodes") + 1] = \
            a[a.index("--b-bin") + 1], a[a.index("--b-eval") + 1], a[a.index("--b-nodes") + 1]
        assert a == x, t.name
        assert [i for i, (p, q) in enumerate(zip(a, b)) if p != q] == [a.index("--a-eval") + 1]
        assert a[a.index("--a-bin") + 1] == b[b.index("--a-bin") + 1] == str(data / ENGINE)
        assert a[a.index("--a-nodes") + 1] == str(std_frame.NODES) and a[-2:] == ["--isready-each-game", "1"]
        assert a[a.index("--b-nodes") + 1] == str(ANCHORS[anchor_of(t.name)])
        s = int(a[a.index("--seed") + 1])
        assert any(s in ss for ss in SETS.values()) and t.name.startswith(PREFIX) and u.name.startswith(PREFIX)
        assert side_of(t.name) == "ref" and side_of(u.name) == "cand" and FIN in u.name and REF not in u.name
    assert sum(anchor_of(t.name) == "tanuki" for _, t in cand) == N_CHUNKS // 2
    # the verdict rules on made-up numbers
    assert verdict(0.5, 9) == "STRONGER" and verdict(-9, -0.5) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    assert verdict(1e-10, 5) == "NOT_SHOWN" and verdict(-5, -1e-10) == "NOT_SHOWN"
    assert verdict(0.5, 9, SHAPE_WORDS) == "SHAPE_GAIN" and verdict(-9, -0.5, SHAPE_WORDS) == "SHAPE_LOSS"
    assert verdict(-1, 1, SHAPE_WORDS) == "SHAPE_NOT_SHOWN" and verdict(1e-10, 1, SHAPE_WORDS) == "SHAPE_NOT_SHOWN"
    rng = np.random.default_rng(1)
    names = [t.name for _, t in cand]
    names313 = [t.name for _, t in t313j.cand_chunks(data)]
    b = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=N_PAIRS)
    a = np.clip(b + 0.1, 0, 1)
    r = judge(a, b, names, a, names313, True, None)
    assert r["verdict"] == "STRONGER" and r["pairs"] == N_PAIRS and set(r["per_anchor"]) == set(ROUTINE)
    assert r["shape"]["word"] == "SHAPE_NOT_SHOWN" and r["shape"]["d_shape"] == 0.0     # the same scores on both sides
    assert judge(b, b, names, b, names313, True, None)["verdict"] == "NOT_SHOWN"
    r2 = judge(b, b, names, a, names313, True, None)["shape"]
    elo_ = t257.g.t240.elo
    assert abs(r2["d_shape"] - (float(elo_(np.mean(a))) - float(elo_(np.mean(b))))) < 1e-9          # stats j1 low 5
    w0 = judge(a, b, names, a, names313, True, None)["shape"]
    assert w0["d_shape"] == 0.0 and w0["ci"][1] - w0["ci"][0] > 1    # drawn separately: same scores, not a 0 width
    m0 = judge(a, b, names, None, None, False, "x")
    assert m0["verdict"] == "STRONGER" and m0["shape"] == dict(word=None, d_shape=None, described_only="x")
    assert r2["word"] == "SHAPE_GAIN" and r2["d_shape"] > 10 and r2["ci"][0] > 0
    assert judge(a, b, names, b, names313, True, None)["shape"]["word"] == "SHAPE_LOSS"
    r3 = judge(b, b, names, a, names313, False, "why")["shape"]
    assert r3["word"] is None and r3["described_only"] == "why" and r3["d_shape"] > 10
    # the shape interval draws each side separately: wider than one side's own interval
    w_main = np.diff(compare_openings(a, b, names, 3)["ci"])[0]
    assert np.diff(r2["ci"])[0] > 0 and w_main > 0
    tk = np.array([anchor_of(names[i // 50]) == "tanuki" for i in range(N_PAIRS)])
    rt = judge(np.where(tk, np.clip(b + 0.1, 0, 1), b), b, names, b, names313, True, None)["per_anchor"]
    assert rt["tanuki"]["delta"] > 10 and rt["aoba"]["delta"] == 0.0
    g = opening_keys(names)
    assert len(g) == N_PAIRS // 2 and all(anchor_of(names[i // 50]) != anchor_of(names[j // 50]) for i, j in g)
    assert abs(compare_openings(a, b, names, 5)["delta"] - t260.compare(a, b, 5)["delta"]) < 1e-9
    # boot_elo in batches equals one batch
    gg, pk = np.array(g), np.random.default_rng(2).integers(0, len(g), size=(30, len(g)))
    assert np.allclose(boot_elo(a, gg, pk, batch=7), boot_elo(a, gg, pk, batch=1000))
    # the fresh check: names and seed ranges of cf859 .. cf871 (odd games rounded up; fills too); own names allowed
    with tempfile.TemporaryDirectory() as td:
        lg = Path(td)
        s0, s871 = SETS["cf859"][0], RESERVED["cf871"][7]
        fresh_check(lg, [f"{PREFIX}cf859_x_seed{s0}_n100.tsv", "t302_ladder_x_c00_seed20859800_n26.tsv",
                         f"t999_x_seed{s0 - 1}_n2.tsv", f"t999_x_seed{s0 + 50}_n100.tsv", "t313_cf846_x_seed20846000_n100.tsv",
                         f"t999_x_seed{s871 + 50}_n100.tsv"])
        for bad in ("other_seed20858999_n3.tsv.part", f"t999_x_seed{s0 + 49}_n100.tsv", f"t999_x_seed{s871}_n100.tsv",
                    f"t999_x_c03_seed{s0}_n100_fill064.tsv", f"t302_cf860_x_tanuki160000_c00_seed1_n100.tsv",
                    "t315cf_cf871_x_seed1_n100.tsv", f"cf870_x_seed1_n100.tsv.bad-1", "other_cf871.tsv",
                    "other_cf858_cf859_seed1_n100.tsv", "othercf871.tsv"):
            try:
                fresh_check(lg, [bad])
                raise AssertionError(f"{bad} was not seen")
            except SystemExit as e_:
                assert "T315J_NOT_FRESH" in str(e_) and "fill" not in str(e_) and ".tsv" not in str(e_), str(e_)
        (lg / f"t999_x_seed{s0}_n100.tsv").write_text("")
        try:
            fresh_check(lg, [])
            raise AssertionError("a local TSV was not seen")
        except SystemExit as e_:
            assert "T315J_NOT_FRESH" in str(e_)
    # the TSV header checks (t313_judge's) for both sides; the yardstick side of the headers (section 3.2 (2))
    c, t = cand[0]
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
        f = tdp / t.name
        f.write_text(line1 + "\n" + line2 + "\n")
        assert header_problem(c, f, ENGINE, f"eval_dirs/{FIN}") is None
        assert header_problem(c, f, ENGINE, f"eval_dirs/{REF}") == ["eval_dir_a(cand)"]
        g_ = tdp / f"{f.stem}_fill064.tsv"
        seed0 = int(a_[a_.index("--seed") + 1])
        g_.write_text(line1.replace(f"seed={seed0}", f"seed={seed0 + 32}").replace("max_games=100", "max_games=36")
                      + "\n" + line2 + "\n")
        assert not headers_problem(c, f, ENGINE, f"eval_dirs/{FIN}")
        g2 = tdp / f"{f.stem}_x.tsv"
        g2.write_text(line1.replace("yaneuraou/eval", "other/eval") + "\n" + line2.replace("go_b='go nodes 160000'",
                      "go_b='go nodes 1'").replace("extra_b=[]", "extra_b=[x]") + "\n")
        assert header_problem(c, g2, ENGINE, f"eval_dirs/{FIN}") and own_side_problem(c, g2, ENGINE, f"eval_dirs/{FIN}") is None
        g2.write_text(line1 + "\n" + line2.replace("go_a='go nodes 100000'", "go_a='go nodes 1'") + "\n")
        assert own_side_problem(c, g2, ENGINE, f"eval_dirs/{FIN}") == ["go_a"]
        assert own_side_problem(c, g2, ENGINE, f"eval_dirs/{REF}") == ["eval_dir_a(cand)", "go_a"]
        assert own_side_problem(c, g_, ENGINE, f"eval_dirs/{FIN}") is None                   # a fill, with fill_cmd
        ys = yardstick_side(f)
        assert ys[2] == "go nodes 160000" and ys[3] == "USI_OwnBook:false,Threads:1" and ys[4] == "[]" and ys[0].endswith("YaneuraOu-by-gcc")
        assert yardstick_sides([(c, f)], lambda n: "tanuki") == {("tanuki", ys)}
        g_.write_text(line1 + "\n" + line2.replace("extra_b=[]", "extra_b=[USI_Hash=64]") + "\n")
        assert len(yardstick_sides([(c, f)], lambda n: "tanuki")) == 2                    # a fill's yardstick differs
        rec = tdp / "rec"
        rec.mkdir()
        (rec / (f.name + ".sha256")).write_text(t302.sha_file(f) + "\n")
        check_used_sha(data, [f], rec)
        f.write_text(line1 + "\n" + line2 + "\nchanged\n")
        try:
            check_used_sha(data, [f], rec)
            raise AssertionError("a changed TSV was read")
        except SystemExit as e:
            assert "T315J_TSV_CHANGED" in str(e)
    # settings_problem: the same yardstick side on both sides passes; one other node count does not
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
    # the records log: all same with a start and a xeon line -> ok; a differ anywhere, or no xeon line -> not
    with tempfile.TemporaryDirectory() as td:
        d_ = Path(td)
        (d_ / WORK).mkdir(parents=True)
        for n in ("start", "xeon", "decide"):
            assert records_all_same(d_) is False
            (d_ / RECORDS).mkdir(parents=True, exist_ok=True)
            (d_ / RECORDS / n).write_text("same\n")
        assert records_all_same(d_) is True
        (d_ / RECORDS / "differ").write_text("differ\n")
        assert records_all_same(d_) is False
        (d_ / RECORDS / "differ").unlink()
        (d_ / RECORDS / "xeon").write_text("differ\n")
        assert records_all_same(d_) is False
        (d_ / RECORDS / "xeon").unlink()
        assert note_records(d_, "xeon", "task315_judge") is True and not (d_ / RECORDS / "xeon").exists()   # sealed only
        assert xeon_marks(d_) is True and records_all_same(d_) is True
        real_now = globals()["records_now"]
        try:
            globals()["records_now"] = lambda: {"x": "y"}                    # a differ at a fill job: noted, not a stop
            assert note_records(d_, "xeon", "task315_judge_fill1") is False and not (d_ / RECORDS / "differ").exists()
        finally:
            globals()["records_now"] = real_now
        assert xeon_marks(d_) is False and (d_ / RECORDS / "differ").exists() and records_all_same(d_) is False
    # stats j3 mid N1: a differ at a job, then the same job name rerun with same: still differ
    with tempfile.TemporaryDirectory() as td:
        d_ = Path(td)
        real_now = globals()["records_now"]
        try:
            globals()["records_now"] = lambda: {"x": "y"}
            note_records(d_, "xeon", "task315_judge_fill1")
        finally:
            globals()["records_now"] = real_now
        note_records(d_, "xeon", "task315_judge_fill1")
        note_records(d_, "xeon", "task315_judge")
        assert xeon_marks(d_) is False
    # stats j3 mid N2 / low 1: Task 313's side failing in load_313 (OSError) or settings_problem: mark with the reason
    with tempfile.TemporaryDirectory() as td:
        d_ = Path(td)
        real_l, real_s = globals()["load_313"], globals()["settings_problem"]
        try:
            def bad_load(_d):
                raise OSError("t313_cf846_x_tanuki160000_c00_seed1_n100_fill064.tsv: read error")
            globals()["load_313"] = bad_load
            import contextlib
            import io
            quiet = contextlib.redirect_stdout(io.StringIO())       # Codex j4 low: no made-up mark in the start log
            quiet.__enter__()
            x = read_313(d_, [])
            mk = (d_ / RECORDS / "t313").read_text().strip()
            assert x[0] is None and x[2].startswith("Task 313's side could not be read") and \
                mk == "unusable STOP OSError ? t313_cf846_x_tanuki160000_c00_seed1_n100", mk
            globals()["load_313"] = lambda _d: (b, names313, [])
            def bad_set(*_a):
                raise SystemExit("T315J: T315J_T313_UNUSABLE x")
            globals()["settings_problem"] = bad_set
            assert read_313(d_, [])[0] is None and (d_ / RECORDS / "t313").read_text().startswith("unusable STOP SystemExit T315J_T313_UNUSABLE")
            globals()["settings_problem"] = lambda *_a: None
            assert read_313(d_, [])[2] is None and (d_ / RECORDS / "t313").read_text().strip() == "read"
        finally:
            quiet.__exit__(None, None, None)
            globals()["load_313"], globals()["settings_problem"] = real_l, real_s
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "r.json"
        f.write_text(json.dumps({"per_anchor": {"tanuki": {"elo": {"candidate": 1.5}}, "aoba": {"elo": {"candidate": 2.5}}}}))
        assert t313_elos(f) == {"tanuki": 1.5, "aoba": 2.5}
        f.write_text('{"per_anchor": {"tanuki": {"elo": {"candidate": NaN}}, "aoba": {"elo": {"candidate": 2.5}}}}')
        try:
            t313_elos(f)
            raise AssertionError("a NaN Elo was taken")
        except SystemExit as e_:
            assert "T315J_T313_RESULT_NONFINITE" in str(e_) and stop_line(e_).split()[2] == "T315J_T313_RESULT_NONFINITE"
    assert set(SET_NAME.findall("x_cf8591_cf871.tsv")) == {"cf8591", "cf871"}
    assert already_done("games", "0 x", True) and not already_done("games", "0 x", False)
    assert already_done("decide", "0 x", True) and not already_done("decide", "0 x", False)
    assert not already_done("games", "1 x", True)
    e_ = SystemExit(f"T315J: T315J_FAULT t315_cf859_{FIN}_tanuki160000_c03_seed20859300_n100.tsv: game 0..57 bad")
    assert stop_line(e_) == f"STOP SystemExit T315J_FAULT t315_cf859_{FIN}_tanuki160000_c03_seed20859300_n100"
    assert stop_line(ValueError("rows 0..63 of t313_cf846_z_aoba56000_c01_seed1_n100_fill064.tsv")) == \
        "STOP ValueError ? t313_cf846_z_aoba56000_c01_seed1_n100"
    assert hide_fill(f"t315_cf859_x_c00_seed1_n100_fill064.tsv") == "t315_cf859_x_c00_seed1_n100_fill###.tsv"
    assert "experiments/alphazero/t313_judge.py" in watched(repo) and "experiments/alphazero/t315_judge_run.sh" in watched(repo)
    print(f"T315J_SELFTEST ok chunks={len(both)} pairs={N_PAIRS}", flush=True)


def main():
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
