#!/usr/bin/env python3
"""Task 282: the adopted base's recipe on ALL the public data (chunks 0-124, 7,992,906,415 positions) for TWO epochs
on the fast trainer path (reports/task282_all_data_two_epochs.md).

The adopted eval since 11/19 (Task 279, task279_fin_c64x4-fx) is chunks 0-31 and 33-64 (4,092,800,000 positions)
for four epochs (15,987,712 updates). This task keeps everything (width 512x2-8-96, the fast path
--fused-ft --checkpoint-on-timer --chunk-ahead, lr 6e-5 linearly to 1% over all updates, seed 20260625, the F204
finish on the same path) and changes only the data: every chunk once per epoch, two epochs (15,611,352 updates, 2.35%
fewer than Task 279). Chunk 124 is the true end of the data (suisho5_c124.partial.bin, 63,106,415 rows), read as four
ranges of its own length. The verdict plays the new eval against the adopted eval on twelve sets nobody has played
(cf782 .. cf793) in Task 279's frame (Xeon, wide AVX2 build, 100k nodes, default hash, --isready-each-game 1,
tanuki 56k and aoba 20k), 9,600 opening pairs per arm; the adopted eval plays them while the base trains (`prep`).

    python t282_all_data.py stamp        size, mtime and sha256 of the 125 chunks, checked against docs/suisho5_chunks.tsv
    python t282_all_data.py enqueue-prep the queue job for prep
    python t282_all_data.py prep         the Xeon: the adopted eval on the twelve sets (a queue job)
    python t282_all_data.py train        base, finish, exports, then the Xeon queue jobs (xeon, decide)
    python t282_all_data.py xeon         the new eval's 192 chunks on the Xeon (a queue job, after train)
    python t282_all_data.py decide       the verdict (once; the report's rules)
    python t282_all_data.py preflight [--local]  names, pairs, frames, fresh sets (no games)
    python t282_all_data.py selftest     names, chunk lists, ranges, updates, the verdict rules on made-up numbers
    python t282_all_data.py power        the report's power table
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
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
import t260_time2x as t260  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t279_four_epochs_fast as t279  # noqa: E402
import t279_confirm as t279c  # noqa: E402

TAG = "task282"
PREFIX = "t282_"
WORK = "work/task282"
EPOCHS = 2
FLAGS = t279.FLAGS                                         # --fused-ft --checkpoint-on-timer --chunk-ahead
FREE_GIB = t279.FREE_GIB
CHUNKS = list(range(125))                                  # 0-123 complete, 124 the end of the data
SPLIT = 4                                                  # each chunk as four ranges, as Tasks 258-279
SEED = t279.SEED                                           # 20260625
CTRL_BASE, ADOPTED = t279.BASE, t279.FIN                   # task279_base_c64x4-fx, task279_fin_c64x4-fx
BASE = f"{TAG}_base_c0-124x2-fx"
FIN = f"{TAG}_fin_c0-124x2-fx"
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in range(20782000, 20794000, 1000)}  # cf782 .. cf793
ROUTINE = dict(std_frame.ANCHORS_TASK203)                          # tanuki 56k, aoba 20k
PER_SET = 8 * (std_frame.CHUNK // 2) * len(ROUTINE)        # 800 opening pairs per set
N_PAIRS = len(SETS) * PER_SET                              # 9,600 opening pairs
N_CHUNKS = len(SETS) * 8 * len(ROUTINE)                    # 192 chunks per arm
LOCK = "task282_decide.lock"
BOOT_SEED = 20821119
RESULTS = "task282_results.json"
STAMPS = f"{WORK}/chunks.json"                             # this task's stamp: size, mtime, sha256 of the 125 chunks
N_TOTAL = 7_992_906_415


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data
def table(repo):
    """docs/suisho5_chunks.tsv: index -> (rows, sha256) for chunks 0-124 (124 may be short; 0-123 must be complete)."""
    want = {}
    for line in (repo / "docs/suisho5_chunks.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        i, rows, sha = line.split("\t")[:3]
        want[int(i)] = (int(rows), sha)
    if sorted(want) != CHUNKS or any(want[i][0] != 63_950_000 for i in CHUNKS[:-1]) or \
            sum(r for r, _ in want.values()) != N_TOTAL:
        raise SystemExit("T282: docs/suisho5_chunks.tsv is not 124 complete chunks + the end (7,992,906,415 rows)")
    return want


def chunk_path(data, i):
    d = data / "public/suisho5_chunks"
    return d / (f"suisho5_c{i:03d}.partial.bin" if i == 124 else f"suisho5_c{i:03d}.bin")


def chunk_ranges(data, rows):
    """Each chunk as SPLIT ranges of its own length (for a complete chunk exactly t199_lazy.ranges(paths, 4))."""
    out = []
    for i in CHUNKS:
        n, step = rows[i], rows[i] // SPLIT
        out += [f"{chunk_path(data, i)}:{k * step}:{n if k == SPLIT - 1 else (k + 1) * step}" for k in range(SPLIT)]
    return out


def planned_updates(rows, batch=1024):
    """The trainer's count: epochs x the sum over ranges of ceil(rows / batch)."""
    per = 0
    for i in CHUNKS:
        step = rows[i] // SPLIT
        per += sum(math.ceil(((rows[i] if k == SPLIT - 1 else (k + 1) * step) - k * step) / batch) for k in range(SPLIT))
    return EPOCHS * per


def stamp(repo, data):
    """Hash every chunk from the medium (page cache dropped), check docs/suisho5_chunks.tsv, write the stamp file."""
    want = table(repo)
    out = {}
    for i in CHUNKS:
        p = chunk_path(data, i)
        st = p.stat()
        if st.st_size != want[i][0] * 40:
            raise SystemExit(f"T282_STAMP {p.name}: {st.st_size} bytes, want {want[i][0] * 40}")
        h = t242.sha256(p)
        if h != want[i][1]:
            raise SystemExit(f"T282_STAMP {p.name}: sha256 {h[:12]} is not docs/suisho5_chunks.tsv's {want[i][1][:12]}")
        out[p.name] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h)
        print(f"T282_STAMP {i} {p.name} ok {time.strftime('%T')}", flush=True)
    f = data / STAMPS
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, f)
    print(f"T282_STAMP_DONE {len(out)} chunks -> {f}", flush=True)


def chunks_unchanged(data):
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    return [p.name for p in (chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in s or
            (p.stat().st_size, p.stat().st_mtime_ns) != (s[p.name]["size"], s[p.name]["mtime_ns"])]


# ---------------------------------------------------------------- training
def base_args(data, repo):
    """Task 279's base arguments with every chunk (125 x 4 ranges) and two epochs; nothing else changes."""
    rows = {i: r for i, (r, _) in table(repo).items()}
    a = list(t279.base_args(data))
    a[a.index("--psv-chunks") + 1] = ",".join(chunk_ranges(data, rows))
    a[a.index("--epochs") + 1] = str(EPOCHS)
    return a


def fin_args(data):
    a = list(t279.fin_args(data))
    a[a.index("--init-weights") + 1] = data / "models" / BASE / "nnue_final.pt"
    return a


def same_identity(mine, control, skip):
    a, b = mine["run_identity"], control["run_identity"]
    return [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]


def check_trained_chunks(h, repo, data):
    """The trainer's record of what it read (run_identity["chunks"]: one entry per range, in order) is exactly the
    500 ranges of chunk_ranges: the resolved path, the half-open range and docs/suisho5_chunks.tsv's sha256 of each
    (gpt-6.2-sol, 1st round: the record must be checked range by range, not the first record of each file only)."""
    want_tab = table(repo)
    rows = {i: r for i, (r, _) in want_tab.items()}
    want = []
    for spec in chunk_ranges(data, rows):
        path, lo, hi = spec.rsplit(":", 2)
        i = CHUNKS[[str(chunk_path(data, k)) for k in CHUNKS].index(path)]
        want.append((str(Path(path).resolve()), int(lo), int(hi), want_tab[i][1]))
    got = [(c["source"]["path"], c["lo"], c["hi"], c["source"]["sha256"]) for c in h["run_identity"]["chunks"]]
    if got != want or h.get("chunks") != h["run_identity"]["chunks"]:
        bad = [k for k, (x, y) in enumerate(zip(got, want)) if x != y]
        raise RuntimeError(f"T282: the trainer's chunk record is not the 500 ranges with the table's sha256 "
                           f"({len(got)} entries, first differing {bad[:3]})")


def check_base(data, repo):
    """Only the data list, the epochs and the output may differ from Task 279's base (the same fast path)."""
    check_base_h(history(data, BASE), history(data, CTRL_BASE), repo, data)


def check_base_h(mine, ctrl, repo, data):
    check_trained_chunks(mine, repo, data)
    a, b = mine["run_identity"], ctrl["run_identity"]
    bad = same_identity(mine, ctrl, ("out", "epochs", "psv_chunks", "chunks", "decoder_stamp", "val_psv_stamp"))
    rows = {i: r for i, (r, _) in table(repo).items()}
    if a["psv_chunks"] != ",".join(chunk_ranges(data, rows)) or len(a["psv_chunks"].split(",")) != SPLIT * len(CHUNKS):
        bad.append("psv_chunks (files, ranges or order)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    va, vb = a["val_psv_stamp"], b["val_psv_stamp"]
    if (va["source"]["sha256"], va["lo"], va["hi"]) != (vb["source"]["sha256"], vb["lo"], vb["hi"]):
        bad.append("val_psv_stamp")
    want = planned_updates(rows)
    if (mine["epochs"], ctrl["epochs"]) != (EPOCHS, 4) or mine["updates"] != want or \
            mine.get("planned_updates") != want or mine["n_train"] != N_TOTAL:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']} want "
                   f"{EPOCHS}/{want}/{N_TOTAL}")
    bad += [f"top {k}" for k in ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "val_psv") if mine.get(k) != ctrl.get(k)]
    if bad:
        raise RuntimeError(f"{BASE} is not {CTRL_BASE}'s recipe on all the data for {EPOCHS} epochs: {bad}")


def check_finish(data):
    mine, ref = history(data, FIN), history(data, ADOPTED)
    bad = same_identity(mine, ref, ("out", "init_weights"))
    if mine["run_identity"]["init_weights"] != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not the adopted eval's finish on {BASE}: {bad}")


def export(name, model_dir, data, logs, py, repo, env):
    """t247.export with this task's stamp file (work/task282/exports.json) and gate directories."""
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    import shutil
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / FIN):
        raise SystemExit(f"T282_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 6)")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    out = data / "models" / BASE
    if not t247.trained(out):
        changed = chunks_unchanged(data)
        if changed:
            raise RuntimeError(f"chunks not as this task's stamp hashed them (run `stamp`): {changed[:3]}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, repo), BASE)
        print(f"T282_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, BASE)
    check_base(data, repo)
    print(f"T282_BASE_VAL {['%.6f' % e['val_loss'] for e in history(data, BASE)['history']]} "
          f"(Task 279's four epochs: {['%.6f' % e['val_loss'] for e in history(data, CTRL_BASE)['history']]})", flush=True)
    export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T282_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, FIN)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data, (("406_t282_xeon.sh", "xeon"), ("407_t282_decide.sh", "decide")))
    print("T282_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    """As t279.enqueue: a job is left alone if pending, running or done with rc 0; a failed record is moved aside and
    the job is queued again (the games reuse the chunks already played; decide stops if a results file exists)."""
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running")):
            print(f"T282_ENQUEUE already queued: {name}", flush=True)
            continue
        rc_file = q / "done" / (name + ".rc")
        if rc_file.exists():
            if rc_file.read_text(encoding="utf-8").split()[0] == "0":
                print(f"T282_ENQUEUE already done: {name}", flush=True)
                continue
            st = time.strftime("%Y%m%d-%H%M%S")
            for f in (rc_file, q / "done" / name):
                if f.exists():
                    f.rename(f.with_name(f"{f.name}.failed-{st}"))
            print(f"T282_ENQUEUE moved the failed record of {name} aside ({st})", flush=True)
        elif (q / "done" / name).exists():
            raise SystemExit(f"T282: done/{name} exists without its .rc; look before queueing again")
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t282_all_data.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T282_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name):
    """Task 279's answer frame on the twelve new sets, named t282_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def cand_chunks():
    return own_chunks(FIN)


def ref_chunks():
    return own_chunks(ADOPTED)


def check_pairs():
    """FIN's chunks must be the adopted eval's chunks with only the eval and the file name changed."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = cand_chunks(), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T282: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a = [str(x) for x in ca]
        b = [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                ta.name.replace(FIN, ADOPTED) != tb.name:
            raise SystemExit(f"T282: {ta.name} is not {tb.name} with {FIN}'s eval")
    return mine, theirs


def all_names():
    return [t.name for _, t in cand_chunks() + ref_chunks()]


def declared_sets():
    """Every set declared for the frames of Tasks 247-279 (t279_confirm's list: ... cf780, cf762-773) plus cf781."""
    return [*t279c.declared_sets(), t279c.SETS]


def fresh_check(logs, remote_names=()):
    """The twelve sets do not overlap each other or any declared set, and no TSV here or on the Xeon but this task's
    plays their openings (a chunk with seed s draws s .. s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(hi > lo2 for (_, hi), (lo2, _) in zip(mine, mine[1:])):
        raise SystemExit("T282: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < bb and a < hi for a, bb in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for d in declared_sets() for ss in d.values() for u in ss):
        raise SystemExit("T282: the sets overlap a declared set")
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T282: the sets' openings were played before: {other[:3]}")


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def check_evals(data, need_fin):
    """The adopted eval's nn.bin as Task 279's export stamped it, and (after train) FIN as this task's export did."""
    p = data / t279.WORK / "exports.json"
    if json.loads(p.read_text(encoding="utf-8")).get(ADOPTED) != t242.sha256(data / "eval_dirs" / ADOPTED / "nn.bin"):
        raise SystemExit(f"T282: eval_dirs/{ADOPTED}/nn.bin is not Task 279's export")
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T282: eval_dirs/{FIN}/nn.bin is not this task's export")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = all_names()
    if len(names) != 2 * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T282: chunk names are not {2 * N_CHUNKS} unique names")
    check_pairs()
    for c, t in cand_chunks() + ref_chunks():
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T282: {t.name} is not Task 257's answer frame")
    t257.check_frame()
    check_evals(data, need_fin)
    remote = []
    if xeon:
        import xeon_frame
        r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                           capture=True)
        if r.returncode != 0:
            raise SystemExit(f"T282_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
        remote = r.stdout.split()
        t257.check_frame_xeon()
    fresh_check(logs, remote)
    done = {k: sum(t106.complete(t) for _, t in f) for k, f in (("fin", cand_chunks()), ("adopted", ref_chunks()))}
    print(f"T282_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    """t279's patterns with task281_ and task282_ added (their jobs end with DONE_<nonce>)."""
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*|*/task275_*|"
                        f"*/task279_*|*/task281_*|*/task282_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T282_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t279.play)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task282_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task282_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T282_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T282_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def prep():
    preflight()
    play([(ADOPTED, ref_chunks())])
    print("T282_PREP_DONE", flush=True)


def xeon():
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T282_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def compare(a, b, seed, sl=slice(None)):
    return t260.compare(a, b, seed, sl)


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T282: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T282: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(data, logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(data, logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, refs = check_pairs()
    missing = [t.name for _, t in mine + refs if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T282_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    a, b = (t246.padded_scores(x) for x in (mine, refs))
    if not len(a) == len(b) == N_PAIRS:
        raise SystemExit(f"T282: {len(a)} / {len(b)} pairs, expected {N_PAIRS}")
    main = compare(a, b, BOOT_SEED)                    # the verdict: FIN - the adopted eval
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, **main, verdict=verdict(*main["ci"]))
    elo = t257.g.t240.elo
    res["elo"] = {k: float(elo(np.nanmean(v))) for k, v in (("arm", a), ("ref", b))}
    half = N_PAIRS // 2
    res["desc"] = dict(first6=compare(a, b, BOOT_SEED + 1, slice(0, half)),
                       last6=compare(a, b, BOOT_SEED + 2, slice(half, N_PAIRS)))
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T282: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    for k, y in enumerate(ROUTINE):
        idx = np.concatenate([np.arange((2 * s + k) * per, (2 * s + k + 1) * per) for s in range(len(SETS))])
        res["desc"][y] = compare(a[idx], b[idx], BOOT_SEED + 5 + k)
    res["exports"] = json.loads((data / WORK / "exports.json").read_text(encoding="utf-8"))
    res["at"] = time.strftime("%F %T")
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T282_RESULT {FIN} - {ADOPTED} = {f(main)} -> {res['verdict']}", flush=True)
    for k, v in res["desc"].items():
        print(f"T282_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T282_PART {k} {f(v)}", flush=True)


# ---------------------------------------------------------------- checks
def power(se=4.36):
    """P(verdict) for a true difference. SE 4.36: the statistics review's recount of Task 275's raw 9,600 pairs in
    this frame (Task 279 section 3; t279.power's 4.22 is slightly optimistic)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print(f"se={se:.2f}\ntrue\tP(STRONGER)\tP(WEAKER)")
    for true in (-15, -10, -5, 0, 5, 8, 10, 15, 20):
        print(f"{true:+d}\t{1 - cdf(1.96 - true / se):.3f}\t{cdf(-1.96 - true / se):.3f}")


def selftest():
    repo, data, *_ = std_frame.paths()
    assert (CTRL_BASE, ADOPTED, SEED) == ("task279_base_c64x4-fx", "task279_fin_c64x4-fx", 20260625)
    assert (BASE, FIN) == ("task282_base_c0-124x2-fx", "task282_fin_c0-124x2-fx")
    assert list(SETS) == [f"cf{k}" for k in range(782, 794)] and len(CHUNKS) == 125
    used = {u for d in declared_sets() for ss in d.values() for u in ss}
    assert not set(u for ss in SETS.values() for u in ss) & used
    want = table(repo)
    rows = {i: r for i, (r, _) in want.items()}
    assert rows[124] == 63_106_415 and sum(rows.values()) == N_TOTAL
    specs = chunk_ranges(data, rows)
    assert len(specs) == 500
    # complete chunks: exactly the ranges Tasks 258-279 used (t199_lazy.ranges(paths, 4))
    from t199_lazy import ranges
    assert specs[:496] == ranges([chunk_path(data, i) for i in range(124)], 4)
    t279_specs = t279.base_args(data)[t279.base_args(data).index("--psv-chunks") + 1].split(",")
    # the same file names and ranges as Task 279's (its chunks 2-15 and 33-64 were on the USB drive then)
    base = lambda sp: os.path.basename(sp)
    assert len(t279_specs) == 256 and set(map(base, t279_specs)) <= set(map(base, specs))
    c124 = [s.rsplit(":", 2) for s in specs[496:]]
    assert all(p.endswith("suisho5_c124.partial.bin") for p, _, _ in c124)
    lohi = [(int(lo), int(hi)) for _, lo, hi in c124]
    assert lohi[0][0] == 0 and lohi[-1][1] == 63_106_415 and all(x[1] == y[0] for x, y in zip(lohi, lohi[1:]))
    assert planned_updates(rows) == 15_611_352, planned_updates(rows)
    # the trainer's count for Task 279 from the same function: 64 chunks x 4 ranges x ceil(15,987,500 / 1024) x 4 epochs
    assert 4 * 256 * math.ceil(15_987_500 / 1024) == 15_987_712
    a, b = base_args(data, repo), t279.base_args(data)
    assert a[-3:] == FLAGS and len(a) == len(b) and "--lazy-ft-kernel" not in a
    diff = [str(b[k - 1]) for k, (x, y) in enumerate(zip(a, b)) if str(x) != str(y)]
    assert diff == ["--psv-chunks", "--epochs"] and a[a.index("--epochs") + 1] == "2", diff
    f, g = fin_args(data), t279.fin_args(data)
    assert len(f) == len(g) and f[-3:] == FLAGS
    diff = [str(g[k - 1]) for k, (x, y) in enumerate(zip(f, g)) if str(x) != str(y)]
    assert diff == ["--init-weights"] and str(f[f.index("--init-weights") + 1]).endswith(f"{BASE}/nnue_final.pt"), diff
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    names = all_names()
    assert len(names) == 384 and len(set(names)) == 384 and all(n.startswith(PREFIX) for n in names)
    check_pairs()
    assert same_identity(dict(run_identity=dict(x=1, out="a")), dict(run_identity=dict(x=1, out="b")), ("out",)) == []
    assert same_identity(dict(run_identity=dict(x=2)), dict(run_identity=dict(x=1)), ()) == ["x"]
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    elo = t257.g.t240.elo
    r = compare(x, y, 5)
    assert abs(r["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9 and r["ci"][0] > 0
    # check_base on a made-up history: Task 279's base record with this task's data, epochs and updates
    import copy
    ctrl = history(data, CTRL_BASE)
    fake = copy.deepcopy(ctrl)
    ri = fake["run_identity"]
    ri.update(out=str(data / "models" / BASE), epochs=EPOCHS, psv_chunks=",".join(specs))
    ri["chunks"] = []
    for sp in specs:
        path, lo, hi = sp.rsplit(":", 2)
        i = CHUNKS[[str(chunk_path(data, k)) for k in CHUNKS].index(path)]
        ri["chunks"].append(dict(source=dict(path=str(Path(path).resolve()), size=rows[i] * 40, mtime_ns=1,
                                             sha256=want[i][1]), lo=int(lo), hi=int(hi)))
    fake.update(chunks=ri["chunks"], epochs=EPOCHS, updates=15_611_352, planned_updates=15_611_352, n_train=N_TOTAL)
    check_base_h(fake, ctrl, repo, data)
    for breaker in (lambda f: f["run_identity"].update(seed=1), lambda f: f["run_identity"]["chunks"][7].update(hi=1),
                    lambda f: f["run_identity"]["chunks"].pop(), lambda f: f.update(updates=15_611_351),
                    lambda f: f["run_identity"]["chunks"][499]["source"].update(sha256="0" * 64)):
        bad = copy.deepcopy(fake)
        breaker(bad)
        bad["chunks"] = bad["run_identity"]["chunks"]
        try:
            check_base_h(bad, ctrl, repo, data)
        except RuntimeError:
            continue
        raise AssertionError("check_base_h passed a broken history")
    print("T282_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stamp":
        stamp(repo, data)
    elif cmd == "prep":
        prep()
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "preflight":
        preflight(xeon="--local" not in sys.argv)
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        power()
    elif cmd == "enqueue-prep":
        enqueue(data, (("405_t282_prep.sh", "prep"),))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
