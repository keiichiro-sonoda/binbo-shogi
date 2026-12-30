#!/usr/bin/env python3
"""Task 258: the adopted base's recipe on about twice the data for ONE epoch (reports/task258_data4x_1ep.md).

The adopted eval task247_fin_c0-31-lrdecay = base task247_base_c0-31-lrdecay (512x2-8-96 from scratch, chunks 0-31 for two
epochs, lr 6e-5 decaying linearly to 6e-7 over every update, seed 20260625) + F204's finish (2 epochs). This task trains
the same base on 64 chunks (0-31 and 33-64; chunk 32 is skipped, its first part lies in the deleted volume 2) for ONE
epoch: the same 3,996,875 updates and the same lr schedule, but no position is seen twice. Then the same finish.

The finished arm plays cf570 / cf571 (std_frame.spaced_set(20570000 / 20571000)) and conf247fresh (spaced_set(20348000))
against tanuki 56k and aoba 20k on the Xeon, in Task 257's answer frame (wide AVX2 build, 100k nodes, default hash,
--isready-each-game 1). The adopted eval played the same chunks in Task 257 (t257_cf57x_task247_fin_c0-31-lrdecay_*)
and in Task 247's confirmation (conf247fresh_task247_fin_c0-31-lrdecay_*); those games are its side of the pairs.

    python t258_data4x.py fetch      chunks 33-64 from the Xeon's SSD to the USB drive (sha256 against docs/suisho5_chunks.tsv),
                                     then every one of the 64 chunks hashed from its medium (stamps for train)
    python t258_data4x.py train      base, finish, exports, then the Xeon queue jobs (answer, decide)
    python t258_data4x.py xeon       the finished arm's 48 answer chunks on the Xeon (a queue job, after Task 257's decide)
    python t258_data4x.py decide     the verdict (once; the report's rule)
    python t258_data4x.py selftest   names, chunk lists, ranges, the verdict rule on made-up numbers
    python t258_data4x.py power      the report's power table
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import t194_scale  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task258"
PREFIX = "t258_"
WORK = "work/task258"
CHUNKS = [*range(0, 32), *range(33, 65)]                 # 64 chunks, 4,092,800,000 positions
EXTERNAL = set(range(2, 16)) | set(range(33, 65))         # on the USB drive (t242.EXT_DIR); 0, 1, 16-31 on the disk
N = 63_950_000
CTRL_BASE = t247.base_name("DW")                           # task247_base_c0-31-lrdecay
ADOPTED = t247.fin_name("DW", 2)                           # task247_fin_c0-31-lrdecay
SEED = t247.SEEDS["DW"]                                    # 20260625, the adopted base's and finish's seed
BASE = f"{TAG}_base_c64x1-lrdecay"
FIN = f"{TAG}_fin_c64x1-lrdecay"
CONF = dict(t247.CONF)                                     # conf247fresh: Task 247's confirmation set (adopted eval played it)
SETS = {**t257.SETS_NEW, **CONF}                           # cf570, cf571, conf247fresh; f247fresh (the choosing set) is not used
ROUTINE = dict(std_frame.ANCHORS_TASK203)                          # tanuki 56k, aoba 20k
N_PAIRS = len(SETS) * 8 * (std_frame.CHUNK // 2) * len(ROUTINE)   # 2,400 opening pairs
N_CHUNKS = len(SETS) * 8 * len(ROUTINE)                    # 48 chunks per arm
LOCK = "task258_decide.lock"
BOOT, BOOT_SEED = 10000, 20581107
RESULTS = "task258_results.json"


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


def chunk_path(data, i):
    return (t242.EXT_DIR if i in EXTERNAL else t194_scale.chunk_dir(data)) / f"suisho5_c{i:03d}.bin"


def table(repo):
    want = {}
    for line in (repo / "docs/suisho5_chunks.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        i, rows, sha = line.split("\t")[:3]
        if int(i) in CHUNKS and int(rows) == N:
            want[int(i)] = sha
    if sorted(want) != CHUNKS:
        raise SystemExit(f"T258: docs/suisho5_chunks.tsv lacks complete rows for chunks {sorted(set(CHUNKS) - set(want))}")
    return want


# ---------------------------------------------------------------- data
def fetch(repo, data):
    """rsync chunks 33-64 to the USB drive (a .part, sha256, rename), then hash all 64 chunks from their media."""
    import xeon_frame
    want = table(repo)
    t242.EXT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(33, 65):
        p = chunk_path(data, i)
        if p.exists() and p.stat().st_size == N * 40 and t242.sha256(p) == want[i]:
            continue
        tmp = p.with_name(p.name + ".part")
        subprocess.run(["rsync", "-a", "--inplace", f"{xeon_frame.HOST}:{t194_scale.REMOTE_CHUNKS}/{p.name}", str(tmp)],
                       check=True)
        if t242.sha256(tmp, flush=True) != want[i]:
            raise SystemExit(f"T258: chunk {i}: sha256 differs after the copy")
        os.replace(tmp, p)
        print(f"T258_FETCHED {p.name} {time.strftime('%T')}", flush=True)
    stamp = {}
    for i in CHUNKS:
        p = chunk_path(data, i)
        if t242.sha256(p) != want[i]:
            raise SystemExit(f"T258: chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        st = p.stat()
        stamp[p.name] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
    (data / WORK).mkdir(parents=True, exist_ok=True)
    (data / WORK / "chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T258_FETCH_DONE {len(stamp)} chunks verified", flush=True)


# ---------------------------------------------------------------- training
def base_args(data):
    paths = [chunk_path(data, i) for i in CHUNKS]
    args = w.base_args(data, ranges(paths, 4), 1, [*w.WIDE, *t247.W_FLAGS, "--seed", str(SEED)])
    args[args.index("--val-every-chunks") + 1] = "64"    # the adopted base's (128 ranges x 2 epochs, every 64 ranges)
    return args


def fin_args(data):
    manifest = data / "work/task205/F204.json"
    val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
    return [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *w.WIDE, "--batch", "1024", "--scale-cp", "600",
            "--factorize", "--augment-mirror", "--mirror-cache", data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam",
            "--objective", "wdl", "--wdl-lambda", "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5",
            "--epochs", "2", "--init-weights", data / "models" / BASE / "nnue_final.pt", "--seed", str(SEED)]
    # t247.fin_args("DW", 2) with this task's base


def check_base(data, repo):
    """Only the data list (64 chunks, 256 ranges), the epochs and the paths may differ from the adopted base."""
    mine, ctrl = history(data, BASE), history(data, CTRL_BASE)
    t242.check_trained_hashes(mine, table(repo), {i: chunk_path(data, i) for i in CHUNKS})
    a, b = mine["run_identity"], ctrl["run_identity"]
    free = {"out", "psv_chunks", "chunks", "decoder_stamp", "epochs"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    want_specs = ranges([chunk_path(data, i) for i in CHUNKS], 4)   # every range's path, first and last row, in order
    if len(want_specs) != 256 or a["psv_chunks"] != ",".join(want_specs):
        bad.append("psv_chunks (files, ranges or order)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    if (mine["epochs"], ctrl["epochs"]) != (1, 2) or mine["updates"] != ctrl["updates"] or \
            mine["n_train"] != 2 * ctrl["n_train"] or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']} vs "
                   f"{ctrl['epochs']}/{ctrl['updates']}/{ctrl['n_train']}")
    bad += [f"top {k}" for k in ("batch_size", "lr") if mine[k] != ctrl[k]]
    if bad:
        raise RuntimeError(f"{BASE} is not {CTRL_BASE}'s recipe on 64 chunks x 1 epoch: {bad}")


def check_finish(data):
    mine, ref = history(data, FIN), history(data, ADOPTED)
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "init_weights") and a.get(k) != b.get(k)]
    if a["init_weights"] != str(data / "models" / BASE / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{FIN} is not the adopted eval's finish on {BASE}: {bad}")


def export(name, model_dir, data, logs, py, repo, env):
    """t247.export with this task's stamp file (work/task258/exports.json) and gate directories."""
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
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        stamp = json.loads((data / WORK / "chunks.json").read_text(encoding="utf-8"))
        changed = [p.name for p in (chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in stamp or
                   (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
        if changed:
            raise RuntimeError(f"chunks not as fetch hashed them (run fetch): {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data), BASE)
        print(f"T258_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    check_base(data, repo)
    export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T258_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data)
    print("T258_TRAIN_DONE", flush=True)


def enqueue(data):
    q = data / "work/queue/xeon"
    for name, cmd in (("300_t258_answer.sh", "xeon"), ("301_t258_decide.sh", "decide")):
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T258_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t258_data4x.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T258_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def answer_chunks(name):
    """cf570, cf571, conf247fresh in Task 257's answer frame, named t258_ (the adopted eval's side is ref_chunks)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def ref_chunks():
    """The adopted eval's side: Task 257's cf570 / cf571 chunks, then Task 247's conf247fresh tanuki and aoba chunks."""
    conf = [(c, t) for c, t in t247.arm_chunks(ADOPTED, sets=CONF) if any(f"_{y}" in t.name for y in ROUTINE)]
    return t257.new_answer_chunks(ADOPTED) + conf


def ref_name(t):
    return t.name[len(t257.PREFIX):] if t.name.startswith(t257.PREFIX) else t.name


def check_pairs():
    """FIN's chunks must be the adopted eval's chunks with only the candidate's eval and the file name changed."""
    _repo, data, *_ = std_frame.paths()
    mine, theirs = answer_chunks(FIN), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T258: not {N_CHUNKS} answer chunks on each side")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a = [str(x) for x in ca]
        b = [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                b[i + 1] != str(data / "eval_dirs" / ADOPTED) or not ta.name.startswith(PREFIX) or \
                ta.name[len(PREFIX):].replace(FIN, ADOPTED) != ref_name(tb):
            raise SystemExit(f"T258: {ta.name} is not the adopted eval's chunk {tb.name} with FIN's eval")
    return mine, theirs


def xeon():
    """FIN's 48 answer chunks on the Xeon with Task 250's reviewed lock and remote-run code, as t257.xeon. Only after
    Task 257 is over (all its 512 answer chunks and its results file): its fresh_check would refuse t258_ files on the
    same openings if it had to be rerun (gpt-6.1-sol, 1st round)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, logs, *_ = std_frame.paths()
    left = [t.name for n in t257.ARMS for _, t in t257.new_answer_chunks(n) if not t106.complete(t)]
    if left or not (logs / "task257_results.json").exists():
        raise SystemExit(f"T258_WAIT_T257: Task 257 is not over ({len(left)} answer chunks missing, results file "
                         f"{'there' if (logs / 'task257_results.json').exists() else 'missing'}); rerun this job after it")
    mine, theirs = check_pairs()
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T258: the adopted eval's chunks on cf570 / cf571 / conf247fresh are not all there")
    if not export_stamp_ok(data):
        raise SystemExit(f"T258: eval_dirs/{FIN}/nn.bin is not the exported file")
    t257.check_frame()
    t257.check_frame_xeon()
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|*/task258_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; *) test -f $d/chunks.sh && "
                        f"! test -f $d/DONE && echo $d;; esac; done; true", check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T258_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, f"task258_{FIN}_answer")
    g.t250.remote_run(xeon_frame, FIN, mine, xeon_frame.PARALLEL, f"task258_{FIN}_answer")
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T258_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print("T258_ARM_DONE", flush=True)


def export_stamp_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def delta(scores_a, scores_b, idx):
    """Elo(A) - Elo(B) on shared openings: point and bootstrap draws (one resampling for both arms)."""
    pa, ba = t257.g.t244.arm_boot({"a": scores_a}, idx)
    pb, bb = t257.g.t244.arm_boot({"b": scores_b}, idx)
    return pa["a"] - pb["b"], ba["a"] - bb["b"]


def same_openings(mine, theirs):
    """Both arms' game rows must be the same openings, opening seeds and colours, chunk by chunk (gpt-6.1-sol, 1st round)."""
    for (_, ta), (_, tb) in zip(mine, theirs):
        ra, rb = t106.load_yane_tsv(ta), t106.load_yane_tsv(tb)
        n = min(len(ra), len(rb))
        key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows[:n]]
        if key(ra) != key(rb):
            raise SystemExit(f"T258: {ta.name} and {tb.name} do not play the same openings")


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T258: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T258: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    mine, theirs = check_pairs()
    missing = [t.name for _, t in mine + theirs if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T258_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    same_openings(mine, theirs)
    a, b = t246.padded_scores(mine), t246.padded_scores(theirs)
    if len(a) != N_PAIRS or len(b) != N_PAIRS:
        raise SystemExit(f"T258: {len(a)} / {len(b)} pairs, expected {N_PAIRS}")
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    d, db = delta(a[keep], b[keep], idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, pairs=m, dropped=N_PAIRS - m, delta=float(d), ci=[lo, hi],
               verdict=verdict(lo, hi), elo=dict(arm=float(t257.g.t240.elo(a[keep].mean())),
                                                  ref=float(t257.g.t240.elo(b[keep].mean()))))
    # descriptive: each set x yardstick (400 pairs each, in chunk order: set outer, yardstick inner)
    parts = {}
    per = N_PAIRS // (len(SETS) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in SETS for y in ROUTINE):
        sl = slice(j * per, (j + 1) * per)
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T258: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        k = keep[sl]
        rng = np.random.default_rng(BOOT_SEED + 1 + j).integers(0, int(k.sum()), size=(BOOT, int(k.sum())))
        dd, ddb = delta(a[sl][k], b[sl][k], rng)
        parts[f"{s}_{y}"] = dict(delta=float(dd), ci=[float(x) for x in np.percentile(ddb, [2.5, 97.5])])
    res["parts"] = parts
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    print(f"T258_RESULT {FIN} - {ADOPTED} = {d:+.1f} [{lo:+.1f}, {hi:+.1f}] pairs={m} -> {res['verdict']}", flush=True)
    for k, v in parts.items():
        print(f"T258_PART {k} {v['delta']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]", flush=True)


# ---------------------------------------------------------------- checks
def power(se=8.3):
    """P(verdict) for a true difference, with the bootstrap SE of a 2,400-pair difference: at 1x (100k nodes) on
    f247fresh the adopted eval minus each of the other 15 arms had SE 13.7-14.8 per 800 pairs (reviewer-stats, 1st
    round; Task 253's 8x frame gives a smaller SE and was the wrong source), so about 14.4 / sqrt(3) = 8.3."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print("true\tP(STRONGER)\tP(WEAKER)")
    for true in (-20, -10, 0, 10, 15, 20, 25, 30, 40):
        print(f"{true:+d}\t{1 - cdf(1.96 - true / se):.3f}\t{cdf(-1.96 - true / se):.3f}")


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert (CTRL_BASE, ADOPTED, SEED) == ("task247_base_c0-31-lrdecay", "task247_fin_c0-31-lrdecay", 20260625)
    assert len(CHUNKS) == 64 and 32 not in CHUNKS and len(set(CHUNKS)) == 64
    specs = base_args(data)[1].split(",")
    assert len(specs) == 256 and all(str(t242.EXT_DIR) in s for s in specs[8:64] + specs[128:])
    assert all(str(t242.EXT_DIR) not in s for s in specs[:8] + specs[64:128])
    a = base_args(data)
    assert a[a.index("--epochs") + 1] == "1" and a[a.index("--val-every-chunks") + 1] == "64"
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    names = [t.name for _, t in answer_chunks(FIN)]
    assert len(names) == 48 and len(set(names)) == 48 and all(n.startswith(PREFIX) for n in names)
    assert [ref_name(t) for _, t in ref_chunks()] == [n[len(PREFIX):].replace(FIN, ADOPTED) for n in names]
    specs = base_args(data)[1]
    assert specs == ",".join(ranges([chunk_path(data, i) for i in CHUNKS], 4))
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=2400, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    idx = rng.integers(0, 2400, size=(200, 2400))
    d, db = delta(x, x, idx)
    assert d == 0 and np.all(db == 0)
    d, db = delta(x, y, idx)
    elo = t257.g.t240.elo
    assert abs(d - (elo(x.mean()) - elo(y.mean()))) < 1e-9
    assert np.allclose(db, elo(x[idx].mean(axis=1)) - elo(y[idx].mean(axis=1)))
    print("T258_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch(repo, data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
