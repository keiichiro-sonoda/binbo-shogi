#!/usr/bin/env python3
"""Task 265: the adopted base's data trained by tatara at batch 65,536, then the adopted finish (reports/task265_tatara512.md).

The adopted eval task247_fin_c0-31-lrdecay = base task247_base_c0-31-lrdecay (binbo's trainer: 512x2-8-96 from scratch,
chunks 0-31 for two epochs, batch 1,024, lazy Adam, lr 6e-5 decaying linearly to 6e-7, game-result target lambda 1,
mirror augmentation, QAT) + F204's finish. Task 263: tatara (MIT, commit 89bdd27) is 16.8x faster on this shape at batch
65,536 (0.70x at batch 1,024). Task 264: tatara's raw checkpoint converts exactly (trainer/tatara_to_binbo.py).

This task trains the base with tatara on the same chunks, the same two epochs and the same target (lambda 1) and lr shape
(linear to 1 %), with tatara's speed-relevant parts (batch 65,536, Ranger, lr 8.75e-4), converts it, gives it the
adopted finish unchanged and judges it against the adopted eval in Task 260's frame (the same six sets, 4,800 pairs).

tatara reads one file per run, and the 32 chunks do not fit the disk as one file, so the base is 64 tatara runs of one
superbatch each (975 batches x 65,536 = 63,897,600 of a chunk's 63,950,000 positions), each resuming the previous
run's raw checkpoint (`--resume`; the reader starts each file at its first record: the checkpoint holds no data cursor)
with the lr horizon pinned (`--lr-final-superbatch 64`; tatara's linear schedule is a staircase: superbatch k runs all its
975 updates at 8.75e-4 - (8.75e-4 - 8.75e-6) * k / 64). One loader thread (`--threads 1`) keeps the reader's order, so
each run uses exactly the chunk's first 63,897,600 positions in file order (Codex 1st round: with more threads finished
batches are delivered out of order and may include positions past them).

    python t265_tatara512.py train      hash chunks, 64 tatara runs, convert + check, finish, export, Xeon queue jobs
    python t265_tatara512.py xeon       the finished arm's 96 chunks on the Xeon (a queue job, after train)
    python t265_tatara512.py decide     the verdict (once; the report's rules)
    python t265_tatara512.py preflight  names, pairs, frames (no games); --local skips the Xeon
    python t265_tatara512.py selftest   arguments, names, chunk order, the verdict rules on made-up numbers
    python t265_tatara512.py power      the report's power table
"""

from __future__ import annotations

import hashlib
import json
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
import t258_data4x as t258  # noqa: E402
import t260_time2x as t260  # noqa: E402

TAG = "task265"
PREFIX = "t265_"
WORK = "work/task265"
CHUNKS = list(range(32))                                    # the adopted base's chunks 0-31, in its order
ADOPTED, ADOPTED_BASE = t258.ADOPTED, t258.CTRL_BASE        # task247_fin_c0-31-lrdecay, task247_base_c0-31-lrdecay
T260_FIN = t260.FIN                                         # descriptive only
BASE = f"{TAG}_base_tatara-c0-31x2"
FIN = f"{TAG}_fin_tatara-c0-31x2"
SETS_OLD, SETS_NEW = t260.SETS_OLD, t260.SETS_NEW           # Task 260's six sets; the adopted eval played all of them
ROUTINE = t260.ROUTINE
N_PAIRS, N_CHUNKS = t260.N_PAIRS, t260.N_CHUNKS             # 4,800 opening pairs, 96 chunks per arm
LOCK = "task265_decide.lock"
RESULTS = "task265_results.json"
BOOT, BOOT_SEED = 10000, 20651110
NONINF = -15.0                                              # the non-inferiority line (the report's §3)

# tatara: the build of Task 263 / 264 (commit 89bdd27, clean tree, CUDA 12.5)
TATARA_REL = "ext/tatara/target/release/nnue-train"
TATARA_SHA = "7ea8144ea4e9bc9c1c6809123db4acac4a5f30997e33f44690ff7cc1fcd30f17"
TATARA_COMMIT = "89bdd2782b68d9df7f51e462290f5315f4c09314"
NET_ID = TAG
EPOCHS = 2
N_SB = EPOCHS * len(CHUNKS)                                 # 64 superbatches, one chunk each
BATCH, BPS = 65536, 975                                     # 975 x 65,536 = 63,897,600 <= 63,950,000 per chunk
LR, LR_FINAL = 8.75e-4, 8.75e-6                             # tatara's default lr; linear to 1 % (the adopted base's shape)
HELDOUT = "public/nodchip_suisho5_depth9/shuffled.bin"      # the adopted base's val PSV (first 200,000); tatara's test set
TEST_POS = 65536
CPUS = "4-11,16-27"                                         # tatara (one loader thread); CPU 0-3 stay free
NEED_GB = 11.5                                              # free space before each step (disk_guard flags < 10 GB)


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- tatara base
def chunk_of(sb):
    """Superbatch sb (1-based) reads chunk CHUNKS[(sb - 1) % 32]: epoch 1 = chunks 0..31, epoch 2 = the same again."""
    return CHUNKS[(sb - 1) % len(CHUNKS)]


def tatara_args(data, sb, out):
    a = [str(data / TATARA_REL), "simple",
         "--data", str(t258.chunk_path(data, chunk_of(sb))),
         "--feature-set", "halfkp", "--ft-factorize", "--arch", "512x2-8-96", "--activation", "crelu",
         "--scale", "600", "--win-rate-model", "--wdl", "1.0",
         "--batch-size", str(BATCH), "--batches-per-superbatch", str(BPS), "--superbatches", str(sb),
         "--optimizer", "ranger", "--lr", f"{LR}", "--lr-schedule", "linear", "--lr-final", f"{LR_FINAL}",
         "--lr-final-superbatch", str(N_SB),
         "--threads", "1", "--save-rate", "1", "--output", str(out), "--net-id", NET_ID,
         "--test-data", str(data / HELDOUT), "--test-positions", str(TEST_POS)]
    if sb > 1:
        a += ["--resume", str(out / f"{NET_ID}-{sb - 1}.ckpt")]
    return a


def verify_chunks(repo, data):
    """sha256 of chunks 0-31 from their media against docs/suisho5_chunks.tsv, once (stamped by size and mtime)."""
    want = t258.table(repo)
    stamp_file = data / WORK / "chunks.json"
    stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
    for i in CHUNKS:
        p = t258.chunk_path(data, i)
        st = p.stat()
        s = stamp.get(str(i))
        if s and (s["size"], s["mtime_ns"], s["sha256"]) == (st.st_size, st.st_mtime_ns, want[i]):
            continue
        if st.st_size != t258.N * 40 or t242.sha256(p) != want[i]:
            raise SystemExit(f"T265: chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        stamp[str(i)] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
        stamp_file.parent.mkdir(parents=True, exist_ok=True)
        stamp_file.write_text(json.dumps(stamp, indent=1), encoding="utf-8")
        print(f"T265_CHUNK_OK {i} {p}", flush=True)
    return stamp


def chunks_unchanged(data, stamp):
    return [i for i in CHUNKS if (lambda st: (st.st_size, st.st_mtime_ns))(t258.chunk_path(data, i).stat()) !=
            (stamp[str(i)]["size"], stamp[str(i)]["mtime_ns"])]


def records(out):
    """The superbatch records. A record cut mid-write can only be the last line: it is dropped from the file (that
    superbatch is trained again); a bad line before the last stops the run (Codex 2nd round)."""
    rec = out / "superbatches.jsonl"
    if not rec.exists():
        return []
    lines = rec.read_text(encoding="utf-8").splitlines(keepends=True)
    rows = []
    for n, l in enumerate(lines):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise SystemExit(f"T265: {rec} line {n + 1} is broken (not the last line)")
            tmp = rec.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(lines[:-1]), encoding="utf-8")
            os.replace(tmp, rec)
            print(f"T265_RECORD_CUT the last line of {rec} was cut; dropped", flush=True)
            return rows
    if lines and not lines[-1].endswith("\n"):     # a whole last record without its newline (Codex 3rd round)
        with open(rec, "a", encoding="utf-8") as f:
            f.write("\n")
    return rows


def last_done(out):
    """The largest superbatch whose checkpoint exists and whose record was written (a record follows its checkpoint)."""
    done = [r["sb"] for r in records(out)]
    k = 0
    for sb in sorted(done):
        if sb == k + 1:
            k = sb
    if k and not (out / f"{NET_ID}-{k}.ckpt").exists():
        raise SystemExit(f"T265: superbatch {k} is recorded but {NET_ID}-{k}.ckpt is gone")
    return k


def wait_disk(data, what):
    """Wait (not fail) while disk_guard's DISK_LOW flag is up or the free space is below NEED_GB (Codex 1st round)."""
    import shutil
    said = 0.0
    while (data / "run/DISK_LOW").exists() or shutil.disk_usage(data).free / 2 ** 30 < NEED_GB:
        if time.time() - said > 600:
            print(f"T265_DISK_WAIT before {what}: free={shutil.disk_usage(data).free / 2 ** 30:.1f} GiB "
                  f"DISK_LOW={(data / 'run/DISK_LOW').exists()} {time.strftime('%F %T')}", flush=True)
            said = time.time()
        time.sleep(60)


def tidy(out):
    """Before any wait or run: keep only the last recorded superbatch's checkpoint (1 GB each; a cut run may leave the
    previous one or an unrecorded newer one) and drop tatara's cut temporary files (Codex 2nd round). Returns it."""
    out.mkdir(parents=True, exist_ok=True)
    k = last_done(out)
    for c in out.glob(f"{NET_ID}-*.ckpt"):
        if c.name != f"{NET_ID}-{k}.ckpt":
            c.unlink()
    for t in out.glob("*.tatara-tmp"):
        t.unlink()
    for t in out.glob(".*.tatara-tmp"):
        t.unlink()
    return k


def run_tatara(data, logs, out):
    env = dict(os.environ, CUDA_HOME=os.environ.get("CUDA_HOME", "/usr/local/cuda-12.5"))
    start = tidy(out) + 1
    for sb in range(start, N_SB + 1):
        wait_disk(data, f"superbatch {sb}")
        if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                          text=True, check=True).stdout.strip():
            raise SystemExit(f"T265_GPU_BUSY before superbatch {sb}")
        stray = out / f"{NET_ID}-{sb}.ckpt"
        if stray.exists():                       # a run cut after its save but before its record: train it again
            stray.unlink()
        t0 = time.time()
        log = logs / f"{TAG}_tatara_sb{sb:02d}.log"
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(["taskset", "-c", CPUS, "nice", "-n", "5", *tatara_args(data, sb, out)],
                                stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        text = log.read_text(encoding="utf-8")
        m = re.search(rf"superbatch {sb}/{sb} \| loss ([0-9.]+) \| ([0-9]+) pos/s .*?\| test_loss ([0-9.]+) \| "
                      rf"test_acc ([0-9.]+)", text)
        if rc != 0 or not m or not stray.exists():
            raise SystemExit(f"T265_TATARA_FAILED sb={sb} rc={rc} ({log})")
        if f"resuming from {out / f'{NET_ID}-{sb - 1}.ckpt'} at superbatch {sb}" not in text and sb > 1:
            raise SystemExit(f"T265: superbatch {sb} did not resume from {sb - 1} ({log})")
        rec = dict(sb=sb, chunk=chunk_of(sb), data=str(t258.chunk_path(data, chunk_of(sb))), loss=float(m[1]),
                   pos_per_sec=int(m[2]), test_loss=float(m[3]), test_acc=float(m[4]), secs=round(time.time() - t0, 1),
                   at=time.strftime("%F %T"))
        with open(out / "superbatches.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        prev = out / f"{NET_ID}-{sb - 1}.ckpt"
        if sb > 1 and prev.exists():
            prev.unlink()
        for b in out.glob(f"{NET_ID}-*.bin"):     # tatara's quantized artifacts are not used (Task 264 converts .ckpt)
            if b.name != f"{NET_ID}-{N_SB}.bin":
                b.unlink()
        print(f"T265_SB {sb}/{N_SB} chunk={rec['chunk']} loss={rec['loss']:.6f} test_loss={rec['test_loss']:.6f} "
              f"pos/s={rec['pos_per_sec']} secs={rec['secs']} {rec['at']}", flush=True)


def tatara_final_metrics(out, run_id):
    """Superbatch 64's held-out test_loss / test_accuracy at full precision, from the experiment json of the run that
    wrote the converted checkpoint (its run id is in the checkpoint header; Codex 1st round: a retried last run leaves
    an older json behind)."""
    p = out / "experiments" / f"{run_id}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("id") not in (None, run_id):
        raise SystemExit(f"T265: {p} is not run {run_id}")
    rows = [h for h in d.get("history", []) if h.get("superbatch") == N_SB]
    if len(rows) != 1:
        raise SystemExit(f"T265: {p} does not hold superbatch {N_SB}'s test metrics once")
    return float(rows[0]["test_loss"]), float(rows[0]["test_accuracy"])


def convert(repo, data, logs, py, env, out):
    """Task 264's converter into a temporary directory, renamed to models/BASE only when both files are written (so
    models/BASE exists only complete; Codex 2nd round), then Task 264's check: the converted base must reproduce
    tatara's own held-out numbers."""
    import shutil
    model = data / "models" / BASE
    if not model.exists():
        part = model.with_name(BASE + ".part")
        shutil.rmtree(part, ignore_errors=True)
        t106.run([py, "-m", "trainer.tatara_to_binbo", out / f"{NET_ID}-{N_SB}.ckpt", "--out-dir", part],
                 logs / f"{BASE}_convert.log", cwd=repo, env=env)
        json.loads((part / "model_config.json").read_text(encoding="utf-8"))
        if not (part / "nnue_final.pt").is_file():
            raise SystemExit(f"T265: the converter did not write {part / 'nnue_final.pt'}")
        os.replace(part, model)
    src = json.loads((model / "model_config.json").read_text(encoding="utf-8"))["source"]
    if src["superbatch"] != N_SB or src["path"] != str(out / f"{NET_ID}-{N_SB}.ckpt"):
        raise SystemExit(f"T265: {model} was not converted from superbatch {N_SB}'s checkpoint")
    loss, acc = tatara_final_metrics(out, src["run_id"])
    t106.run([py, "-B", "experiments/tatara/t264_check_convert.py", model, "--heldout", data / HELDOUT,
              "--n", str(TEST_POS), "--score-drop-abs", "0", "--wdl-lambda", "1.0",
              "--tatara-loss", repr(loss), "--tatara-acc", repr(acc), "--out-json", model / "check.json"],
             logs / f"{BASE}_check.log", cwd=repo, env=env)
    if "T264_CHECK MATCH" not in (logs / f"{BASE}_check.log").read_text(encoding="utf-8"):
        raise SystemExit(f"T265: the converted base does not reproduce tatara's held-out numbers ({logs / f'{BASE}_check.log'})")
    print(f"T265_CONVERTED {BASE} tatara test_loss={loss} test_acc={acc}", flush=True)


# ---------------------------------------------------------------- finish
def fin_args(data):
    a = t258.fin_args(data)
    a[a.index("--init-weights") + 1] = data / "models" / BASE / "nnue_final.pt"
    return a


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
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "experiments/tatara",
                            "trainer", "src"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    if t242.sha256(data / TATARA_REL) != TATARA_SHA:
        raise RuntimeError("the tatara binary is not Task 263 / 264's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / WORK / "tatara"
    model = data / "models" / BASE
    if not model.exists():
        import shutil
        shutil.rmtree(model.with_name(BASE + ".part"), ignore_errors=True)   # before any wait (Codex 3rd round)
        tidy(out)
        wait_disk(data, "the base")
        stamp = verify_chunks(repo, data)
        changed = chunks_unchanged(data, stamp)
        if changed:
            raise RuntimeError(f"chunks changed since they were hashed: {changed}")
        t0 = time.time()
        run_tatara(data, logs, out)
        print(f"T265_BASE_TRAINED {N_SB} superbatches wall_min={(time.time() - t0) / 60:.1f} {time.strftime('%F %T')}",
              flush=True)
    convert(repo, data, logs, py, env, out)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        wait_disk(data, "the finish")
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T265_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    ck = out / f"{NET_ID}-{N_SB}.ckpt"
    if ck.exists():                              # 1 GB; the converted base (models/BASE) is what the finish used
        ck.unlink()
    enqueue(data, (("341_t265_xeon.sh", "xeon"), ("342_t265_decide.sh", "decide")))
    print("T265_TRAIN_DONE", flush=True)


def enqueue(data, jobs):
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T265_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t265_tatara512.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T265_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name, sets):
    """Task 257 / 258 / 260's answer frame on `sets`, named t265_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=sets, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def cand_chunks():
    """FIN on Task 260's six sets in Task 260's order (set outer, yardstick inner, 8 chunks each)."""
    return own_chunks(FIN, SETS_OLD) + own_chunks(FIN, SETS_NEW)


def ref_chunks():
    """The adopted eval's side exactly as Task 260's decide reads it."""
    return t260.ref_chunks()


def t260_chunks():
    """Task 260's finish (descriptive only)."""
    return t260.cand_chunks()


def bare(name):
    for p in (PREFIX, t260.PREFIX, t258.PREFIX, t257.PREFIX):
        if name.startswith(p):
            return name[len(p):]
    return name


def check_pairs(theirs, other):
    """FIN's chunks must be `other`'s chunks with only the eval and the file name changed."""
    _repo, data, *_ = std_frame.paths()
    mine = cand_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS:
        raise SystemExit(f"T265: not {N_CHUNKS} chunks on each side ({len(mine)} / {len(theirs)})")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a = [str(x) for x in ca]
        b = [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or a[i + 1] != str(data / "eval_dirs" / FIN) or \
                b[i + 1] != str(data / "eval_dirs" / other) or not ta.name.startswith(PREFIX) or \
                bare(ta.name).replace(FIN, other) != bare(tb.name):
            raise SystemExit(f"T265: {ta.name} is not {tb.name} with FIN's eval")
    return mine


def exported_ok(data):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(FIN) == t242.sha256(data / "eval_dirs" / FIN / "nn.bin")


def preflight(xeon=True, need_fin=False):
    _repo, data, logs, *_ = std_frame.paths()
    names = [t.name for _, t in cand_chunks()]
    if len(names) != N_CHUNKS or len(set(names)) != N_CHUNKS:
        raise SystemExit("T265: FIN's chunk names are not 96 unique names")
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t260_chunks(), T260_FIN)
    for c, t in cand_chunks():
        c = [str(x) for x in c]
        if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE):
            raise SystemExit(f"T265: {t.name} is not Task 257's answer frame")
    if any(not t106.complete(t) for _, t in ref_chunks()):
        raise SystemExit("T265: the adopted eval's chunks on the six sets are not all there")
    if any(t.exists() for _, t in cand_chunks()) and not need_fin:
        raise SystemExit("T265: FIN's chunks exist before training")
    t257.check_frame()
    if need_fin and not exported_ok(data):
        raise SystemExit(f"T265: eval_dirs/{FIN}/nn.bin is not this task's export")
    if xeon:
        t257.check_frame_xeon()
    done = sum(t106.complete(t) for _, t in cand_chunks())
    t60 = sum(t106.complete(t) for _, t in t260_chunks())
    print(f"T265_PREFLIGHT ok fin_complete={done}/96 t260_complete={t60}/96 xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*) {g.t250.RUNNING_SH.format(job='$d')} | "
                        f"grep -q RUNNING && echo $d;; "
                        f"*) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T265_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def play(arms):
    """Each (eval, chunks) on the Xeon with Task 250's reviewed lock and remote-run code (as t257 / t258 / t260)."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in arms:
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task265_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task265_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T265_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T265_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)


def xeon():
    preflight(need_fin=True)
    play([(FIN, cand_chunks())])
    print("T265_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def noninferior(lo):
    return lo > NONINF


def compare(a, b, seed, sl=slice(None)):
    """Δ = Elo(a) - Elo(b) over the pairs in `sl` both arms have, with a 95% bootstrap interval (as Task 260)."""
    a, b = a[sl], b[sl]
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())
    idx = np.random.default_rng(seed).integers(0, m, size=(BOOT, m))
    d, db = t258.delta(a[keep], b[keep], idx)
    lo, hi = (float(x) for x in np.percentile(db, [2.5, 97.5]))
    return dict(delta=float(d), ci=[lo, hi], pairs=m, dropped=len(a) - m)


def decide():
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (freed when this run ends)."""
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T265: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T265: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(logs):
    import t246_more_arms as t246
    out = logs / RESULTS
    refs, t60s = ref_chunks(), t260_chunks()
    mine = check_pairs(refs, ADOPTED)
    check_pairs(t60s, T260_FIN)
    missing = [t.name for _, t in mine + refs if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T265_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t260.same_openings(mine, refs)
    a, b = (t246.padded_scores(x) for x in (mine, refs))
    if not len(a) == len(b) == N_PAIRS:
        raise SystemExit(f"T265: {len(a)} / {len(b)} pairs, expected {N_PAIRS}")
    old, new = slice(0, N_PAIRS // 2), slice(N_PAIRS // 2, N_PAIRS)
    main = compare(a, b, BOOT_SEED)
    res = dict(task=TAG, arm=FIN, ref=ADOPTED, **main, verdict=verdict(*main["ci"]),
               noninferior=noninferior(main["ci"][0]), noninferior_line=NONINF)
    elo = t257.g.t240.elo
    res["elo"] = {"arm": float(elo(np.nanmean(a))), "ref": float(elo(np.nanmean(b)))}
    res["desc"] = dict(main_old=compare(a, b, BOOT_SEED + 1, old), main_new=compare(a, b, BOOT_SEED + 2, new))
    if all(t106.complete(t) for _, t in t60s):
        t260.same_openings(mine, t60s)
        c = t246.padded_scores(t60s)
        res["desc"]["vs_t260_fin"] = compare(a, c, BOOT_SEED + 3)
    parts = {}
    per = N_PAIRS // ((len(SETS_OLD) + len(SETS_NEW)) * len(ROUTINE))
    for j, (s, y) in enumerate((s, y) for s in [*SETS_OLD, *SETS_NEW] for y in ROUTINE):
        if not all(f"{s}_" in t.name and f"_{y}" in t.name for _, t in mine[j * 8:(j + 1) * 8]):
            raise SystemExit(f"T265: chunks {j * 8}-{j * 8 + 7} are not {s} x {y}")
        parts[f"{s}_{y}"] = compare(a, b, BOOT_SEED + 10 + j, slice(j * per, (j + 1) * per))
    res["parts"] = parts
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)            # fails if a results file appeared meanwhile
    os.unlink(tmp)
    f = lambda r: f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] pairs={r['pairs']}"
    print(f"T265_RESULT {FIN} - {ADOPTED} = {f(main)} -> {res['verdict']} noninferior={res['noninferior']}", flush=True)
    for k, v in res["desc"].items():
        print(f"T265_DESC {k} {f(v)}", flush=True)
    for k, v in parts.items():
        print(f"T265_PART {k} {f(v)}", flush=True)


# ---------------------------------------------------------------- checks
def power(se=5.6):
    """P(verdict) and P(non-inferior) for a true difference, SE 5.6 on 4,800 pairs (Task 260's pre-registration)."""
    from math import erf, sqrt
    cdf = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    print("true\tP(STRONGER)\tP(WEAKER)\tP(lower > -15)")
    for true in (-30, -20, -15, -10, -5, 0, 5, 10, 15):
        print(f"{true:+d}\t{1 - cdf(1.96 - true / se):.3f}\t{cdf(-1.96 - true / se):.3f}\t"
              f"{1 - cdf((NONINF + 1.96 * se - true) / se):.3f}")


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert (ADOPTED, ADOPTED_BASE) == ("task247_fin_c0-31-lrdecay", "task247_base_c0-31-lrdecay")
    assert list(SETS_OLD) == ["cf570", "cf571", "conf247fresh"] and list(SETS_NEW) == ["cf600", "cf601", "cf602"]
    assert N_PAIRS == 4800 and N_CHUNKS == 96 and N_SB == 64
    assert [chunk_of(s) for s in range(1, 65)] == CHUNKS + CHUNKS
    assert BPS * BATCH <= t258.N and (BPS + 1) * BATCH > t258.N          # one superbatch = (almost) one whole chunk
    h = history(data, ADOPTED_BASE)                                       # the adopted base read chunks 0-31 in order, x2
    files = [str(Path(c["source"]["path"]).resolve()) for c in h["chunks"]]
    order = [files[k] for k in range(0, len(files), 4)]
    assert len(files) == 128 and order == [str(t258.chunk_path(data, i).resolve()) for i in CHUNKS]
    assert h["epochs"] == EPOCHS and h["lr_schedule"] == "wsd" and h["lr_decay_frac"] == 1.0
    assert h["run_identity"]["lr_min_frac"] == 0.01 and abs(LR_FINAL / LR - 0.01) < 1e-12
    out = data / WORK / "tatara"
    a1, a2 = tatara_args(data, 1, out), tatara_args(data, 33, out)
    assert "--resume" not in a1 and a2[a2.index("--resume") + 1] == str(out / f"{NET_ID}-32.ckpt")
    assert a2[a2.index("--data") + 1] == str(t258.chunk_path(data, 0)) and a2[a2.index("--superbatches") + 1] == "33"
    assert a1[a1.index("--lr-final-superbatch") + 1] == "64" and a1[a1.index("--wdl") + 1] == "1.0"
    assert a1[a1.index("--threads") + 1] == "1"
    f, g = fin_args(data), t258.fin_args(data)
    j = f.index("--init-weights")
    assert f[:j + 1] + f[j + 2:] == g[:j + 1] + g[j + 2:] and str(f[j + 1]).endswith(f"{BASE}/nnue_final.pt")
    assert verdict(0.1, 30) == "STRONGER" and verdict(-30, -0.1) == "WEAKER" and verdict(-1, 1) == "NOT_SHOWN"
    assert noninferior(-14.9) and not noninferior(-15.0)
    names = [t.name for _, t in cand_chunks()]
    assert len(names) == 96 and len(set(names)) == 96 and all(n.startswith(PREFIX) for n in names)
    check_pairs(ref_chunks(), ADOPTED)
    check_pairs(t260_chunks(), T260_FIN)
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    r = compare(x, x, 5)
    assert r["delta"] == 0 and r["ci"] == [0.0, 0.0] and r["pairs"] == N_PAIRS
    elo = t257.g.t240.elo
    r = compare(x, y, 5)
    assert abs(r["delta"] - (elo(x.mean()) - elo(y.mean()))) < 1e-9 and r["ci"][0] > 0
    import tempfile
    with tempfile.TemporaryDirectory() as d:                           # a cut last record is dropped, the rest kept
        o = Path(d)
        (o / f"{NET_ID}-1.ckpt").write_bytes(b"x")
        (o / f"{NET_ID}-2.ckpt").write_bytes(b"x")
        (o / f".{NET_ID}-3.ckpt.123.tatara-tmp").write_bytes(b"x")
        (o / "superbatches.jsonl").write_text('{"sb": 1}\n{"sb": 2', encoding="utf-8")
        assert tidy(o) == 1 and sorted(p.name for p in o.iterdir()) == sorted([f"{NET_ID}-1.ckpt", "superbatches.jsonl"])
        assert (o / "superbatches.jsonl").read_text(encoding="utf-8") == '{"sb": 1}\n'
        (o / "superbatches.jsonl").write_text('{"sb": 1}', encoding="utf-8")      # whole, but no newline
        assert [r["sb"] for r in records(o)] == [1]
        assert (o / "superbatches.jsonl").read_text(encoding="utf-8") == '{"sb": 1}\n'
    print("T265_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
