#!/usr/bin/env python3
"""Task 269, stage 1: the later layers in 8 stacks chosen by progress (reports/task269_progress_buckets.md).

One new arm: Task 247's W base (512x2-8-96 from scratch, chunks 0-15 for two epochs, lr 6e-5 decaying linearly to 6e-7,
seed 20260622 = task247_base_lrdecay) with the later layers in 8 stacks (--stacks 8 --progress work/task269/progress.bin),
then the adopted finish (F204's material, 2 epochs, the same seed) from that base. Nothing else differs from
task247_base_lrdecay / task247_fin_lrdecay, the reference arm (one stack).

The finished arm plays the reference arm's own chunks (f247fresh tanuki + aoba from Task 247, cf570 / cf571 from
Task 257: 48 chunks, 2,400 opening pairs, 100k nodes) with only the engine (the pb8 build, tools/yaneuraou_pb8) and the
eval directory changed, so the two arms are paired opening by opening.

    python t269_progress.py verify     hash chunks 0-15 from their media (stamps for train)
    python t269_progress.py train      base, finish, exports (0cp gate on the pb8 engine, all 8 stacks), the queue jobs
    python t269_progress.py xeon       the arm's 48 chunks on the Xeon (a queue job)
    python t269_progress.py decide     stage 1's reading (once; not a verdict, see the report's section 5)
    python t269_progress.py selftest   names, arguments and chunk lists against the reference arm
    python t269_progress.py make-ctl   stage 2's control progress file (all coefficients 0, every position in stack 0)
    python t269_progress.py train2     stage 2's three new bases and finishes with exports (no queue jobs)
    python t269_progress.py enqueue2   stage 2's queue jobs 352 (xeon2) and 353 (decide2), by hand after train2
    python t269_progress.py xeon2      the three new arms' 48 chunks each on the Xeon (a queue job)
    python t269_progress.py decide2    stage 2's verdict, 8 stacks - control over two seeds (once)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t258_data4x as t258  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task269"
PREFIX = "t269_"
WORK = "work/task269"
CELL = "W"                                                 # Task 247's cell: chunks 0-15, lr decay, seed 20260622
CHUNKS = list(t247.chunks_of(CELL))                        # 0 .. 15 (1,023,200,000 positions)
CTRL_BASE = t247.base_name(CELL)                           # task247_base_lrdecay
REF = t247.fin_name(CELL, 2)                               # task247_fin_lrdecay (the one-stack arm)
BASE = f"{TAG}_base_lrdecay-pb8"
FIN = f"{TAG}_fin_lrdecay-pb8"
STACKS = 8
PROGRESS = f"{WORK}/progress.bin"
PROGRESS_SHA = "450861ed70338862ed9bd3f47e09b992c8385d8c9f930bb571cbce4a153ea81a"
ENGINE_PB8 = "engines/yaneuraou_pb8_build/wide-avx2-pb8"   # tools/yaneuraou_pb8/build.sh (NNUE_PROGRESS_STACKS=8)
ENGINE_PB8_SHA = "6e8ace125d6d956beaf8a315cf74781c7c25ca4c4fb666f71537cd5cb79660d3"   # its BUILD_INFO.txt
GATE_POSITIONS_SHA_HEAD = "f89ee88c4ebe9544"
GATE_POSITIONS = f"{WORK}/gate_positions_8stacks.sfen"      # 64 positions in each of the 8 stacks
STACK_KEYS = {"stacks", "progress", "progress_sha256"}     # what the stacked run adds to a run identity
ROUTINE = dict(std_frame.ANCHORS_TASK203)                          # tanuki 56k, aoba 20k
N_CHUNKS = 3 * 8 * len(ROUTINE)                            # 48
N_PAIRS = N_CHUNKS * (std_frame.CHUNK // 2)                # 2,400
SIGMA_BASE = 5.4                                           # one base's training noise (Task 247, rough, df 4)
GO, LEAN, STOP = 20.0, 10.0, 0.0                           # stage 1's reading (report section 5)
LOCK = "task269_decide.lock"
BOOT, BOOT_SEED = 10000, 20691111
RESULTS = "task269_stage1.json"

# stage 2's training (report section 5, fixed 11/11 06:12 before stage 1's result). Trained ahead of stage 1's reading
# because the GPU is idle; stopped and unused if stage 1 reads STOP. Games and the reading come later, after review.
SEED_S2 = 20269622
PROGRESS_CTL = f"{WORK}/progress_ctl.bin"     # coefficients all 0, thresholds 1..7: every position in stack 0
PROGRESS_CTL_SHA = "92c498cd1ffa7b9afee4cee9b4eb96bc7571c32dd29ee8782d7f797717cfcc77"
STAGE2 = [  # (base, finish, progress file, its sha256, seed), in training order (the s2 pair first)
    (f"{TAG}_base_lrdecay-pb8-s2", f"{TAG}_fin_lrdecay-pb8-s2", PROGRESS, PROGRESS_SHA, SEED_S2),
    (f"{TAG}_base_lrdecay-pb8ctl-s2", f"{TAG}_fin_lrdecay-pb8ctl-s2", PROGRESS_CTL, PROGRESS_CTL_SHA, SEED_S2),
    (f"{TAG}_base_lrdecay-pb8ctl", f"{TAG}_fin_lrdecay-pb8ctl", PROGRESS_CTL, PROGRESS_CTL_SHA, 20260622),
]

# stage 2's games and reading (report section 5: the 06:12 part and the 11/11 13:07 re-decision, which overrides it:
# no stage-1 gate, stage 1 descriptive only; control - one stack is part of the reading; the line for stage 3)
ARMS2 = {  # role -> finished arm; p8 = 8 stacks, ctl = the control (same holding, every position in stack 0)
    "p8_s1": FIN, "p8_s2": STAGE2[0][1], "ctl_s2": STAGE2[1][1], "ctl_s1": STAGE2[2][1], "ref": REF}
NEW2 = [fin for _b, fin, *_ in STAGE2]                     # the arms xeon2 plays (stage 1's arm is played by xeon)
PROG2 = {fin: sha for _b, fin, _p, sha, _s in STAGE2}
LINE3 = 10.0                                               # stage 3: STRONGER and the chosen point estimate >= +10
LOCK2 = "task269_decide2.lock"
BOOT2_SEED = 20691112                                      # stage 2's pair bootstrap (new constant, fixed 11/11)
RESULTS2 = "task269_stage2.json"


def sha256(path):
    return t242.sha256(path)


def stack_flags(data, progress=PROGRESS):
    return ["--stacks", str(STACKS), "--progress", data / progress]


def with_seed(args, seed):
    """The same arguments with the one --seed value replaced (None keeps it)."""
    a = list(args)
    if seed is not None:
        if [str(x) for x in a].count("--seed") != 1:
            raise RuntimeError("expected exactly one --seed")
        a[[str(x) for x in a].index("--seed") + 1] = str(seed)
    return a


def engine_sha(data):
    """The pb8 engine and the gate's positions are the registered files."""
    if sha256(data / ENGINE_PB8) != ENGINE_PB8_SHA:
        raise SystemExit(f"T269: {ENGINE_PB8} is not the registered pb8 build")
    if not sha256(data / GATE_POSITIONS).startswith(GATE_POSITIONS_SHA_HEAD):
        raise SystemExit(f"T269: {GATE_POSITIONS} is not the registered positions file")
    return ENGINE_PB8_SHA


# ---------------------------------------------------------------- data
def verify(repo, data):
    """Hash chunks 0-15 from their media (2-15 on the USB drive), stamp size and mtime for train; the progress file."""
    want = t242.table(repo)
    stamp = {}
    for i in CHUNKS:
        p = t242.chunk_path(data, i)
        if sha256(p) != want[i]:
            raise SystemExit(f"T269: chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        st = p.stat()
        stamp[p.name] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
    if sha256(data / PROGRESS) != PROGRESS_SHA:
        raise SystemExit(f"T269: {PROGRESS} is not the registered progress file")
    (data / WORK).mkdir(parents=True, exist_ok=True)
    (data / WORK / "chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T269_VERIFY_DONE {len(stamp)} chunks and the progress file match", flush=True)


# ---------------------------------------------------------------- training
def base_args(data, progress=PROGRESS, seed=None):
    """t247's base command for cell W (as its train() builds it) with the two stack flags appended (stage 2: another
    progress file and / or seed)."""
    paths = [t242.chunk_path(data, i) for i in CHUNKS]
    return w.base_args(data, ranges(paths, 4), 2, [*with_seed(t247.base_extra(CELL), seed), *stack_flags(data, progress)])


def fin_args(data, base=BASE, progress=PROGRESS, seed=None):
    """t247.fin_args(W, 2) from this task's base, with the two stack flags appended."""
    a = with_seed(t247.fin_args(data, CELL, 2), seed)
    a[a.index("--init-weights") + 1] = data / "models" / base / "nnue_final.pt"
    return [*a, *stack_flags(data, progress)]


def check_identity(mine, ctrl, free, what, progress_sha=PROGRESS_SHA, seed=None):
    a, b = mine["run_identity"], ctrl["run_identity"]
    if seed is not None:
        free = {*free, "seed"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    if seed is not None and a.get("seed") != seed:
        bad.append(f"seed={a.get('seed')}")
    if (a.get("stacks"), a.get("progress_sha256")) != (STACKS, progress_sha) or STACK_KEYS & set(b):
        bad.append(f"stacks / progress ({a.get('stacks')}, {str(a.get('progress_sha256'))[:12]})")
    bad += [f"top {k}" for k in ("epochs", "updates", "n_train", "batch_size", "lr") if mine[k] != ctrl[k]]
    if bad:
        raise RuntimeError(f"{what}: differs from the one-stack arm in more than the stacks: {bad}")


def check_base(data, repo, base=BASE, progress_sha=PROGRESS_SHA, seed=None):
    mine, ctrl = t258.history(data, base), t258.history(data, CTRL_BASE)
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in CHUNKS})
    check_identity(mine, ctrl, {"out", *STACK_KEYS}, base, progress_sha, seed)
    if mine["run_identity"]["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        raise RuntimeError(f"{base}: decoder_stamp")


def check_finish(data, fin=FIN, base=BASE, progress_sha=PROGRESS_SHA, seed=None):
    mine, ref = t258.history(data, fin), t258.history(data, REF)
    check_identity(mine, ref, {"out", "init_weights", *STACK_KEYS}, fin, progress_sha, seed)
    if mine["run_identity"]["init_weights"] != str(data / "models" / base / "nnue_final.pt"):
        raise RuntimeError(f"{fin}: init_weights")


def export(name, model_dir, data, logs, py, repo, env, progress_sha=PROGRESS_SHA):
    """BNQ3 -> nn.bin + progress.bin, the 0cp gate on the pb8 engine over positions in all 8 stacks, then a verified,
    atomic copy of BOTH files to eval_dirs/<name>/. Done only if both have the sha256 stamped after their copy."""
    eval_dir = data / "eval_dirs" / name
    files = {"nn.bin": eval_dir / "nn.bin", "progress.bin": eval_dir / "progress.bin"}
    stamp_file = data / WORK / "exports.json"
    stamps = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
    if all(p.exists() for p in files.values()) and stamps.get(name) == {k: sha256(p) for k, p in files.items()}:
        return eval_dir
    bnnq = model_dir / "nnue_final.bnnq"
    gate_dir = data / WORK / f"gate_{name}"
    shutil.rmtree(gate_dir, ignore_errors=True)
    t106.run([py, "-m", "trainer.export_nnue", model_dir, "--weights", "nnue_final.pt", "--out", bnnq],
             logs / f"{name}_export.log", cwd=repo, env=env)
    log = t247.new_log(logs, f"{name}_0cp_{time.strftime('%Y%m%d-%H%M%S')}")
    control = progress_sha == PROGRESS_CTL_SHA       # stage 2's control: every position is in stack 0
    t106.run(["bash", "scripts/nnue_gate.sh", "--from-bnnq", bnnq, "--engine", data / ENGINE_PB8,
              "--work-dir", gate_dir, "--positions", data / GATE_POSITIONS,
              *(["--stack0-only"] if control else [])], log, cwd=repo, env=env)
    text = log.read_text(encoding="utf-8")
    cover = "only stack 0 has positions" if control else "all stacks have positions"
    if "RED" in text or text.count("GREEN") < 2 or cover not in text:
        raise RuntimeError(f"{name}: 0cp gate RED ({log})")
    want = {k: sha256(gate_dir / "eval" / k) for k in files}
    if want["progress.bin"] != progress_sha:
        raise RuntimeError(f"{name}: the exported progress.bin is not the registered file")
    eval_dir.mkdir(parents=True, exist_ok=True)
    for k, final in files.items():
        part = final.with_name(final.name + ".part")
        shutil.copyfile(gate_dir / "eval" / k, part)
        if t242.sha256(part, flush=True) != want[k]:
            raise RuntimeError(f"{name}: {k} differs after the copy")
        os.replace(part, final)
    stamps[name] = want
    tmp = stamp_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    os.replace(tmp, stamp_file)
    print(f"T269_EXPORTED {name} nn.bin={want['nn.bin'][:12]} progress.bin={want['progress.bin'][:12]}", flush=True)
    return eval_dir


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src",
                            "tools/yaneuraou_pb8"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    if sha256(data / PROGRESS) != PROGRESS_SHA:
        raise RuntimeError(f"{PROGRESS} is not the registered progress file")
    engine_sha(data)
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not t247.trained(out):
        stamp = json.loads((data / WORK / "chunks.json").read_text(encoding="utf-8"))
        changed = [p.name for p in (t242.chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in stamp or
                   (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
        if changed:
            raise RuntimeError(f"chunks not as verify hashed them (run verify): {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data), BASE)
        print(f"T269_BASE_TRAINED {BASE} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    check_base(data, repo)
    export(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FIN
    if not t247.trained(fin):
        secs = w.run_train(py, logs, repo, env, fin, fin_args(data), FIN)
        print(f"T269_FIN_TRAINED {FIN} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    check_finish(data)
    export(FIN, fin, data, logs, py, repo, env)
    enqueue(data)
    print("T269_TRAIN_DONE", flush=True)


def make_ctl(repo, data):
    """Write stage 2's control progress file (deterministic) and print its sha256; refuses to overwrite another."""
    sys.path.insert(0, str(repo))
    from trainer import progress
    path = data / PROGRESS_CTL
    if path.exists():
        print(f"T269_CTL exists sha256={sha256(path)}", flush=True)
        return
    tmp = path.with_name(path.name + ".part")
    progress.save(str(tmp), np.zeros(progress.N_COEF, dtype=np.int32), STACKS, np.arange(1, STACKS, dtype=np.int32))
    coef, thr = progress.load(str(tmp))
    assert not coef.any() and thr.tolist() == list(range(1, STACKS)) and progress.bucket_of(0, thr) == 0
    os.replace(tmp, path)
    print(f"T269_CTL written sha256={sha256(path)}", flush=True)


def train2(repo, data, logs, py):
    """Stage 2's three new bases and their finishes, one after another, each exported through the 0cp gate.
    No queue jobs: the games and the reading are added after stage 1's reading and a review."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src", "scripts",
                            "tools/yaneuraou_pb8"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    for f, h in ((PROGRESS, PROGRESS_SHA), (PROGRESS_CTL, PROGRESS_CTL_SHA)):
        if sha256(data / f) != h:
            raise RuntimeError(f"{f} is not the registered progress file")
    engine_sha(data)
    env = dict(os.environ, PYTHONPATH=str(repo))
    stamp = json.loads((data / WORK / "chunks.json").read_text(encoding="utf-8"))
    for base, fin, prog, prog_sha, seed in STAGE2:
        out = data / "models" / base
        if not t247.trained(out):
            changed = [p.name for p in (t242.chunk_path(data, i) for i in CHUNKS) if not p.exists() or
                       p.name not in stamp or
                       (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
            if changed:
                raise RuntimeError(f"chunks not as verify hashed them (run verify): {changed}")
            secs = w.run_train(py, logs, repo, env, out, base_args(data, prog, seed), base)
            print(f"T269S2_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
        check_base(data, repo, base, prog_sha, seed)
        export(base, out, data, logs, py, repo, env, prog_sha)
        fdir = data / "models" / fin
        if not t247.trained(fdir):
            secs = w.run_train(py, logs, repo, env, fdir, fin_args(data, base, prog, seed), fin)
            print(f"T269S2_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        check_finish(data, fin, base, prog_sha, seed)
        export(fin, fdir, data, logs, py, repo, env, prog_sha)
    print("T269S2_TRAIN_DONE", flush=True)


def enqueue(data):
    q = data / "work/queue/xeon"
    for name, cmd in (("350_t269_answer.sh", "xeon"), ("351_t269_decide.sh", "decide")):
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T269_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t269_progress.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T269_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def ref_chunks():
    """The one-stack arm's side: Task 247's f247fresh tanuki and aoba chunks, then Task 257's cf570 / cf571 chunks."""
    first = [(c, t) for c, t in t247.arm_chunks(REF) if any(f"_{y}" in t.name for y in ROUTINE)]
    return first + t257.new_answer_chunks(REF)


def ref_name(t):
    return t.name[len(t257.PREFIX):] if t.name.startswith(t257.PREFIX) else t.name


def my_chunks(fin=FIN):
    """The reference arm's commands with only the engine, the eval directory and the file name changed (stage 2:
    another finished arm `fin` on the same chunks)."""
    _repo, data, *_ = std_frame.paths()
    out = []
    for c, t in ref_chunks():
        a = [str(x) for x in c]
        if a[a.index("--a-bin") + 1] != str(data / t257.ENGINE) or a[a.index("--a-eval") + 1] != str(data / "eval_dirs" / REF):
            raise SystemExit(f"T269: {t.name} is not the reference arm on the wide AVX2 build")
        a[a.index("--a-bin") + 1] = str(data / ENGINE_PB8)
        a[a.index("--a-eval") + 1] = str(data / "eval_dirs" / fin)
        out.append((a, t.with_name(PREFIX + ref_name(t).replace(REF, fin))))
    return out


def check_pairs(fin=FIN):
    _repo, data, *_ = std_frame.paths()
    mine, theirs = my_chunks(fin), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS or len({t.name for _, t in mine}) != N_CHUNKS:
        raise SystemExit(f"T269: not {N_CHUNKS} distinct chunks on each side")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if len(a) != len(b) or diff != [(str(data / ENGINE_PB8), str(data / t257.ENGINE)),
                                        (str(data / "eval_dirs" / fin), str(data / "eval_dirs" / REF))]:
            raise SystemExit(f"T269: {ta.name} differs from {tb.name} in more than the engine and the eval")
    return mine, theirs


def export_stamp_ok(data, fin=FIN):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    d = data / "eval_dirs" / fin
    return stamps.get(fin) == {k: sha256(d / k) for k in ("nn.bin", "progress.bin")}


def xeon(fin=FIN):
    """The arm's 48 chunks on the Xeon with Task 250's reviewed lock and remote-run code (as t258.xeon). The pb8
    engine is copied to the same relative path there and must answer readyok with the arm's eval directory first.
    Stage 2 (xeon2) calls this once per new finished arm `fin`."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    mine, theirs = check_pairs(fin)
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T269: the one-stack arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not export_stamp_ok(data, fin):
        raise SystemExit(f"T269: eval_dirs/{fin} is not the exported pair of files")
    want = engine_sha(data)
    t257.check_frame()
    t257.check_frame_xeon()
    R = xeon_frame.REMOTE
    for rel in (ENGINE_PB8, f"eval_dirs/{fin}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    r = xeon_frame.ssh(f"sha256sum {R}/{ENGINE_PB8} {R}/eval_dirs/{fin}/nn.bin {R}/eval_dirs/{fin}/progress.bin | cut -c1-64; "
                       f"cd {R}/engines/yaneuraou_pb8_build && printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{fin}\\n"
                       f"setoption name FV_SCALE value 16\\nisready\\nquit\\n' | timeout 120 ./wide-avx2-pb8 | grep -c '^readyok'",
                       check=False, capture=True)
    got = r.stdout.split()
    d = data / "eval_dirs" / fin
    if got != [want, sha256(d / "nn.bin"), sha256(d / "progress.bin"), "1"]:
        raise SystemExit(f"T269: the pb8 engine or the eval on the Xeon is not as here, or no readyok: {got}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(f"for d in {R}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|*/task258_*|*/task260_*|"
                        f"*/task262_*|*/task265_*|*/task266_*|*/task269_*) {g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T269_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, f"task269_{fin}_answer")
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, f"task269_{fin}_answer")
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T269_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print("T269_ARM_DONE", flush=True)


# ---------------------------------------------------------------- stage 1's reading
def reading(d):
    """>= +20 go to stage 2; <= 0 stop; in between the author decides, with the recommendation fixed beforehand
    (>= +10 go, below stop)."""
    if d >= GO:
        return "GO_STAGE2"
    if d <= STOP:
        return "STOP"
    return "ASK_AUTHOR_RECOMMEND_GO" if d >= LEAN else "ASK_AUTHOR_RECOMMEND_STOP"


def decide(results=RESULTS, lock=LOCK, body=None):
    """Once: a results file stops a second run, an O_EXCL lock stops two at once (stage 2: decide2 passes its own)."""
    _repo, _data, logs, *_ = std_frame.paths()
    if (logs / results).exists():
        raise SystemExit(f"T269: {logs / results} exists; decide runs once")
    try:
        fd = os.open(logs / lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T269: {logs / lock} exists; another decide runs (remove it by hand only if none does)")
    try:
        (body or _decide)(logs)
    finally:
        os.close(fd)
        os.unlink(logs / lock)


def _decide(logs):
    import t246_more_arms as t246
    mine, theirs = check_pairs()
    missing = [t.name for _, t in mine + theirs if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T269_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    t258.same_openings(mine, theirs)
    a, b = t246.padded_scores(mine), t246.padded_scores(theirs)
    if len(a) != N_PAIRS or len(b) != N_PAIRS:
        raise SystemExit(f"T269: {len(a)} / {len(b)} pairs, expected {N_PAIRS}")
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    d, db = t258.delta(a[keep], b[keep], idx)
    se_games = float(np.std(db))
    se = float(np.hypot(se_games, SIGMA_BASE * np.sqrt(2)))       # one base against one base
    lo, hi = d - 1.96 * se, d + 1.96 * se
    per = {}
    for label, pick in (("f247fresh", lambda n: "f247fresh" in n), ("cf570", lambda n: "cf570" in n),
                        ("cf571", lambda n: "cf571" in n), ("tanuki", lambda n: "_tanuki" in n),
                        ("aoba", lambda n: "_aoba" in n)):
        sa = t246.padded_scores([x for x in mine if pick(x[1].name)])
        sb = t246.padded_scores([x for x in theirs if pick(x[1].name)])
        k = np.isfinite(sa) & np.isfinite(sb)
        one = np.arange(int(k.sum()))[None, :]
        per[label] = round(float(t258.delta(sa[k], sb[k], one)[0]), 1)
    res = dict(task=TAG, stage=1, candidate=FIN, ref=REF, pairs=m, dropped=int(N_PAIRS - m), delta=round(float(d), 2),
               se_games=round(se_games, 2), sigma_base=SIGMA_BASE, se=round(se, 2), lo=round(lo, 1), hi=round(hi, 1),
               ci_games=[round(float(x), 1) for x in np.percentile(db, [2.5, 97.5])], reading=reading(d),
               go=GO, lean=LEAN, stop=STOP, per=per, at=time.strftime("%F %T"),
               note=("stage 1 is one base against one base: a reading for the next step, not a verdict. Since 11/11 13:07 "
                     "(before this result) stage 1 is descriptive only: 'reading' is not used; stage 2 runs regardless"))
    tmp = (logs / RESULTS).with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    os.link(tmp, logs / RESULTS)
    os.unlink(tmp)
    print(f"T269_STAGE1 {res['reading']} delta={res['delta']:+.1f} se_games={res['se_games']} se={res['se']} "
          f"[{res['lo']:+.1f}, {res['hi']:+.1f}] pairs={m} per={per}", flush=True)



# ---------------------------------------------------------------- stage 2's games and reading
def enqueue2(data):
    """Stage 2's queue jobs (a separate subcommand; train2 queues nothing): the three new arms' games, then the reading."""
    q = data / "work/queue/xeon"
    for name, cmd in (("352_t269s2_answer.sh", "xeon2"), ("353_t269s2_decide.sh", "decide2")):
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T269S2_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t269_progress.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T269S2_ENQUEUED {job}", flush=True)


def xeon2():
    """The three new finished arms, each on the reference arm's 48 chunks (the same openings and seeds as stage 1's
    arm), engine pb8, its own eval directory. All three must be exported (stamps in exports.json, the registered
    progress.bin) before any game; then xeon(fin) for each, in training order (the s2 pair first)."""
    _repo, data, *_ = std_frame.paths()
    for fin in NEW2:
        if not export_stamp_ok(data, fin):
            raise SystemExit(f"T269S2: eval_dirs/{fin} is not the exported pair of files")
        if sha256(data / "eval_dirs" / fin / "progress.bin") != PROG2[fin]:
            raise SystemExit(f"T269S2: eval_dirs/{fin}/progress.bin is not the registered progress file")
    for fin in NEW2:
        xeon(fin)
        print(f"T269S2_ARM_DONE {fin}", flush=True)
    print("T269S2_XEON_DONE", flush=True)


def verdict2(delta, se):
    """Delta +- 1.96 SE: low end > 0 STRONGER, high end < 0 WEAKER, else NOT_SHOWN."""
    if delta - 1.96 * se > 0:
        return "STRONGER"
    if delta + 1.96 * se < 0:
        return "WEAKER"
    return "NOT_SHOWN"


def stage3_line(verdict, delta, ctl_ref, p8_ref):
    """13:07: chosen = Delta if control - one stack >= 0, else the smaller of Delta and 8 stacks - one stack (s1);
    stage 3 if STRONGER and chosen >= +10. Returns (chosen, go)."""
    chosen = delta if ctl_ref >= 0 else min(delta, p8_ref)
    return chosen, bool(verdict == "STRONGER" and chosen >= LINE3)


def reading2(scores, idx):
    """scores: role -> per-pair scores on the same opening pairs (no NaN; ARMS2's roles), idx: bootstrap draws.
    All arms are resampled together with the same idx (one draw of pairs for every arm)."""
    p, b = t257.g.t244.arm_boot(scores, idx)
    d1, d2 = p["p8_s1"] - p["ctl_s1"], p["p8_s2"] - p["ctl_s2"]
    db = ((b["p8_s1"] - b["ctl_s1"]) + (b["p8_s2"] - b["ctl_s2"])) / 2
    delta = (d1 + d2) / 2
    se_games = float(np.std(db))
    # sigma: each arm's seed difference, (Elo_s1 - Elo_s2)^2 / 2, averaged over the two arms (df 2), minus the games
    # part. The games part is the bootstrap variance of (Elo_s1 - Elo_s2) / 2 per arm, which is "one arm's games
    # variance" when the two seeds' games are independent and stays right when the shared openings correlate them.
    q = [(p[f"{a}_s1"] - p[f"{a}_s2"]) ** 2 / 2 for a in ("p8", "ctl")]
    g = [float(np.var(b[f"{a}_s1"] - b[f"{a}_s2"])) / 2 for a in ("p8", "ctl")]
    lit = [float(np.var(b[f"{a}_{s}"])) for a in ("p8", "ctl") for s in ("s1", "s2")]   # literal: one arm's variance
    measured = float(np.sqrt(max(0.0, np.mean(q) - np.mean(g))))
    measured_lit = float(np.sqrt(max(0.0, np.mean(q) - np.mean(lit))))
    sigma = max(SIGMA_BASE, measured)
    se = float(np.hypot(se_games, sigma))
    verdict = verdict2(delta, se)
    ctl_ref, p8_ref = p["ctl_s1"] - p["ref"], p["p8_s1"] - p["ref"]
    chosen, go3 = stage3_line(verdict, delta, ctl_ref, p8_ref)
    sd = lambda x: round(float(np.std(x)), 2)
    return dict(delta=round(float(delta), 2), d_s1=round(float(d1), 2), d_s2_only=round(float(d2), 2),
                se_games=round(se_games, 2), sigma_measured=round(measured, 2),
                sigma_measured_one_arm_var=round(measured_lit, 2), sigma_floor=SIGMA_BASE, sigma=round(sigma, 2),
                se=round(se, 2), lo=round(delta - 1.96 * se, 1), hi=round(delta + 1.96 * se, 1),
                ci_games=[round(float(x), 1) for x in np.percentile(db, [2.5, 97.5])], verdict=verdict,
                ctl_minus_ref=round(float(ctl_ref), 2), ctl_minus_ref_se_games=sd(b["ctl_s1"] - b["ref"]),
                ctl_minus_ref_se=round(float(np.hypot(sd(b["ctl_s1"] - b["ref"]), np.sqrt(2) * sigma)), 2),
                p8_minus_ref=round(float(p8_ref), 2), p8_minus_ref_se_games=sd(b["p8_s1"] - b["ref"]),
                p8_minus_ref_se=round(float(np.hypot(sd(b["p8_s1"] - b["ref"]), np.sqrt(2) * sigma)), 2),
                d_s2_only_se_games=sd(b["p8_s2"] - b["ctl_s2"]),
                claim_split_gain=bool(ctl_ref >= 0), chosen=round(float(chosen), 2), stage3=go3, line3=LINE3,
                elo={k: round(float(v), 2) for k, v in p.items()})


def _decide2(logs):
    import t246_more_arms as t246
    theirs = ref_chunks()
    arms = {role: (theirs if fin == REF else check_pairs(fin)[0]) for role, fin in ARMS2.items()}
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T269S2_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for role, cl in arms.items():
        if role != "ref":
            t258.same_openings(cl, theirs)
    sc = {role: t246.padded_scores(cl) for role, cl in arms.items()}
    if any(len(v) != N_PAIRS for v in sc.values()):
        raise SystemExit(f"T269S2: pairs {[len(v) for v in sc.values()]}, expected {N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    m = int(keep.sum())
    idx = np.random.default_rng(BOOT2_SEED).integers(0, m, size=(BOOT, m))
    res = reading2({k: v[keep] for k, v in sc.items()}, idx)
    del idx
    per = {}
    for label, pick in (("f247fresh", lambda n: "f247fresh" in n), ("cf570", lambda n: "cf570" in n),
                        ("cf571", lambda n: "cf571" in n), ("tanuki", lambda n: "_tanuki" in n),
                        ("aoba", lambda n: "_aoba" in n)):
        s = {k: t246.padded_scores([x for x in cl if pick(x[1].name)]) for k, cl in arms.items()}
        k = np.logical_and.reduce([np.isfinite(v) for v in s.values()])
        p, _ = t257.g.t244.arm_boot({r: v[k] for r, v in s.items()}, np.arange(int(k.sum()))[None, :])
        per[label] = round(float((p["p8_s1"] - p["ctl_s1"] + p["p8_s2"] - p["ctl_s2"]) / 2), 1)
    res = dict(task=TAG, stage=2, arms=ARMS2, pairs=m, dropped=int(N_PAIRS - m), boot=BOOT, boot_seed=BOOT2_SEED, **res,
               per=per, at=time.strftime("%F %T"),
               note=("Delta = mean over seeds of (8 stacks - control); verdict on Delta +- 1.96 SE, SE^2 = games^2 + "
                     "sigma^2, sigma = max(5.4, measured). If control - one stack < 0, do not write 'the gain of the "
                     "split'; write both 8 stacks - control and 8 stacks - one stack (s1). Stage 1 is descriptive only. "
                     "claim_split_gain is the sign of one point estimate (its SE, ctl_minus_ref_se, is about 11). "
                     "NOT_SHOWN is not 'no difference' (a true +15 gives NOT_SHOWN about 6 times in 10); after "
                     "NOT_SHOWN or WEAKER, stop at stage 2 and do not add seeds or games to this reading."))
    tmp = (logs / RESULTS2).with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    os.link(tmp, logs / RESULTS2)
    os.unlink(tmp)
    print(f"T269_STAGE2 {res['verdict']} delta={res['delta']:+.1f} se_games={res['se_games']} sigma={res['sigma']} "
          f"se={res['se']} [{res['lo']:+.1f}, {res['hi']:+.1f}] s2_only={res['d_s2_only']:+.1f} "
          f"ctl-ref={res['ctl_minus_ref']:+.1f} p8-ref={res['p8_minus_ref']:+.1f} chosen={res['chosen']:+.1f} "
          f"stage3={res['stage3']} pairs={m} per={per}", flush=True)


def decide2():
    decide(RESULTS2, LOCK2, _decide2)


def simulate2(truth, n, boot, seed, nan=0):
    """Synthetic per-pair scores (two games per pair, no draws) for ARMS2's roles with true Elo `truth` (vs the
    anchors), a shared per-opening shift (N(0, 100) Elo) so that the arms are correlated pair by pair as in real games (the
    shift also compresses Elo differences a little, as mixed openings do; the tolerances allow for it)."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0, 100, size=(n, 1))
    sc = {}
    for role, e in truth.items():
        pw = 1 / (1 + 10 ** (-(e + u) / 400))
        sc[role] = (rng.random((n, 2)) < pw).mean(axis=1)
    if nan:
        sc["ctl_s2"][rng.choice(n, nan, replace=False)] = np.nan
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    m = int(keep.sum())
    return reading2({k: v[keep] for k, v in sc.items()}, np.random.default_rng(seed + 1).integers(0, m, size=(boot, m))), m


# ---------------------------------------------------------------- selftest
def selftest(data):
    assert (CTRL_BASE, REF, BASE, FIN) == ("task247_base_lrdecay", "task247_fin_lrdecay",
                                           "task269_base_lrdecay-pb8", "task269_fin_lrdecay-pb8")
    assert CHUNKS == list(range(16)) and (N_CHUNKS, N_PAIRS) == (48, 2400)
    paths = [t242.chunk_path(data, i) for i in CHUNKS]
    ctrl = [str(x) for x in w.base_args(data, ranges(paths, 4), 2, t247.base_extra(CELL))]   # as t247.train builds it
    mine = [str(x) for x in base_args(data)]
    assert mine == [*ctrl, "--stacks", "8", "--progress", str(data / PROGRESS)], "base args"
    assert ctrl[ctrl.index("--seed") + 1] == "20260622" and "wsd" in ctrl and ctrl[ctrl.index("--epochs") + 1] == "2"
    fa, fb = [str(x) for x in fin_args(data)], [str(x) for x in t247.fin_args(data, CELL, 2)]
    i = fb.index("--init-weights") + 1
    assert fa[:i] == fb[:i] and fa[i + 1:len(fb)] == fb[i + 1:] and fa[len(fb):] == mine[-4:], "finish args"
    assert fa[i] == str(data / "models" / BASE / "nnue_final.pt") and fb[i] == str(data / "models" / CTRL_BASE / "nnue_final.pt")
    my, ref = check_pairs()
    names = [t.name for _, t in my]
    assert sum("f247fresh" in n for n in names) == 16 and sum("cf570" in n for n in names) == 16 and \
        sum("cf571" in n for n in names) == 16 and all(n.startswith(PREFIX) and FIN in n and REF not in n for n in names)
    assert not any("micro" in n for n in names)
    assert all(t106.complete(t) for _, t in ref), "the reference arm's 48 chunks are not all there"
    assert (reading(20.0), reading(19.9), reading(10.0), reading(9.9), reading(0.1), reading(0.0), reading(-5)) == \
        ("GO_STAGE2", "ASK_AUTHOR_RECOMMEND_GO", "ASK_AUTHOR_RECOMMEND_GO", "ASK_AUTHOR_RECOMMEND_STOP",
         "ASK_AUTHOR_RECOMMEND_STOP", "STOP", "STOP")
    assert abs(np.hypot(8.03, SIGMA_BASE * np.sqrt(2)) - 11.08) < 0.01
    assert engine_sha(data) == ENGINE_PB8_SHA and sha256(data / PROGRESS) == PROGRESS_SHA
    # stage 2: the same commands with only the progress file and the seed changed
    assert [b for b, *_ in STAGE2] == ["task269_base_lrdecay-pb8-s2", "task269_base_lrdecay-pb8ctl-s2",
                                       "task269_base_lrdecay-pb8ctl"]
    for base, fin, prog, prog_sha, seed in STAGE2:
        b2, f2 = [str(x) for x in base_args(data, prog, seed)], [str(x) for x in fin_args(data, base, prog, seed)]
        diff_b = [(x, y) for x, y in zip(mine, b2) if x != y]
        want_b = [x for x in [("20260622", str(seed)), (str(data / PROGRESS), str(data / prog))] if x[0] != x[1]]
        assert len(b2) == len(mine) and diff_b == want_b, (base, diff_b)
        diff_f = [(x, y) for x, y in zip(fa, f2) if x != y]
        want_f = [x for x in [(str(data / "models" / BASE / "nnue_final.pt"), str(data / "models" / base / "nnue_final.pt")),
                              ("20260622", str(seed)),
                              (str(data / PROGRESS), str(data / prog))] if x[0] != x[1]]
        assert len(f2) == len(fa) and sorted(diff_f) == sorted(want_f), (fin, diff_f)
        assert sha256(data / prog) == prog_sha
    # stage 2's games: each new arm on the same 48 chunks, only the eval directory (and the file name) differs from
    # stage 1's arm; names distinct from stage 1's and from each other
    assert ARMS2 == {"p8_s1": "task269_fin_lrdecay-pb8", "p8_s2": "task269_fin_lrdecay-pb8-s2",
                     "ctl_s2": "task269_fin_lrdecay-pb8ctl-s2", "ctl_s1": "task269_fin_lrdecay-pb8ctl",
                     "ref": "task247_fin_lrdecay"}
    assert NEW2 == [ARMS2["p8_s2"], ARMS2["ctl_s2"], ARMS2["ctl_s1"]] and PROG2[ARMS2["ctl_s1"]] == PROGRESS_CTL_SHA
    seen = set(names)
    for fin in NEW2:
        m2, r2 = check_pairs(fin)
        n2 = [t.name for _, t in m2]
        assert len(n2) == N_CHUNKS and len(set(n2)) == N_CHUNKS and not seen & set(n2), fin
        assert all(n.startswith(PREFIX) and fin in n and REF not in n for n in n2) and r2 == ref
        assert [n.replace(fin, FIN) for n in n2] == names, fin
        for (c1, _), (c2, _) in zip(my, m2):
            dd = [(x, y) for x, y in zip(c1, c2) if x != y]
            assert len(c1) == len(c2) and dd == [(str(data / "eval_dirs" / FIN), str(data / "eval_dirs" / fin))], fin
        seen |= set(n2)
    # stage 2's reading: the thresholds, then synthetic per-pair results with known true differences
    assert (verdict2(10.0, 5.0), verdict2(9.8, 5.0), verdict2(-9.81, 5.0), verdict2(-9.8, 5.0)) == \
        ("STRONGER", "NOT_SHOWN", "WEAKER", "NOT_SHOWN")
    assert stage3_line("STRONGER", 10.0, 0.0, -50.0) == (10.0, True)          # control - one stack = 0: Delta
    assert stage3_line("STRONGER", 9.99, 3.0, 40.0) == (9.99, False)
    assert stage3_line("NOT_SHOWN", 30.0, 3.0, 40.0) == (30.0, False)
    assert stage3_line("STRONGER", 20.0, -0.1, 12.0) == (12.0, True)          # control - one stack < 0: the smaller
    assert stage3_line("STRONGER", 20.0, -0.1, 9.0) == (9.0, False)
    assert stage3_line("STRONGER", 11.0, -5.0, 30.0) == (11.0, True)
    T = lambda p8, ctl, ref=0.0: dict(p8_s1=p8[0], p8_s2=p8[1], ctl_s1=ctl[0], ctl_s2=ctl[1], ref=ref)
    sim = []
    # A: true Delta +15, no seed noise -> sigma at the floor, STRONGER, control - one stack +5 >= 0, stage 3
    r, _ = simulate2(T((20, 20), (5, 5)), 60000, 200, 1)
    assert abs(r["delta"] - 15) < 4 and r["sigma_measured"] < 4 and r["sigma"] == SIGMA_BASE, r
    assert r["verdict"] == "STRONGER" and r["claim_split_gain"] and r["chosen"] == r["delta"] and r["stage3"], r
    sim.append(f"A d={r['delta']:+.1f} sig={r['sigma']} {r['verdict']} s3={r['stage3']}")
    # B: true Delta +15, seed differences of 20 in both arms -> measured sigma ~14.1 replaces the floor, NOT_SHOWN
    r, _ = simulate2(T((30, 10), (15, -5)), 60000, 200, 2)
    assert abs(r["delta"] - 15) < 4 and abs(r["sigma_measured"] - 14.1) < 3 and r["sigma"] == r["sigma_measured"], r
    assert r["verdict"] == "NOT_SHOWN" and not r["stage3"] and abs(r["d_s2_only"] - 15) < 4, r
    sim.append(f"B d={r['delta']:+.1f} sig={r['sigma']} {r['verdict']} s3={r['stage3']}")
    # C: control - one stack -10 < 0: STRONGER on Delta +18, but chosen = 8 stacks - one stack (+8) < 10: no stage 3
    r, _ = simulate2(T((8, 8), (-10, -10)), 60000, 200, 3)
    assert abs(r["delta"] - 18) < 4 and r["verdict"] == "STRONGER" and not r["claim_split_gain"], r
    assert r["chosen"] == r["p8_minus_ref"] and abs(r["chosen"] - 8) < 4 and not r["stage3"], r
    sim.append(f"C d={r['delta']:+.1f} ctl-ref={r['ctl_minus_ref']:+.1f} chosen={r['chosen']:+.1f} s3={r['stage3']}")
    # C': control - one stack -5 < 0, 8 stacks - one stack +12 is the smaller and >= 10: stage 3
    r, _ = simulate2(T((12, 12), (-5, -5)), 60000, 200, 4)
    assert r["verdict"] == "STRONGER" and not r["claim_split_gain"] and r["chosen"] == r["p8_minus_ref"], r
    assert abs(r["chosen"] - 12) < 4 and r["stage3"] == (r["chosen"] >= LINE3), r
    sim.append(f"C' d={r['delta']:+.1f} chosen={r['chosen']:+.1f} s3={r['stage3']}")
    # D: true Delta -20 -> WEAKER
    r, _ = simulate2(T((-20, -20), (0, 0)), 60000, 200, 5)
    assert abs(r["delta"] + 20) < 4 and r["verdict"] == "WEAKER" and not r["stage3"], r
    sim.append(f"D d={r['delta']:+.1f} {r['verdict']}")
    # E: the real size (2,400 pairs, 7 dropped by NaN), true Delta 0: games-only SE and the total SE (~7.7 in section 5)
    r, m = simulate2(T((0, 0), (0, 0)), N_PAIRS, 2000, 6, nan=7)
    assert m == N_PAIRS - 7 and 3 < r["se_games"] < 9 and r["sigma"] == SIGMA_BASE and r["verdict"] == "NOT_SHOWN", r
    assert abs(r["se"] - np.hypot(r["se_games"], SIGMA_BASE)) < 0.02, r
    sim.append(f"E pairs={m} se_games={r['se_games']} se={r['se']} {r['verdict']}")
    print(f"T269_SELFTEST ok chunks={len(my)} first={names[0]} last={names[-1]} stage2={len(STAGE2)}")
    print(f"T269S2_SELFTEST ok chunks={3 * N_CHUNKS} sim: " + "; ".join(sim))


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        verify(repo, data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "make-ctl":
        make_ctl(repo, data)
    elif cmd == "train2":
        train2(repo, data, logs, py)
    elif cmd == "xeon2":
        xeon2()
    elif cmd == "decide2":
        decide2()
    elif cmd == "enqueue2":
        enqueue2(data)
    elif cmd == "selftest":
        selftest(data)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
