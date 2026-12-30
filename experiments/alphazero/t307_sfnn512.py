#!/usr/bin/env python3
"""Task 307 (評価関数の形 段 3, reports/task307_sfnn512.md): YaneuraOu's SFNN without PSQT at width 512
(SFNN_halfkahm2_512_15_32_k3k3: HalfKA_hm2, product FT, nine king-rank stacks, 16 -> 30 -> 32 -> 1 with the skip;
trainer/sfnn.py), trained with Task 295's DK recipe and rows, two seeds, played at equal nodes (the verdict) and at
equal time (a description) against Task 295's DK arms on the same openings (reports/task307_sfnn512.md).

    S_s1, S_s2   DK's base and finish commands + --halfka-hm --sfnn --feature-dim 512

Everything else is DK's (the rows, ranges, epochs, updates, seeds, the finish, the fast path --fused-ft; SFNN's
later layers take autograd, not the autograd-free head). The exports are experiments/net_shape/export_sfnn.py's
(nn.bin, then the gate: the engine == the Python integer forward == the trainer's fake-quant forward). Before any game,
`speed` measures the search speed ratio r (SFNN 512 / HalfKP 512, both with the speed rewrites A-E of
combined-ABCDE-hm2.diff; the unmodified ratio is described) on Dell with the trained nets and writes work/task307/speed.json once; the equal-time arms (S) play at round(100,000 x r / 100) x 100 nodes,
the equal-node arms (Sn: the verdict's) at 100,000, all with the unmodified SFNN 512 build. The frame is Task 295's
(Task 203b's yardstick and nodes for the anchors, 48 chunks = 2,400 opening pairs, the Xeon at 19 games at once,
--isready-each-game 1): DK's games are not played again.

The verdict (report section 3.3) is AT EQUAL NODES, on its four arms' common pairs:
    d_S = mean(Sn_s1, Sn_s2) - mean(DK_s1, DK_s2): <= -30 SFNN_BUILD_SUSPECT, -30 < d <= -10 SFNN_SMALL_OR_BUILD,
          otherwise SFNN_BUILD_OK
The equal-time roles (S) are a description, read against the prediction d_n + 201 x log2(r) (report section 3.4).

This file is a copy of t305_net_shape.py (reviewed for Task 305, 11/29) with the kind (one: S), its arguments and
run_identity keys, the export tool, the speed combos (four: rewritten and unmodified, both nets), the verdict's word and the queue numbers changed.

    python t307_sfnn512.py start            record the commit and the data / engine stamps (the run script, once)
    python t307_sfnn512.py train <arm>      the base, its finish and the exports (GPU)
    python t307_sfnn512.py speed            Dell: the speed ratios with the trained nets (once, before any game)
    python t307_sfnn512.py wait-t305        wait (<= 48 h) for the mark of Task 305's HM_BUILD_OK (run script)
    python t307_sfnn512.py enqueue <role>   one Xeon queue job: that role's games (or `decide`)
    python t307_sfnn512.py games <role>     (queue job) the role's 48 chunks on the Xeon
    python t307_sfnn512.py decide           (queue job) logs/task307_results.json, written once
    python t307_sfnn512.py selftest [--quick]
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t290_thin_data as t290  # noqa: E402
import t295_teacher_dl as t295  # noqa: E402
import t305_net_shape as t305  # noqa: E402

TAG = "task307"
WORK = "work/task307"
PREFIX = "t307_"
SEEDS = {"s1": 20260622, "s2": 20272002}                    # Task 295's (DK_s1, DK_s2 are each arm's twin)
KINDS = {"S": "sfnn512"}
EXTRA_ARGS = {"S": ["--halfka-hm", "--sfnn", "--feature-dim", "512"]}   # the last --feature-dim wins (DK's is 512)
IDENTITY = {"S": {"halfka_hm": True, "sfnn": True}}   # the run_identity keys that differ from DK's (feature_dim stays 512)
NEW = {f"{k}_{s}": dict(seed=s, kind=k, twin=f"DK_{s}", base=f"{TAG}_base_dl15b-k175-{n}-e3-{s}",
                        fin=f"{TAG}_fin_dl15b-k175-{n}-e3-{s}") for k, n in KINDS.items() for s in SEEDS}
ORDER = ["S_s1", "S_s2"]                                    # the training order (run script)
EQN = {f"{k}n_{s}": f"{k}_{s}" for k in KINDS for s in SEEDS}   # the equal-node roles (THE VERDICT's arms) -> their arm
ROLES = ["Sn_s1", "Sn_s2", *ORDER]                          # the queue order of the games: the verdict's first
ELO_PER_DOUBLING = 201.0   # equal-time prediction: d(equal time) = d(equal nodes) + 201 x log2(r) (A03: +46.9 + 201 x
                           # log2(0.785) = -23.3, measured -23.2; PROJECT_MAP A03b / A04c)
CONVERSION_TOL = 15.0      # description: |measured equal-time d - predicted| above this -> CONVERSION_OFF (report 3.4)
CTRL = ("DK_s1", "DK_s2")                                    # Task 295's arms, played already
NODES = 100_000                                             # DK's (std_frame.NODES)
SUSPECT_LINE = -30.0       # d_S <= -30 -> SFNN_BUILD_SUSPECT (the line included; report section 3.3)
SMALL_LINE = -10.0         # -30 < d_S <= -10 -> SFNN_SMALL_OR_BUILD (go to stage 4; build error and size not told apart)
VAL_STOP = 0.05            # any base above its DK twin's validation loss x (1 + VAL_STOP): stop (report section 4)
T305_CHECKED = f"{WORK}/t305_checked"   # put by hand after Task 305's post-run check: line 1 the check's commit, line 2
                                        # the HM word. The games wait for HM_BUILD_OK there (report section 0; stats r2 mid B)
T305_RESULT = "task305_results.json"   # decide reads Task 305's d_HM for the description (after the mark exists)
T305_WAIT_H = 48           # t307_run.sh's `wait-t305` waits this many hours at most
EPS_ELO = 1e-9             # a value this close to a line is on it (as Task 289)
BOOT, BOOT_SEED = 10000, 20901122
FREE_GIB = 10.0
RESULT = "task307_results.json"
START = f"{WORK}/start_code.json"
STAMPS = f"{WORK}/data_stamp.json"
SPEED = f"{WORK}/speed.json"
EXPORTS = f"{WORK}/exports.json"
EXTRA = ("scripts/env.sh", "experiments/net_shape/export_sfnn.py", "experiments/net_shape/export_shapes.py",
         "tools/yaneuraou_win/compare_probe.py")   # code r3 low 2: SAME_SEARCH uses it again
JOBS = {**{r: (f"{500 + i}_t307_{r}.sh", (f"games {r}",)) for i, r in enumerate(ROLES)},
        "decide": ("504_t307_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"
# Task 290's start differs from this run's code in these trainer files only: the HalfKA_hm2 edits and the
# new modules. The HalfKP path through them is byte-identical on the CPU (same_as_before.py, SAME_OK) and on the fused
# GPU path (fused_check.py, report section 1.5).
ALLOWED_CHANGED = ("trainer/export_nnue.py", "trainer/ft_fused.py", "trainer/nnue.py", "trainer/qat_eval.py",
                   "trainer/train_nnue.py")
ALLOWED_NEW = ("trainer/halfka_hm.py", "trainer/test_halfka_hm.py", "trainer/test_ft_fused_shapes.py", "trainer/yane_nnue_shapes.py",
               "trainer/yane_sfnn.py", "trainer/sfnn.py", "trainer/test_sfnn.py")   # sfnn: stage 2's model (this task's arms)

# The engines: 820940e unmodified (experiments/net_shape/build.sh) and the rewritten ones (build_patched.sh), their
# sha256 from build_patched.log / BUILD_INFO.txt. Linux builds play on the Xeon and gate the exports; Windows builds
# measure the speed on Dell.
BUILD = "work/net_shape/build"
LINUX = {"S": ("SFNN_halfkahm2_512_15_32_k3k3-linux-avx2", "9bd83fadbc0c19fb176b10da00ffed0ad246052fddfc6fe3b67602146fe8af30")}
ENGINE_DIR = "engines/net_shape"                            # where start copies the Linux builds (data root)
WIN = {   # Dell name: (exe, sha256: BUILD_INFO_20261128_three_shapes.txt / BUILD_INFO_20261129_sfnn.txt / build_abcdehm.log)
    "hp512": ("halfkp_512x2_8_96-win-avx2.exe", "c8a7cda1ceb646bcad87b5fda5643daba989ae0f46f18fb8a6272ecf7e01cb51"),
    "sf512": ("SFNN_halfkahm2_512_15_32_k3k3-win-avx2.exe", "c6da1dc1979b44b4d3ea15f3b2aaec24aa201ab66c65ecf4e03d38a2461c621f"),
    "e512": ("abcdehm-halfkp_512x2_8_96-win-avx2.exe", "40600417998e8e1fd0a5288981d2a7996ff63dadaa265d0932ccb3bfa66879bc"),
    "esf512": ("abcdehm-SFNN_halfkahm2_512_15_32_k3k3-win-avx2.exe", "14f19085e2741252aba605c2192f9be8cb67dea014f767d679ff2b92eab9d492"),
}
# The speed combos of one seed: (name, Dell engine, whose net). The main ratio (the equal-time arm's nodes): S = esf512 /
# e512, both with the speed rewrites A-E (combined-ABCDE-hm2.diff, which carries A, C and E to HalfKA_hm2 / SFNN;
# the same search as unmodified) -- the same tier of technique on both sides, as Task 305's W (stats r3 mid
# 1). Described: S_plain / DK_plain (both unmodified). The rewritten and the unmodified builds must search the same
# with each net (SAME_SEARCH, every round).
COMBOS = [("DK_plain", "hp512", "DK"), ("DK_e", "e512", "DK"), ("S_plain", "sf512", "S"), ("S_e", "esf512", "S")]
RATIOS = {"S": ("S_e", "DK_e"), "Sn": ("S_plain", "DK_plain")}   # main (S) and the described unmodified one
SAME_SEARCH = [("DK_plain", "DK_e"), ("S_plain", "S_e")]
# 19 games at once, not xeon_frame.PARALLEL's 20 (11/29: t250.remote_run waits for parallel x 2.6 + 4 GiB
# free, and the Xeon's free memory is just short of that at 20; Task 306 stopped at 20 on 11/29). The count only sets
# xargs -P on the Xeon: the chunks, their commands, seeds, node budgets and names do not depend on it (each game is
# node-fixed, one thread per engine).
PARALLEL = 19
SPEED_ROUNDS, SPEED_NODES = 6, 1_000_000   # even: the order and its reverse alternate (each combo's mean place is the same)
DELL = os.environ.get("BINBO_LAPTOP_HOST", "")    # the ssh alias of the Windows laptop (defined in ~/.ssh/config)
DELL_W = os.environ.get("BINBO_LAPTOP_DIR", "")   # the absolute Windows path of the folder binbo-engine in its login home
DELL_PY = os.environ.get("BINBO_LAPTOP_PY", "")  # the absolute Windows path of python.exe on it


def stop(msg):
    raise SystemExit(f"T307: {msg}")


# ---------------------------------------------------------------- the code stays what it was at the start
def imported_files(here, entry):
    import ast
    seen, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse((here / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
            todo += [f"{m.split('.')[0]}.py" for m in mods if (here / f"{m.split('.')[0]}.py").is_file()]
    return sorted(seen)


def watched(repo):
    """The trainer (every .py under trainer/), the engine source (src/), this runner with the modules it imports, the
    run script and EXTRA (the environment, the shapes' exporter, the probe comparison)."""
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in imported_files(here, "t307_sfnn512.py")]
    files.append("experiments/alphazero/t307_run.sh")
    files += list(EXTRA)
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def not_head(repo, files):
    bad = []
    for f in files:
        r = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=repo, capture_output=True)
        if r.returncode != 0 or r.stdout != (repo / f).read_bytes():
            bad.append(f)
    return bad


def code_changed(repo, start):
    now = snapshot(repo)
    return sorted(f for f in set(now) | set(start) if now.get(f) != start.get(f))


def first_problem(mine, first):
    """The trainer and src files against Task 290's start (DK's code): only ALLOWED_CHANGED may differ and only
    ALLOWED_NEW may be new. Other watched files (the shared runner modules, changed mechanically since, e.g. Task
    302's yardstick names) are not compared here; DK's games are checked by their files (same_openings)."""
    keys = lambda d: {f for f in d if f.startswith(("trainer/", "src/"))}   # noqa: E731
    a, b = keys(mine), keys(first)
    changed = sorted(f for f in a & b if mine[f] != first[f] and f not in ALLOWED_CHANGED)
    new = sorted(f for f in a - b if f not in ALLOWED_NEW)
    gone = sorted(b - a)
    if changed or new or gone:
        return f"changed {changed[:5]}, new {new[:5]}, gone {gone[:5]}"
    if not any(f.startswith("src/") for f in a & b) or len(a & b) < 40:
        return f"{len(a & b)} common files: not Task 290's start record"
    return None


def check_first(data, files):
    first = json.loads((data / t290.START).read_text(encoding="utf-8"))
    why = first_problem(files, first["files"])
    if why:
        stop(f"T307_CODE_NOT_FIRST against Task 290's start ({first['head'][:7]}): {why}")
    return first["head"]


def check_code(repo, data):
    f = data / START
    if not f.exists():
        stop(f"{f} is missing (t307_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    changed = code_changed(repo, start["files"])
    if changed:
        stop(f"T307_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); nothing more is made or read")
    if engines_changed(data, start):
        stop(f"T307_ENGINE_CHANGED {engines_changed(data, start)}")
    return start["head"]


def engine_shas(data):
    """{relative path under data: sha256} of the Linux engines the games and gates use (the copies under
    ENGINE_DIR), and {Dell name: sha256} of the Windows ones."""
    lin = {f"{ENGINE_DIR}/{n}": s for n, s in LINUX.values()}
    win = {k: s for k, (_, s) in WIN.items()}
    return lin, win


def engines_changed(data, start):
    lin = start["engines"]["linux"]
    return sorted(p for p, s in lin.items() if not (data / p).is_file() or sha256(data / p) != s)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


FUSED = "work/net_shape/fused_check"   # experiments/net_shape/fused_check.py --scratch (report section 1.5)


def fused_problem(repo, data):
    """The GPU check passed (fused_check.json is written only after FUSED_CHECK_OK) on this trainer: its stamp's
    trainer sha256 are this tree's trainer/*.py (code r4 mid 2). None if fine."""
    d = data / FUSED
    if not (d / "fused_check.json").is_file() or not (d / "stamp.json").is_file():
        return f"no passed GPU check in {d} (run experiments/net_shape/fused_check.py --scratch {d} first)"
    st = json.loads((d / "stamp.json").read_text(encoding="utf-8"))
    now = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted((repo / "trainer").rglob("*.py")) if "__pycache__" not in p.parts}
    res = json.loads((d / "fused_check.json").read_text(encoding="utf-8"))
    if "S" not in res or "S_gate" not in res:            # code r1 low 5: the check must have covered SFNN 512 (--builds)
        return "the GPU check's record has no SFNN 512 part (S, S_gate): run the current fused_check.py with --builds"
    if st.get("trainer") != now:
        diff = sorted(f for f in set(now) | set(st.get("trainer", {})) if now.get(f) != st.get("trainer", {}).get(f))
        return f"the GPU check was of other trainer files: {diff[:5]}"
    return None


def mark_start(repo, data):
    """Once: the commit, the watched files' sha256, and the engines (the Linux builds copied to ENGINE_DIR with their
    recorded sha256; the Windows ones recorded for the speed step)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        stop(f"watched code is not committed:\n{dirty}")
    odd = not_head(repo, files)
    if odd:
        stop(f"watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
    now = snapshot(repo)
    first = check_first(data, now)                 # before the start record is written
    why = fused_problem(repo, data)
    if why:
        stop(f"T307_NO_FUSED_CHECK {why}")
    lin, win = engine_shas(data)
    for rel, want in lin.items():
        dst = data / rel
        if not dst.exists():
            src = data / BUILD / Path(rel).name
            if sha256(src) != want:
                stop(f"{src} is not the recorded build")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst.with_suffix(".part"))
            os.replace(dst.with_suffix(".part"), dst)
        if sha256(dst) != want:
            stop(f"{dst} is not the recorded build")
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=git("rev-parse", "HEAD").strip(), at=time.strftime("%F %T"), files=now,
                                       engines=dict(linux=lin, windows=win)), indent=1), encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    start = check_code(repo, data)
    check_first(data, json.loads(f.read_text(encoding="utf-8"))["files"])
    sealed_ok(data)
    print(f"T307_START_HEAD {start} (Task 290's start {first[:7]}; trainer differs only in {len(ALLOWED_CHANGED)} "
          f"allowed files)", flush=True)


# ---------------------------------------------------------------- data and arguments (DK's)
def dk_files(data):
    return t295.files_of(t295.slice_info(data), "DK")


def stamp_now(data):
    return {f: dict(size=(data / f).stat().st_size, mtime_ns=(data / f).stat().st_mtime_ns) for f, _, _ in dk_files(data)}


def mark_data(data):
    """Once: DK's two files are the recorded ones (sizes; their sha256 are checked from the trainer's record by
    check_base, as Task 298), and their size and mtime are written down."""
    now = stamp_now(data)
    for f, rows, _ in dk_files(data):
        if now[f]["size"] != rows * 40:
            stop(f"{f} is not {rows} rows")
    st = data / STAMPS
    if not st.exists():
        tmp = st.with_suffix(".tmp")
        tmp.write_text(json.dumps(now, indent=1), encoding="utf-8")
        os.link(tmp, st)
        os.unlink(tmp)
    if data_changed(data):
        stop(f"data files are not the start's: {data_changed(data)}")
    print(f"T307_DATA {[(f, r) for f, r, _ in dk_files(data)]}", flush=True)


def data_changed(data):
    s = json.loads((data / STAMPS).read_text(encoding="utf-8"))
    now = stamp_now(data)
    return sorted(n for n in set(s) | set(now) if s.get(n) != now.get(n))


def base_args(data, arm):
    """DK's base command (its twin's seed) + the kind's flags at the end."""
    spec = NEW[arm]
    return [*t295.base_args(data, spec["twin"]), *EXTRA_ARGS[spec["kind"]]]


def fin_args(data, arm):
    """DK's finish command with this arm's base + the kind's flags at the end."""
    spec = NEW[arm]
    a = t272.replace_one(t295.fin_args(data, spec["twin"]), "--init-weights", data / "models" / spec["base"] / "nnue_final.pt")
    return [*a, *EXTRA_ARGS[spec["kind"]]]


# ---------------------------------------------------------------- checks after training
TOP_KEYS = ("batch_size", "lr", "lr_schedule", "lr_decay_frac", "val_every_chunks", "n_train", "updates",
            "planned_updates", "epochs", "chunks")


def identity_problem(mine, twin, arm, skip=("out",)):
    """mine's run_identity is its twin's (DK's record) but for the output and the kind's keys (IDENTITY), which must
    have the kind's values and be absent or other in the twin; the top-level counts are the twin's too."""
    keys = IDENTITY[NEW[arm]["kind"]]
    a, b = mine["run_identity"], twin["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in (*skip, *keys) and a.get(k) != b.get(k)]
    for key, value in keys.items():
        if a.get(key) != value or b.get(key) == value:
            bad.append(f"{key}={a.get(key)} (twin {b.get(key)})")
    bad += [f"top {k}" for k in TOP_KEYS if k in twin and mine.get(k) != twin.get(k)]
    if len(mine.get("history", [])) != len(twin.get("history", [])):
        bad.append("history length")
    return bad


def check_base(data, arm):
    spec = NEW[arm]
    bad = identity_problem(t258.history(data, spec["base"]), t258.history(data, t295.NEW[spec["twin"]]["base"]), arm)
    if bad:
        raise RuntimeError(f"{spec['base']} is not {spec['twin']}'s base recipe + {EXTRA_ARGS[spec['kind']]}: {bad}")


def check_finish(data, arm):
    spec = NEW[arm]
    mine, twin = t258.history(data, spec["fin"]), t258.history(data, t295.NEW[spec["twin"]]["fin"])
    bad = identity_problem(mine, twin, arm, skip=("out", "init_weights"))
    if mine["run_identity"].get("init_weights") != str(data / "models" / spec["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    if bad:
        raise RuntimeError(f"{spec['fin']} is not {spec['twin']}'s finish on {spec['base']} + {EXTRA_ARGS[spec['kind']]}: {bad}")


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_not_diverged(logs, arm):
    """The first range's train loss below DIVERGED x the twin's (the same rows)."""
    spec = NEW[arm]
    h = t272.first_chunk_loss(logs, spec["base"])
    ref = t272.first_chunk_loss(logs, t295.NEW[spec["twin"]]["base"])
    limit = t272.DIVERGED * ref
    ok = math.isfinite(h) and h < limit
    print(f"T307_DIVERGENCE_CHECK {arm} first={h:.6f} twin_first={ref:.6f} limit={limit:.6f} -> {'ok' if ok else 'STOP'}",
          flush=True)
    if not ok:
        raise RuntimeError(f"T307: {arm} looks broken; stop and report")


def exported_ok(data, name):
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    f = data / "eval_dirs" / name / "nn.bin"
    return f.exists() and stamps.get(name) == sha256(f)


def export(repo, data, logs, py, env, arm, name):
    """export_sfnn.py export into a fresh directory, its gate (engine == the Python integer forward == the trainer's
    fake-quant forward, 300 positions + the 18 king-rank positions, the SFNN 512 Linux build), then an atomic move to
    eval_dirs/<name> and the stamp (as t247.export)."""
    if exported_ok(data, name):
        return
    kind = NEW[arm]["kind"]
    model = data / "models" / name
    tmp = data / WORK / f"export_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tool = repo / "experiments/net_shape/export_sfnn.py"
    engine = data / ENGINE_DIR / LINUX[kind][0]
    for cmd in (["export", "--model-dir", model, "--out", tmp],
                ["gate", "--model-dir", model, "--eval-dir", tmp, "--engine", engine, "--n", "300", "--cpus", "12-15"]):
        log = logs / f"{name}_{cmd[0]}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        with open(log, "w") as f:
            r = subprocess.run([py, str(tool), *map(str, cmd)], cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8")
        if r.returncode != 0 or (cmd[0] == "gate" and not text.splitlines()[-1].startswith("SFNN_GATE_OK")):
            raise RuntimeError(f"{name}: {cmd[0]} failed ({log})")
    want = sha256(tmp / "nn.bin")
    dst = data / "eval_dirs" / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp / "nn.bin", dst / "nn.bin.part")
    if sha256(dst / "nn.bin.part") != want:
        raise RuntimeError(f"{name}: nn.bin differs after the copy")
    os.replace(dst / "nn.bin.part", dst / "nn.bin")
    p = data / EXPORTS
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    stamps[name] = want
    p.with_suffix(".tmp").write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    os.replace(p.with_suffix(".tmp"), p)
    print(f"T307_EXPORTED {name} sha256={want[:12]}", flush=True)


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        stop(f"T307_DISK free {free:.1f} GiB < {FREE_GIB}")
    check_code(repo, data)
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    base, fin = spec["base"], spec["fin"]
    out = data / "models" / base
    if not t247.trained(out):
        if data_changed(data):
            raise RuntimeError(f"data files are not the start's: {data_changed(data)}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T307_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, arm)
    check_not_diverged(logs, arm)
    vb, vt = val_losses(data, base)[-1], val_losses(data, t295.NEW[spec["twin"]]["base"])[-1]
    print(f"T307_VAL_CHECK {arm} base={vb:.6f} twin={vt:.6f} ratio={vb / vt:.4f} stop_above={1 + VAL_STOP}", flush=True)
    if vb > vt * (1 + VAL_STOP):
        raise RuntimeError(f"T307_VAL_STOP {arm}: the base's validation loss is more than {VAL_STOP:.0%} above its DK "
                           f"twin's; stop before the finish, the other arm and the games (report section 4)")
    print(f"T307_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T307_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    export(repo, data, logs, py, env, arm, fin)
    print(f"T307_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- the speed ratio (report section 3.2), once
def net_of(seed, who):
    """The finished net of a speed combo: DK's (Task 295's export) or this task's arm of the seed."""
    return t295.NEW[f"DK_{seed}"]["fin"] if who == "DK" else NEW[f"{who}_{seed}"]["fin"]


def speed_ratios(nps):
    """nps: {seed: {combo: [nps of round 0..R-1]}}. For each ratio: per seed the median over rounds of the
    per-round ratio, then the mean of the seeds. Returns {key: dict(seeds=..., r=...)}."""
    import statistics as st
    out = {}
    for key, (num, den) in RATIOS.items():
        per = {s: st.median([a / b for a, b in zip(nps[s][num], nps[s][den], strict=True)]) for s in sorted(nps)}
        r = math.fsum(per.values()) / len(per)
        # the nodes come from the unrounded r (code r1 high: a rounded r moved 0.8054997 to 80,600 nodes)
        out[key] = dict(seeds={s: round(v, 6) for s, v in per.items()}, r=round(r, 6), r_exact=r.hex())
    return out


def POSITIONS_24(data):
    """The 24 probe positions in order (the file Dell reads, kept here: work/net_shape/same_search/positions_24.txt)."""
    return [x.strip() for x in (data / "work/net_shape/same_search/positions_24.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")]


PROBE_OPTIONS = {"Threads": "1", "USI_Hash": "256", "USI_OwnBook": "false", "BookFile": "no_book", "FV_SCALE": "16",
                 "PvInterval": "0"}   # usi_probe.py --threads 1 --hash 256 --preset probe --opt PvInterval=0


def probe_problem(rows, engine_sha, nn_sha, n=24, positions=None):
    """usi_probe.py's JSONL of one speed run is of the registered engine and net, n positions at SPEED_NODES with 1
    thread and the probe preset, every position present, the engine ended with rc 0 (code r1 mid 3). None if fine."""
    if len(rows) != n + 2 or rows[0].get("kind") != "header" or rows[-1].get("kind") != "footer":
        return f"{len(rows)} lines, not header + {n} + footer"
    h, f = rows[0], rows[-1]
    want = dict(engine_sha256=engine_sha, nn_sha256=nn_sha, nodes=SPEED_NODES, n_positions=n, preset="probe")
    bad = [k for k, v in want.items() if h.get(k) != v]
    if h.get("options") != PROBE_OPTIONS or str(h.get("affinity_mask")) != "4":
        bad.append(f"options / affinity {h.get('options')} {h.get('affinity_mask')}")
    pos = rows[1:-1]
    if [(r.get("kind"), r.get("rep"), r.get("idx")) for r in pos] != [("pos", 0, i) for i in range(n)]:
        bad.append("position lines are not rep 0, idx 0..n-1 in order")
    if any(not r.get("position") or not r.get("bestmove") or int(r.get("nodes", 0)) < SPEED_NODES for r in pos):
        bad.append("a position line without position / bestmove / the nodes")
    if positions is not None and [r.get("position") for r in pos] != positions:
        bad.append("the positions are not the registered 24 in order")   # code r3 mid 1
    if f.get("engine_rc") != 0 or not f.get("nps_engine"):
        bad.append(f"engine_rc {f.get('engine_rc')}")
    if any(r.get("kind") == "header" or r.get("kind") == "footer" for r in rows[1:-1]):
        bad.append("extra header or footer")
    return ", ".join(bad) or None


def speed_order(r):
    """Round r's order of the combos: COMBOS on even rounds, reversed on odd ones (stats r1 low 5: with a rotation
    the two sides of a ratio were not placed alike; with an even number of rounds every combo's mean place is 3)."""
    return list(COMBOS) if r % 2 == 0 else list(reversed(COMBOS))


def nodes_of(r):
    """round(100,000 x r / 100) x 100 (Python's round: half to even), at least 100."""
    return max(100, int(round(NODES * r / 100)) * 100)


def dell(cmd, capture=True):
    if not DELL or not DELL_W:
        stop("T307_DELL set BINBO_LAPTOP_HOST to the ssh alias of the laptop and BINBO_LAPTOP_DIR to the Windows path of "
             "binbo-engine on it")
    r = subprocess.run(["ssh", DELL, cmd], capture_output=capture, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"T307_DELL rc={r.returncode}: {cmd[:80]} {r.stderr[-300:] if capture else ''}")
    return r.stdout


def speed(repo, data):
    """Dell, 1 thread, --affinity-mask 4, positions_24 x 1,000,000 nodes, SPEED_ROUNDS rounds with the four combos in
    the order and its reverse alternately (speed_order), for each seed; the engines' and nets' sha256 checked on Dell
    first; every record checked (probe_problem); the rewritten and unmodified builds search the same with each net
    (SAME_SEARCH, compare_probe on every round's files). Written once. It does not wait for Task 305.""" 
    import statistics as st
    check_code(repo, data)
    out = data / SPEED
    if out.exists():
        print(f"T307_SPEED_ALREADY {out}", flush=True)
        return
    for arm in NEW:
        if not exported_ok(data, NEW[arm]["fin"]):
            stop(f"T307_WAIT_TRAINING {NEW[arm]['fin']} is not exported yet")
    start = json.loads((data / START).read_text(encoding="utf-8"))
    win = start["engines"]["windows"]
    py = DELL_PY
    if not py:
        stop("T307_DELL set BINBO_LAPTOP_PY to the Windows path of the laptop's python.exe")
    shas = {}
    for k, (exe, _) in WIN.items():
        got = dell(f'"{py}" -c "import hashlib;print(hashlib.sha256(open(r\'{DELL_W}\\net_shape\\{exe}\',\'rb\').read()).hexdigest())"').strip()
        if got != win[k]:
            stop(f"Dell's {exe} is {got[:12]}, the recorded build is {win[k][:12]}")
        shas[k] = got
    nets = {}
    for s in SEEDS:
        for who in ("DK", *KINDS):
            name = net_of(s, who)
            want = t295_export_sha(data, name) if who == "DK" else json.loads((data / EXPORTS).read_text())[name]
            if sha256(data / "eval_dirs" / name / "nn.bin") != want:
                stop(f"eval_dirs/{name}/nn.bin is not its export")
            dell(f"if not exist {DELL_W}\\eval\\t307_{name} mkdir {DELL_W}\\eval\\t307_{name}")
            subprocess.run(["scp", "-q", str(data / "eval_dirs" / name / "nn.bin"),
                            f"{DELL}:binbo-engine/eval/t307_{name}/nn.bin"], check=True)
            got = dell(f'"{py}" -c "import hashlib;print(hashlib.sha256(open(r\'{DELL_W}\\eval\\t307_{name}\\nn.bin\',\'rb\').read()).hexdigest())"').strip()
            if got != want:
                stop(f"Dell's copy of {name} is {got[:12]}, not {want[:12]}")
            nets[name] = want
    local = data / WORK / "speed"
    local.mkdir(parents=True, exist_ok=True)
    nps = {s: {c: [] for c, _, _ in COMBOS} for s in SEEDS}
    pos_sha = set()
    for s in SEEDS:
        for r in range(SPEED_ROUNDS):
            for combo, eng, who in speed_order(r):
                tag = f"t307_{s}_{r}_{combo}"
                line = dell(f'"{py}" {DELL_W}\\usi_probe.py --engine {DELL_W}\\net_shape\\{WIN[eng][0]} '
                            f"--eval-dir {DELL_W}\\eval\\t307_{net_of(s, who)} --positions {DELL_W}\\probe\\positions_24.txt "
                            f"--nodes {SPEED_NODES} --threads 1 --hash 256 --affinity-mask 4 --preset probe "
                            f"--opt PvInterval=0 --out {DELL_W}\\out\\{tag}.jsonl --tag {tag}").strip().splitlines()[-1]
                if "rc=0" not in line:
                    raise RuntimeError(f"T307_SPEED probe failed: {line}")
                subprocess.run(["scp", "-q", f"{DELL}:binbo-engine/out/{tag}.jsonl", str(local / f"{tag}.jsonl")], check=True)
                rows = [json.loads(x) for x in (local / f"{tag}.jsonl").read_text().splitlines() if x.strip()]
                why = probe_problem(rows, shas[eng], nets[net_of(s, who)], positions=POSITIONS_24(data))
                if why:
                    stop(f"T307_SPEED_RECORD {tag}: {why}")
                pos_sha.add(rows[0]["positions_sha256"])
                nps[s][combo].append(int(rows[-1]["nps_engine"]))
                print(f"T307_SPEED_RUN {tag} nps={rows[-1]['nps_engine']}", flush=True)
    # the plain and the rewritten builds search the same (every round's pair of files)
    for s in SEEDS:
        for r in range(SPEED_ROUNDS):
            for a, b in SAME_SEARCH:
                fa, fb = (local / f"t307_{s}_{r}_{c}.jsonl" for c in (a, b))
                res = subprocess.run([sys.executable, str(repo / "tools/yaneuraou_win/compare_probe.py"), str(fa), str(fb),
                                      "--table", str(local / f"same_{s}_{r}_{a}_{b}.tsv")], capture_output=True, text=True)
                if "COMPARE_OK" not in (res.stdout.strip().splitlines() or [""])[-1]:
                    stop(f"T307_SPEED_NOT_SAME {s} round {r}: {a} and {b} do not search the same")
    if pos_sha != {sha256(data / "work/net_shape/same_search/positions_24.txt")}:
        stop(f"T307_SPEED_RECORD the runs did not read the registered positions file: {sorted(pos_sha)}")
    ratios = speed_ratios(nps)
    rec = dict(at=time.strftime("%F %T"), rounds=SPEED_ROUNDS, nodes=SPEED_NODES, engines=shas, nets=nets, nps=nps,
               ratios=ratios, play_nodes={k: nodes_of(float.fromhex(v["r_exact"])) for k, v in ratios.items() if k in KINDS},
               spread={s: {c: [min(v), round(st.median(v)), max(v)] for c, v in nps[s].items()} for s in SEEDS})
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, out)
    os.unlink(tmp)
    print(f"T307_SPEED_DONE play_nodes={rec['play_nodes']} r={ {k: v['r'] for k, v in ratios.items()} }", flush=True)


def t295_export_sha(data, name):
    p = data / t295.WORK / "exports.json"
    return json.loads(p.read_text(encoding="utf-8"))[name]


def play_nodes(data):
    p = data / SPEED
    if not p.exists():
        stop("T307_WAIT_SPEED work/task307/speed.json is not written yet (run `speed` after the two exports)")
    return json.loads(p.read_text(encoding="utf-8"))["play_nodes"]


# ---------------------------------------------------------------- games
def role_spec(role, data):
    """(arm, engine relative path, nodes, the name tag in the TSVs) of a game role."""
    arm = EQN.get(role, role)
    kind = NEW[arm]["kind"]
    nodes = NODES if role in EQN else play_nodes(data)[kind]
    tag = f"{NEW[arm]['fin']}-{'eqn' if role in EQN else 'eqt'}{nodes}"
    return arm, f"{ENGINE_DIR}/{LINUX[kind][0]}", nodes, tag


def chunks_of(role):
    """The reference arm's 48 commands (t272.ref_chunks: Task 295's DK frame) with the engine, the eval, the
    candidate's nodes and the file name changed. Checked: nothing else differs, and the reference plays NODES."""
    import t257_guarded512 as t257
    import t269_progress as t269
    _repo, data, *_ = std_frame.paths()
    arm, engine, nodes, tag = role_spec(role, data)
    out = []
    for c, t in t272.ref_chunks():
        a = [str(x) for x in c]
        if (a[a.index("--a-bin") + 1], a[a.index("--a-eval") + 1], a[a.index("--a-nodes") + 1]) != (
                str(data / t257.ENGINE), str(data / "eval_dirs" / t272.REF), str(NODES)) or a.count("--a-nodes") != 1:
            stop(f"{t.name} is not the reference arm on the wide AVX2 build at {NODES} nodes")
        b = list(a)
        b[a.index("--a-bin") + 1] = str(data / engine)
        b[a.index("--a-eval") + 1] = str(data / "eval_dirs" / NEW[arm]["fin"])
        b[a.index("--a-nodes") + 1] = str(nodes)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(a) != len(b) or any(a[i - 1] not in ("--a-bin", "--a-eval", "--a-nodes") for i in diff):
            stop(f"{t.name}: more than the engine, the eval and the nodes changed")
        out.append((b, t.with_name(PREFIX + t269.ref_name(t).replace(t272.REF, tag))))
    if len({t.name for _, t in out}) != t272.N_CHUNKS or not all(tag in t.name for _, t in out):
        stop(f"{role}: not {t272.N_CHUNKS} distinct t307_ files")
    return out


NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_",
              "task294_", "task299_", "task302_", "task305_", "task306_", "task307_")   # task299_ as Task 299's no_job_left; Task 302's ladder and
                                                                # frame jobs end with DONE_<nonce> (code r1 mid 2); this task's are task307_


def job_left_sh(root):
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(role):
    """The role's 48 chunks on the Xeon with Task 250's lock and remote-run code (as t269.xeon: the shape's engine is
    copied to the same relative path and must answer readyok with the arm's net and no hash warning first)."""
    import signal
    import t106_filter as t106
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    arm, engine, nodes, tag = role_spec(role, data)
    fin = NEW[arm]["fin"]
    mine = chunks_of(role)
    if any(not t106.complete(t) for _, t in t272.ref_chunks()):
        stop("the reference arm's chunks are not all there")
    if not exported_ok(data, fin):
        stop(f"eval_dirs/{fin}/nn.bin is not the exported file")
    job = f"task307_{role}_{tag}"
    if all(t106.complete(t) for _, t in mine):
        print(f"T307_ROLE_ALREADY_DONE {job}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    left = xeon_frame.remote_option_files(mine)
    if left:
        stop(f"T307_OPTION_FILES on the Xeon: {left}")
    R = xeon_frame.REMOTE
    for rel in (engine, f"eval_dirs/{fin}"):
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./{rel}", f"{xeon_frame.HOST}:{R}/"], check=True)
    want = json.loads((data / START).read_text(encoding="utf-8"))["engines"]["linux"][engine]
    r = xeon_frame.ssh(f"sha256sum {R}/{engine} {R}/eval_dirs/{fin}/nn.bin | cut -c1-64; echo ===; "
                       f"printf 'usi\\nsetoption name EvalDir value {R}/eval_dirs/{fin}\\nsetoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\n"
                       f"isready\\nquit\\n' | timeout 120 {R}/{engine} 2>&1; echo \"=== rc=$?\"",
                       check=False, capture=True)
    why = ready_problem(r.returncode, r.stdout, [want, sha256(data / "eval_dirs" / fin / "nn.bin")])
    print(f"T307_XEON_READY {job} {'ok' if why is None else why}", flush=True)
    if why:
        stop(f"the engine or the net on the Xeon is not as here, or not one clean readyok: {why}")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        stop(f"T307_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, job)
    g.t250.remote_run(xeon_frame, fin, mine, PARALLEL, job)
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        stop(f"T307_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T307_ROLE_DONE {job}", flush=True)


def ready_problem(ssh_rc, out, want_shas):
    """The Xeon's check: ssh ended with 0, the two sha256 lines are the wanted ones, the engine's reply has exactly
    one line that is exactly "readyok", no line with mismatch / error / warning / failed, and the engine's exit code
    is 0 (code r1 mid 4, r2 mid 3). None if fine."""
    if ssh_rc != 0:
        return f"ssh rc={ssh_rc}"
    parts = out.split("===")
    if len(parts) != 3:
        return "the reply is not sha / engine / rc"
    if parts[0].split() != want_shas:
        return f"sha256 {parts[0].split()}"
    lines = [x.strip() for x in parts[1].splitlines()]
    if sum(x == "readyok" for x in lines) != 1:
        return f"{sum(x == 'readyok' for x in lines)} readyok lines"
    import re
    if any(re.search(r"mismatch|error|warning|failed", x, re.I) for x in lines):
        return "a warning line from the engine"
    if parts[2].strip() != "rc=0":
        return f"engine {parts[2].strip()}"
    return None


SEALED_PREFIXES = "work/monitor/sealed_prefixes.txt"   # the monitor page hides TSVs with these prefixes (code r3 high)


def sealed_ok(data):
    """The monitor page must hide t307_ TSVs while they are written (it would show their score as they arrive)."""
    try:
        lines = (data / SEALED_PREFIXES).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    if PREFIX not in [x.strip() for x in lines if not x.startswith("#")]:
        stop(f"T307_NOT_SEALED add {PREFIX} to {SEALED_PREFIXES} before any game")


def games(role):
    repo, data, *_ = std_frame.paths()
    check_code(repo, data)
    sealed_ok(data)
    ok, why = t305_hm_ok(data)
    if not ok:
        stop(f"T307_WAIT_T305 {why}")
    play_nodes(data)
    xeon(role)
    print(f"T307_GAMES_DONE {role}", flush=True)


# ---------------------------------------------------------------- the reading (report section 3.3)
def _side(p, b, names):
    import numpy as np
    return math.fsum(float(p[k]) for k in names) / len(names), np.mean([b[k] for k in names], axis=0)


def _diff(x, y):
    import numpy as np
    v, vb = x[0] - y[0], x[1] - y[1]
    lo, hi = (round(float(np.percentile(vb, c)), 2) for c in (2.5, 97.5))
    return dict(v=round(v, 2), lo=lo, hi=hi), v


def word_s(d):
    """Report section 3.3: d <= -30 SUSPECT; -30 < d <= -10 SMALL_OR_BUILD; d > -10 OK. A value within EPS_ELO of a
    line is on it. The validation loss does not enter (stats r2 high A: it does not tell a build error from size)."""
    if d <= SUSPECT_LINE + EPS_ELO:
        return "SFNN_BUILD_SUSPECT"
    if d <= SMALL_LINE + EPS_ELO:
        return "SFNN_SMALL_OR_BUILD"
    return "SFNN_BUILD_OK"


def val_ratios(val):
    """Description: each S base's last validation loss over its DK twin's."""
    return {s: dict(S=val[f"S_{s}"][-1], DK=val[f"DK_{s}"][-1], ratio=val[f"S_{s}"][-1] / val[f"DK_{s}"][-1]) for s in SEEDS}


def verdict(kind, p, b):
    """One verdict on its four arms at EQUAL NODES (the kind's two equal-node roles <kind>n_s1, _s2 at 100,000 nodes
    and DK's two), on their own common pairs (stats r1 high 1, 2: at this depth the equal-time difference is mostly
    the speed loss, A03; decided 11/29)."""
    roles = [f"{kind}n_{s}" for s in SEEDS]
    want = sorted(roles + list(CTRL))
    if sorted(p) != want:
        stop(f"the {kind} verdict is read on {want} only, not {sorted(p)}")
    side = {kind: _side(p, b, roles), "DK": _side(p, b, list(CTRL))}
    d, dv = _diff(side[kind], side["DK"])
    return dict(word=word_s(dv), d=d, means={k: round(v[0], 2) for k, v in side.items()},
                per_seed={s: round(float(p[f"{kind}n_{s}"]) - float(p[f"DK_{s}"]), 2) for s in SEEDS},
                elo={k: round(float(v), 2) for k, v in p.items()})


def description(p, b, ratios):
    """All six roles (S, Sn and DK, two seeds each) on their own common pairs (no verdict): the equal-node and the equal-time differences to DK, the
    equal-time difference predicted from the equal-node one and the main speed ratio (d_n + 201 x log2 r), and the
    gap measured - predicted (CONVERSION_OFF beyond CONVERSION_TOL; report section 3.4). ratios: speed.json's."""
    if sorted(p) != sorted([*ROLES, *CTRL]):
        stop(f"the description is of the six roles, not {sorted(p)}")
    side = {r[:-3]: _side(p, b, [f"{r[:-3]}_{s}" for s in SEEDS]) for r in ROLES if r.endswith("_s1")}
    side["DK"] = _side(p, b, list(CTRL))
    vs = {k: _diff(side[k], side["DK"]) for k in side if k != "DK"}
    conv = {}
    for kind in KINDS:
        loss = ELO_PER_DOUBLING * math.log2(float.fromhex(ratios[kind]["r_exact"]))   # unrounded (code r2 high)
        pred = vs[f"{kind}n"][1] + loss
        gap = vs[kind][1] - pred
        conv[kind] = dict(r=ratios[kind]["r"], speed_loss=round(loss, 2), predicted=round(pred, 2),
                          measured=round(vs[kind][1], 2), gap=round(gap, 2),
                          word="CONVERSION_OFF" if abs(gap) > CONVERSION_TOL else "CONVERSION_OK")
    return dict(**{f"{k}_vs_DK": v[0] for k, v in vs.items()}, equal_time=conv,
                means={k: round(v[0], 2) for k, v in side.items()}, elo={k: round(float(v), 2) for k, v in p.items()})


def announce(res):
    return f"T307_RESULT written to {RESULT} pairs={res['pairs']}"


def load_scores(roles):
    """The pair scores of the roles (this task's and DK's), on the pairs every one of them has."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: (t295.chunks_of(r) if r in CTRL else chunks_of(r)) for r in roles}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(arms) * t272.N_CHUNKS:
        stop(f"the roles' files are not {len(arms)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        stop(f"T307_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        stop(f"pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        if data_changed(data):
            stop(f"data files are not the start's: {data_changed(data)}")
        for arm in NEW:
            check_base(data, arm)
            check_finish(data, arm)
        for arm in CTRL:
            t295.check_base(data, arm)
            t295.check_finish(data, arm)
        spd = json.loads((data / SPEED).read_text(encoding="utf-8"))
        val = {a: val_losses(data, NEW[a]["base"]) for a in NEW} | {a: val_losses(data, t295.NEW[a]["base"]) for a in CTRL}
        verdict_sc = {kind: load_scores([*[f"{kind}n_{s}" for s in SEEDS], *CTRL]) for kind in KINDS}
        desc_sc = load_scores([*ROLES, *CTRL])
        ok, why = t305_hm_ok(data)                         # the games needed the mark; so does the reading
        if not ok:
            stop(f"T307_WAIT_T305 {why}")
        t305r = json.loads((logs / T305_RESULT).read_text(encoding="utf-8"))
        res = result_from(verdict_sc, desc_sc, spd, val, start, t305r, t257.g.t244.arm_boot)
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def result_from(verdict_sc, desc_sc, spd, val, start, t305r, arm_boot):
    """The results file's content from the scores (verdict_sc: {kind: (pair scores, m)} on the verdict's four arms;
    desc_sc: the six roles'), speed.json, the bases' validation losses, Task 305's results and the bootstrap. Pure,
    so the selftest runs it on made-up scores (stats r1 high 1)."""
    import numpy as np
    read, pairs = {}, {}
    for kind, (sc, m) in verdict_sc.items():
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        read[kind] = verdict(kind, *arm_boot(sc, idx))
        pairs[kind] = m
    sc, m = desc_sc
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    desc = description(*arm_boot(sc, idx), spd["ratios"])
    hm = t305r.get("read", {}).get("HM", {}).get("d", {}).get("v")
    desc["S_minus_HM"] = None if hm is None else round(read["S"]["d"]["v"] - hm, 2)   # stats r1 high 2 (description)
    return dict(task=TAG, verdict={k: v["word"] for k, v in read.items()}, read=read, pairs=pairs,
                dropped={k: t272.N_PAIRS - v for k, v in pairs.items()}, desc_pairs=m, desc=desc,
                speed=dict(ratios=spd["ratios"], play_nodes=spd["play_nodes"]), val=val, val_ratio=val_ratios(val),
                lines=dict(suspect=SUSPECT_LINE, small=SMALL_LINE), boot=BOOT,
                boot_seed=BOOT_SEED, start_head=start, t305_verdict=t305r.get("verdict"), at=time.strftime("%F %T"),
                note="THE VERDICT IS AT EQUAL NODES (100,000 both sides): d = mean(Sn's two seeds) - mean(DK's two), on "
                     "the four arms' common pairs. d <= -30 SFNN_BUILD_SUSPECT (stop and look for a porting error); "
                     "-30 < d <= -10: SFNN_SMALL_OR_BUILD (go to stage 4; a build error and the small width are not told apart "
                     "here, stage 4 tells them); d > -10 SFNN_BUILD_OK. The range is the games' only (one arm's training "
                     "SD is about 7.8; DK is the side Task 295 chose as the better, so d can read 0 to a few Elo low). "
                     "desc: the six roles on their own common pairs, the equal-time arms (S at round(100000 r / 100) x "
                     "100 nodes) against d_n + 201 log2 r (at r ~ 1.045, the rewritten builds' ratio, this cannot tell the value of a node doubling: "
                     "not carried to stage 4), and S_minus_HM = d_S - Task 305's d_HM (other pairs; a description).")


def t305_hm_ok(data):
    """The mark after Task 305's post-run check (T305_CHECKED: the check's commit, then the HM word) says
    HM_BUILD_OK. Task 305's results file is not read here (stats r2 mid B). The reason does not carry the word."""
    p = data / T305_CHECKED
    if not p.exists():
        return False, "Task 305's checked mark is not there yet"
    lines = p.read_text(encoding="utf-8").split()
    if len(lines) != 2 or len(lines[0]) < 7:
        return False, "Task 305's checked mark is not 'commit, word'"
    return lines[1] == "HM_BUILD_OK", "Task 305's checked mark is not HM_BUILD_OK"


def wait_t305(data):
    """t307_run.sh, before the games are queued: wait for the mark, at most T305_WAIT_H hours (an hourly line)."""
    t0 = time.time()
    while True:
        ok, why = t305_hm_ok(data)
        if ok:
            print(f"T307_T305_OK {time.strftime('%F %T')}", flush=True)
            return
        if (data / T305_CHECKED).exists():
            stop(f"T307_T305_STOP {why}: the games are not queued (report section 0)")
        if time.time() - t0 > T305_WAIT_H * 3600:
            stop(f"T307_WAIT_T305 no mark after {T305_WAIT_H} h; start t307_run.sh again after the mark")
        print(f"T307_WAITING_T305 {time.strftime('%F %T')}", flush=True)
        time.sleep(3600)


def enqueue(data, key):
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T307_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T307_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T307_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        stop(f"done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t307_sfnn512.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T307_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- self-tests
def selftest_quick():
    import inspect
    import numpy as np
    # the verdict on made-up numbers
    def flat(p):
        return verdict("S", p, {k: np.full(200, v) for k, v in p.items()})
    dk = {"DK_s1": 280.0, "DK_s2": 284.0}
    r = flat({**dk, "Sn_s1": 272.0, "Sn_s2": 272.0})                            # d = -10: the middle band
    assert (r["word"], r["d"]["v"], r["per_seed"]) == ("SFNN_SMALL_OR_BUILD", -10.0, dict(s1=-8.0, s2=-12.0)), r
    assert flat({**dk, "Sn_s1": 272.0, "Sn_s2": 272.0 + 0.0003})["word"] == "SFNN_BUILD_OK"     # -9.99985
    assert flat({**dk, "Sn_s1": 272.0 + 1e-13, "Sn_s2": 272.0})["word"] == "SFNN_SMALL_OR_BUILD"
    assert flat({**dk, "Sn_s1": 252.0, "Sn_s2": 252.0})["word"] == "SFNN_BUILD_SUSPECT"         # d = -30: on the line
    assert flat({**dk, "Sn_s1": 252.0, "Sn_s2": 252.0 + 0.0003})["word"] == "SFNN_SMALL_OR_BUILD"   # -29.99985
    assert flat({**dk, "Sn_s1": 380.0, "Sn_s2": 380.0})["word"] == "SFNN_BUILD_OK"           # no upper verdict
    assert flat({**dk, "Sn_s1": 330.0, "Sn_s2": 240.0})["word"] == "SFNN_BUILD_OK"           # the mean decides (+3)
    vr = val_ratios({"S_s1": [0.02, 0.0174], "S_s2": [0.0175], "DK_s1": [0.0171], "DK_s2": [0.0171]})
    assert abs(vr["s1"]["ratio"] - 0.0174 / 0.0171) < 1e-12 and vr["s2"]["S"] == 0.0175
    # the mark after Task 305's post-run check
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d0 = Path(td)
        assert t305_hm_ok(d0) == (False, "Task 305's checked mark is not there yet")
        (d0 / T305_CHECKED).parent.mkdir(parents=True)
        (d0 / T305_CHECKED).write_text("abc1234\nHM_BUILD_OK\n")
        assert t305_hm_ok(d0)[0]
        (d0 / T305_CHECKED).write_text("abc1234\nHM_BUILD_SUSPECT\n")
        ok, why = t305_hm_ok(d0)
        assert not ok and "SUSPECT" not in why                                # the word is not printed
        (d0 / T305_CHECKED).write_text("HM_BUILD_OK\n")
        assert not t305_hm_ok(d0)[0]
    # the whole result on made-up pair scores (stats r1 high 1: decide's body must run)
    def boot(sc, idx):
        return {k: float(v.mean()) for k, v in sc.items()}, {k: v[idx].mean(axis=1) for k, v in sc.items()}
    g = np.random.default_rng(3)
    mk = lambda mu: g.normal(mu, 0.3, 50)  # noqa: E731
    vsc = {"S": ({"Sn_s1": mk(0.5), "Sn_s2": mk(0.5), "DK_s1": mk(0.6), "DK_s2": mk(0.6)}, 50)}
    dsc = ({"Sn_s1": mk(0.5), "Sn_s2": mk(0.5), "S_s1": mk(0.45), "S_s2": mk(0.45), "DK_s1": mk(0.6), "DK_s2": mk(0.6)}, 50)
    spd = dict(ratios={"S": dict(r=0.955, r_exact=(0.955).hex(), seeds={})}, play_nodes={"S": 95500})
    val = {"S_s1": [0.0174], "S_s2": [0.0174], "DK_s1": [0.0171], "DK_s2": [0.0171]}
    res = result_from(vsc, dsc, spd, val, "abc", {"verdict": {"HM": "HM_BUILD_OK"}, "read": {"HM": {"d": {"v": 3.0}}}}, boot)
    assert res["verdict"]["S"] in ("SFNN_BUILD_OK", "SFNN_SMALL_OR_BUILD", "SFNN_BUILD_SUSPECT") and "val_ratio" in res
    assert res["desc"]["S_minus_HM"] == round(res["read"]["S"]["d"]["v"] - 3.0, 2) and res["t305_verdict"] == {"HM": "HM_BUILD_OK"}
    assert json.dumps(res) and res["lines"] == dict(suspect=-30.0, small=-10.0)
    assert result_from(vsc, dsc, spd, val, "abc", {}, boot)["desc"]["S_minus_HM"] is None
    # the run script trains ORDER and queues ROLES, in order (stats r1 mid 6), and waits for the mark before them
    import re as _re
    sh = (Path(__file__).resolve().parent / "t307_run.sh").read_text()
    assert _re.search(r"for arm in (.*); do", sh).group(1).split() == ORDER
    assert _re.search(r"for role in (\S+(?: \S+)*); do", sh).group(1).split() == ROLES
    assert sh.index("wait-t305") < sh.index("for role in") and sh.index("$R speed") < sh.index("wait-t305")
    for bad in ({**dk, "Sn_s1": 1.0}, {**dk, "Sn_s1": 1.0, "Sn_s2": 1.0, "S_s1": 1.0}, {**dk, "S_s1": 1.0, "S_s2": 1.0}):
        try:                                                                     # the equal-time roles never decide
            flat(bad)
            raise AssertionError("verdict read other arms")
        except SystemExit as e:
            assert "T307" in str(e)
    rng = np.random.default_rng(1)
    p = {**dk, "Sn_s1": 270.0, "Sn_s2": 276.0}
    b = {k: v + rng.normal(0, 3, 500) for k, v in p.items()}
    r = verdict("S", p, b)
    want = np.percentile((b["Sn_s1"] + b["Sn_s2"]) / 2 - (b["DK_s1"] + b["DK_s2"]) / 2, [2.5, 97.5])
    assert abs(r["d"]["lo"] - want[0]) < 0.006 and abs(r["d"]["hi"] - want[1]) < 0.006
    # the description: equal nodes +5; equal time as the conversion predicts; then 20 off
    rat = {"S": dict(r=0.955, r_exact=(0.955).hex())}
    q = {**dk, "Sn_s1": 287.0, "Sn_s2": 287.0, "S_s1": 287.0 + 201 * math.log2(0.955), "S_s2": 287.0 + 201 * math.log2(0.955)}
    d = description(q, {k: np.full(10, v) for k, v in q.items()}, rat)
    assert sorted(d) == ["S_vs_DK", "Sn_vs_DK", "elo", "equal_time", "means"], sorted(d)
    assert d["Sn_vs_DK"]["v"] == 5.0
    e = d["equal_time"]["S"]
    assert e["word"] == "CONVERSION_OK" and abs(e["gap"]) < 0.01 and e["speed_loss"] == round(201 * math.log2(0.955), 2)
    q2 = {**q, "S_s1": q["S_s1"] + 15.0001, "S_s2": q["S_s2"] + 15.0001}
    assert description(q2, {k: np.full(10, v) for k, v in q2.items()}, rat)["equal_time"]["S"]["word"] == "CONVERSION_OFF"
    x = 668100 / 700004                                                          # the unrounded r is used
    rat2 = {"S": dict(r=round(x, 6), r_exact=x.hex())}
    q3 = {**q, "S_s1": 287.0 + 201 * math.log2(x) + 15.0001, "S_s2": 287.0 + 201 * math.log2(x) + 15.0001}
    assert description(q3, {k: np.full(10, v) for k, v in q3.items()}, rat2)["equal_time"]["S"]["word"] == "CONVERSION_OFF"
    assert ROLES[:2] == ["Sn_s1", "Sn_s2"]                                       # the verdict's games first
    assert "task305_" in NONCE_JOBS and "task307_" in NONCE_JOBS               # code r1 mid 3
    assert PARALLEL == 19 and "PARALLEL" not in inspect.getsource(chunks_of) + inspect.getsource(role_spec)
    assert "remote_run(xeon_frame, fin, mine, PARALLEL, job)" in inspect.getsource(xeon)
    # the speed ratio and the nodes
    nps = {s: {"DK_plain": [740000] * 6, "S_plain": [705000] * 6, "DK_e": [897000] * 6, "S_e": [937000] * 6} for s in SEEDS}
    nps["s1"]["S_e"] = [937000, 938000, 936000, 937500, 1, 937200]              # one bad round: the median ignores it
    sr = speed_ratios(nps)
    assert sorted(sr) == ["S", "Sn"] and sr["S"]["seeds"]["s2"] == round(937000 / 897000, 6), sr
    assert sr["Sn"]["seeds"]["s1"] == round(705000 / 740000, 6)
    assert nodes_of(1.045) == 104500 and nodes_of(float.fromhex(sr["S"]["r_exact"])) == nodes_of(
        (st_median([v / 897000 for v in nps["s1"]["S_e"]]) + 937000 / 897000) / 2)
    places = {c: [] for c, _, _ in COMBOS}
    for r in range(SPEED_ROUNDS):
        for i, (c, _, _) in enumerate(speed_order(r)):
            places[c].append(i)
    assert SPEED_ROUNDS % 2 == 0 and len({sum(v) for v in places.values()}) == 1, places
    assert RATIOS == {"S": ("S_e", "DK_e"), "Sn": ("S_plain", "DK_plain")}
    assert SAME_SEARCH == [("DK_plain", "DK_e"), ("S_plain", "S_e")]
    assert {c for c, _, _ in COMBOS} == {"DK_plain", "DK_e", "S_plain", "S_e"} and sorted(WIN) == ["e512", "esf512", "hp512", "sf512"]
    # names
    assert sorted(NEW) == sorted(ORDER) == ["S_s1", "S_s2"] and all(NEW[a]["twin"] in CTRL for a in NEW)
    names = [v[k] for v in NEW.values() for k in ("base", "fin")]
    assert len(set(names)) == 4 and all(n.startswith("task307_") for n in names)
    assert sorted(EQN.values()) == sorted(NEW) and sorted(ROLES) == sorted([*NEW, *EQN])
    assert [JOBS[r][0] for r in ROLES] == [f"{500 + i}_t307_{r}.sh" for i, r in enumerate(ROLES)]
    assert JOBS["decide"] == ("504_t307_decide.sh", ("decide",)) and len(JOBS) == 5
    # the code against Task 290's start
    first = {**{f"trainer/t{i}.py": "x" for i in range(40)}, "src/a.rs": "y", "trainer/nnue.py": "1",
             "experiments/alphazero/std_frame.py": "1"}
    mine = {**first, "trainer/nnue.py": "2", "trainer/sfnn.py": "n", "experiments/alphazero/std_frame.py": "9"}
    assert first_problem(mine, first) is None
    assert "t3.py" in first_problem({**mine, "trainer/t3.py": "z"}, first)
    assert "other.py" in first_problem({**mine, "trainer/other.py": "z"}, first)
    # the identity check on made-up records: both keys, nothing else
    twin = dict(run_identity=dict(seed=1, out="a", feature_dim=512, lr=6e-5, chunks=[1]), batch_size=1024, lr=6e-5,
                n_train=10, updates=5, planned_updates=5, epochs=3, chunks=[1], history=[1, 2, 3])
    sf = {**twin, "run_identity": {**twin["run_identity"], "out": "b", "halfka_hm": True, "sfnn": True}}
    assert identity_problem(sf, twin, "S_s1") == []
    assert identity_problem({**sf, "run_identity": {**sf["run_identity"], "lr": 1.0}}, twin, "S_s1") == ["lr"]
    assert identity_problem({**sf, "run_identity": {k: v for k, v in sf["run_identity"].items() if k != "sfnn"}}, twin, "S_s1")
    assert identity_problem({**sf, "run_identity": {**sf["run_identity"], "feature_dim": 1024}}, twin, "S_s1") == ["feature_dim"]
    assert identity_problem({**sf, "updates": 4}, twin, "S_s1") == ["top updates"]
    print("T307_SELFTEST_QUICK ok")


def st_median(v):
    import statistics
    return statistics.median(v)


def selftest(data, repo):
    selftest_quick()
    # the arguments: DK's own + the kind's flags, nothing else
    for arm, spec in NEW.items():
        dk_b = [str(x) for x in t295.base_args(data, spec["twin"])]
        dk_f = [str(x) for x in t295.fin_args(data, spec["twin"])]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        n = len(EXTRA_ARGS[spec["kind"]])
        assert a[:-n] == dk_b and a[-n:] == EXTRA_ARGS[spec["kind"]], arm
        assert f[-n:] == EXTRA_ARGS[spec["kind"]] and len(f) == len(dk_f) + n
        assert [(x, y) for x, y in zip(f[:-n], dk_f) if x != y] == [(str(data / "models" / spec["base"] / "nnue_final.pt"),
                                                                    dk_f[dk_f.index("--init-weights") + 1])], arm
        assert "--fused-ft" in a and "--fused-ft" in f and a[a.index("--seed") + 1] == str(SEEDS[spec["seed"]])
        assert dk_b[len(dk_b) - 1 - dk_b[::-1].index("--feature-dim") + 1] == "512"   # DK's last --feature-dim is 512 too
    # the trainer would record DK's identity + the kind's keys: parse the commands with the trainer's own parser
    ident = would_be_identity(repo, data)
    for arm, spec in NEW.items():
        keys = IDENTITY[spec["kind"]]
        twin = t258.history(data, t295.NEW[spec["twin"]]["base"])["run_identity"]
        mine = ident[arm]
        post = {"async_loss", "fused_adam", "sparse_ft", "lr_warmup_updates", "psv_threads"}
        diff = sorted(k for k in set(mine) | set(twin) if k not in ("out", "chunks", "decoder_stamp", "val_psv_stamp")
                      and k not in post and mine.get(k) != twin.get(k))
        assert diff == sorted(keys) and all(mine[k] == v for k, v in keys.items()), (arm, diff)
    # games: the reference frame, four roles of 48 distinct files
    for role in EQN:
        cl = chunks_of(role)
        assert len(cl) == t272.N_CHUNKS and all(t.name.startswith(PREFIX) for _, t in cl)
    real = globals()["play_nodes"]
    globals()["play_nodes"] = lambda _data: {"S": nodes_of(0.955)}
    try:
        seen = {}
        for role in ROLES:
            cl = chunks_of(role)
            got = {c[c.index("--a-nodes") + 1] for c, _ in cl}
            eng = {c[c.index("--a-bin") + 1] for c, _ in cl}
            assert len(got) == 1 and len(eng) == 1 and len(cl) == t272.N_CHUNKS, role
            seen[role] = (got.pop(), eng.pop())
        assert {r: n for r, (n, _) in seen.items()} == {**{f"S_{s}": "95500" for s in SEEDS}, **{r: str(NODES) for r in EQN}}, seen
        assert all(e == str(data / ENGINE_DIR / LINUX["S"][0]) for _, e in seen.values())
        names = [t.name for r in ROLES for _, t in chunks_of(r)]
        assert len(set(names)) == len(ROLES) * t272.N_CHUNKS
        t305_names = {t.name for r in t305.ROLES for _, t in t305_chunks(r)}
        assert not set(names) & t305_names
    finally:
        globals()["play_nodes"] = real
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    # the speed records of the 11/29 SFNN measurement pass the record check; others do not
    for tag, eng in (("hp512", "hp512"), ("sf512", "sf512")):
        rec = [json.loads(x) for x in (data / f"work/net_shape/speed/sfnn/ns_0_{tag}.jsonl").read_text().splitlines() if x.strip()]
        assert probe_problem(rec, WIN[eng][1], rec[0]["nn_sha256"], positions=POSITIONS_24(data)) is None, tag
        assert "engine_sha256" in probe_problem(rec, "0" * 64, rec[0]["nn_sha256"])
    # the Xeon's readiness check on this machine's SFNN 512 build and test net (the same command, run here)
    exe, ev = data / BUILD / LINUX["S"][0], data / "work/net_shape/nets/sfnn512"
    cmd = (f"sha256sum {exe} {ev}/nn.bin | cut -c1-64; echo ===; printf 'usi\\nsetoption name EvalDir value {ev}\\n"
           f"setoption name FV_SCALE value 16\\nsetoption name BookFile value no_book\\nisready\\nquit\\n' | timeout 120 taskset -c 12-15 {exe} 2>&1; echo \"=== rc=$?\"")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    shas = [LINUX["S"][1], sha256(ev / "nn.bin")]
    assert ready_problem(r.returncode, r.stdout, shas) is None, ready_problem(r.returncode, r.stdout, shas)
    lin, win = engine_shas(data)
    assert len(lin) == 1 and len(win) == 4 and all(len(s) == 64 for s in [*lin.values(), *win.values()])
    print("T307_SELFTEST ok")


def t305_chunks(role):
    """Task 305's file names of a role (with made-up equal-time nodes), to show none is shared with this task's."""
    real = t305.play_nodes
    t305.play_nodes = lambda _data: {"HM": 92900, "W": 80500}
    try:
        return t305.chunks_of(role)
    finally:
        t305.play_nodes = real


def would_be_identity(repo, data):
    """{arm: the run_identity the trainer would record for the base command}: the trainer's parser on the command,
    then the same pops as train_nnue.main (read from that function, checked by the comparison with DK's record)."""
    code = r'''
import json, sys
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import argparse
from trainer import train_nnue as t
got = {}
class Stop(Exception):
    pass
real = argparse.ArgumentParser.parse_args
def grab(self, *a, **k):
    ns = real(self, *a, **k)
    got.update(vars(ns))
    raise Stop()
for arm, argv in json.loads(sys.argv[2]).items():
    got.clear()
    with patch.object(argparse.ArgumentParser, "parse_args", grab), patch.object(sys, "argv", ["train_nnue", *argv]):
        try:
            t.main()
        except Stop:
            pass
    ident = dict(got)
    if not ident.get("lazy_ft_adam"):
        ident.pop("lazy_ft_adam", None)
    for k in ("resume", "checkpoint_minutes", "stop_file", "chunk_ahead", "checkpoint_on_timer", "lazy_ft_kernel"):
        ident.pop(k, None)
    print(json.dumps([arm, ident]))
'''
    argv = {arm: ["--out", f"/nonexistent/{arm}", *[str(x) for x in base_args(data, arm)]] for arm in NEW}
    r = subprocess.run([sys.executable, "-c", code, str(repo), json.dumps(argv)], capture_output=True, text=True,
                       cwd=repo, env=dict(os.environ, PYTHONPATH=str(repo)))
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    out = {}
    for line in r.stdout.splitlines():
        if line.startswith("["):
            arm, ident = json.loads(line)
            out[arm] = ident
    return out


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd == "train" and arg not in NEW) or (cmd == "games" and arg not in ROLES) or (cmd == "enqueue" and arg not in JOBS):
        raise SystemExit(__doc__)
    if cmd == "start":
        mark_start(repo, data)
        mark_data(data)
    elif cmd == "train":
        train(repo, data, logs, py, arg)
    elif cmd == "speed":
        speed(repo, data)
    elif cmd == "wait-t305":
        wait_t305(data)
    elif cmd == "trained":                 # the run script: 0 if every arm's finish is exported (no GPU needed)
        sys.exit(0 if all(exported_ok(data, NEW[a]["fin"]) for a in NEW) else 1)
    elif cmd == "enqueue":
        enqueue(data, arg)
    elif cmd == "games":
        games(arg)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest_quick() if arg == "--quick" else selftest(data, repo)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
