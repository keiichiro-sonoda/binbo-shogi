#!/usr/bin/env python3
"""Task 289: does keeping the input layer's Adam moments in scaled half precision (--ft-state-half, about 17% fewer
seconds per update) cost strength? (reports/task289_half_state.md)

    FU_s1, FU_s2   Task 277's small bases (chunks 0-15, three epochs) + finish on the fused path (trained and played)
    FU_s3, FU_s4   the same recipe with two new seeds (made here)
    HF_s1 .. s4    the same recipe and seeds, the base with --ft-state-half (made here)

Only the base uses --ft-state-half; every finish is the fused path's (the finish is about a minute). The frame is
Task 274 / 277's (2,400 opening pairs per arm, the same openings). The reading is in the report's section 3.

    python t289_half_state.py start           record the commit the run starts at (the run script, once)
    python t289_half_state.py train <arm>     the base, its finish and the exports (GPU)
    python t289_half_state.py early           after HF_s1 and HF_s2: exit 4 if their train-loss gap says stop
    python t289_half_state.py enqueue <arm>   one Xeon queue job: that arm's games
    python t289_half_state.py enqueue decide  the queue job of the reading
    python t289_half_state.py games <arm>     (queue job) the arm's 48 chunks on the Xeon
    python t289_half_state.py decide          (queue job) logs/task289_results.json, written once
    python t289_half_state.py selftest        names, arguments, the reading on made-up numbers (no GPU, no network)
    python t289_half_state.py selftest --quick   the parts that need no data directory (the push-time regression list)
"""

from __future__ import annotations

import contextlib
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
import t277_fused_check as t277  # noqa: E402
import t278_fused_second as t278  # noqa: E402
import t282_all_data as t282  # noqa: E402

TAG = "task289"
WORK = "work/task289"
PREFIX = "t289_"
HALF = "--ft-state-half"
SEEDS = {"s1": 20260622, "s2": 20272002, "s3": 20289003, "s4": 20289004}     # s1, s2 are Task 272's
OLD = {"FU_s1": dict(seed="s1", half=False, **{k: t277.NEW["FU_s1"][k] for k in ("base", "fin")}),
       "FU_s2": dict(seed="s2", half=False, **{k: t277.NEW["FU_s2"][k] for k in ("base", "fin")})}
NEW = {**{f"HF_{s}": dict(seed=s, half=True, base=f"{TAG}_base_e3-hf-{s}", fin=f"{TAG}_fin_e3-hf-{s}") for s in SEEDS},
       **{f"FU_{s}": dict(seed=s, half=False, base=f"{TAG}_base_e3-fx-{s}", fin=f"{TAG}_fin_e3-fx-{s}")
          for s in ("s3", "s4")}}
ALL = {**OLD, **NEW}
ORDER = ["HF_s1", "HF_s2", "HF_s3", "HF_s4", "FU_s3", "FU_s4"]               # the training order (run script)
CTRL_BASE, CTRL_FIN = OLD["FU_s1"]["base"], OLD["FU_s1"]["fin"]              # the recipe every new arm is checked against
CHUNKS = list(t272.CHUNKS)                                                   # 0 .. 15
GAME_LINE = -8.0             # report section 3: D = mean(HF) - mean(FU) below this -> HALF_NO
VAL_LINE = 1.0e-4            # ... the four seeds' mean of (HF - FU) final base validation loss above this -> HALF_NO
TRAIN_LINE = 3.0e-5          # ... the four seeds' mean of t278.train_gap(HF, FU) above this -> HALF_NO
EARLY_LINE = 6.0e-5          # report section 4: after HF_s1 and HF_s2, their mean train-loss gap above this -> stop, HALF_NO
FREE_GIB = 10.0
START = f"{WORK}/start_code.json"       # the commit the run started at and its watched files' sha256 (written once)
EXTRA = ("scripts/nnue_gate.sh", "scripts/env.sh", "docs/suisho5_chunks.tsv")   # the export's gate script and the
                                        # environment it reads again; the chunk table check_base reads (gpt-6.2-sol, 3rd round)
EPS_LOSS, EPS_ELO = 1e-12, 1e-9         # a value this close to a line is the line itself (floating-point sums of the
                                        # logs' decimals: 3.0e-5 came out as 3.000000000000008e-5; the logs' own step
                                        # is 1e-9 per chunk, about 8e-12 for the four seeds' mean)
BOOT, BOOT_SEED = 10000, 20891121
RESULT = "task289_results.json"
JOBS = {**{arm: (f"{422 + i}_t289_{arm}.sh", (f"games {arm}",)) for i, arm in enumerate(ORDER)},
        "decide": ("428_t289_decide.sh", ("decide",))}
PIN = "taskset -c 12-15 nice -n 19"   # the queue's local side (rsync, import, bootstrap) stays off the CPUs of the
                                      # timed games running here (another task)


# ---------------------------------------------------------------- the code stays what it was at the start
def imported_files(here, entry):
    """entry and every module of its own directory that it imports, directly or through another such module, at the
    top or inside a function (read from the source, nothing is imported)."""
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
    """What the arms' weights, games and reading depend on: the trainer (every .py under trainer/), the engine
    source (src/), this runner with the modules it imports, and the run script. Another task's runner in
    experiments/alphazero is not here (reviewer-stats, 2nd round: watching the whole directory would stop this run
    on an unrelated commit; gpt-6.2-sol, 2nd round: so would a file merely added to the index)."""
    here = repo / "experiments/alphazero"
    files = [f"experiments/alphazero/{n}" for n in imported_files(here, "t289_half_state.py")]
    files.append("experiments/alphazero/t289_run.sh")
    files += list(EXTRA)
    for top, pattern in (("trainer", "*.py"), ("src", "*.rs")):
        files += [str(p.relative_to(repo)) for p in sorted((repo / top).rglob(pattern)) if "__pycache__" not in p.parts]
    return sorted(set(files))


def snapshot(repo):
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in watched(repo)}


def not_head(repo, files):
    """Watched files whose content in the working tree is not HEAD's blob. `git status` alone can miss this (a file
    marked assume-unchanged; gpt-6.2-sol, 3rd round), and the start record must be a commit's content."""
    bad = []
    for f in files:
        r = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=repo, capture_output=True)
        if r.returncode != 0 or r.stdout != (repo / f).read_bytes():
            bad.append(f)
    return bad


def code_changed(repo, start):
    """Watched files whose content is not the start's: changed, gone, or new (a new trainer module or import)."""
    now = snapshot(repo)
    return sorted(f for f in set(now) | set(start) if now.get(f) != start.get(f))


def check_code(repo, data):
    """Every arm is trained by a new Python process over about eight hours and the games and the reading run
    hours later from the queue: stop if the code they depend on is not, byte for byte, what the run started with
    (reviewer-stats, 1st round: a change in between would reach only the later arms, and the comparison side is
    trained last). Restoring the start's content lets the run go on (report section 6)."""
    f = data / START
    if not f.exists():
        raise SystemExit(f"T289: {f} is missing (t289_run.sh writes it before the first arm)")
    start = json.loads(f.read_text(encoding="utf-8"))
    changed = code_changed(repo, start["files"])
    if changed:
        raise SystemExit(f"T289_CODE_CHANGED since the start ({start['head'][:7]}): {changed[:5]} ({len(changed)}); "
                         f"nothing more is made or read")
    return start["head"]


def mark_start(repo, data):
    """Write the run's first commit and the watched files' sha256 once (the run script, before the first arm). The
    watched files must be committed, so that the record is that commit's content. A second start keeps the first
    record, and check_code compares against it."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    files = watched(repo)
    dirty = git("status", "--porcelain", "--", *files).strip()
    if dirty:
        raise SystemExit(f"T289: watched code is not committed:\n{dirty}")
    odd = not_head(repo, files)
    if odd:
        raise SystemExit(f"T289: watched files are not HEAD's content: {odd[:5]} ({len(odd)})")
    head = git("rev-parse", "HEAD").strip()
    f = data / START
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(head=head, at=time.strftime("%F %T"), files=snapshot(repo)), indent=1),
                       encoding="utf-8")
        os.link(tmp, f)
        os.unlink(tmp)
    start = check_code(repo, data)
    print(f"T289_START_HEAD {start} (HEAD now {head}, {len(files)} watched files)", flush=True)


# ---------------------------------------------------------------- arguments
def ssd_specs(data, specs):
    """Task 274's 64 ranges (chunks 0-15 x 4) with every file taken from the data disk (Task 282 moved chunks 2-15
    off the external drive on 11/19; the files are the same by sha256, which check_base reads from the trainer's
    own record)."""
    out = []
    for k, spec in enumerate(specs.split(",")):
        path, lo, hi = spec.rsplit(":", 2)
        i = CHUNKS[k // 4]
        if Path(path).name != f"suisho5_c{i:03d}.bin":
            raise RuntimeError(f"range {k} is {Path(path).name}, expected chunk {i}")
        out.append(f"{t282.chunk_path(data, i)}:{lo}:{hi}")
    if len(out) != 4 * len(CHUNKS):
        raise RuntimeError(f"{len(out)} ranges, expected {4 * len(CHUNKS)}")
    return ",".join(out)


def base_args(data, arm):
    """Task 277's FU_s1 command with the seed, the chunks' directory and (HF) one more flag."""
    spec = ALL[arm]
    a = t272.replace_one(t277.base_args(data, "FU_s1"), "--seed", str(SEEDS[spec["seed"]]))
    a = t272.replace_one(a, "--psv-chunks", ssd_specs(data, str(a[a.index("--psv-chunks") + 1])))
    return [*a, HALF] if spec["half"] else a


def fin_args(data, arm):
    """Task 277's FU_s1 finish with the seed and this arm's base; never --ft-state-half."""
    spec = ALL[arm]
    a = t272.replace_one(t277.fin_args(data, "FU_s1"), "--seed", str(SEEDS[spec["seed"]]))
    return t272.replace_one(a, "--init-weights", data / "models" / spec["base"] / "nnue_final.pt")


def chunks_changed(data):
    """Chunks 0-15 against Task 282's stamp (size, mtime; its sha256 was checked against docs/suisho5_chunks.tsv)."""
    s = json.loads((data / t282.STAMPS).read_text(encoding="utf-8"))
    return [p.name for p in (t282.chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in s or
            (p.stat().st_size, p.stat().st_mtime_ns) != (s[p.name]["size"], s[p.name]["mtime_ns"])]


# ---------------------------------------------------------------- checks after training
def identity_diff(mine, control, skip):
    a, b = mine["run_identity"], control["run_identity"]
    return [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]


def check_base_h(mine, control, arm, data, want_sha):
    """mine is the control's recipe (Task 277's FU_s1 base) but for the seed, the output, the chunks' directory and
    (HF) ft_state_half; the data read is, range by range, the control's (the same lo, hi and sha256)."""
    spec = ALL[arm]
    a, b = mine["run_identity"], control["run_identity"]
    bad = identity_diff(mine, control, ("out", "seed", "psv_chunks", "chunks", "ft_state_half", "decoder_stamp",
                                        "val_psv_stamp"))
    if a.get("seed") != SEEDS[spec["seed"]]:
        bad.append("seed")
    if a.get("ft_state_half") != (True if spec["half"] else None) or a.get("fused_ft") is not True:
        bad.append(f"path keys fused_ft={a.get('fused_ft')} ft_state_half={a.get('ft_state_half')}")
    if a["psv_chunks"] != ssd_specs(data, b["psv_chunks"]):
        bad.append("psv_chunks (files, ranges or order)")
    got = [(c["lo"], c["hi"], c["source"]["sha256"]) for c in a["chunks"]]
    if got != [(c["lo"], c["hi"], c["source"]["sha256"]) for c in b["chunks"]] or \
            [s for _, _, s in got] != [want_sha[CHUNKS[k // 4]] for k in range(len(got))] or \
            mine.get("chunks") != a["chunks"]:
        bad.append("chunks (the trainer's record of what it read)")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    va, vb = a["val_psv_stamp"], b["val_psv_stamp"]
    if (va["source"]["sha256"], va["lo"], va["hi"]) != (vb["source"]["sha256"], vb["lo"], vb["hi"]):
        bad.append("val_psv_stamp")
    bad += [f"top {k}" for k in ("batch_size", "n_train", "lr", "epochs", "updates", "lr_schedule", "lr_decay_frac",
                                 "val_every_chunks") if mine.get(k) != control.get(k)]
    if mine.get("planned_updates") != mine["updates"] or len(mine["history"]) != 3:
        bad.append("planned_updates / epochs recorded")
    return bad


def check_base(data, repo, arm):
    want_sha = {i: sha for i, (_, sha) in t282.table(repo).items()}
    bad = check_base_h(t258.history(data, ALL[arm]["base"]), t258.history(data, CTRL_BASE), arm, data, want_sha)
    if bad:
        raise RuntimeError(f"{ALL[arm]['base']} is not {CTRL_BASE}'s recipe for {arm}: {bad}")


def check_finish(data, arm):
    spec = ALL[arm]
    mine, ref = t258.history(data, spec["fin"]), t258.history(data, CTRL_FIN)
    a = mine["run_identity"]
    bad = identity_diff(mine, ref, ("out", "init_weights", "seed"))
    if a["init_weights"] != str(data / "models" / spec["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    if a.get("seed") != SEEDS[spec["seed"]] or "ft_state_half" in a:
        bad.append("seed / ft_state_half")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{spec['fin']} is not {CTRL_FIN}'s finish on {spec['base']}: {bad}")


@contextlib.contextmanager
def as_t289():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_not_diverged(logs, arm):
    """Report section 4: the first chunk's train_loss below 2 x the control's first chunk (a broken-run guard)."""
    h, ref = t272.first_chunk_loss(logs, ALL[arm]["base"]), t272.first_chunk_loss(logs, CTRL_BASE)
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T289_DIVERGENCE_CHECK {arm} first={h:.6f} ctrl_first={ref:.6f} -> {'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T289: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    spec = NEW[arm]
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / spec["fin"]):
        raise SystemExit(f"T289_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 4)")
    check_code(repo, data)        # replaces t277's git-status check: the watched files are the start's, byte for byte
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    base, fin = spec["base"], spec["fin"]
    out = data / "models" / base
    if not t247.trained(out):
        changed = chunks_changed(data)
        if changed:
            raise RuntimeError(f"chunks not as Task 282's stamp hashed them: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T289_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, repo, arm)
    check_not_diverged(logs, arm)
    print(f"T289_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]}", flush=True)
    with as_t289():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T289_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t289():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T289_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games and the reading (report section 3)
def chunks_of(role):
    if role in OLD:
        return t277.chunks_of(role)
    with as_t289():
        return t272.check_pairs(NEW[role]["fin"])[0]


NONCE_JOBS = ("task250_", "task256_", "task257_", "task258_", "task260_", "task262_", "task265_", "task266_", "task269_",
              "task272_", "task275_", "task279_", "task281_", "task282_", "task283_", "task285_", "task286_", "task287_")


def job_left_sh(root):
    """Shell text listing the job directories under <root>/jobs that are not finished. Jobs of NONCE_JOBS end with
    DONE_<nonce> for every START_<nonce>.d (t250.RUNNING_SH); older ones with a DONE file. t272.xeon's own list
    stops at task275_, so a finished job of Tasks 279-287 (which run on the Xeon just before this task's) looked
    unfinished to it (gpt-6.2-sol, 1st round)."""
    import t257_guarded512 as t257
    names = "|".join(f"*/{n}*" for n in NONCE_JOBS)
    return (f"for d in {root}/jobs/*/; do case $d in {names}) "
            f"{t257.g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
            f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true")


def xeon(fin):
    """t272.xeon (one finished arm's 48 chunks on the Xeon with Task 250's lock and remote-run code) with
    job_left_sh as the leftover-job check. Call inside as_t289()."""
    import signal
    import t106_filter as t106
    import t242_wide_c32 as t242
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    mine, theirs = t272.check_pairs(fin)
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T289: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not t272.exported_ok(data, fin):
        raise SystemExit(f"T289: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T289_ARM_ALREADY_DONE {fin}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T289: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(job_left_sh(R), check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T289_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, f"task272_{fin}_answer")
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, f"task272_{fin}_answer")
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T289_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T289_ARM_DONE {fin}", flush=True)


def early(logs):
    """Report section 4, after HF_s1 and HF_s2 are trained: the mean of their train-loss gaps against FU_s1 and
    FU_s2 (trained on 11/17) above EARLY_LINE -> exit 4; the run script then makes no more arms (HALF_NO)."""
    gaps = [t278.train_gap(logs, ALL[f"HF_{s}"]["base"], ALL[f"FU_{s}"]["base"]) for s in ("s1", "s2")]
    stop = early_stop(gaps)
    print(f"T289_EARLY train gaps {['%+.2e' % g for g in gaps]} line {EARLY_LINE:.1e} -> {'STOP' if stop else 'go on'}",
          flush=True)
    if stop:
        raise SystemExit(4)


def early_stop(gaps):
    return sum(gaps) / len(gaps) > EARLY_LINE + EPS_LOSS


def games(arm):
    repo, data, *_ = std_frame.paths()
    check_code(repo, data)
    fin = NEW[arm]["fin"]
    with as_t289():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T289_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        xeon(fin)                     # its remote job is named task272_<fin>_answer; <fin> starts with task289_
    print(f"T289_GAMES_DONE {arm}", flush=True)


def reading_from(p, b, val, gaps):
    """p: each arm's Elo against the anchors; b: its bootstrap draws (the same opening pairs for every arm);
    val: {arm: the base's per-epoch validation losses}; gaps: {seed: t278.train_gap(HF base, FU base)}.
    Report section 3: HALF_OK needs all three lines."""
    import numpy as np
    seeds = list(SEEDS)
    hf, fu = [f"HF_{s}" for s in seeds], [f"FU_{s}" for s in seeds]
    d_boot = np.mean([b[k] for k in hf], axis=0) - np.mean([b[k] for k in fu], axis=0)
    d = float(np.mean([p[k] for k in hf]) - np.mean([p[k] for k in fu]))
    out = dict(elo={k: round(float(v), 2) for k, v in p.items()}, d=round(d, 2),
               d_lo=round(float(np.percentile(d_boot, 2.5)), 2), d_hi=round(float(np.percentile(d_boot, 97.5)), 2),
               per_seed={s: round(float(p[f"HF_{s}"] - p[f"FU_{s}"]), 2) for s in seeds},
               val={k: list(v) for k, v in val.items()})
    epochs_ok = all(len(val[k]) == 3 for k in hf + fu)
    val_gap = float(np.mean([val[f"HF_{s}"][-1] - val[f"FU_{s}"][-1] for s in seeds])) if epochs_ok else None
    train_gap = float(np.mean([gaps[s] for s in seeds]))
    out["val_excess"] = ({s: round(val[f"HF_{s}"][-1] - val[f"FU_{s}"][-1], 8) for s in seeds} if epochs_ok else None)
    out["val_gap"] = round(val_gap, 8) if epochs_ok else None
    out["train_gaps"] = {s: round(float(gaps[s]), 8) for s in seeds}
    out["train_gap"] = round(train_gap, 8)
    # the lines are compared on the unrounded values (gpt-6.2-sol, 1st round: -8.00007 rounded to -8.00 passed)
    # ... and a value on a line passes even when the floating-point sum lands a hair beyond it (2nd round)
    out["lines"] = dict(games=bool(d >= GAME_LINE - EPS_ELO), val=bool(epochs_ok and val_gap <= VAL_LINE + EPS_LOSS),
                        train=bool(train_gap <= TRAIN_LINE + EPS_LOSS))
    out["verdict"] = "HALF_OK" if all(out["lines"].values()) else "HALF_NO"
    return out


def announce(res):
    """The queue log's line: that the reading was written, nothing of what it says (gpt-6.2-sol, 1st round: the
    verdict and d in the log could be read before the post-run check; they are in the results file only)."""
    return f"T289_RESULT written to {RESULT} pairs={res['pairs']} dropped={res['dropped']}"


def load_scores(roles):
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(roles) * t272.N_CHUNKS:
        raise SystemExit(f"T289: the arms' files are not {len(roles)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T289_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T289: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        repo, data, *_ = std_frame.paths()
        start = check_code(repo, data)
        roles = sorted(ALL)
        sc, m = load_scores(roles)
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        val = {a: val_losses(data, ALL[a]["base"]) for a in roles}
        gaps = {s: t278.train_gap(logs, ALL[f"HF_{s}"]["base"], ALL[f"FU_{s}"]["base"]) for s in SEEDS}
        res = dict(task=TAG, arms_played={r: ALL[r]["fin"] for r in roles}, pairs=m, dropped=t272.N_PAIRS - m,
                   boot=BOOT, boot_seed=BOOT_SEED, game_line=GAME_LINE, val_line=VAL_LINE, train_line=TRAIN_LINE,
                   start_head=start, eps_loss=EPS_LOSS, eps_elo=EPS_ELO,
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), val, gaps), at=time.strftime("%F %T"),
                   note="d = mean of the four HF arms - mean of the four FU arms (the same openings; the range is the "
                        "games' only: with the training noise d has SD about 5.5). HALF_OK: d >= -8, the four "
                        "seeds' mean excess of the final base validation loss at most 1e-4, and their mean "
                        "train-loss gap over epoch 1's chunks 1..32 at most 3e-5. Not a proof of equal strength: by "
                        "the games' line alone a path 5 Elo weaker passes about 71% of the time, 10 weaker about "
                        "36%, 15 weaker about 10%.")
        t272.write_once(logs, RESULT, res)
        print(announce(res), flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data, key):
    """The queue job of one arm's games, or of the reading. Left alone if pending, running or done with rc 0; a
    failed record is moved aside and the job is queued again (as t277.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOBS[key]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T289_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T289_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T289_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T289: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"{PIN} $VENV_PY experiments/alphazero/t289_half_state.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T289_ENQUEUED {job}", flush=True)


def selftest_quick():
    """The parts that need no data directory (the push check's regression list runs these): the reading, the queue log's line, the
    leftover-job check."""
    import tempfile
    import numpy as np
    v = lambda x: [0.0166, 0.0159, x]
    val = {**{f"FU_{s}": v(0.015500) for s in SEEDS}, **{f"HF_{s}": v(0.015540) for s in SEEDS}}
    gaps = {s: 1.0e-5 for s in SEEDS}
    p = {**{f"FU_{s}": 196.0 for s in SEEDS}, **{f"HF_{s}": 194.0 for s in SEEDS}}
    flat = lambda p, val=val, gaps=gaps: reading_from(p, {k: np.full(40, x) for k, x in p.items()}, val, gaps)
    r = flat(p)
    assert (r["verdict"], r["d"], round(r["val_gap"], 8), r["train_gap"]) == ("HALF_OK", -2.0, 4.0e-5, 1.0e-5), r
    assert r["per_seed"] == {s: -2.0 for s in SEEDS} and r["lines"] == dict(games=True, val=True, train=True)
    assert flat({**p, **{f"HF_{s}": 188.0 for s in SEEDS}})["verdict"] == "HALF_OK"            # d = -8.0 exactly
    assert flat({**p, **{f"HF_{s}": 187.9 for s in SEEDS}})["lines"] == dict(games=False, val=True, train=True)
    assert flat({**p, "HF_s1": 160.0})["verdict"] == "HALF_NO"                               # d = -10.5: the mean decides
    assert flat({**p, "HF_s1": 170.0})["verdict"] == "HALF_OK"                               # d = -8.0
    hi = {**val, **{f"HF_{s}": v(0.015601) for s in SEEDS}}                                  # +1.01e-4
    assert flat(p, hi)["lines"] == dict(games=True, val=False, train=True) and flat(p, hi)["verdict"] == "HALF_NO"
    assert flat(p, {**val, **{f"HF_{s}": v(0.015599) for s in SEEDS}})["verdict"] == "HALF_OK"   # +0.99e-4
    assert flat(p, {**val, "HF_s2": v(0.015700)})["verdict"] == "HALF_OK"                    # one seed +2e-4: mean 8e-5
    assert flat(p, {**val, "HF_s2": v(0.015900)})["verdict"] == "HALF_NO"                    # mean excess 1.3e-4
    assert flat(p, {**val, **{f"HF_{s}": v(0.0150) for s in SEEDS}})["verdict"] == "HALF_OK"  # lower is fine
    assert flat(p, {**val, "HF_s3": [0.0166, 0.0159]})["verdict"] == "HALF_NO"               # a missing epoch
    assert flat(p, gaps={s: 2.9e-5 for s in SEEDS})["verdict"] == "HALF_OK"
    assert flat(p, gaps={s: 3.1e-5 for s in SEEDS})["lines"] == dict(games=True, val=True, train=False)
    assert flat(p, gaps={**gaps, "s4": 1.0e-4})["verdict"] == "HALF_NO"                      # mean 3.25e-5
    assert flat(p, gaps={s: -5e-5 for s in SEEDS})["verdict"] == "HALF_OK"                   # lower is fine
    # just outside each line: the stored (rounded) value looks like the line, the reading is still HALF_NO (r1 high 1)
    r = flat({**p, **{f"HF_{s}": 196.0 - 8.00007 for s in SEEDS}})
    assert (r["d"], r["lines"]["games"], r["verdict"]) == (-8.0, False, "HALF_NO"), r
    r = flat(p, {**val, **{f"HF_{s}": v(0.0155 + 1.00004e-4) for s in SEEDS}})
    assert (r["val_gap"], r["lines"]["val"], r["verdict"]) == (1.0e-4, False, "HALF_NO"), r
    r = flat(p, gaps={s: 3.0004e-5 for s in SEEDS})
    assert (r["train_gap"], r["lines"]["train"], r["verdict"]) == (3.0e-5, False, "HALF_NO"), r
    # the queue log's line carries nothing of the reading (r1 high 2)
    line = announce(dict(flat(p), pairs=2400, dropped=0))
    assert line == "T289_RESULT written to task289_results.json pairs=2400 dropped=0", line
    import inspect
    body = inspect.getsource(decide)
    assert body.count("print(") == 1 and "print(announce(res), flush=True)" in body
    # the leftover-job check: finished jobs of Tasks 272 and 287 (DONE_<nonce>) and an old finished job (DONE) are
    # not listed; a job with an open START_<nonce>.d and an old job without DONE are (r1 mid)
    with tempfile.TemporaryDirectory() as d:
        jobs = Path(d) / "jobs"
        for name, files, dirs in (("task287_fin_done", ["chunks.sh", "DONE_abc"], ["START_abc.d"]),
                                  ("task272_task289_fin_e3-hf-s1_answer", ["chunks.sh", "DONE_x1"], ["START_x1.d"]),
                                  ("task283_open", ["chunks.sh", "DONE_a"], ["START_a.d", "START_b.d"]),
                                  ("task199_old_done", ["chunks.sh", "DONE"], []),
                                  ("task199_old_open", ["chunks.sh"], [])):
            (jobs / name).mkdir(parents=True)
            for f in files:
                (jobs / name / f).write_text("", encoding="utf-8")
            for x in dirs:
                (jobs / name / x).mkdir()
        got = subprocess.run(["bash", "-c", job_left_sh(d)], capture_output=True, text=True, check=True).stdout.split()
        assert sorted(Path(x).name for x in got) == ["task199_old_open", "task283_open"], got
    # the code must not change during the run (stats r1 mid 2, r2 mid 1; code r2 mid): a scratch repository
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        def git(*a):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", *a], cwd=d,
                                  capture_output=True, text=True, check=True).stdout.strip()
        src = {"experiments/alphazero/t289_half_state.py": "import os\nimport b_top\n",
               "experiments/alphazero/b_top.py": "def f():\n    import c_lazy\n    from d_from import x\n",
               "experiments/alphazero/c_lazy.py": "import json\n", "experiments/alphazero/d_from.py": "x = 1\n",
               "experiments/alphazero/t999_other.py": "import b_top\n", "experiments/alphazero/t289_run.sh": "true\n",
               "trainer/a.py": "1\n", "trainer/sub/k.py": "1\n", "src/main.rs": "1\n", "docs/c.md": "1\n",
               **{f: "1\n" for f in EXTRA}}
        for f, text in src.items():
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text(text, encoding="utf-8")
        assert imported_files(root / "experiments/alphazero", "t289_half_state.py") == [
            "b_top.py", "c_lazy.py", "d_from.py", "t289_half_state.py"]
        assert "experiments/alphazero/t999_other.py" not in watched(root) and len(watched(root)) == 8 + len(EXTRA)
        assert all(f in watched(root) for f in EXTRA)
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "start")
        start = snapshot(root)
        assert code_changed(root, start) == []
        (root / "docs/c.md").write_text("2\n", encoding="utf-8")                          # a document
        (root / "experiments/alphazero/t999_other.py").write_text("2\n", encoding="utf-8")  # another task's runner, changed
        (root / "experiments/alphazero/t998_new.py").write_text("1\n", encoding="utf-8")   # ... and a new one, staged
        git("add", "-A")
        assert code_changed(root, start) == []
        git("commit", "-q", "-m", "unrelated")
        assert code_changed(root, start) == []
        (root / "experiments/alphazero/c_lazy.py").write_text("import json  # x\n", encoding="utf-8")   # uncommitted
        assert code_changed(root, start) == ["experiments/alphazero/c_lazy.py"]
        git("commit", "-q", "-am", "an imported module changed")
        assert code_changed(root, start) == ["experiments/alphazero/c_lazy.py"]
        (root / "experiments/alphazero/c_lazy.py").write_text("import json\n", encoding="utf-8")        # restored
        assert code_changed(root, start) == []
        assert not_head(root, watched(root)) == ["experiments/alphazero/c_lazy.py"]     # restored, not committed yet
        git("commit", "-q", "-am", "restored")
        assert not_head(root, watched(root)) == []
        (root / "scripts/nnue_gate.sh").write_text("2\n", encoding="utf-8")              # the export's gate script (code r3)
        assert code_changed(root, start) == ["scripts/nnue_gate.sh"]
        git("update-index", "--assume-unchanged", "scripts/nnue_gate.sh")               # git status no longer shows it
        assert git("status", "--porcelain", "--", *watched(root)) == ""
        assert not_head(root, watched(root)) == ["scripts/nnue_gate.sh"]
        git("update-index", "--no-assume-unchanged", "scripts/nnue_gate.sh")
        (root / "scripts/nnue_gate.sh").write_text("1\n", encoding="utf-8")
        (root / "trainer/sub/new.py").write_text("1\n", encoding="utf-8")                # a new trainer module
        (root / "trainer/a.py").write_text("2\n", encoding="utf-8")
        assert code_changed(root, start) == ["trainer/a.py", "trainer/sub/new.py"]
    # the early stop (stats r1 mid 3)
    assert not early_stop([6.0e-5, 6.0e-5]) and early_stop([6.0e-5, 6.1e-5]) and not early_stop([1.2e-4, -1e-5])
    # a value on a line passes although its floating-point sum is a hair beyond it; the logs' next step does not
    # (code r2 high): decimals as the training logs print them (9 places), summed as train_gap and reading_from do
    def gap_of(mine, ctrl):
        return sum(a - c for a, c in zip(mine, ctrl)) / len(mine)
    ctrl = [0.030585000 - 1e-6 * k for k in range(32)]
    on = gap_of([c + 3.0e-5 for c in ctrl], ctrl)
    off = gap_of([c + 3.0e-5 + (1e-9 if k == 0 else 0.0) for k, c in enumerate(ctrl)], ctrl)   # one chunk one step up
    assert abs(on - 3.0e-5) < EPS_LOSS < off - 3.0e-5, (on, off)
    assert flat(p, gaps={s: on for s in SEEDS})["verdict"] == "HALF_OK"
    assert flat(p, gaps={**{s: on for s in SEEDS}, "s1": off})["lines"]["train"] is False
    assert flat(p, gaps={s: 3.000000000000008e-5 for s in SEEDS})["verdict"] == "HALF_OK"
    assert not early_stop([6.000000000000005e-5, 6.000000000000005e-5]) and early_stop([6.0e-5, 6.0e-5 + 4e-11])
    edge = {**val, **{f"HF_{s}": v(0.0155 + 0.00010000000000000026) for s in SEEDS}}
    assert flat(p, edge)["verdict"] == "HALF_OK" and flat(p, {**edge, "HF_s1": v(0.0155 + 1.0001e-4)})["verdict"] == "HALF_NO"
    print("T289_SELFTEST_QUICK ok")


def selftest(data, repo):
    import numpy as np
    selftest_quick()
    assert sorted(ALL) == ["FU_s1", "FU_s2", "FU_s3", "FU_s4", "HF_s1", "HF_s2", "HF_s3", "HF_s4"]
    assert sorted(NEW) == sorted(ORDER) and len(set(ORDER)) == 6
    names = [v[k] for v in ALL.values() for k in ("base", "fin")]
    assert len(set(names)) == 16 and all(n.startswith(("task289_", "task277_")) for n in names)
    assert ALL["FU_s1"] == dict(seed="s1", half=False, base="task277_base_e3-fx-s1", fin="task277_fin_e3-fx-s1")
    assert NEW["HF_s3"] == dict(seed="s3", half=True, base="task289_base_e3-hf-s3", fin="task289_fin_e3-hf-s3")
    assert NEW["FU_s4"] == dict(seed="s4", half=False, base="task289_base_e3-fx-s4", fin="task289_fin_e3-fx-s4")
    assert {s: SEEDS[s] for s in ("s1", "s2")} == t272.SEEDS and len(set(SEEDS.values())) == 4
    ctrl_b = [str(x) for x in t277.base_args(data, "FU_s1")]
    ctrl_f = [str(x) for x in t277.fin_args(data, "FU_s1")]
    h = t258.history(data, CTRL_BASE)
    want_sha = {i: sha for i, (_, sha) in t282.table(repo).items()}
    for arm, spec in NEW.items():
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        core = a[:-1] if spec["half"] else a
        assert (a[-1] == HALF) == spec["half"] and a.count(HALF) == int(spec["half"]) and HALF not in f, arm
        assert len(core) == len(ctrl_b) and core[-3:] == t277.FLAGS and f[-3:] == t277.FLAGS, arm
        diff = {ctrl_b[i - 1] for i, (x, y) in enumerate(zip(ctrl_b, core)) if x != y}
        assert diff == ({"--psv-chunks"} if spec["seed"] == "s1" else {"--psv-chunks", "--seed"}), (arm, diff)
        assert core[core.index("--seed") + 1] == str(SEEDS[spec["seed"]]) and core[core.index("--epochs") + 1] == "3"
        specs = core[core.index("--psv-chunks") + 1].split(",")
        old = ctrl_b[ctrl_b.index("--psv-chunks") + 1].split(",")
        assert len(specs) == 64 and [s.rsplit(":", 2)[1:] for s in specs] == [s.rsplit(":", 2)[1:] for s in old]
        assert [Path(s.rsplit(":", 2)[0]).name for s in specs] == [Path(s.rsplit(":", 2)[0]).name for s in old]
        assert all(Path(s.rsplit(":", 2)[0]).parent == data / "public/suisho5_chunks" for s in specs)
        assert all(Path(s.rsplit(":", 2)[0]).is_file() for s in specs), "a chunk is not on the data disk"
        fdiff = {ctrl_f[i - 1] for i, (x, y) in enumerate(zip(ctrl_f, f)) if x != y}
        assert len(f) == len(ctrl_f) and fdiff == ({"--init-weights"} if spec["seed"] == "s1"
                                                   else {"--init-weights", "--seed"}), (arm, fdiff)
        assert f[f.index("--init-weights") + 1] == str(data / "models" / spec["base"] / "nnue_final.pt")
        # the check on a made-up history: the control's own record moved to the data disk, with this arm's keys
        ri = {**h["run_identity"], "seed": SEEDS[spec["seed"]], "out": "x",
              "psv_chunks": ssd_specs(data, h["run_identity"]["psv_chunks"])}
        if spec["half"]:
            ri["ft_state_half"] = True
        mine = {**h, "run_identity": ri, "chunks": ri["chunks"]}
        assert check_base_h(mine, h, arm, data, want_sha) == [], check_base_h(mine, h, arm, data, want_sha)
        wrong = {**mine, "run_identity": {**ri, "lr": 1.0}}
        assert check_base_h(wrong, h, arm, data, want_sha) == ["lr"]
        flipped = dict(ri)
        if spec["half"]:
            del flipped["ft_state_half"]
        else:
            flipped["ft_state_half"] = True
        assert any("path keys" in x for x in check_base_h({**mine, "run_identity": flipped}, h, arm, data, want_sha))
        other = [dict(c, source=dict(c["source"], sha256="0" * 64)) if k == 5 else c for k, c in enumerate(ri["chunks"])]
        assert any("chunks" in x for x in check_base_h({**mine, "run_identity": {**ri, "chunks": other},
                                                        "chunks": other}, h, arm, data, want_sha))
        assert any("seed" == x for x in check_base_h({**mine, "run_identity": {**ri, "seed": 1}}, h, arm, data, want_sha))
    assert chunks_changed(data) == [], chunks_changed(data)
    assert h["updates"] == 2997696 and h["epochs"] == 3 and len(h["history"]) == 3
    assert [want_sha[CHUNKS[k // 4]] for k in range(64)] == [c["source"]["sha256"] for c in h["run_identity"]["chunks"]]

    logs = std_frame.paths()[2]
    g = t278.train_gap(logs, "task277_base_e3-fx-s1", "task274_base_e3-s1")                  # the log format, as t278
    assert 1.5e-5 < g < 2.2e-5, g

    # games: the old arms' files are there, the new arms' names are this task's
    import t106_filter as t106
    lists = {r_: chunks_of(r_) for r_ in ALL}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 8 * t272.N_CHUNKS
    assert all(t106.complete(t) for r_ in OLD for _, t in lists[r_])
    assert all(t.name.startswith(PREFIX) and NEW[r_]["fin"] in t.name for r_ in NEW for _, t in lists[r_])
    assert all(t.name.startswith("t277_") for r_ in OLD for _, t in lists[r_])
    assert (t272.WORK, t272.PREFIX) == ("work/task272", "t272_")
    assert sorted(n for n, _ in JOBS.values()) == [f"{422 + i}_t289_{a}.sh" for i, a in enumerate(ORDER)] + \
        ["428_t289_decide.sh"]
    assert all(c == (f"games {a}",) for a, (_, c) in JOBS.items() if a != "decide") and JOBS["decide"][1] == ("decide",)
    print("T289_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd in ("train", "games") and arg not in NEW) or (cmd == "enqueue" and arg not in JOBS):
        raise SystemExit(__doc__)
    if cmd == "start":
        mark_start(repo, data)
    elif cmd == "early":
        early(logs)
    elif cmd == "train":
        train(repo, data, logs, py, arg)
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
