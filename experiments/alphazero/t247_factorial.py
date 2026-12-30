#!/usr/bin/env python3
"""Task 247: a 2^3 x 2 factorial on F512's recipe (reports/task247_factorial.md; docs/factorial_plan_2026-11-03.md B).

Base factors (whole plots: 8 bases from scratch, 512x2-8-96, two epochs, the default trainer seed 20260621):
  D  data     chunks 0-15 (F512's base) -> 0-31 (Task 242's base); the updates double with the data
  W  lr       6e-5 constant -> linear decay to 6e-7 over every update (--lr-schedule wsd --lr-decay-frac 1
              --lr-min-frac 0.01, Task 211)
  R  results  lambda 1 -> 0.7 (Task 207: target = 0.7 sigmoid(eval/600) + 0.3 result)
Finish factor (split plots): F204's finish (work/task205/F204.json, lr 1e-5) for 2 epochs (F512's) or 1 (Task 215).
16 arms; reused: cell 0 = task219_D16w512 / task219_F512, cell D = task242_base_c0-31 / task242_fin_c0-31 (2 epochs).
Every arm plays one never-played set (f247fresh = spaced_set(20347000)) against tanuki 56k, aoba 20k and micro 22k,
800 games each, without carryover (--isready-each-game 1): 2,400 games per arm on the Xeon.

    python t247_factorial.py verify          sha256 of chunks 0-31 against docs/suisho5_chunks.tsv (stamps for train)
    python t247_factorial.py train           every base and finish not trained yet, in ORDER; queues each cell's
                                             judge as soon as its two arms exist, then the decide job
    python t247_factorial.py judge CELL      both arms of CELL on the Xeon (a queue job)
    python t247_factorial.py decide          effects, verdicts and the chosen recipe (the report's rule)
    python t247_factorial.py confirm         the chosen arm and F512 anew on conf247fresh (nothing if the choice is F512)
    python t247_factorial.py confirm-decide  ADOPT_CANDIDATE / NOT_CONFIRMED (docs/evaluation_protocol.md)
    python t247_factorial.py selftest        the effect arithmetic on made-up arms, names, flags and chunk lists
    python t247_factorial.py power           the simulation behind the report's power table
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task247"
CELLS = ["0", "D", "W", "R", "DW", "DR", "WR", "DWR"]          # the base factors at their + level
ORDER = ["0", "D", "W", "R", "WR", "DW", "DR", "DWR"]          # training order: reused first, then the 6 h bases
EPOCHS = (2, 1)                                                # the finish: F512's 2 epochs, then 1
ARMS = [(c, e) for c in CELLS for e in EPOCHS]                 # 16
WP = ["D", "W", "R", "DW", "DR", "WR", "DWR"]                  # whole-plot contrasts
WP_ERR = ["DW", "DR", "WR", "DWR"]                             # assumed zero: the whole-plot error (4 dof)
T4 = 2.7764451051977987                                        # t(0.975, 4)
W_FLAGS = ["--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"]
R_FLAGS = ["--wdl-lambda", "0.7"]
DECODER_SHA = "0e33eb4a726369e1f24169e416fc4ca1e084dbb38406cfda873e0ab88d29d157"   # Task 242's binbo-shogi (PSV)
SETS = {"f247fresh": std_frame.spaced_set(20347000)}
CONF = {"conf247fresh": std_frame.spaced_set(20348000)}
ANCHORS = {**std_frame.ANCHORS_TASK203, **std_frame.CONFIRM_ANCHORS_TASK203}  # tanuki 56k, aoba 20k, micro 22k
ROUTINE = tuple(std_frame.ANCHORS_TASK203)
PAIRS = 1200                                                   # opening pairs per arm (24 chunks x 50)
BOOT, BOOT_SEED = 10000, 20471103
WORK = "work/task247"
# reviewer-stats (1st round): with one shared seed, each D level's data-order draw (and the 2nd finish epoch's draw)
# is common to its 4 bases, stays in D (and F) and never reaches the error terms. The 6 new bases each get their own
# seed, and each cell's finishes use its base's seed. Cells 0 and D are the reused models (the default seed).
SEEDS = {"0": 20260621, "D": 20260621, "W": 20260622, "R": 20260623, "WR": 20260624, "DW": 20260625,
         "DR": 20260626, "DWR": 20260627}
F512 = w.FINISHED


def suffix(cell):
    return "-".join(p for f, p in (("D", "c0-31"), ("W", "lrdecay"), ("R", "lam07")) if f in cell)


def base_name(cell):
    return {"0": w.BASE, "D": t242.BASE}.get(cell) or f"{TAG}_base_{suffix(cell)}"


def fin_name(cell, epochs):
    if epochs == 2 and cell in ("0", "D"):
        return {"0": w.FINISHED, "D": t242.FINISHED}[cell]
    return f"{TAG}_fin_" + "-".join(x for x in (suffix(cell), "e1" if epochs == 1 else "") if x)


def new_models():
    """The 20 models this task trains: 6 bases and 14 finishes."""
    return ([base_name(c) for c in CELLS if c not in ("0", "D")]
            + [fin_name(c, e) for c, e in ARMS if (c, e) not in (("0", 2), ("D", 2))])


def chunks_of(cell):
    return range(0, 32) if "D" in cell else range(0, 16)


def base_extra(cell):
    return [*w.WIDE, *(W_FLAGS if "W" in cell else []), *(R_FLAGS if "R" in cell else []), "--seed", str(SEEDS[cell])]


def fin_args(data, cell, epochs):
    manifest = data / "work/task205/F204.json"
    val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
    init = data / "models" / base_name(cell) / "nnue_final.pt"
    return [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *w.WIDE, "--batch", "1024", "--scale-cp", "600",
            "--factorize", "--augment-mirror", "--mirror-cache", data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam",
            "--objective", "wdl", "--wdl-lambda", "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5",
            "--epochs", str(epochs), "--init-weights", init, "--seed", str(SEEDS[cell])]
    # Task 242's finish (= F512's) with the epochs and the cell's seed


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- chunks and training

def verify(repo, data):
    """Hash every chunk from the medium (t242.sha256 drops the pages it read), stamp size and mtime for train."""
    want = t242.table(repo)
    stamp = {}
    for i in range(32):
        p = t242.chunk_path(data, i)
        if t242.sha256(p) != want[i]:
            raise SystemExit(f"chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        st = p.stat()
        stamp[p.name] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
    (data / WORK).mkdir(parents=True, exist_ok=True)
    (data / WORK / "chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T247_VERIFY_DONE 32 chunks match (2-15 on {t242.EXT_DIR})", flush=True)


def check_base(data, repo, cell):
    """Only the factor flags, the data list and the paths may differ from the control base of the same D level."""
    mine, ctrl = history(data, base_name(cell)), history(data, base_name("D" if "D" in cell else "0"))
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in chunks_of(cell)})
    a, b = mine["run_identity"], ctrl["run_identity"]
    free = {"out", "psv_chunks", "chunks", "decoder_stamp", "lr_schedule", "lr_decay_frac", "lr_warmup_updates",
            "wdl_lambda", "seed"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    shape = lambda s: [(Path(x.split(":")[0]).name, *x.split(":")[1:]) for x in s.split(",")]
    if shape(a["psv_chunks"]) != shape(b["psv_chunks"]):
        bad.append("psv_chunks (files or ranges)")
    if a["decoder_stamp"]["sha256"] != DECODER_SHA:
        bad.append("decoder_stamp")
    want = dict(lr_schedule="wsd", lr_decay_frac=1.0, lr_warmup_updates=0, lr_min_frac=0.01) if "W" in cell else \
        dict(lr_schedule="none", lr_decay_frac=None, lr_warmup_updates=None)
    want["wdl_lambda"] = 0.7 if "R" in cell else 1.0
    want["seed"] = SEEDS[cell]
    bad += [f"{k}={a.get(k)!r}" for k, v in want.items() if a.get(k) != v]
    bad += [f"top {k}" for k in ("n_train", "updates", "epochs", "batch_size", "lr") if mine[k] != ctrl[k]]
    if "W" in cell and mine.get("planned_updates") != mine["updates"]:
        bad.append("planned_updates")
    if bad:
        raise RuntimeError(f"{base_name(cell)} is not its control's recipe with {cell}'s flags: {bad}")


def check_finish(data, cell, epochs):
    mine, ref = history(data, fin_name(cell, epochs)), history(data, F512)
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "init_weights", "epochs", "seed") and a.get(k) != b.get(k)]
    if a["seed"] != SEEDS[cell]:
        bad.append(f"seed={a['seed']}")
    if a["init_weights"] != str(data / "models" / base_name(cell) / "nnue_final.pt"):
        bad.append("init_weights")
    if (mine["epochs"], mine["updates"] * 2 // epochs, mine["n_train"]) != (epochs, ref["updates"], ref["n_train"]):
        bad.append(f"epochs/updates/n_train {mine['epochs']}/{mine['updates']}/{mine['n_train']}")
    if bad:
        raise RuntimeError(f"{fin_name(cell, epochs)} is not F512's finish with {epochs} epochs: {bad}")


def trained(out):
    """history.json is the trainer's last write (after nnue_final.pt). A cut write leaves bad JSON: it is moved aside
    and the run resumes from train_state.pt (gpt-6.1-sol, 1st round)."""
    p = out / "history.json"
    if not p.exists():
        return False
    try:
        h = json.loads(p.read_text(encoding="utf-8"))
        if "run_identity" in h and "updates" in h:
            return True
    except json.JSONDecodeError:
        pass
    p.rename(p.with_name(f"history.json.cut-{time.strftime('%Y%m%d-%H%M%S')}"))
    print(f"T247_HISTORY_CUT {p} moved aside; the run resumes", flush=True)
    return False


def export(name, model_dir, data, logs, py, repo, env):
    """t219_wide.export_wide's path (BNNQ -> nn.bin, 0cp gate on the wide engine), with a fresh gate log per attempt
    and a verified, atomic copy. Done only if eval_dirs/<name>/nn.bin has the sha256 stamped after its copy
    (gpt-6.1-sol, 1st round: a cut copy was taken as done, and an old RED in an appended log failed a good retry)."""
    eval_dir = data / "eval_dirs" / name
    final = eval_dir / "nn.bin"
    stamp_file = data / WORK / "exports.json"
    stamps = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
    if final.exists() and stamps.get(name) == t242.sha256(final):
        return eval_dir
    bnnq = model_dir / "nnue_final.bnnq"
    gate_dir = data / WORK / f"gate_{name}"
    shutil.rmtree(gate_dir, ignore_errors=True)
    t106.run([py, "-m", "trainer.export_nnue", model_dir, "--weights", "nnue_final.pt", "--out", bnnq],
             logs / f"{name}_export.log", cwd=repo, env=env)
    log = new_log(logs, f"{name}_0cp_{time.strftime('%Y%m%d-%H%M%S')}")
    t106.run(["bash", "scripts/nnue_gate.sh", "--from-bnnq", bnnq, "--engine", data / w.ENGINE_LOCAL,
              "--work-dir", gate_dir], log, cwd=repo, env=env)
    text = log.read_text(encoding="utf-8")
    if "RED" in text or text.count("GREEN") < 2:
        raise RuntimeError(f"{name}: 0cp gate RED ({log})")
    src = gate_dir / "eval/nn.bin"
    want = t242.sha256(src)
    eval_dir.mkdir(parents=True, exist_ok=True)
    part = eval_dir / "nn.bin.part"
    shutil.copyfile(src, part)
    if t242.sha256(part, flush=True) != want:
        raise RuntimeError(f"{name}: nn.bin differs after the copy")
    os.replace(part, final)
    stamps[name] = want
    tmp = stamp_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    os.replace(tmp, stamp_file)
    print(f"T247_EXPORTED {name} sha256={want[:12]}", flush=True)
    return eval_dir


def new_log(logs, stem):
    """A log file of its own, created exclusively (t106.run appends; two attempts in one second must not share one,
    gpt-6.1-sol 2nd round)."""
    for i in itertools.count():
        log = logs / f"{stem}_{i}.log"
        try:
            with open(log, "x", encoding="utf-8"):
                return log
        except FileExistsError:
            continue


def exported_ok(data, name):
    stamp_file = data / WORK / "exports.json"
    stamps = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
    return stamps.get(name) == t242.sha256(data / "eval_dirs" / name / "nn.bin")


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    binbo = repo / "target/release/binbo-shogi"
    if hashlib.sha256(binbo.read_bytes()).hexdigest() != DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    env = dict(os.environ, PYTHONPATH=str(repo))
    stamp_file = data / WORK / "chunks.json"
    stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
    for cell in ORDER:
        if cell not in ("0", "D"):
            out = data / "models" / base_name(cell)
            if not trained(out):
                paths = [t242.chunk_path(data, i) for i in chunks_of(cell)]
                changed = [p.name for p in paths if not p.exists() or p.name not in stamp or
                           (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"],
                                                                        stamp[p.name]["mtime_ns"])]
                if changed:
                    raise RuntimeError(f"chunks not as verify hashed them (run verify): {changed}")
                secs = w.run_train(py, logs, repo, env, out, w.base_args(data, ranges(paths, 4), 2, base_extra(cell)),
                                   base_name(cell))
                print(f"T247_BASE_TRAINED {base_name(cell)} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}",
                      flush=True)
            check_base(data, repo, cell)
            export(base_name(cell), out, data, logs, py, repo, env)
        for e in EPOCHS:
            if (cell, e) in (("0", 2), ("D", 2)):
                continue
            name = fin_name(cell, e)
            fin = data / "models" / name
            if not trained(fin):
                secs = w.run_train(py, logs, repo, env, fin, fin_args(data, cell, e), name)
                print(f"T247_FIN_TRAINED {name} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
            check_finish(data, cell, e)
            export(name, fin, data, logs, py, repo, env)
        enqueue(data, f"235_t247_{cell}.sh", f"judge {cell}")
    enqueue(data, "236_t247_decide.sh", "decide", "confirm", "confirm-decide")
    print("T247_TRAIN_DONE", flush=True)


def enqueue(data, job_name, *cmds):
    q = data / "work/queue/xeon"
    if any((q / d / job_name).exists() for d in ("pending", "running", "done")):
        print(f"T247_ENQUEUE already there: {job_name}", flush=True)
        return
    job = q / "pending" / job_name
    tmp = job.with_suffix(".tmp")   # the runner only takes *.sh
    tmp.write_text("set -e\n" + "".join(f"$VENV_PY experiments/alphazero/t247_factorial.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T247_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- judging on the Xeon

def arm_chunks(name, sets=None):
    return [([*c, "--isready-each-game", "1"], t) for c, t in w.chunk_list(name, 1, sets=sets or SETS, which=ANCHORS,
                                                                           prefix_tag="")]


def fresh_check(logs, sets, own):
    """Task 245's check: the set's chunks do not share openings with each other, the routine sets, or any TSV in
    logs other than this task's own (a chunk with seed s draws openings s .. s + n/2 - 1)."""
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in sets.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("the set's chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("the set overlaps a routine seed set")
    other = []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and p.name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(p.name)
    if other:
        raise SystemExit(f"the set's openings were played before: {other[:3]}")


def all_arm_tsvs():
    return {t.name for c, e in ARMS for _, t in arm_chunks(fin_name(c, e))}


def pre_import(xeon_frame, cl, tag, glob):   # Task 245's (reviewed there), with the TSV glob as an argument
    """Before playing: stop if an earlier job of this tag has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T247_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task247_factorial.md 止まったとき)")
    if rc != 0:
        raise SystemExit(f"T247_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '{glob}' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T247_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    if there:
        subprocess.run(["rsync", "-a", "--files-from=-", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(there) + "\n", text=True, check=True)
    n = 0
    with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
        for name in there:
            t, got = todo[name], stage / name
            if got.exists() and "status=ok" in got.read_text(encoding="utf-8") and t106.complete(got):
                t.write_bytes(got.read_bytes())
                manifest.write(f"{t.name}\t{xeon_frame.HOST}\tpre_import\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                n += 1
    print(f"T247_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def play(names, cl, tag, glob):
    import xeon_frame
    import t240_frame_carryover as t240
    _repo, data, *_ = std_frame.paths()
    for n in names:
        if not (data / "eval_dirs" / n / "nn.bin").exists():
            raise SystemExit(f"missing eval_dirs/{n}/nn.bin")
    if not all(c[-2:] == ["--isready-each-game", "1"] for c, _ in cl):
        raise SystemExit("a chunk lacks --isready-each-game 1")
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != t240.XEON_BINBO_SHA:
        raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not {t240.XEON_BINBO_SHA[:12]}")
    t242.check_artifacts()
    pre_import(xeon_frame, cl, tag, glob)
    xeon_frame.run_remote(names, cl, xeon_frame.PARALLEL, tag)
    missing = [t.name for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T247_MISSING {len(missing)} chunks after the Xeon job: {missing[:3]}")


def judge(cell, logs):
    names = [fin_name(cell, e) for e in EPOCHS]
    _repo, data, *_ = std_frame.paths()
    bad = [n for n in names if n in new_models() and not exported_ok(data, n)]
    if bad:
        raise SystemExit(f"T247_EXPORT_UNSTAMPED {bad}: nn.bin is not the verified copy")
    fresh_check(logs, SETS, all_arm_tsvs())
    cl = [x for n in names for x in arm_chunks(n)]
    play(names, cl, f"{TAG}_{cell}", "f247fresh_*.tsv")
    print(f"T247_JUDGE_DONE {cell}: {' '.join(names)}", flush=True)


# ---------------------------------------------------------------- the analysis

def sign(cell, x):
    return int(np.prod([1 if f in cell else -1 for f in x]))


def effects(y):
    """y: {(cell, epochs): Elo}. Effects are differences (+ level minus - level, averaged over everything else).
    Whole plots: the bases' means over both finishes; their error from the 4 interactions in WP_ERR (4 dof).
    Split plots: g = 1-epoch minus 2-epoch arm of each base; F = mean g, F x X = (F at X+) - (F at X-); their error
    from F x the 4 interactions in WP_ERR (4 dof). Every whole-plot contrast has the same variance, and so has every
    F x X contrast (each is +-1/4 over 8 bases); F's variance is a quarter of an F x X contrast's."""
    m = {c: (y[(c, 2)] + y[(c, 1)]) / 2 for c in CELLS}
    g = {c: y[(c, 1)] - y[(c, 2)] for c in CELLS}
    e = {x: sum(sign(c, x) * m[c] for c in CELLS) / 4 for x in WP}
    fx = {x: sum(sign(c, x) * g[c] for c in CELLS) / 4 for x in WP}
    f = sum(g.values()) / 8
    se_wp = float(np.sqrt(np.mean([e[x] ** 2 for x in WP_ERR])))
    se_fx = float(np.sqrt(np.mean([fx[x] ** 2 for x in WP_ERR])))
    return dict(E=e, FX=fx, F=f, se_wp=se_wp, se_fx=se_fx, se_f=se_fx / 2)


def verdict(est, se, plus="HELPS", minus="HURTS"):
    lo, hi = est - T4 * se, est + T4 * se
    return dict(est=est, se=se, ci95=[lo, hi], verdict=plus if lo > 0 else minus if hi < 0 else "NOT_SHOWN")


def table2x2(y):
    """Mean Elo of the 4 arms at each (W level, epochs), over D and R."""
    return {(wv, e): float(np.mean([y[(c, e)] for c in CELLS if ("W" in c) == wv])) for wv in (False, True)
            for e in EPOCHS}


def choose(ef, y):
    """The report's rule: D and R at the sign of their effects; W and the finish together at the best cell of the
    W x finish table (the one interaction the design names). Returns (cell, epochs)."""
    t = table2x2(y)
    wv, e = max(t, key=t.get)
    cell = "".join(f for f, on in (("D", ef["E"]["D"] > 0), ("W", wv), ("R", ef["E"]["R"] > 0)) if on) or "0"
    return cell, e


def arm_scores():
    import t240_frame_carryover as t240
    out = {}
    for c, e in ARMS:
        cl = arm_chunks(fin_name(c, e))
        if not all(t106.complete(t) for _, t in cl):
            raise SystemExit(f"{fin_name(c, e)}: frames incomplete")
        out[(c, e)] = t240.pair_scores(cl)
    if any(len(v) != PAIRS for v in out.values()):
        raise SystemExit(f"T247: {sorted({len(v) for v in out.values()})} opening pairs, expected {PAIRS} each")
    return out


def analyse(scores):
    import t240_frame_carryover as t240
    y = {k: float(t240.elo(v.mean())) for k, v in scores.items()}
    ef = effects(y)
    res = dict(arms={fin_name(c, e): dict(cell=c, epochs=e, elo=y[(c, e)]) for c, e in ARMS})
    res["effects"] = {x: verdict(ef["E"][x], ef["se_wp"]) for x in ("D", "W", "R")}
    res["effects"]["F (1 epoch - 2)"] = verdict(ef["F"], ef["se_f"])
    res["effects"]["W x F"] = verdict(ef["FX"]["W"], ef["se_fx"], "INTERACTS", "INTERACTS")
    res["sum D+W+R"] = verdict(ef["E"]["D"] + ef["E"]["W"] + ef["E"]["R"], ef["se_wp"] * 3 ** 0.5)
    res["descriptive"] = dict(
        whole_plot_interactions={x: ef["E"][x] for x in WP_ERR}, F_x={x: ef["FX"][x] for x in WP},
        se_wp=ef["se_wp"], se_fx=ef["se_fx"],
        table_W_by_epochs={f"W{'+' if k[0] else '-'} e{k[1]}": v for k, v in table2x2(y).items()},
        W_at_2_epochs=ef["E"]["W"] - ef["FX"]["W"] / 2, W_at_1_epoch=ef["E"]["W"] + ef["FX"]["W"] / 2)
    # games alone: every arm drawn with the same openings (bootstrap over the 1,200 opening pairs)
    idx = np.random.default_rng(BOOT_SEED).integers(0, PAIRS, size=(BOOT, PAIRS))
    boot = {k: t240.elo(v[idx].mean(axis=1)) for k, v in scores.items()}
    eb = [effects({k: float(v[i]) for k, v in boot.items()}) for i in range(BOOT)]
    game_wp = float(np.std([b["E"]["D"] for b in eb]))
    game_fx = float(np.std([b["FX"]["W"] for b in eb]))
    res["descriptive"]["games_only_sd"] = dict(whole_plot=game_wp, F_x=game_fx)
    # model parts (reviewer-stats: not "the seed noise" of Task 217; the 1-epoch arm is nearly the 2-epoch arm's
    # first epoch): var(F x X) = var(g)/2 and var(E_X) = var(m)/2, games taken out with the bootstrap
    pair2 = 2 * (ef["se_fx"] ** 2 - game_fx ** 2)    # within one base: the 1-epoch minus 2-epoch arm's difference
    base2 = 2 * (ef["se_wp"] ** 2 - game_wp ** 2)    # between bases: the mean of a base's 2 arms
    res["descriptive"]["model_sd_rough_4dof"] = dict(pair_difference=float(np.sqrt(max(pair2, 0))),
                                                     base_mean=float(np.sqrt(max(base2, 0))))
    vs = {}
    for c, e in ARMS:
        if (c, e) != ("0", 2):
            d = boot[(c, e)] - boot[("0", 2)]
            vs[fin_name(c, e)] = dict(point=y[(c, e)] - y[("0", 2)], games_ci=t240.ci(d))
    res["descriptive"]["arm_minus_F512"] = vs
    cell, e = choose(ef, y)
    res["chosen"] = fin_name(cell, e)
    res["chosen_cell"] = dict(cell=cell, epochs=e)
    return res


def decide(logs):
    res = analyse(arm_scores())
    res["sets"], res["anchors"] = SETS, ANCHORS
    (logs / "task247_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for n, a in res["arms"].items():
        print(f"T247_ARM {n} cell={a['cell']} e{a['epochs']} elo={a['elo']:+.1f} "
              f"vs_F512={res['descriptive']['arm_minus_F512'].get(n, {'point': 0.0})['point']:+.1f}", flush=True)
    for k, v in [*res["effects"].items(), ("sum D+W+R", res["sum D+W+R"])]:
        print(f"T247_EFFECT {k} {v['est']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] se={v['se']:.1f} "
              f"{v['verdict']}", flush=True)
    d = res["descriptive"]
    print(f"T247_NOISE se_wp={d['se_wp']:.1f} se_fx={d['se_fx']:.1f} games_only={d['games_only_sd']} "
          f"model_rough={d['model_sd_rough_4dof']}", flush=True)
    print(f"T247_CHOSEN {res['chosen']} ({res['chosen_cell']})", flush=True)
    return res


def confirm(logs):
    res = json.loads((logs / "task247_results.json").read_text(encoding="utf-8"))
    chosen = res["chosen"]
    if chosen == F512:
        print("T247_CONFIRM_SKIP the chosen recipe is F512's", flush=True)
        return
    names = [chosen, F512]
    cl = [x for n in names for x in arm_chunks(n, CONF)]
    fresh_check(logs, CONF, {t.name for _, t in cl})
    play(names, cl, f"{TAG}_confirm", "conf247fresh_*.tsv")
    print(f"T247_CONFIRM_JUDGED {chosen} and {F512}", flush=True)


def confirm_decide(logs):
    import t234_new_vs_f512 as t234
    res = json.loads((logs / "task247_results.json").read_text(encoding="utf-8"))
    chosen = res["chosen"]
    if chosen == F512:
        print("T247_CONFIRM_VERDICT NONE (the chosen recipe is F512's; nothing to confirm)", flush=True)
        return
    games = std_frame.CHUNK * sum(len(s) for s in CONF.values()) * len(ANCHORS)
    c = t234.checked_frames(logs, chosen, CONF, ANCHORS)
    b = t234.checked_frames(logs, F512, CONF, ANCHORS)
    if any(sum(len(r) for s in x.values() for r in s.values()) != games for x in (c, b)):
        raise SystemExit(f"expected {games} games per arm")
    routine, per, _ = t234.compare(t234.pick(c, ROUTINE), t234.pick(b, ROUTINE), "conf247fresh routine")
    micro, _, _ = t234.compare(t234.pick(c, ("micro",)), t234.pick(b, ("micro",)), "conf247fresh micro")
    all3, _, _ = t234.compare(c, b, "conf247fresh all anchors")
    verdict_ = "ADOPT_CANDIDATE" if routine["delta_elo"] > 0 and micro["delta_elo"] > 0 else "NOT_CONFIRMED"
    if chosen == t242.FINISHED and verdict_ == "ADOPT_CANDIDATE":   # Task 245 said NOT_CONFIRMED (reviewer-stats)
        verdict_ = "ADOPT_CANDIDATE_AFTER_PRIOR_FAIL"
    out = dict(chosen=chosen, sets=CONF, anchors=ANCHORS, routine=dict(pooled=routine, per_anchor=per), micro=micro,
               all_anchors=all3, verdict=verdict_)
    (logs / "task247_confirm.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    fmt = lambda d: f"{d['delta_elo']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"
    print(f"T247_CONFIRM {chosen} - F512 routine {fmt(routine)}; micro {fmt(micro)}; all anchors {fmt(all3)}",
          flush=True)
    print(f"T247_CONFIRM_VERDICT {verdict_} (routine point and micro point both > 0"
          + ("; the chosen model failed Task 245's confirmation: shown beside it, never pooled, the author decides)"
             if chosen == t242.FINISHED else ")"), flush=True)


# ---------------------------------------------------------------- checks

def synth(true, noise=None, rng=None):
    """Arms from effects: true = {"D": .., "W": .., "R": .., "F": .., "WF": ..} (differences)."""
    y = {}
    for c, e in ARMS:
        fl = 1 if e == 1 else -1
        v = sum(true.get(x, 0) / 2 * sign(c, x) for x in ("D", "W", "R")) + true.get("F", 0) / 2 * fl
        v += true.get("WF", 0) / 4 * sign(c, "W") * fl
        y[(c, e)] = v
    if noise:
        sb, sf = noise
        base = {c: rng.normal(0, sb) for c in CELLS}
        y = {k: v + base[k[0]] + rng.normal(0, sf) for k, v in y.items()}
    return y


def selftest(repo, data, logs):
    true = {"D": 10.0, "W": -4.0, "R": 3.0, "F": 5.0, "WF": 6.0}
    ef = effects(synth(true))
    got = (ef["E"]["D"], ef["E"]["W"], ef["E"]["R"], ef["F"], ef["FX"]["W"], ef["se_wp"], ef["se_fx"])
    assert np.allclose(got, (10, -4, 3, 5, 6, 0, 0)), got
    assert all(abs(ef["E"][x]) < 1e-12 for x in WP_ERR) and all(abs(ef["FX"][x]) < 1e-12 for x in ("D", "R", *WP_ERR))
    # the 16-arm contrast vectors are orthogonal
    vec = lambda f: np.array([f(c, e) for c, e in ARMS], dtype=float)
    vs = [vec(lambda c, e, x=x: sign(c, x) / 8) for x in WP] + \
         [vec(lambda c, e, x=x: sign(c, x) * (1 if e == 1 else -1) / 4) for x in WP] + \
         [vec(lambda c, e: (1 if e == 1 else -1) / 8)]
    gram = np.array([[a @ b for b in vs] for a in vs])
    assert np.allclose(gram - np.diag(np.diag(gram)), 0)
    # the error terms estimate the effects' variance under the model (sb base noise, sf per arm)
    rng = np.random.default_rng(5)
    sims = [effects(synth({}, (5.0, 9.0), rng)) for _ in range(20000)]
    v_wp = (5.0 ** 2 + 9.0 ** 2 / 2) / 2
    assert abs(np.var([s["E"]["D"] for s in sims]) / v_wp - 1) < 0.05
    assert abs(np.mean([s["se_wp"] ** 2 for s in sims]) / v_wp - 1) < 0.05
    assert abs(np.var([s["F"] for s in sims]) / (np.mean([s["se_f"] ** 2 for s in sims])) - 1) < 0.05
    assert abs(np.var([s["FX"]["W"] for s in sims]) / (np.mean([s["se_fx"] ** 2 for s in sims])) - 1) < 0.05
    rate = np.mean([abs(s["E"]["D"]) > T4 * s["se_wp"] for s in sims])
    assert abs(rate - 0.05) < 0.01, rate
    # the choice
    assert choose(effects(synth(true)), synth(true)) == ("DR", 1)   # table: W-e1 +3.0 > W+e1 +2.0 > W-e2 > W+e2
    t2 = {"D": -1.0, "W": 6.0, "R": 2.0, "F": -3.0, "WF": 0.0}
    assert choose(effects(synth(t2)), synth(t2)) == ("WR", 2)
    assert choose(effects(synth({"D": -1, "R": -1, "W": -1, "F": -1})), synth({"D": -1, "R": -1, "W": -1, "F": -1})) \
        == ("0", 2)
    assert verdict(5, 1)["verdict"] == "HELPS" and verdict(-5, 1)["verdict"] == "HURTS" and \
        verdict(2, 1)["verdict"] == "NOT_SHOWN"
    # names (docs/MODELS.md §1) and flags
    names = [fin_name(c, e) for c, e in ARMS]
    assert len(set(names)) == 16 and names[:4] == [F512, "task247_fin_e1", t242.FINISHED, "task247_fin_c0-31-e1"]
    assert fin_name("DWR", 2) == "task247_fin_c0-31-lrdecay-lam07" and base_name("WR") == "task247_base_lrdecay-lam07"
    assert len(new_models()) == 20 and len(set(new_models())) == 20
    assert base_extra("W") == [*w.WIDE, *W_FLAGS, "--seed", "20260622"]
    assert base_extra("DWR") == [*w.WIDE, *W_FLAGS, *R_FLAGS, "--seed", "20260627"]
    assert len({SEEDS[c] for c in CELLS if c not in ("0", "D")}) == 6 and SEEDS["0"] == SEEDS["D"] == 20260621
    for c in CELLS:
        paths = [t242.chunk_path(data, i) for i in chunks_of(c)]
        specs = ranges(paths, 4)
        assert len(specs) == (128 if "D" in c else 64) and all(str(t242.EXT_DIR) in s for s in specs[8:64])
    fa = fin_args(data, "W", 1)
    assert fa[-6:] == ["--epochs", "1", "--init-weights", data / "models/task247_base_lrdecay/nnue_final.pt",
                       "--seed", "20260622"]
    assert fin_args(data, "D", 1)[-2:] == ["--seed", "20260621"]
    # chunk lists: 24 per arm, same seeds across arms, never the routine sets, every chunk without carryover
    lists = {fin_name(c, e): arm_chunks(fin_name(c, e)) for c, e in ARMS}
    seeds = lambda cl: [x[0][x[0].index("--seed") + 1] for x in cl]
    first = seeds(next(iter(lists.values())))
    assert all(len(cl) == 24 and seeds(cl) == first for cl in lists.values())
    assert all(c[-2:] == ["--isready-each-game", "1"] for cl in lists.values() for c, _ in cl)
    assert len(all_arm_tsvs()) == 16 * 24 and all(x.startswith("f247fresh_") for x in all_arm_tsvs())
    conf = arm_chunks(F512, CONF)
    assert len(conf) == 24 and all(t.name.startswith("conf247fresh_") for _, t in conf)
    fresh_check(logs, SETS, all_arm_tsvs())
    fresh_check(logs, CONF, {t.name for n in names for _, t in arm_chunks(n, CONF)})
    # decide's arithmetic end to end on made-up per-opening scores (no NaN, JSON as written by decide)
    fake = {k: rng.binomial(2, 1 / (1 + 10 ** (-v / 400)), PAIRS) / 2 for k, v in
            synth({"D": 40, "W": -20, "F": 10}).items()}
    out = analyse(fake)
    json.dumps(out, allow_nan=False, default=str)
    assert out["chosen_cell"]["cell"][0] in "D0" and len(out["descriptive"]["arm_minus_F512"]) == 15
    # resume guards (gpt-6.1-sol, 1st round): a cut history.json, a cut nn.bin, an old RED in an earlier gate log
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "m"
        out.mkdir()
        assert not trained(out)
        (out / "history.json").write_text('{"run_identity": {}, "upd', encoding="utf-8")
        assert not trained(out) and not (out / "history.json").exists() and list(out.glob("history.json.cut-*"))
        (out / "history.json").write_text('{"run_identity": {}, "updates": 1}', encoding="utf-8")
        assert trained(out)
        calls, gate_says, real_run = [], ["RED\n"], t106.run

        def fake_run(command, log_path, *, cwd, env):   # appends to its log like t106.run
            calls.append(str(command[1]))
            if any("nnue_gate.sh" in str(c) for c in command):
                gate = Path(command[command.index("--work-dir") + 1])
                (gate / "eval").mkdir(parents=True, exist_ok=True)
                (gate / "eval/nn.bin").write_bytes(b"weights" * 1000)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(gate_says[0])
        t106.run = fake_run
        try:
            (tmp / "logs").mkdir()
            try:   # a failed attempt, then a good retry in the same second: separate logs, so the retry passes
                export("x", out, tmp, tmp / "logs", "py", repo, {})
                raise AssertionError("a RED gate must fail")
            except RuntimeError:
                pass
            gate_says[0] = "GREEN\nGREEN\n"
            export("x", out, tmp, tmp / "logs", "py", repo, {})
            assert len(list((tmp / "logs").glob("x_0cp_*.log"))) == 2
            calls.clear()
            assert exported_ok(tmp, "x")
            export("x", out, tmp, tmp / "logs", "py", repo, {})                # done: nothing runs
            assert len(calls) == 0
            nn = tmp / "eval_dirs/x/nn.bin"
            nn.write_bytes(nn.read_bytes()[:10])                               # a cut copy
            assert not exported_ok(tmp, "x")
            export("x", out, tmp, tmp / "logs", "py", repo, {})
            assert exported_ok(tmp, "x") and len(calls) == 2 and not (tmp / "eval_dirs/x/nn.bin.part").exists()
        finally:
            t106.run = real_run
    # the checks the new models must pass, on Task 242's reused base (against itself) and finish (against F512)
    check_base(data, repo, "D")
    check_finish(data, "D", 2)
    print(f"T247_SELFTEST_OK effects, orthogonality, error terms (5% rate {rate:.3f}), choice, resume guards, names, flags, "
          f"chunk lists (16 x 24, sets {list(SETS)} / {list(CONF)} fresh)", flush=True)


def power(sims=40000, seed=1):
    """Power of the t(4) rule and P(point > 0) for one base effect, game SD 7.7 per arm (Task 245: all anchors,
    2,400 games), finish-seed SD 5 (Task 217), base-seed SD 0 / 5 / 10 (unmeasured)."""
    rng = np.random.default_rng(seed)
    x = np.array(list(itertools.product([-1, 1], repeat=3)))   # D, W, R
    rows = []
    for sb in (0.0, 5.0, 10.0):
        for eff in (0.0, 10.0, 15.0, 20.0):
            yb = rng.normal(0, sb, (sims, 8)) + (x[:, 0] > 0) * eff
            yy = yb[:, :, None] + rng.normal(0, np.hypot(5.0, 7.7), (sims, 8, 2))
            m = yy.mean(axis=2)
            con = lambda v: (m * (v > 0)).sum(1) / 4 - (m * (v < 0)).sum(1) / 4
            d = con(x[:, 0])
            se = np.sqrt(np.mean([con(x[:, 0] * x[:, 1]) ** 2, con(x[:, 0] * x[:, 2]) ** 2,
                                  con(x[:, 1] * x[:, 2]) ** 2, con(x[:, 0] * x[:, 1] * x[:, 2]) ** 2], axis=0))
            se_true = np.sqrt((sb ** 2 + (25 + 7.7 ** 2) / 2) / 2)
            rows.append((sb, eff, se_true, float((d - T4 * se > 0).mean()), float((d > 0).mean()),
                         float((d + T4 * se < 0).mean())))
            print(f"T247_POWER base_sd={sb:.0f} effect={eff:+.0f} se={se_true:.1f} helps={rows[-1][3]:.2f} "
                  f"point>0={rows[-1][4]:.2f} hurts={rows[-1][5]:.3f}", flush=True)
    return rows


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        verify(repo, data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "judge":
        judge(sys.argv[2], logs)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "confirm":
        confirm(logs)
    elif cmd == "confirm-decide":
        confirm_decide(logs)
    elif cmd == "selftest":
        selftest(repo, data, logs)
    elif cmd == "power":
        power()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
