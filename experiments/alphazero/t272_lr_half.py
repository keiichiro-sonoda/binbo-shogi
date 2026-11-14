#!/usr/bin/env python3
"""Task 272: does ONE epoch at twice the learning rate reach the current two-epoch base? (reports/task272_lr_half_time.md)

Bases on Task 247's cell W recipe (HalfKP 512x2-8-96, chunks 0-15 = 1,023,200,000 positions, lr decayed linearly to
1%, lazy Adam), changing only the epochs and the starting learning rate, two seeds per arm:

    R2  2 epochs, lr 6e-5    seed 20260622 = task247_base_lrdecay (trained 11/3, reused), seed 20272002 new
    H1  1 epoch,  lr 1.2e-4  both seeds new
    L1  1 epoch,  lr 6e-5    both seeds new

Every base gets the adopted eval's finish (t247.fin_args("W", 2)) with the base's seed. New runs use
--lazy-ft-kernel (Task 271: the same bits, about 2.4x faster).

    python t272_lr_half.py verify     hash chunks 0-15 once (stamps for train)
    python t272_lr_half.py train      the five new bases, their finishes and exports, in the report's order
    python t272_lr_half.py selftest   names, arguments (no GPU)

    python t272_lr_half.py enqueue first|rest   one Xeon queue job: first = xeon-first then interim (once H1 seed 1
                                      is exported); rest = xeon-rest then decide (once the arms it needs are exported)
    python t272_lr_half.py xeon-first H1 seed 1's 48 chunks on the Xeon
    python t272_lr_half.py interim    the one interim look (written once): STOP or CONTINUE
    python t272_lr_half.py xeon-rest  on STOP only L1 seed 1, otherwise the other four arms
    python t272_lr_half.py decide     the reading (written once)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task272"
WORK = "work/task272"
CELL = "W"                                         # Task 247's cell: chunks 0-15, lr decay
CHUNKS = list(t247.chunks_of(CELL))                # 0 .. 15
CTRL_BASE = t247.base_name(CELL)                   # task247_base_lrdecay (R2, seed 20260622)
REF = t247.fin_name(CELL, 2)                       # task247_fin_lrdecay
SEEDS = {"s1": 20260622, "s2": 20272002}
KINDS = {  # kind -> (epochs, starting lr as the command line writes it, its float)
    "e2": (2, "6e-5", 6e-5),
    "e1-lr2x": (1, "1.2e-4", 1.2e-4),
    "e1": (1, "6e-5", 6e-5),
}
ROLE = {"e2": "R2", "e1-lr2x": "H1", "e1": "L1"}
ORDER = [("e1-lr2x", "s1"), ("e1", "s1"), ("e1-lr2x", "s2"), ("e1", "s2"), ("e2", "s2")]   # the new runs, in order
KERNEL = "--lazy-ft-kernel"
DIVERGED = 2.0     # report section 4: H1's first chunk train_loss at or above this multiple of the current recipe's


def base_name(kind, s):
    return CTRL_BASE if (kind, s) == ("e2", "s1") else f"{TAG}_base_{kind}-{s}"


def fin_name(kind, s):
    return REF if (kind, s) == ("e2", "s1") else f"{TAG}_fin_{kind}-{s}"


def replace_one(args, flag, value):
    a = [str(x) for x in args]
    if a.count(flag) != 1:
        raise RuntimeError(f"expected exactly one {flag}")
    out = list(args)
    out[a.index(flag) + 1] = value
    return out


def base_args(data, kind, s):
    """t247's cell-W base command (as t269 builds it) with the epochs, the starting lr and the seed of this arm."""
    epochs, lr, _ = KINDS[kind]
    paths = [t242.chunk_path(data, i) for i in CHUNKS]
    a = w.base_args(data, ranges(paths, 4), epochs, replace_one(t247.base_extra(CELL), "--seed", str(SEEDS[s])))
    return [*replace_one(a, "--lr", lr), KERNEL]


def fin_args(data, kind, s):
    a = replace_one(t247.fin_args(data, CELL, 2), "--seed", str(SEEDS[s]))
    return [*replace_one(a, "--init-weights", data / "models" / base_name(kind, s) / "nnue_final.pt"), KERNEL]


def verify(repo, data):
    want = t242.table(repo)
    stamp = {}
    for i in CHUNKS:
        p = t242.chunk_path(data, i)
        if t242.sha256(p) != want[i]:
            raise SystemExit(f"T272: chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        st = p.stat()
        stamp[p.name] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
    (data / WORK).mkdir(parents=True, exist_ok=True)
    (data / WORK / "chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T272_VERIFY_DONE {len(stamp)} chunks match", flush=True)


def check_base(data, repo, kind, s):
    """Only the output, the seed, the epochs and the starting lr may differ from task247_base_lrdecay."""
    epochs, _, lr = KINDS[kind]
    name = base_name(kind, s)
    mine, ctrl = t258.history(data, name), t258.history(data, CTRL_BASE)
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in CHUNKS})
    a, b = mine["run_identity"], ctrl["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "seed", "epochs", "lr") and a.get(k) != b.get(k)]
    if (a.get("seed"), a.get("epochs"), a.get("lr")) != (SEEDS[s], epochs, lr):
        bad.append(f"seed/epochs/lr {a.get('seed')}/{a.get('epochs')}/{a.get('lr')}")
    if (b.get("seed"), b.get("epochs"), b.get("lr")) != (SEEDS["s1"], 2, 6e-5):
        bad.append("the control is not seed 20260622, 2 epochs, lr 6e-5")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    if (mine["epochs"], mine["lr"], mine["batch_size"], mine["n_train"]) != (epochs, lr, ctrl["batch_size"], ctrl["n_train"]):
        bad.append(f"top epochs/lr/batch/n_train {mine['epochs']}/{mine['lr']}/{mine['batch_size']}/{mine['n_train']}")
    if mine["updates"] * 2 != ctrl["updates"] * epochs or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"updates {mine['updates']} (control {ctrl['updates']})")
    if bad:
        raise RuntimeError(f"{name} is not task247_base_lrdecay's recipe with {kind} / {s}: {bad}")


def check_finish(data, kind, s):
    name = fin_name(kind, s)
    mine, ref = t258.history(data, name), t258.history(data, REF)
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "init_weights", "seed") and a.get(k) != b.get(k)]
    if a["seed"] != SEEDS[s] or a["init_weights"] != str(data / "models" / base_name(kind, s) / "nnue_final.pt"):
        bad.append(f"seed/init_weights {a['seed']} {a['init_weights']}")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{name} is not task247_fin_lrdecay's finish on {base_name(kind, s)}: {bad}")


def export(name, model_dir, data, logs, py, repo, env):
    old = t247.WORK
    t247.WORK = WORK
    try:
        return t247.export(name, model_dir, data, logs, py, repo, env)
    finally:
        t247.WORK = old


def exported_ok(data, name):
    p = data / WORK / "exports.json"
    stamps = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return stamps.get(name) == t242.sha256(data / "eval_dirs" / name / "nn.bin")


def first_chunk_loss(logs, name):
    """train_loss of epoch 1's first chunk from the model's training log (the last such line: resumes append)."""
    found = None
    for line in (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("epoch=1 chunk=1/") and "train_loss=" in line:
            found = float(line.rsplit("train_loss=", 1)[1])
    if found is None:
        raise RuntimeError(f"{name}: no first-chunk train_loss in its log")
    return found


def check_finite(data, name):
    """Every loss the trainer recorded for this model is a finite number: each epoch's train and validation loss,
    each chunk's train loss, and the best validation loss (which stays inf if every validation was NaN)."""
    h = t258.history(data, name)
    vals = [h.get("best_val_loss")]
    for e in h["history"]:
        vals += [e.get("train_loss"), e.get("val_loss"), *(c.get("train_loss") for c in e.get("chunks", []))]
    bad = [v for v in vals if not isinstance(v, (int, float)) or not math.isfinite(v)]
    if bad or len(h["history"]) != h["epochs"]:
        raise RuntimeError(f"T272: {name} has a non-finite or missing loss (report section 4): {bad[:3]}; "
                           f"stop and report to the author")
    print(f"T272_FINITE {name} losses={len(vals)} best_val={h['best_val_loss']:.6f}", flush=True)


def check_not_diverged(logs, s):
    """Report section 4: H1's first chunk train_loss must be below DIVERGED x the current recipe's first chunk
    (task247_base_lrdecay, 0.030592). Called right after an H1 base is trained (it already passed check_finite),
    before its export and finish; a failure stops everything (the reading is then HALF_TIME_FAILS, unstable)."""
    h1, ref = first_chunk_loss(logs, base_name("e1-lr2x", s)), first_chunk_loss(logs, CTRL_BASE)
    ok = math.isfinite(h1) and math.isfinite(ref) and abs(ref - 0.030592335) < 1e-9 and h1 < DIVERGED * ref
    print(f"T272_DIVERGENCE_CHECK {s} h1_first={h1:.6f} ref_first={ref:.6f} -> {'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T272: H1 {s} looks diverged (report section 4: HALF_TIME_FAILS, unstable); "
                           f"stop and report to the author")


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    stamp = json.loads((data / WORK / "chunks.json").read_text(encoding="utf-8"))
    env = dict(os.environ, PYTHONPATH=str(repo))
    for kind, s in ORDER:
        base, fin = base_name(kind, s), fin_name(kind, s)
        out = data / "models" / base
        if not t247.trained(out):
            changed = [p.name for p in (t242.chunk_path(data, i) for i in CHUNKS) if not p.exists() or p.name not in stamp
                       or (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
            if changed:
                raise RuntimeError(f"chunks not as verify hashed them (run verify): {changed}")
            secs = w.run_train(py, logs, repo, env, out, base_args(data, kind, s), base)
            print(f"T272_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
        check_finite(data, base)                      # before any export or finish of this base
        check_base(data, repo, kind, s)
        if kind == "e1-lr2x":
            check_not_diverged(logs, s)
        export(base, out, data, logs, py, repo, env)
        fout = data / "models" / fin
        if not t247.trained(fout):
            secs = w.run_train(py, logs, repo, env, fout, fin_args(data, kind, s), fin)
            print(f"T272_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        check_finite(data, fin)
        check_finish(data, kind, s)
        export(fin, fout, data, logs, py, repo, env)
    print("T272_TRAIN_DONE", flush=True)


# ---------------------------------------------------------------- games (report section 2)
PREFIX = "t272_"
N_CHUNKS = 48                                      # 3 sets x 8 chunks x 2 anchors, as Task 269's frame
N_PAIRS = N_CHUNKS * (std_frame.CHUNK // 2)        # 2,400
SIGMA_FLOOR = 5.4                                  # one base's training noise (Task 247, rough)
SIGMA_ONE = 8.64                                   # Task 269 stage 2's measured one-model seed SD (the interim look)
CANDIDATE_LINE = -5.0
BOOT, BOOT_SEED = 10000, 20721112
ARMS = {f"{ROLE[k]}_{s}": fin_name(k, s) for k in KINDS for s in SEEDS}     # R2_s1 is task247_fin_lrdecay
NEW = [fin_name(k, s) for k, s in ORDER]                                    # the five arms to play, training order
INTERIM, RESULTS = "task272_interim.json", "task272_results.json"
QUEUE = {  # one queue job per stage; the second command runs only if the first succeeded (set -e)
    "first": ("360_t272_first.sh", ("xeon-first", "interim")),     # once H1 seed 1 is exported
    "rest": ("362_t272_rest.sh", ("xeon-rest", "decide")),         # once the arms xeon-rest needs are exported
}


def ref_chunks():
    import t269_progress as t269
    assert t269.REF == REF
    return t269.ref_chunks()


def my_chunks(fin):
    """The reference arm's 48 commands with only the eval directory and the file name changed."""
    import t257_guarded512 as t257
    import t269_progress as t269
    _repo, data, *_ = std_frame.paths()
    out = []
    for c, t in ref_chunks():
        a = [str(x) for x in c]
        if a[a.index("--a-bin") + 1] != str(data / t257.ENGINE) or a[a.index("--a-eval") + 1] != str(data / "eval_dirs" / REF):
            raise SystemExit(f"T272: {t.name} is not the reference arm on the wide AVX2 build")
        a[a.index("--a-eval") + 1] = str(data / "eval_dirs" / fin)
        out.append((a, t.with_name(PREFIX + t269.ref_name(t).replace(REF, fin))))
    return out


def check_pairs(fin):
    _repo, data, *_ = std_frame.paths()
    mine, theirs = my_chunks(fin), ref_chunks()
    if len(mine) != N_CHUNKS or len(theirs) != N_CHUNKS or len({t.name for _, t in mine}) != N_CHUNKS:
        raise SystemExit(f"T272: not {N_CHUNKS} distinct chunks on each side")
    for (ca, ta), (cb, tb) in zip(mine, theirs):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        if len(a) != len(b) or [(x, y) for x, y in zip(a, b) if x != y] != [
                (str(data / "eval_dirs" / fin), str(data / "eval_dirs" / REF))]:
            raise SystemExit(f"T272: {ta.name} differs from {tb.name} in more than the eval")
        if fin not in ta.name or not ta.name.startswith(PREFIX) or ta == tb:
            raise SystemExit(f"T272: bad file name {ta.name}")
    return mine, theirs


def read_json(logs, name):
    p = logs / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_once(logs, name, res):
    """A results file is written once (hard link: fails if it exists)."""
    tmp = (logs / name).with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    os.link(tmp, logs / name)
    os.unlink(tmp)


def xeon(fin):
    """One finished arm's 48 chunks on the Xeon with Task 250's reviewed lock and remote-run code (as t258.xeon)."""
    import signal
    import t106_filter as t106
    import t257_guarded512 as t257
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _repo, data, _logs, *_ = std_frame.paths()
    mine, theirs = check_pairs(fin)
    if any(not t106.complete(t) for _, t in theirs):
        raise SystemExit("T272: the reference arm's chunks on f247fresh / cf570 / cf571 are not all there")
    if not exported_ok(data, fin):
        raise SystemExit(f"T272: eval_dirs/{fin}/nn.bin is not the exported file")
    if all(t106.complete(t) for _, t in mine):
        print(f"T272_ARM_ALREADY_DONE {fin}", flush=True)
        return
    t257.check_frame()
    t257.check_frame_xeon()
    R = xeon_frame.REMOTE
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{fin}", f"{xeon_frame.HOST}:{R}/"], check=True)
    got = xeon_frame.ssh(f"sha256sum {R}/eval_dirs/{fin}/nn.bin | cut -c1-64", check=False, capture=True).stdout.split()
    if got != [t242.sha256(data / "eval_dirs" / fin / "nn.bin")]:
        raise SystemExit(f"T272: eval_dirs/{fin}/nn.bin on the Xeon is not the file here")
    g = t257.g
    g.t250.PREFIX = PREFIX
    rc = xeon_frame.ssh(f"for d in {R}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|*/task258_*|*/task260_*|"
                        f"*/task262_*|*/task265_*|*/task266_*|*/task269_*|*/task272_*) "
                        f"{g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T272_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")
    g.t250.pre_import(xeon_frame, mine, f"task272_{fin}_answer")
    g.t250.remote_run(xeon_frame, fin, mine, xeon_frame.PARALLEL, f"task272_{fin}_answer")
    missing = [t.name for _, t in mine if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T272_MISSING {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
    print(f"T272_ARM_DONE {fin}", flush=True)


def xeon_first():
    """The interim look's arm: H1 seed 1."""
    xeon(ARMS["H1_s1"])


def xeon_rest(logs):
    """After the interim look: on STOP only L1 seed 1 (descriptive B); otherwise the other four arms. An arm that is
    not exported yet stops this job with a message (requeue it when the training is over)."""
    _repo, data, *_ = std_frame.paths()
    look = read_json(logs, INTERIM)
    if look is None:
        raise SystemExit("T272: the interim look has not run")
    todo = [ARMS["L1_s1"]] if look["stop"] else [f for f in NEW if f != ARMS["H1_s1"]]
    for fin in todo:
        if not exported_ok(data, fin):
            raise SystemExit(f"T272_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue 362 and 363 later")
        xeon(fin)
    print(f"T272_XEON_REST_DONE stop={look['stop']} arms={len(todo)}", flush=True)


def load_scores(roles):
    """role -> per-pair scores on the pairs every listed arm finished (same openings, checked), and the pair count."""
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = ref_chunks()
    arms = {r: (theirs if ARMS[r] == REF else check_pairs(ARMS[r])[0]) for r in roles}
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T272_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for r, cl in arms.items():
        if ARMS[r] != REF:
            t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != N_PAIRS for v in sc.values()):
        raise SystemExit(f"T272: pairs {[len(v) for v in sc.values()]}, expected {N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def word(x, se):
    return "STRONGER" if x - 1.96 * se > 0 else ("WEAKER" if x + 1.96 * se < 0 else "NOT_SHOWN")


def interim_reading(scores, idx):
    """D1 = H1_s1 - R2_s1; SE1^2 = games^2 + 2 * 8.64^2; stop if D1 + 1.96 SE1 < 0 (report section 2)."""
    import numpy as np
    import t257_guarded512 as t257
    p, b = t257.g.t244.arm_boot(scores, idx)
    d = float(p["H1_s1"] - p["R2_s1"])
    se_games = float(np.std(b["H1_s1"] - b["R2_s1"]))
    se = float(np.hypot(se_games, np.sqrt(2) * SIGMA_ONE))
    return dict(d1=round(d, 2), se_games=round(se_games, 2), sigma_one=SIGMA_ONE, se1=round(se, 2),
                hi=round(d + 1.96 * se, 1), stop=bool(d + 1.96 * se < 0),
                elo={k: round(float(v), 2) for k, v in p.items()})


def interaction_ss(e):
    """Sum of squares of the arm x seed interaction of a [3 arms, 2 seeds, ...] table (2 dof)."""
    r = e - e.mean(axis=0, keepdims=True) - e.mean(axis=1, keepdims=True) + e.mean(axis=(0, 1), keepdims=True)
    return (r ** 2).sum(axis=(0, 1))


def classify(a_word, a_value):
    """Report section 2, on the UNROUNDED point estimate: FAILS if A is WEAKER; CANDIDATE if A is not WEAKER and
    its point estimate is at least -5; else NOT_SHOWN."""
    if a_word == "WEAKER":
        return "HALF_TIME_FAILS"
    return "HALF_TIME_CANDIDATE" if a_value >= CANDIDATE_LINE else "NOT_SHOWN"


def reading_from(p, b):
    """p: role -> Elo; b: role -> bootstrap Elo array (every arm resampled with the same draws).
    A = mean_s(H1 - R2), B = mean_s(H1 - L1), C = mean_s(L1 - R2), each +- 1.96 SE with SE^2 = games^2 + sigma^2,
    sigma = max(5.4, measured); measured^2 = the arm x seed interaction mean square (2 dof) minus the same mean
    square of the bootstrap deviations (its games part). Var(A)'s training part is 2 sigma^2 / 2 = sigma^2."""
    import numpy as np
    roles = ("R2", "H1", "L1")
    e = np.array([[p[f"{a}_{s}"] for s in SEEDS] for a in roles], dtype=float)        # [3, 2]
    eb = np.array([[b[f"{a}_{s}"] for s in SEEDS] for a in roles], dtype=float)       # [3, 2, boot]
    ms = float(interaction_ss(e)) / 2
    games_ms = float(np.mean(interaction_ss(eb - e[:, :, None]))) / 2
    measured = float(np.sqrt(max(0.0, ms - games_ms)))
    sigma = max(SIGMA_FLOOR, measured)
    out = dict(sigma_measured=round(measured, 2), sigma_floor=SIGMA_FLOOR, sigma=round(sigma, 2),
               interaction_ms=round(ms, 2), interaction_games_ms=round(games_ms, 2),
               elo={k: round(float(v), 2) for k, v in p.items()})
    ix = {a: i for i, a in enumerate(roles)}
    raw = {}
    for name, (x, y) in (("A", ("H1", "R2")), ("B", ("H1", "L1")), ("C", ("L1", "R2"))):
        per = e[ix[x]] - e[ix[y]]
        d = float(per.mean())
        se_games = float(np.std((eb[ix[x]] - eb[ix[y]]).mean(axis=0)))
        se = float(np.hypot(se_games, sigma))
        raw[name] = (d, word(d, se))
        out[name] = dict(value=round(d, 2), per_seed=[round(float(v), 2) for v in per], se_games=round(se_games, 2),
                         se=round(se, 2), lo=round(d - 1.96 * se, 1), hi=round(d + 1.96 * se, 1), word=raw[name][1])
    verdict = classify(raw["A"][1], raw["A"][0])
    out.update(verdict=verdict,
               next_stage_with_L1=bool(verdict == "HALF_TIME_CANDIDATE" and raw["C"][0] >= CANDIDATE_LINE),
               ask_author_lr_at_two_epochs=bool(raw["B"][1] == "STRONGER"))
    return out


def full_reading(scores, idx):
    import t257_guarded512 as t257
    return reading_from(*t257.g.t244.arm_boot(scores, idx))


def locked(logs, name, body):
    """Once: the results file stops a second run, an O_EXCL lock stops two at once."""
    if (logs / name).exists():
        raise SystemExit(f"T272: {logs / name} exists; it is written once")
    lock = logs / (name + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T272: {lock} exists; another run is reading (remove it by hand only if none is)")
    try:
        body()
    finally:
        os.close(fd)
        os.unlink(lock)


def boot_idx(m):
    import numpy as np
    return np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))


def interim(logs):
    def body():
        sc, m = load_scores(("H1_s1", "R2_s1"))
        res = dict(task=TAG, look="interim", arms={r: ARMS[r] for r in ("H1_s1", "R2_s1")}, pairs=m, boot=BOOT,
                   boot_seed=BOOT_SEED, **interim_reading(sc, boot_idx(m)), at=time.strftime("%F %T"),
                   note="stop: HALF_TIME_FAILS at the interim look; stop the training, play only L1 seed 1. "
                        "Otherwise nothing is read from this look.")
        write_once(logs, INTERIM, res)
        print(f"T272_INTERIM {'STOP' if res['stop'] else 'CONTINUE'} pairs={m} (the values are in {INTERIM}; on "
              f"CONTINUE they are not read before the final reading)", flush=True)
    locked(logs, INTERIM, body)


def decide(logs):
    def body():
        look = read_json(logs, INTERIM)
        if look is None:
            raise SystemExit("T272: the interim look has not run")
        if look["stop"]:
            sc, m = load_scores(("R2_s1", "H1_s1", "L1_s1"))
            import t257_guarded512 as t257
            import numpy as np
            p, b = t257.g.t244.arm_boot(sc, boot_idx(m))
            desc = {n: dict(value=round(float(p[x] - p[y]), 2), se_games=round(float(np.std(b[x] - b[y])), 2),
                            se_with_training=round(float(np.hypot(np.std(b[x] - b[y]), np.sqrt(2) * SIGMA_ONE)), 2))
                    for n, (x, y) in (("A_s1", ("H1_s1", "R2_s1")), ("B_s1", ("H1_s1", "L1_s1")),
                                      ("C_s1", ("L1_s1", "R2_s1")))}
            res = dict(task=TAG, verdict="HALF_TIME_FAILS", reason="interim look", interim=look, pairs=m,
                       descriptive_seed1=desc, elo={k: round(float(v), 2) for k, v in p.items()})
        else:
            sc, m = load_scores(tuple(ARMS))
            res = dict(task=TAG, reason="full reading", interim=look, pairs=m, dropped=N_PAIRS - m,
                       **full_reading(sc, boot_idx(m)))
        res.update(arms=ARMS, boot=BOOT, boot_seed=BOOT_SEED, at=time.strftime("%F %T"),
                   note="A = H1 - R2 (primary), B = H1 - L1, C = L1 - R2, means over the two seeds. HALF_TIME_FAILS: A "
                        "WEAKER (or the interim look); HALF_TIME_CANDIDATE: A not WEAKER and its point >= -5 (the next "
                        "stage is judged on NEW seeds only); else NOT_SHOWN: stop, add no seeds or games. FAILS is for "
                        "lr x2, linear decay, 1.02e9 positions, 100k nodes only. After a CONTINUE at the interim look "
                        "the descriptive A, B, C may sit 3-4 Elo high. A false FAILS at A = 0 is 2-8% depending on the "
                        "true training noise (report section 2).")
        write_once(logs, RESULTS, res)
        print(f"T272_RESULT {res['verdict']} " + (f"(interim d1={look['d1']:+.1f})" if look["stop"] else
              " ".join(f"{k}={res[k]['value']:+.1f}[{res[k]['lo']:+.1f},{res[k]['hi']:+.1f}]{res[k]['word']}" for k in "ABC")
              + f" sigma={res['sigma']}"), flush=True)
    locked(logs, RESULTS, body)


def enqueue(data, stage):
    """Queue one stage's job. Left alone if it is pending, running or done with rc 0; a FAILED record (rc != 0) is
    moved aside (kept, with a time stamp) and the job is queued again."""
    q = data / "work/queue/xeon"
    name, cmds = QUEUE[stage]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T272_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T272_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T272_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T272: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"$VENV_PY experiments/alphazero/t272_lr_half.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T272_ENQUEUED {job}", flush=True)


def selftest_reading():
    import numpy as np
    assert list(ARMS) == ["R2_s1", "R2_s2", "H1_s1", "H1_s2", "L1_s1", "L1_s2"] and ARMS["R2_s1"] == REF
    assert NEW == [ARMS[r] for r in ("H1_s1", "L1_s1", "H1_s2", "L1_s2", "R2_s2")] and REF not in NEW
    rng = np.random.default_rng(1)
    n = 2400

    def made(elos):   # per-pair scores in {0, .5, 1} whose mean is the given Elo against the anchors
        out = {}
        for r, x in elos.items():
            pwin = 1 / (1 + 10 ** (-x / 400))
            out[r] = rng.choice([0.0, 0.5, 1.0], size=n, p=[(1 - pwin) * 0.9, 0.1, pwin - 0.1 + (1 - pwin) * 0.1])
        return out
    idx = np.random.default_rng(2).integers(0, n, size=(2000, n))
    base = dict(R2_s1=170.0, R2_s2=190.0, H1_s1=170.0, H1_s2=190.0, L1_s1=170.0, L1_s2=190.0)
    r = full_reading(made(base), idx)                                   # a pure seed effect: sigma stays at the floor
    assert r["sigma"] == SIGMA_FLOOR and r["verdict"] in ("HALF_TIME_CANDIDATE", "NOT_SHOWN"), r
    assert abs(r["A"]["value"]) < 15 and 7 < r["A"]["se"] < 9.5, r["A"]
    far = dict(base, H1_s1=110.0, H1_s2=130.0, L1_s1=100.0, L1_s2=120.0)
    r = full_reading(made(far), idx)
    assert r["verdict"] == "HALF_TIME_FAILS" and r["A"]["word"] == "WEAKER" and r["C"]["word"] == "WEAKER", r
    good = dict(base, H1_s1=215.0, H1_s2=235.0)
    r = full_reading(made(good), idx)
    assert r["verdict"] == "HALF_TIME_CANDIDATE" and r["A"]["word"] == "STRONGER" and r["ask_author_lr_at_two_epochs"], r
    assert r["next_stage_with_L1"] == (r["C"]["value"] >= CANDIDATE_LINE)
    noisy = dict(R2_s1=170.0, R2_s2=170.0, H1_s1=215.0, H1_s2=125.0, L1_s1=170.0, L1_s2=170.0)   # arms disagree by seed
    r = full_reading(made(noisy), idx)
    assert r["sigma"] > 20 and r["A"]["word"] == "NOT_SHOWN", r
    assert r["verdict"] == ("HALF_TIME_CANDIDATE" if r["A"]["value"] >= CANDIDATE_LINE else "NOT_SHOWN")
    # exact arithmetic of the interaction and the words
    e = np.array([[0.0, 0.0], [10.0, -10.0], [0.0, 0.0]])
    assert abs(float(interaction_ss(e)) - 2 * ((10 - 10 / 3) ** 2) - 4 * ((10 / 3) ** 2)) < 1e-9
    assert float(interaction_ss(np.array([[1.0, 21.0], [5.0, 25.0], [-3.0, 17.0]]))) < 1e-18
    assert (word(10, 5), word(-10, 5), word(9.7, 5), word(-9.7, 5)) == ("STRONGER", "WEAKER", "NOT_SHOWN", "NOT_SHOWN")
    look = interim_reading(made(dict(H1_s1=110.0, R2_s1=170.0)), idx)
    assert look["stop"] and abs(look["se1"] - float(np.hypot(look["se_games"], np.sqrt(2) * 8.64))) < 0.02, look
    assert not interim_reading(made(dict(H1_s1=150.0, R2_s1=170.0)), idx)["stop"]
    # the candidate line is read on the unrounded value
    assert classify("NOT_SHOWN", -5.0037897) == "NOT_SHOWN" and classify("NOT_SHOWN", -5.0) == "HALF_TIME_CANDIDATE"
    assert classify("NOT_SHOWN", -4.9999) == "HALF_TIME_CANDIDATE" and classify("STRONGER", 30.0) == "HALF_TIME_CANDIDATE"
    assert classify("WEAKER", -4.0) == "HALF_TIME_FAILS" and classify("WEAKER", -40.0) == "HALF_TIME_FAILS"
    # exact numbers 1: no games noise at all (every bootstrap draw equals the point)
    tab = dict(R2_s1=170.0, R2_s2=170.0, H1_s1=215.0, H1_s2=125.0, L1_s1=170.0, L1_s2=170.0)
    r = reading_from(tab, {k: np.full(50, v) for k, v in tab.items()})
    assert r["interaction_games_ms"] == 0 and r["sigma_measured"] == round(float(np.sqrt(1350.0)), 2) == 36.74, r
    assert r["A"]["se_games"] == 0 and r["A"]["se"] == r["sigma"] == 36.74 and r["A"]["value"] == 0.0, r
    assert r["A"]["per_seed"] == [45.0, -45.0] and r["B"]["value"] == 0.0 and r["C"]["value"] == 0.0
    # the two lines at -5, through reading_from itself (no games noise: sigma is the floor, A is never WEAKER here)
    flat = lambda h1, l1: (lambda t: reading_from(t, {k: np.full(20, v) for k, v in t.items()}))(
        dict(R2_s1=170.0, R2_s2=170.0, H1_s1=h1, H1_s2=h1, L1_s1=l1, L1_s2=l1))
    for h1, l1, want, with_l1 in ((164.9962103, 165.0, "NOT_SHOWN", False), (165.0, 165.0, "HALF_TIME_CANDIDATE", True),
                                  (165.0001, 164.9962103, "HALF_TIME_CANDIDATE", False),
                                  (165.0, 165.0001, "HALF_TIME_CANDIDATE", True), (160.0, 165.0, "NOT_SHOWN", False)):
        r = flat(h1, l1)
        assert (r["verdict"], r["next_stage_with_L1"]) == (want, with_l1) and r["sigma"] == SIGMA_FLOOR, (h1, l1, r)
    assert flat(164.9962103, 165.0)["A"]["value"] == -5.0                # the rounded value would have passed the line
    # exact numbers 2: known point values and known bootstrap deviations, checked against separate formulas
    rg = np.random.default_rng(7)
    roles6 = list(tab)
    point = dict(zip(roles6, (171.0, 189.0, 150.0, 195.0, 140.0, 152.0)))
    dev = {k: rg.normal(0, 6.0, size=4000) for k in roles6}
    r = reading_from(point, {k: point[k] + dev[k] for k in roles6})
    seed_diff = lambda t: np.array([t["R2_s1"] - t["R2_s2"], t["H1_s1"] - t["H1_s2"], t["L1_s1"] - t["L1_s2"]])
    ss = lambda t: ((seed_diff(t) - seed_diff(t).mean(axis=0)) ** 2).sum(axis=0) / 2    # 3 x 2 interaction, another way
    want_ms, want_games = float(ss(point)) / 2, float(np.mean(ss(dev))) / 2
    assert abs(r["interaction_ms"] - want_ms) < 0.006 and abs(r["interaction_games_ms"] - want_games) < 0.006, r
    assert 30.0 < want_games < 42.0                                  # about one cell's variance (36)
    want_sigma = max(SIGMA_FLOOR, float(np.sqrt(max(0.0, want_ms - want_games))))
    assert abs(r["sigma"] - want_sigma) < 0.006 and want_sigma > SIGMA_FLOOR, (r["sigma"], want_sigma)
    for nm, (x, y) in (("A", ("H1", "R2")), ("B", ("H1", "L1")), ("C", ("L1", "R2"))):
        val = (point[f"{x}_s1"] - point[f"{y}_s1"] + point[f"{x}_s2"] - point[f"{y}_s2"]) / 2
        g2 = float(np.var((dev[f"{x}_s1"] - dev[f"{y}_s1"] + dev[f"{x}_s2"] - dev[f"{y}_s2"]) / 2))
        assert abs(r[nm]["value"] - val) < 0.006 and abs(r[nm]["se_games"] - np.sqrt(g2)) < 0.006, (nm, r[nm])
        assert abs(r[nm]["se"] - np.sqrt(g2 + want_sigma ** 2)) < 0.011, (nm, r[nm])
        assert 5.5 < r[nm]["se_games"] < 6.5                          # sqrt(4 x 36 / 4) = 6
    look0 = interim_reading({k: np.full(n, 0.5 + (0.1 if k == "R2_s1" else 0.0)) for k in ("H1_s1", "R2_s1")}, idx)
    assert look0["se_games"] == 0 and look0["se1"] == round(float(np.sqrt(2) * 8.64), 2) == 12.22, look0
    for fin in NEW:                                                     # the real commands: only the eval differs
        check_pairs(fin)
    print("T272_SELFTEST_READING ok")


def selftest(data):
    names = [base_name(k, s) for k in KINDS for s in SEEDS] + [fin_name(k, s) for k in KINDS for s in SEEDS]
    assert len(set(names)) == 12 and names.count(CTRL_BASE) == 1 and names.count(REF) == 1
    assert [(k, s) for k, s in ORDER] == [("e1-lr2x", "s1"), ("e1", "s1"), ("e1-lr2x", "s2"), ("e1", "s2"), ("e2", "s2")]
    assert ("e2", "s1") not in ORDER and len(ORDER) == 5
    ctrl = [str(x) for x in w.base_args(data, ranges([t242.chunk_path(data, i) for i in CHUNKS], 4), 2,
                                        t247.base_extra(CELL))]
    assert ctrl[ctrl.index("--seed") + 1] == "20260622" and ctrl[ctrl.index("--lr") + 1] == "6e-5"
    for kind, (epochs, lr, lrf) in KINDS.items():
        assert float(lr) == lrf
        for s, seed in SEEDS.items():
            a = [str(x) for x in base_args(data, kind, s)]
            assert a[-1] == KERNEL and len(a) == len(ctrl) + 1
            diff = {ctrl[i - 1]: (x, y) for i, (x, y) in enumerate(zip(ctrl, a)) if x != y}
            want = {}
            if epochs != 2:
                want["--epochs"] = ("2", "1")
            if lr != "6e-5":
                want["--lr"] = ("6e-5", lr)
            if seed != 20260622:
                want["--seed"] = ("20260622", str(seed))
            assert diff == want, (kind, s, diff)
            f = [str(x) for x in fin_args(data, kind, s)]
            g = [str(x) for x in t247.fin_args(data, CELL, 2)]
            fd = {g[i - 1]: y for i, (x, y) in enumerate(zip(g, f)) if x != y}
            assert f[-1] == KERNEL and len(f) == len(g) + 1
            assert set(fd) <= {"--seed", "--init-weights"} and f[f.index("--seed") + 1] == str(seed)
            assert f[f.index("--init-weights") + 1] == str(data / "models" / base_name(kind, s) / "nnue_final.pt")
    # the e2 / s1 command is the control's own command plus the kernel flag
    assert [str(x) for x in base_args(data, "e2", "s1")][:-1] == ctrl
    check_finite(data, CTRL_BASE)
    check_finite(data, REF)
    _repo, _data, logs, *_ = std_frame.paths()
    assert abs(first_chunk_loss(logs, CTRL_BASE) - 0.030592335) < 1e-9
    real = t258.history
    try:
        for breakit in (lambda h: h.update(best_val_loss=float("inf")),
                        lambda h: h["history"][-1].update(val_loss=float("nan")),
                        lambda h: h["history"][0]["chunks"][3].update(train_loss=float("nan")),
                        lambda h: h["history"].pop()):
            made = real(data, CTRL_BASE)
            breakit(made)
            t258.history = lambda _d, _n, made=made: made
            try:
                check_finite(data, "made-up")
            except RuntimeError:
                continue
            raise AssertionError("check_finite passed a broken history")
    finally:
        t258.history = real
    selftest_reading()
    print("T272_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        verify(repo, data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "selftest":
        selftest(data)
    elif cmd == "enqueue" and len(sys.argv) > 2 and sys.argv[2] in QUEUE:
        enqueue(data, sys.argv[2])
    elif cmd == "xeon-first":
        xeon_first()
    elif cmd == "interim":
        interim(logs)
    elif cmd == "xeon-rest":
        xeon_rest(logs)
    elif cmd == "decide":
        decide(logs)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
