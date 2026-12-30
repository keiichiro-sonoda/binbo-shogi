#!/usr/bin/env python3
"""Task 262: does the adopted eval's own self-play (Task 261) make a better finish than Task 204's (D16_new vs itself)?
(reports/task262_finish_sp261.md)

One base, chosen once by the rule of Task 261 §5 (`choose-base`): task247_base_c0-31-lrdecay (the adopted eval's
base) unless Task 260's base passed its judging, its confirmation and the author's adoption.
Sixteen finishes of that base with the adopted eval's finish recipe (t258.fin_args: lr 1e-5, 2 epochs, ...), eight
seeds in each group, the same eight seeds in both (the author, 11/9: 8 per group at 2,400 pairs, not 4 at 4,800):
  sp261  Task 261's self-play (the adopted eval vs itself), 30% result premixed, masked to Task 202's 9,770,993 rows
         (numpy seed 262), + the Suisho5 validation 7.24M (P) -> work/task262/F261.json
  sp204  Task 204's self-play, exactly the adopted eval's manifest (work/task205/F204.json)
Judged on Task 260's answer frame (Xeon, wide AVX2 build, 100k nodes, tanuki 56k / aoba 20k) on its three new sets
cf600-602, 2,400 opening pairs per arm. Δ = mean Elo of the sp261 arms - mean Elo of the sp204 arms; its SE adds the
games (bootstrap over the shared opening pairs) and the training noise (per-arm SD = max(5.4, the 14-dof estimate)).
Δ's 95% interval: low > 0 -> STRONGER, high < 0 -> WEAKER, else NOT_SHOWN.

    python t262_finish_sp.py choose-base [--confirm <json> --author adopted|not-adopted '<words>']
                                         once, after Task 260's verdict: derives the base by Task 261 §5's
                                         rule from the records and writes work/task262/base.json
    python t262_finish_sp.py train       manifest, 16 finishes, exports, then the Xeon queue jobs (xeon, decide)
    python t262_finish_sp.py xeon        the 16 arms' 48 chunks each on the Xeon (a queue job)
    python t262_finish_sp.py decide      the verdict (once)
    python t262_finish_sp.py preflight   names, pairs, frames (no games)
    python t262_finish_sp.py selftest    names, args, the verdict on made-up numbers
    python t262_finish_sp.py power       the report's power table (simulation)
"""

from __future__ import annotations

import json
import os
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
from t172_build import dump, part_record, premix  # noqa: E402

TAG = "task262"
PREFIX = "t262_"
WORK = "work/task262"
ADOPTED = t258.ADOPTED                                   # task247_fin_c0-31-lrdecay (its finish recipe and manifest)
BASES = {"t247": t258.CTRL_BASE, "t260": t260.BASE}     # task247_base_c0-31-lrdecay, task260_base_c64x2-lrdecay
SEEDS = tuple(range(20272621, 20272629))                # 8 seeds, shared by both groups
GROUPS = ("sp261", "sp204")                              # new material first
KEEP = 9_770_993                                         # Task 202 / 205 / 208's self-play rows
MASK_SEED = 262
F204 = "work/task205/F204.json"
SETS = dict(t260.SETS_NEW)                               # cf600, cf601, cf602 (Task 260's new sets)
ROUTINE = dict(std_frame.ANCHORS_TASK203)                        # tanuki 56k, aoba 20k
N_PAIRS = len(SETS) * t260.PER_SET                       # 2,400
N_CHUNKS = len(SETS) * 8 * len(ROUTINE)                  # 48 per arm
N_ARMS = len(SEEDS) * len(GROUPS)                         # 16
SIGMA_SEED = 5.4      # floor: Task 247's between-base SD (4 dof; includes base noise, so large for a finish alone)
BOOT, BOOT_SEED = 10000, 20621109
RESULTS = "task262_results.json"
LOCK = "task262_decide.lock"


def arm_name(group, i):
    return f"{TAG}_fin_{group}-s{i + 1}"


def arms():
    """Interleaved, so a cut run has both groups: sp261-s1, sp204-s1, sp261-s2, ... (16 arms)"""
    return [(arm_name(g, i), g, s) for i, s in enumerate(SEEDS) for g in GROUPS]


# ---------------------------------------------------------------- base and manifests
T260_RESULTS = "task260_results.json"                    # Task 260's decide (logs/)
CONFIRM_TASK = "task260_confirm"                         # the confirmation runner (written if Task 260 is STRONGER)
CONFIRM_VERDICTS = ("ADOPT_CANDIDATE", "NOT_CONFIRMED")   # must write task, candidate, ref and one of these


def derive_base(logs, confirm=None, author=None):
    """Task 261 §5's rule, from the records: Task 260's main verdict not STRONGER -> the adopted base (t247). STRONGER
    -> Task 260's base only if its confirmation's results say ADOPT_CANDIDATE and the author adopted it (recorded with
    the author's words); otherwise t247. Returns (base, evidence)."""
    p = logs / T260_RESULTS
    if not p.exists():
        raise SystemExit(f"T262: {p} is not there yet; the base waits for Task 260's verdict")
    v = json.loads(p.read_text(encoding="utf-8"))["verdict"]
    ev = dict(t260_results=str(p), t260_results_sha256=t242.sha256(p), t260_verdict=v)
    if v != "STRONGER":
        if confirm is not None or author is not None:
            raise SystemExit(f"T262: Task 260 is {v}; the rule takes the adopted base, no confirmation or author record")
        return BASES["t247"], ev
    if confirm is None or author is None or author[0] not in ("adopted", "not-adopted") or not author[1].strip():
        raise SystemExit("T262: Task 260 is STRONGER: pass --confirm <its confirmation's results.json> and "
                         "--author adopted|not-adopted '<the author's words and time>'")
    c = Path(confirm)
    rec = json.loads(c.read_text(encoding="utf-8"))
    want = dict(task=CONFIRM_TASK, candidate=t260.FIN, ref=ADOPTED)
    if any(rec.get(k) != v for k, v in want.items()) or rec.get("verdict") not in CONFIRM_VERDICTS:
        raise SystemExit(f"T262: {c} is not Task 260's finished confirmation ({want}, verdict in {CONFIRM_VERDICTS}): "
                         f"{ {k: rec.get(k) for k in (*want, 'verdict')} }")
    cv = rec["verdict"]
    ev.update(confirm=str(c), confirm_sha256=t242.sha256(c), confirm_verdict=cv, author=author[0], author_quote=author[1])
    ok = cv == "ADOPT_CANDIDATE" and author[0] == "adopted"
    return (BASES["t260"] if ok else BASES["t247"]), ev


def chosen_base(data, logs=None):
    """base.json, checked again against the records it was derived from (they must not have changed)."""
    if logs is None:
        _repo, _data, logs, *_ = std_frame.paths()
    p = data / WORK / "base.json"
    if not p.exists():
        raise SystemExit("T262: no base chosen yet (choose-base, after Task 260's verdict; reports/task262 §3)")
    b = json.loads(p.read_text(encoding="utf-8"))
    ev = b.get("evidence", {})
    conf = ev.get("confirm")
    auth = (ev["author"], ev["author_quote"]) if "author" in ev else None
    base, ev2 = derive_base(logs, conf, auth)
    if base != b.get("base") or ev2 != ev:
        raise SystemExit(f"T262: {p} does not follow from the records now ({base} / {ev2})")
    return base


def choose_base(data, logs, confirm=None, author=None):
    p = data / WORK / "base.json"
    if p.exists():
        raise SystemExit(f"T262: {p} exists ({p.read_text(encoding='utf-8').strip()}); the base is chosen once")
    base, ev = derive_base(logs, confirm, author)
    if not t247.trained(data / "models" / base):
        raise SystemExit(f"T262: {base} is not trained")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(base=base, evidence=ev, at=time.strftime("%F %T")), ensure_ascii=False),
                   encoding="utf-8")
    os.link(tmp, p)                                       # fails if another choose-base won
    os.unlink(tmp)
    print(f"T262_BASE {base} evidence={ev}", flush=True)


def build_new(data):
    """F261.json: Task 261's self-play (30% result premixed like Task 202, masked to KEEP rows) + F204's P and val."""
    work = data / WORK
    path = work / "F261.json"
    if path.exists():
        return path
    work.mkdir(parents=True, exist_ok=True)
    cache = data / "work/task261/cache"
    if not (data / "work/task261/cache_compact/compact.json").exists():
        raise SystemExit("T262: Task 261's compact cache is not complete")
    raw = np.load(cache / "train_evals.npy", mmap_mode="r")
    wdl = np.load(cache / "train_wdl.npy", mmap_mode="r")
    labels = work / "B261_result30.npy"
    if not labels.exists():
        out = np.lib.format.open_memmap(work / "B261_result30.tmp.npy", mode="w+", dtype=np.int16, shape=raw.shape)
        for start in range(0, len(raw), 65536):
            out[start:start + 65536] = premix(raw[start:start + 65536], wdl[start:start + 65536])
        out.flush()
        del out
        os.replace(work / "B261_result30.tmp.npy", labels)
    mask = work / "B261_keep.npy"
    if not mask.exists():
        keep = np.zeros(len(raw), dtype=np.bool_)
        keep[np.random.default_rng(MASK_SEED).choice(len(raw), KEEP, replace=False)] = True
        np.save(work / "B261_keep.tmp.npy", keep)
        os.replace(work / "B261_keep.tmp.npy", mask)
    ref = json.loads((data / F204).read_text(encoding="utf-8"))
    p = ref["parts"][1]                                   # P: the Suisho5 validation 7.24M (= MR.json's part 2)
    b = part_record(cache, data / "work/task261/cache_compact", labels, len(raw), "train", mask, 0)
    tmp = work / "F261.tmp.json"
    dump(tmp, dict(format=ref["format"], rows=b["rows"] + p["rows"], parts=[b, dict(p, offset=b["rows"])],
                   val=ref["val"], arm="F261", result_lambda_cli=1, result_mix=0.3,
                   provenance=f"B261: {ADOPTED} selfplay (Task 261), 30% result premixed, {KEEP} rows kept "
                              f"(numpy seed {MASK_SEED}); P: Suisho5 validation 7.24M (F204.json's part 1)"))
    from trainer.multi_cache import Manifest
    Manifest(tmp)
    os.replace(tmp, path)
    return path


def manifest(data, group):
    return build_new(data) if group == "sp261" else data / F204


# ---------------------------------------------------------------- training
def fin_args(data, base, man, seed):
    """The adopted eval's finish (t258.fin_args = t247.fin_args("DW", 2)) with the base, the manifest and the seed."""
    a = t258.fin_args(data)
    ref = json.loads(man.read_text(encoding="utf-8"))
    a[0] = ref["val"]["cache"]
    a[a.index("--manifest") + 1] = man
    a[a.index("--init-weights") + 1] = data / "models" / base / "nnue_final.pt"
    a[a.index("--seed") + 1] = str(seed)
    return a


def history(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))


def check_finish(data, name, base, man, seed):
    """Only the output, the base, the seed and the manifest may differ from the adopted eval's finish."""
    mine, ref = history(data, name), history(data, ADOPTED)
    a, b = mine["run_identity"], ref["run_identity"]
    free = {"out", "init_weights", "seed", "manifest", "manifest_sha256"}
    bad = [k for k in sorted(set(a) | set(b)) if k not in free and a.get(k) != b.get(k)]
    if a["init_weights"] != str(data / "models" / base / "nnue_final.pt"):
        bad.append("init_weights")
    if a["seed"] != seed or a["manifest"] != str(man):
        bad.append(f"seed/manifest {a['seed']} {a['manifest']}")
    if man == data / F204 and a["manifest_sha256"] != b["manifest_sha256"]:
        bad.append("manifest_sha256 (F204.json changed)")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr") if mine[k] != ref[k]]
    if mine["n_train"] != json.loads(man.read_text(encoding="utf-8"))["rows"]:   # rows before the mask (F208: 17,363,644)
        bad.append(f"n_train {mine['n_train']}")
    if bad:
        raise RuntimeError(f"{name} is not the adopted eval's finish on {base} with seed {seed}: {bad}")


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


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    base = chosen_base(data)
    env = dict(os.environ, PYTHONPATH=str(repo))
    for name, group, seed in arms():
        man = manifest(data, group)
        out = data / "models" / name
        if not t247.trained(out):
            secs = w.run_train(py, logs, repo, env, out, fin_args(data, base, man, seed), name)
            print(f"T262_FIN_TRAINED {name} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        check_finish(data, name, base, man, seed)
        export(name, out, data, logs, py, repo, env)
    enqueue(data, (("331_t262_xeon.sh", "xeon"), ("332_t262_decide.sh", "decide")))
    print(f"T262_TRAIN_DONE base={base}", flush=True)


def enqueue(data, jobs):
    q = data / "work/queue/xeon"
    for name, cmd in jobs:
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T262_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t262_finish_sp.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T262_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- games
def own_chunks(name):
    """Task 260's answer frame on its new sets cf600-602, named t262_ (no other task's chunk has this name)."""
    _repo, data, *_ = std_frame.paths()
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in w.chunk_list(name, 1, sets=SETS, which=ROUTINE, prefix_tag="", engine=data / t257.ENGINE)]


def all_chunks():
    return {name: own_chunks(name) for name, _g, _s in arms()}


def check_pairs(chunks):
    """Every arm's chunks are the first arm's with only the eval and the file name changed; Task 260's frame."""
    _repo, data, *_ = std_frame.paths()
    first, ref = arms()[0][0], None
    for name, cl in chunks.items():
        if len(cl) != N_CHUNKS:
            raise SystemExit(f"T262: {name} has {len(cl)} chunks, not {N_CHUNKS}")
        for c, t in cl:
            c = [str(x) for x in c]
            if any(x in ("--a-opt", "--b-opt") for x in c) or int(c[c.index("--a-nodes") + 1]) != std_frame.NODES or \
                    c[-2:] != ["--isready-each-game", "1"] or c[c.index("--a-bin") + 1] != str(data / t257.ENGINE) or \
                    c[c.index("--a-eval") + 1] != str(data / "eval_dirs" / name) or not t.name.startswith(PREFIX):
                raise SystemExit(f"T262: {t.name} is not Task 260's answer frame for {name}")
        if ref is None:
            ref = cl
            continue
        for (ca, ta), (cb, tb) in zip(cl, ref):
            a, b = [str(x) for x in ca], [str(x) for x in cb]
            i = a.index("--a-eval")
            if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:] or ta.name.replace(name, first) != tb.name:
                raise SystemExit(f"T262: {ta.name} is not {tb.name} with {name}'s eval")
    # the same openings as Task 260's chunks on cf600-602 (its candidate's list, the eval swapped)
    t60 = t260.own_chunks(t260.FIN, t260.SETS_NEW)
    if len(t60) != len(ref):
        raise SystemExit(f"T262: Task 260's new-set chunks are {len(t60)}, not {len(ref)}")
    for (ca, ta), (cb, tb) in zip(ref, t60):
        a, b = [str(x) for x in ca], [str(x) for x in cb]
        i = a.index("--a-eval")
        if a[:i + 1] + a[i + 2:] != b[:i + 1] + b[i + 2:]:
            raise SystemExit(f"T262: {ta.name} does not play {tb.name}'s openings")


def preflight(xeon=True, need_evals=False):
    _repo, data, logs, *_ = std_frame.paths()
    chunks = all_chunks()
    names = [t.name for cl in chunks.values() for _, t in cl]
    if len(names) != N_ARMS * N_CHUNKS or len(set(names)) != len(names):
        raise SystemExit(f"T262: chunk names are not {N_ARMS * N_CHUNKS} unique names")
    check_pairs(chunks)
    t257.check_frame()
    if need_evals:
        bad = [n for n in chunks if not exported_ok(data, n)]
        if bad:
            raise SystemExit(f"T262: not this task's exports: {bad}")
    clash = [p.name for p in logs.glob(f"{PREFIX}*.tsv") if p.name not in set(names)]
    if clash:
        raise SystemExit(f"T262: TSVs with this task's prefix that are not its chunks: {clash[:3]}")
    if xeon:
        t257.check_frame_xeon()
    done = {n: sum(t106.complete(t) for _, t in cl) for n, cl in chunks.items()}
    print(f"T262_PREFLIGHT ok chunks={len(names)} complete={done} (of {N_CHUNKS} each) xeon_checked={xeon}", flush=True)


def no_job_left(xeon_frame, g):
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*|*/task256_*|*/task257_*|"
                        f"*/task258_*|*/task260_*|*/task262_*|*/task265_*|*/task266_*) {g.t250.RUNNING_SH.format(job='$d')} | grep -q RUNNING "
                        f"&& echo $d;; *) test -f $d/chunks.sh && ! test -f $d/DONE && echo $d;; esac; done; true",
                        check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T262_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]}")


def xeon():
    import signal
    import xeon_frame
    preflight(need_evals=True)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = PREFIX
    for name, chunks in all_chunks().items():
        no_job_left(xeon_frame, g)
        g.t250.pre_import(xeon_frame, chunks, f"task262_{name}")
        g.t250.remote_run(xeon_frame, name, chunks, xeon_frame.PARALLEL, f"task262_{name}")
        missing = [t.name for _, t in chunks if not t106.complete(t)]
        if missing:
            raise SystemExit(f"T262_MISSING {name}: {len(missing)} chunks after the Xeon job, e.g. {missing[:2]}")
        print(f"T262_ARM_DONE {name} {time.strftime('%F %T')}", flush=True)
    print("T262_XEON_DONE", flush=True)


# ---------------------------------------------------------------- verdict
def verdict(lo, hi):
    return "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "NOT_SHOWN")


def contrast(elos):
    """elos: (..., 2n) in arms() order (interleaved) -> mean of sp261 arms - mean of sp204 arms."""
    e = np.asarray(elos)
    return e[..., 0::2].mean(-1) - e[..., 1::2].mean(-1)


def within_var(elos):
    """Pooled within-group variance of the arms' Elo (2n - 2 dof: 14 with 8 arms per group)."""
    e = np.asarray(elos)
    a, b = e[..., 0::2], e[..., 1::2]
    ss = ((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) + ((b - b.mean(-1, keepdims=True)) ** 2).sum(-1)
    return ss / (e.shape[-1] - 2)


def analyse(point, boot):
    """point: (2n,) arm Elo; boot: (BOOT, 2n) the same arms on resampled opening pairs (one resampling for all arms).
    SE^2 = games (bootstrap SD of the contrast)^2 + sigma^2 (1/n + 1/n), sigma = max(SIGMA_SEED, the model part of
    the within-group SD: within variance minus its games part, the bootstrap mean of the centred draws' within
    variance)."""
    n = len(point) // 2
    d = float(contrast(point))
    se_games = float(np.std(contrast(boot)))
    v_within = float(within_var(point))
    v_games = float(np.mean(within_var(boot - point)))
    s_model = float(np.sqrt(max(v_within - v_games, 0.0)))
    sigma = max(SIGMA_SEED, s_model)
    se = float(np.sqrt(se_games ** 2 + sigma ** 2 * (2 / n)))
    lo, hi = d - 1.96 * se, d + 1.96 * se
    return dict(delta=d, ci=[lo, hi], se=se, se_games=se_games, sigma_used=sigma, s_model=s_model, dof=2 * n - 2,
                within_sd=float(np.sqrt(v_within)), within_games_sd=float(np.sqrt(v_games)), verdict=verdict(lo, hi))


def decide():
    _repo, data, logs, *_ = std_frame.paths()
    if (logs / RESULTS).exists():
        raise SystemExit(f"T262: {logs / RESULTS} exists; decide runs once")
    try:
        fd = os.open(logs / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"T262: {logs / LOCK} exists; another decide runs (remove it by hand only if none does)")
    try:
        _decide(data, logs)
    finally:
        os.close(fd)
        os.unlink(logs / LOCK)


def _decide(data, logs):
    import t246_more_arms as t246
    chunks = all_chunks()
    check_pairs(chunks)
    missing = [t.name for cl in chunks.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T262_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    names = list(chunks)
    first = chunks[names[0]]
    for n in names[1:]:
        t260.same_openings(chunks[n], first)
    base = chosen_base(data)
    # descriptive comparator: the adopted eval of the time on cf600-602 (Task 260's finish if its base was adopted)
    comp = t260.FIN if base == t260.BASE else ADOPTED
    ref_cl = t260.own_chunks(comp, t260.SETS_NEW)
    if any(not t106.complete(t) for _, t in ref_cl):
        raise SystemExit(f"T262: {comp}'s chunks on cf600-602 are not all there")
    t260.same_openings(first, ref_cl)
    scores = np.stack([t246.padded_scores(chunks[n]) for n in names])
    ref = t246.padded_scores(ref_cl)
    if scores.shape != (N_ARMS, N_PAIRS) or len(ref) != N_PAIRS:
        raise SystemExit(f"T262: scores {scores.shape} / {len(ref)}, expected ({N_ARMS}, {N_PAIRS})")
    keep = np.isfinite(scores).all(0)
    m = int(keep.sum())
    s = scores[:, keep]
    idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
    elo = t257.g.t240.elo
    point = np.array([float(elo(v.mean())) for v in s])
    boot = np.stack([elo(v[idx].mean(axis=1)) for v in s], axis=1)
    res = dict(task=TAG, base=base, comparator=comp, arms=names, pairs=m, dropped=N_PAIRS - m,
               main=analyse(point, boot), arm_elo={n: float(e) for n, e in zip(names, point)})
    # descriptive: each arm and each group's mean against the adopted eval on the same pairs (games only)
    keep_r = keep & np.isfinite(ref)
    r = ref[keep_r]
    idx_r = np.random.default_rng(BOOT_SEED + 1).integers(0, len(r), size=(BOOT, len(r)))
    rb = elo(r[idx_r].mean(axis=1))
    rp = float(elo(r.mean()))
    vs = {}
    for n, v in zip(names, scores):
        v = v[keep_r]
        vb = elo(v[idx_r].mean(axis=1)) - rb
        vs[n] = dict(delta=float(elo(v.mean())) - rp, games_ci=[float(x) for x in np.percentile(vb, [2.5, 97.5])])
    res["desc_vs_comparator"] = vs
    res["desc_group_means_vs_comparator"] = {g: float(np.mean([vs[n]["delta"] for n in names if f"_{g}-" in n]))
                                          for g in GROUPS}
    res["best_sp261"] = max((n for n in names if "_sp261-" in n), key=lambda n: res["arm_elo"][n])
    out = logs / RESULTS
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.link(tmp, out)
    os.unlink(tmp)
    mres = res["main"]
    print(f"T262_RESULT sp261 - sp204 = {mres['delta']:+.1f} [{mres['ci'][0]:+.1f}, {mres['ci'][1]:+.1f}] "
          f"se={mres['se']:.2f} (games {mres['se_games']:.2f}, sigma {mres['sigma_used']:.2f}, {mres['dof']}-dof model sd "
          f"{mres['s_model']:.2f}) pairs={m} -> {mres['verdict']}", flush=True)
    for n in names:
        print(f"T262_ARM {n} elo={res['arm_elo'][n]:+.1f} vs_{comp}={vs[n]['delta']:+.1f}", flush=True)


# ---------------------------------------------------------------- checks
def power(sims=200000, seed=1, n=8, g=5.6):
    """P(verdict) by simulation: arm Elo = group mean + training noise N(0, s^2) + games N(0, g^2), n arms per group.
    g: one arm's games SD at 2,400 pairs = Task 260's 1-to-1 SE at 4,800 pairs (5.6) / sqrt(2) * sqrt(2) (the
    openings' common part cancels in every contrast). The rule's games SE and the games part of the within variance
    are taken as known (the bootstrap estimates them closely)."""
    rng = np.random.default_rng(seed)
    print(f"arms_per_group={n} games_sd_per_arm={g}")
    print("true_s\ttrue_delta\tP(STRONGER)\tP(WEAKER)")
    for s in (3.0, 5.4, 8.0, 10.0, 15.0):
        for true in (0, 5, 10, 15, 20):
            mu = np.tile([true, 0.0], n)
            e = mu + rng.normal(0, s, (sims, 2 * n)) + rng.normal(0, g, (sims, 2 * n))
            d = contrast(e)
            sm = np.sqrt(np.maximum(within_var(e) - g ** 2, 0))
            sig = np.maximum(SIGMA_SEED, sm)
            se = np.sqrt(g ** 2 * (2 / n) + sig ** 2 * (2 / n))
            print(f"{s}\t{true:+d}\t{np.mean(d - 1.96 * se > 0):.3f}\t{np.mean(d + 1.96 * se < 0):.3f}")


def selftest():
    _repo, data, *_ = std_frame.paths()
    assert BASES == {"t247": "task247_base_c0-31-lrdecay", "t260": "task260_base_c64x2-lrdecay"}
    assert ADOPTED == "task247_fin_c0-31-lrdecay" and t258.SEED not in SEEDS
    assert [a[0] for a in arms()][:3] == ["task262_fin_sp261-s1", "task262_fin_sp204-s1", "task262_fin_sp261-s2"]
    assert len({a[0] for a in arms()}) == N_ARMS == 16 and arms()[-1][0] == "task262_fin_sp204-s8"
    assert (N_PAIRS, N_CHUNKS) == (2400, 48)
    base = BASES["t247"]
    man = data / F204
    a, b = fin_args(data, base, man, SEEDS[0]), t258.fin_args(data)
    for k in ("--manifest", "--init-weights", "--seed"):
        i = a.index(k)
        a, b = a[:i + 1] + a[i + 2:], b[:i + 1] + b[i + 2:]
    assert [str(x) for x in a] == [str(x) for x in b]     # only the manifest, the base and the seed differ
    f = fin_args(data, base, man, SEEDS[0])
    assert str(f[f.index("--init-weights") + 1]).endswith(f"{base}/nnue_final.pt") and f[f.index("--seed") + 1] == "20272621"
    assert history(data, ADOPTED)["run_identity"]["manifest"] == str(man)
    chunks = all_chunks()
    check_pairs(chunks)
    assert list(SETS) == ["cf600", "cf601", "cf602"]
    # the verdict on made-up arms: equal arms -> 0 and NOT_SHOWN; a clear shift -> STRONGER
    rng = np.random.default_rng(3)
    p = np.zeros(N_ARMS)
    bt = rng.normal(0, 3, (2000, N_ARMS))
    r = analyse(p, bt)
    assert r["delta"] == 0 and r["verdict"] == "NOT_SHOWN" and r["sigma_used"] == SIGMA_SEED
    p2 = np.tile([30.0, 0.0], N_ARMS // 2)
    assert analyse(p2, p2 + bt)["verdict"] == "STRONGER" and analyse(-p2, -p2 + bt)["verdict"] == "WEAKER"
    p3 = np.tile([20.0, 0, -20, 0], N_ARMS // 4)  # a big spread in sp261: the model SD is used, not 5.4
    r3 = analyse(p3, p3 + bt)
    assert r3["sigma_used"] > 10 and abs(r3["delta"]) < 1e-9 and r3["dof"] == 14
    # the base rule on made-up records
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        lg = Path(d)
        try:
            derive_base(lg)
            raise AssertionError("no Task 260 results must stop")
        except SystemExit:
            pass
        for v in ("NOT_SHOWN", "WEAKER"):
            (lg / T260_RESULTS).write_text(json.dumps(dict(verdict=v)), encoding="utf-8")
            assert derive_base(lg)[0] == BASES["t247"]
        (lg / T260_RESULTS).write_text(json.dumps(dict(verdict="STRONGER")), encoding="utf-8")
        cf = lg / "conf.json"
        ok_rec = dict(task=CONFIRM_TASK, candidate=t260.FIN, ref=ADOPTED)
        for cv, au, want in (("ADOPT_CANDIDATE", "adopted", "t260"), ("ADOPT_CANDIDATE", "not-adopted", "t247"),
                             ("NOT_CONFIRMED", "adopted", "t247")):
            cf.write_text(json.dumps(dict(ok_rec, verdict=cv)), encoding="utf-8")
            assert derive_base(lg, cf, (au, "11/10 author: ..."))[0] == BASES[want]
        for rec in ({}, dict(ok_rec, verdict="ADOPT_CANDIDATE x"), dict(ok_rec, verdict=None),
                    dict(ok_rec, verdict="ADOPT_CANDIDATE", candidate="task247_fin_c0-31-lrdecay"),
                    dict(ok_rec, verdict="ADOPT_CANDIDATE", task="task247_confirm"),
                    dict(ok_rec, verdict="ADOPT_CANDIDATE", ref="task219_F512")):
            cf.write_text(json.dumps(rec), encoding="utf-8")
            try:
                derive_base(lg, cf, ("adopted", "q"))
                raise AssertionError(f"{rec} must stop")
            except SystemExit:
                pass
        cf.write_text(json.dumps(dict(ok_rec, verdict="ADOPT_CANDIDATE")), encoding="utf-8")
        for bad in ((None, None), (cf, None), (cf, ("yes", "q")), (cf, ("adopted", " "))):
            try:
                derive_base(lg, *bad)
                raise AssertionError(f"{bad} must stop")
            except SystemExit:
                pass
    print("T262_SELFTEST ok", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "choose-base":
        rest = sys.argv[2:]
        confirm = author = None
        if "--confirm" in rest:
            confirm = rest[rest.index("--confirm") + 1]
        if "--author" in rest:
            k = rest.index("--author")
            author = (rest[k + 1], rest[k + 2])
        choose_base(data, logs, confirm, author)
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
    elif cmd == "build":
        print(build_new(data), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
