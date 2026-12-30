"""Task 328: AobaZero 2025 (resnet30x384) values on Task 311's 399,648,336 rows, part by part, resumable.

reports/task328_teacher_avg.md §12 is the pre-record. The rows are Task 311's (make_t311.py): the rows of
work/task294/thin-both/full_thin.bin whose position hash is 0 modulo 8, in that file's order. They are read from the
DL Suisho 15b relabel's parts (work/relabel_dl15b/r1 and r2: full_thin.bin's rows with only the score replaced by DL's
value, 640 parts of 5,000,000 source rows; make_t311.py checked that they cover the file once and equal it but for the
score). Each part's sha256 is checked against its part record, the runs against their run.json (make_t311.run_info /
parts_of, the same checks as Task 311's data build), and every kept row against full.json's keep rule.

What is computed: z = the AobaZero value head's pre-sigmoid output for the side to move (aoba_probe.py: input features
copied from the public sources, TensorRT fp16 engine built in stage 0, batch 512 cut from each part's first kept row).
The value later used is a = clip(rint(600 z), -30000, 30000) (aoba_probe.to_a); z is stored so nothing is lost.

Output (OUT, default ~/binbo-shogi-data/work/task328/relabel):
  run.json             the settings (model / plan / code sha256, the source records, the guards), written once; a
                       later start with other settings stops (RELABEL_AOBA_SETTINGS_CHANGED)
  z_GGGG.f32           part G's z (float32 little-endian), one per kept row in order (G = 0..639 over r1 then r2)
  z_GGGG.json          written last: source run/part/range, rows kept, sha256 of the source part, of the kept rows'
                       40-byte records, of z_GGGG.f32, the settings fp, the canary and guard numbers, secs
  done.json            after the last part: rows (must be 399,648,336), the sha256 of the part list
Resumable: a rerun of the same command skips every part whose z file matches its json (size, sha256, settings fp);
stray .tmp files are removed; a part without its json is computed again from its start. STOP in OUT stops the run at the next part
boundary (before or after a part); the run that stops renames it to STOP.used-<time>, so no STOP is left over and a STOP
present at a start (placed any time) stops that start before its first part. One start at a time (OUT/lock).

Guards, each part, before its files are written (any failure stops without writing the part):
  canary   the first 512 rows of the stage-0 sample (probe idx[:512], one batch, as labelled in stage 0) again:
           mean |a - a_stage0| <= 1 and max <= 16 (same engine and batch; expected 0)  -> RELABEL_AOBA_CANARY_FAIL
  values   all z finite; corr(a, d) >= 0.80 over |d| < 30000 and sign(a) != sign(d) <= 12% over |d| >= 200
           (d = the part's DL values; stage 0 on 3M rows: 0.951 and 3.6%)            -> RELABEL_AOBA_SUSPECT
No outcome is read: the relabel sees only positions, DL values and its own outputs.

    source scripts/env.sh
    nice -n 10 taskset -c 4-15 $VENV_PY -I experiments/teacher_aoba/relabel_aoba.py run      # the relabel
    $VENV_PY -I experiments/teacher_aoba/relabel_aoba.py status
    $VENV_PY -I experiments/teacher_aoba/relabel_aoba.py gputest   # GPU, ~1 min: determinism and stage-0 agreement
    $VENV_PY -I experiments/teacher_aoba/relabel_aoba.py selftest  # no GPU, made-up data, seconds
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "teacher_dl"))
import aoba_probe as ap  # noqa: E402
import make_t311 as mt  # noqa: E402

DATA = ap.DATA
OUT = DATA / "work/task328/relabel"
PLAN = ap.OUT / "trt/aoba_fp16_logit.plan"
# the engine stage 0 labelled with (built 12/15 13:48, before the stage-0 label 13:51-13:59; unchanged since)
PLAN_SHA = "8c058916093924856257273ba803481b9b7fa4028c8f8903e293e0315caffa70"
FULL_REC = DATA / mt.FULL_REC
RUNS = [(r, DATA / d) for r, d in mt.RUNS]
ROWS_T311 = 399_648_336                 # work/task311/data.json files.DK.rows
CANARY_N = 512
CANARY_MEAN_MAX, CANARY_MAX_MAX = 1.0, 16
CORR_MIN, FLIP_MAX = 0.80, 0.12
WAIT = 600                              # seconds to wait for one batch of features
WORKERS = 10
AHEAD = 32                              # feature batches computed ahead of the GPU


def code_sha():
    h = hashlib.sha256()
    for p in (Path(__file__), HERE / "aoba_probe.py", HERE.parent / "teacher_dl/make_t311.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


def kept_rows(raw, keep):
    """Task 311's rows of a part (uint8 [n, 40] of the part's records): position hash 0 mod 8, each passing the keep
    rule of full.json (as make_t311.build_core)."""
    rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
    sel = (mt.position_hash(rows) % np.uint64(mt.MOD)) == np.uint64(mt.RESIDUE)
    k = rows[sel]
    t, d = (np.uint64(x) for x in keep)
    if not np.all(mt.third_hash(mt.second_hash(k)) % d < t):
        raise SystemExit("RELABEL_AOBA_FAIL a kept row fails full.json's keep rule")
    return np.ascontiguousarray(k)


def fields(k):
    """sfen (uint8 [n, 32]), gamePly (uint16), score (int16) of 40-byte PackedSfenValue records."""
    sfen = k[:, :32]
    score = np.ascontiguousarray(k[:, 32:34]).view("<i2").ravel()
    ply = np.ascontiguousarray(k[:, 36:38]).view("<u2").ravel()
    return sfen, ply, score


def guard(z, d):
    """The values guard (module doc). Returns (ok, numbers)."""
    fin = bool(np.all(np.isfinite(z)))
    if not fin:
        return False, dict(finite=False)
    a = ap.to_a(z).astype(np.float64)
    d = d.astype(np.float64)
    nm = np.abs(d) < 30000
    corr = float(np.corrcoef(a[nm], d[nm])[0, 1]) if nm.sum() > 2 else float("nan")
    m = np.abs(d) >= 200
    flip = float(np.mean(np.sign(a[m]) != np.sign(d[m]))) if m.any() else 0.0
    num = dict(finite=True, corr_a_d=corr, flip_absd200=flip, mean_a_minus_d=float(np.mean(a - d)),
               mean_abs_a=float(np.mean(np.abs(a))))
    return bool(corr >= CORR_MIN and flip <= FLIP_MAX), num


def canary_check(z, z0):
    dd = np.abs(ap.to_a(z).astype(np.int64) - ap.to_a(z0).astype(np.int64))
    num = dict(mean=float(dd.mean()), max=int(dd.max()))
    return bool(num["mean"] <= CANARY_MEAN_MAX and num["max"] <= CANARY_MAX_MAX), num


def part_ok(out, g, fp):
    j, f = out / f"z_{g:04d}.json", out / f"z_{g:04d}.f32"
    if not (j.exists() and f.exists()):
        return False
    try:
        rec = json.loads(j.read_text())
        return (isinstance(rec, dict) and rec.get("self_sha256") == self_sha(rec) and rec.get("settings_fp") == fp
                and rec.get("part") == g and f.stat().st_size == 4 * int(rec["rows"])
                and ap.sha256_file(f) == rec["z_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return False         # a damaged record: the part is computed again


def self_sha(rec):
    """sha256 of a part record without its own self_sha256 field (a record changed after writing is redone)."""
    return hashlib.sha256(json.dumps({k: v for k, v in rec.items() if k != "self_sha256"}, sort_keys=True)
                          .encode()).hexdigest()


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def take_lock(out, log=print):
    """One start at a time on OUT (taken before the GPU is set up)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / "lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"RELABEL_AOBA_FAIL another start holds {out / 'lock'}; not started")
    return lock


def consume_stop(out):
    """True when OUT/STOP is there; it is renamed to STOP.used-<time> (the stop it asked for is the one made now)."""
    st = out / "STOP"
    if not st.exists():
        return False
    os.replace(st, out / f"STOP.used-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}")
    return True


def relabel(out, parts, keep, st, infer, canary, total_rows=ROWS_T311, max_parts=None, log=print, lock=None):
    """The core (fakes in selftest): parts = make_t311.parts_of(...) output, infer(sfen, ply) -> z (float32),
    canary = (sfen, ply, z_stage0). lock: the handle from take_lock (taken here when None)."""
    out = Path(out)
    if lock is None:
        lock = take_lock(out, log)
    fp = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()[:16]
    rj = out / "run.json"
    if rj.exists():
        first = json.loads(rj.read_text())
        if {k: v for k, v in first.items() if k not in ("at", "fp")} != st:
            diff = sorted(k for k in set(first) | set(st) if k not in ("at", "fp") and first.get(k) != st.get(k))
            raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED {diff}; not started")
        log(f"RELABEL_AOBA_RESUME first start {first['at']} settings {fp}")
    else:
        write_atomic(rj, json.dumps(dict(st, fp=fp, at=time.strftime("%F %T")), indent=1).encode())
        log(f"RELABEL_AOBA_FIRST settings {fp}")
    for t in out.glob("*.tmp"):
        t.unlink()
    done = [g for g in range(len(parts)) if part_ok(out, g, fp)]
    log(f"RELABEL_AOBA_PARTS total={len(parts)} done={len(done)} {time.strftime('%F %T')}")
    t0, n_new = time.time(), 0
    for g, (run, k, path, rec) in enumerate(parts):
        if g in done:
            continue
        if max_parts is not None and n_new >= max_parts:
            log(f"RELABEL_AOBA_PAUSED after {n_new} parts (max_parts)")
            return None
        if consume_stop(out):
            log(f"RELABEL_AOBA_STOPPED at the STOP file, before part {g} {time.strftime('%F %T')}")
            return None
        t = time.time()
        raw = path.read_bytes()
        if len(raw) != rec["rows"] * mt.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
            raise SystemExit(f"RELABEL_AOBA_FAIL {path} is not its record (size or sha256)")
        kr = kept_rows(raw, keep)
        del raw
        sfen, ply, d = fields(kr)
        ok_c, num_c = canary_check(infer(*canary[:2]), canary[2])
        if not ok_c:
            raise SystemExit(f"RELABEL_AOBA_CANARY_FAIL part {g} {json.dumps(num_c)}")
        z = np.asarray(infer(sfen, ply), dtype="<f4")
        if len(z) != len(kr):
            raise SystemExit(f"RELABEL_AOBA_FAIL part {g}: {len(z)} values for {len(kr)} rows")
        ok_v, num_v = guard(z, d)
        if not ok_v:
            raise SystemExit(f"RELABEL_AOBA_SUSPECT part {g} {json.dumps(num_v)}")
        zb = z.tobytes()
        write_atomic(out / f"z_{g:04d}.f32", zb)
        secs = time.time() - t
        prec = dict(part=g, run=run, run_part=k, src_lo=rec["src_lo"], src_hi=rec["src_hi"], rows=int(len(kr)),
                    src_part_sha256=rec["sha256"], kept_sha256=hashlib.sha256(kr.tobytes()).hexdigest(),
                    z_sha256=hashlib.sha256(zb).hexdigest(), settings_fp=fp, canary=num_c, values=num_v,
                    secs=round(secs, 1), rows_per_s=round(len(kr) / max(secs, 1e-9)), at=time.strftime("%F %T"))
        prec["self_sha256"] = self_sha(prec)
        write_atomic(out / f"z_{g:04d}.json", json.dumps(prec, indent=1).encode())
        n_new += 1
        done.append(g)
        log(f"RELABEL_AOBA_PART {g} ({run} {k}) rows={len(kr)} {prec['rows_per_s']} rows/s corr={num_v['corr_a_d']:.3f} "
            f"flip={num_v['flip_absd200']:.3f} canary_max={num_c['max']} done={len(done)}/{len(parts)} "
            f"{time.time() - t0:.0f}s {prec['at']}")
        if consume_stop(out):
            log(f"RELABEL_AOBA_STOPPED at the STOP file, after part {g} {time.strftime('%F %T')}")
            return None
    recs = [json.loads((out / f"z_{g:04d}.json").read_text()) for g in range(len(parts))]
    rows = sum(r["rows"] for r in recs)
    if rows != total_rows:
        raise SystemExit(f"RELABEL_AOBA_FAIL {rows} rows in all, not {total_rows}")
    lst = [[r["part"], r["rows"], r["kept_sha256"], r["z_sha256"]] for r in recs]
    res = dict(rows=rows, parts=len(recs), settings_fp=fp,
               parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(), at=time.strftime("%F %T"))
    write_atomic(out / "done.json", json.dumps(res, indent=1).encode())
    log(f"RELABEL_AOBA_DONE rows={rows} parts={len(recs)} parts_sha256={res['parts_sha256'][:16]}")
    return res


# ---------------------------------------------------------------- the real run

def sources():
    full_rec = json.loads(FULL_REC.read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        raise SystemExit("RELABEL_AOBA_FAIL full.json is not Task 294's record of the thinned file")
    info = mt.run_info(RUNS, full_rec["sha256"])
    parts = mt.parts_of(RUNS, full_rec["rows"], {r: v["fp"] for r, v in info.items()})
    return full_rec, info, parts


def load_canary():
    sf = np.load(ap.OUT / "sfen.npy", mmap_mode="r")[:CANARY_N]
    pl = np.load(ap.OUT / "ply.npy", mmap_mode="r")[:CANARY_N]
    z0 = np.load(ap.OUT / "z_trt16.npy", mmap_mode="r")[:CANARY_N]
    return np.array(sf), np.array(pl), np.array(z0)


def settings(full_rec, info, parts):
    sys.path.insert(0, str(ap.TRT_PKGS))
    import tensorrt as trt
    return dict(task="task328_relabel_aoba", model_sha256=ap.MODEL_SHA, plan_sha256=ap.sha256_file(PLAN),
                trt=trt.__version__, code_sha256=code_sha(), full_sha256=full_rec["sha256"],
                full_rows=full_rec["rows"], keep=full_rec["keep"], runs={r: v["fp"] for r, v in info.items()},
                parts=len(parts), parts_list_sha256=hashlib.sha256(json.dumps(
                    [[r, k, rec["src_lo"], rec["sha256"]] for r, k, _, rec in parts]).encode()).hexdigest(),
                residue=mt.RESIDUE, mod=mt.MOD, batch=ap.BATCH, scale=ap.SCALE, clamp=ap.CLAMP,
                input="aoba_probe.feats (ply = PSV gamePly, draw_ply 0)", rows_total=ROWS_T311,
                canary=dict(n=CANARY_N, z_stage0_sha256=ap.sha256_file(ap.OUT / "z_trt16.npy"),
                            mean_max=CANARY_MEAN_MAX, max_max=CANARY_MAX_MAX),
                guard=dict(corr_min=CORR_MIN, flip_max=FLIP_MAX), env=env_info(), workers=WORKERS)


def env_info():
    import importlib.metadata as md
    import platform
    import torch
    v = {}
    for name in ("cshogi", "numpy", "torch", "onnx"):
        try:
            v[name] = md.version(name)
        except md.PackageNotFoundError:
            v[name] = None
    return dict(v, python=platform.python_version(), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


class Infer:
    """TRT fp16 over feature batches made by a spawn pool (aoba_probe.Runner's loop with a wait limit)."""

    def __init__(self, workers=WORKERS):
        from multiprocessing import get_context
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.net = ap.Net("trt16")
        self.pool = get_context("spawn").Pool(workers)

    def __call__(self, sfens, plies):
        torch = self.torch
        from collections import deque
        jobs = [(sfens[a:a + ap.BATCH], plies[a:a + ap.BATCH], False, False) for a in range(0, len(sfens), ap.BATCH)]
        q, nxt, zs = deque(), 0, []
        with torch.inference_mode():
            for _ in range(len(jobs)):
                while nxt < len(jobs) and len(q) < AHEAD:      # at most AHEAD batches of features ahead (~0.4 GB)
                    q.append(self.pool.apply_async(ap._job, (jobs[nxt],)))
                    nxt += 1
                try:
                    f1, f2 = q.popleft().get(timeout=WAIT)
                except Exception as e:  # noqa: BLE001  (a dead or stuck worker: stop, the part is redone next start)
                    raise SystemExit(f"RELABEL_AOBA_FAIL features: {type(e).__name__} {e}")
                z, _ = self.net(torch.from_numpy(f1).cuda().half(), torch.from_numpy(f2).cuda().half())
                zs.append(z.float().cpu().numpy())
        return np.concatenate(zs) if zs else np.zeros(0, np.float32)

    def close(self):
        self.pool.terminate()
        self.pool.join()


def run(out, max_parts=None):
    log = lambda m: print(m, flush=True)  # noqa: E731
    lock = take_lock(out, log)
    if ap.sha256_file(ap.MODEL) != ap.MODEL_SHA:
        raise SystemExit("RELABEL_AOBA_FAIL the model's sha256 differs")
    if ap.sha256_file(PLAN) != PLAN_SHA:
        raise SystemExit("RELABEL_AOBA_FAIL the TensorRT engine is not stage 0's (sha256)")
    full_rec, info, parts = sources()
    st = settings(full_rec, info, parts)
    inf = Infer()
    try:
        return relabel(out, parts, full_rec["keep"], st, inf, load_canary(), max_parts=max_parts, log=log, lock=lock)
    finally:
        inf.close()


def status(out, n_parts=640, total=ROWS_T311, log=print):
    """Progress counting only the parts a restart would keep (part_ok with run.json's fp); done only when every part
    is good and done.json names the same parts list."""
    out = Path(out)
    try:
        first = json.loads((out / "run.json").read_text())
    except (OSError, ValueError):
        log("RELABEL_AOBA_STATUS no run.json")
        return dict(good=0, bad=[], done=False)
    # the fp as relabel computes it (from the settings), not the stored field, which could be damaged
    fp = hashlib.sha256(json.dumps({k: v for k, v in first.items() if k not in ("at", "fp")}, sort_keys=True)
                        .encode()).hexdigest()[:16]
    if first.get("fp") != fp:
        log(f"RELABEL_AOBA_STATUS run.json's fp field {first.get('fp')} is not its settings' {fp} (damaged record)")
    good, bad, recs = [], [], []
    for g in range(n_parts):
        if part_ok(out, g, fp):
            good.append(g)
            recs.append(json.loads((out / f"z_{g:04d}.json").read_text()))
        elif (out / f"z_{g:04d}.json").exists() or (out / f"z_{g:04d}.f32").exists():
            bad.append(g)
    rows = sum(r["rows"] for r in recs)
    done = False
    if len(good) == n_parts and (out / "done.json").exists():
        try:
            dj = json.loads((out / "done.json").read_text())
            lst = [[r["part"], r["rows"], r["kept_sha256"], r["z_sha256"]] for r in recs]
            done = (dj.get("settings_fp") == fp and dj.get("rows") == rows == total and dj.get("parts_sha256")
                    == hashlib.sha256(json.dumps(lst).encode()).hexdigest())
        except (OSError, ValueError):
            done = False
    last = sorted(recs, key=lambda r: r["at"])[-10:]
    rate = np.mean([r["rows_per_s"] for r in last]) if last else 0
    left = (total - rows) / rate / 3600 if rate else float("nan")
    log(f"RELABEL_AOBA_STATUS good={len(good)}/{n_parts} bad={bad} rows={rows} ({rows / total:.1%}) "
        f"last10 {rate:.0f} rows/s left ~{left:.1f} h done={done}")
    return dict(good=len(good), bad=bad, done=done)


def gputest():
    """GPU, about a minute: the first 50,000 kept rows of part 0 twice (same bytes), and the stage-0 sample rows among
    them against stage 0's z (other batch neighbours)."""
    full_rec, info, parts = sources()
    run_, k, path, rec = parts[0]
    kr = kept_rows(path.read_bytes(), full_rec["keep"])[:50_000]
    sfen, ply, d = fields(kr)
    inf = Infer()
    try:
        z1 = inf(sfen, ply)
        z2 = inf(sfen, ply)
        c = load_canary()
        ok_c, num_c = canary_check(inf(*c[:2]), c[2])
    finally:
        inf.close()
    same = bool(np.array_equal(z1, z2))
    ok_v, num_v = guard(z1, d)
    # stage-0 rows in this range: probe idx are full_thin.bin row numbers; part 0's kept rows' row numbers
    allrows = np.frombuffer(path.read_bytes(), np.uint8).reshape(-1, mt.REC)
    rown = np.nonzero((mt.position_hash(allrows) % np.uint64(mt.MOD)) == 0)[0][:50_000] + rec["src_lo"]
    idx = np.load(ap.OUT / "idx.npy")
    zs0 = np.load(ap.OUT / "z_trt16.npy")
    common, i_new, i_old = np.intersect1d(rown, idx, return_indices=True)
    da = np.abs(ap.to_a(z1[i_new]).astype(np.int64) - ap.to_a(zs0[i_old]).astype(np.int64))
    sf0 = np.load(ap.OUT / "sfen.npy", mmap_mode="r")
    pos_same = bool(np.array_equal(np.array(sf0[i_old]), sfen[i_new]))
    res = dict(rows=len(kr), same_bytes_twice=same, canary=num_c, canary_ok=ok_c, values=num_v, values_ok=ok_v,
               stage0_common_rows=int(len(common)), stage0_positions_same=pos_same,
               stage0_abs_diff_mean=float(da.mean()) if len(da) else None,
               stage0_abs_diff_max=int(da.max()) if len(da) else None)
    print("RELABEL_AOBA_GPUTEST " + json.dumps(res), flush=True)
    ok_s0 = len(da) > 0 and float(da.mean()) <= CANARY_MEAN_MAX and int(da.max()) <= CANARY_MAX_MAX  # review r4
    assert same and ok_c and ok_v and pos_same and ok_s0, res


# ---------------------------------------------------------------- self-test (no GPU)

def selftest():
    rng = np.random.default_rng(328)
    keep = (7, 10)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pre = rng.integers(0, 256, size=(12000, mt.REC), dtype=np.uint8)
        full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        d_all = rng.integers(-3000, 3000, n)
        d_all[:4] = [32000, -32000, 150, -150]
        full = mt.with_scores(full, d_all)
        parts, part = [], 900
        for run_, a, b in (("r1", 0, 4000), ("r2", 4000, n)):
            rd = td / run_
            rd.mkdir()
            for k, lo in enumerate(range(a, b, part)):
                hi = min(lo + part, b)
                p = rd / f"part_{k:04d}.bin"
                p.write_bytes(full[lo:hi].tobytes())
                parts.append((run_, k, p, dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo,
                                               sha256=hashlib.sha256(full[lo:hi].tobytes()).hexdigest())))
        sel = (mt.position_hash(full) % np.uint64(mt.MOD)) == 0
        total = int(sel.sum())
        assert total > 100

        # a made-up "net": z from the row's DL score, looked up by the sfen bytes (the score bytes are not passed)
        table = {full[i, :32].tobytes(): d_all[i] for i in range(n)}
        calls = []

        def infer(sfen, ply):
            calls.append(len(sfen))
            dd = np.array([table.get(bytes(s), 0) for s in sfen], dtype=np.float64)
            return (dd / 600.0 + 0.01 * (ply.astype(np.float64) % 7)).astype(np.float32)
        csf = full[:5, :32].copy()
        cpl = np.ascontiguousarray(full[:5, 36:38]).view("<u2").ravel().copy()
        canary = (csf, cpl, infer(csf, cpl))
        st = dict(task="t", x=1)
        quiet = lambda m: None  # noqa: E731
        out = td / "out"
        # 1. paused after 2 parts, then resumed: parts done once, the rest computed, all rows, values right
        assert relabel(out, parts, keep, st, infer, canary, total, max_parts=2, log=quiet) is None
        assert len(list(out.glob("z_*.json"))) == 2
        n_calls = len(calls)
        res = relabel(out, parts, keep, st, infer, canary, total, log=quiet)
        assert res["rows"] == total and res["parts"] == len(parts)
        assert len(calls) - n_calls == 2 * (len(parts) - 2)          # canary + part, only the parts not done
        z = np.concatenate([np.fromfile(out / f"z_{g:04d}.f32", "<f4") for g in range(len(parts))])
        kept = full[sel]
        want = infer(kept[:, :32], np.ascontiguousarray(kept[:, 36:38]).view("<u2").ravel())
        assert np.array_equal(z, want)
        j0 = json.loads((out / "z_0000.json").read_text())
        assert j0["kept_sha256"] == hashlib.sha256(full[:900][sel[:900]].tobytes()).hexdigest()
        # 2. a rerun computes nothing; a damaged z file is redone; a part without json is redone
        calls.clear()
        res2 = relabel(out, parts, keep, st, infer, canary, total, log=quiet)
        assert not calls and res2["parts_sha256"] == res["parts_sha256"]
        f = out / "z_0003.f32"
        b = bytearray(f.read_bytes())
        b[0] ^= 1
        f.write_bytes(bytes(b))
        (out / "z_0005.json").unlink()
        j6 = json.loads((out / "z_0006.json").read_text())
        (out / "z_0006.json").write_text(json.dumps(dict(j6, kept_sha256="0" * 64)))   # changed after writing
        j7 = json.loads((out / "z_0007.json").read_text())
        del j7["rows"]
        (out / "z_0007.json").write_text(json.dumps(j7))                               # a field lost
        (out / "z_0001.f32.tmp").write_bytes(b"x")
        calls.clear()
        res3 = relabel(out, parts, keep, st, infer, canary, total, log=quiet)
        assert len(calls) == 8 and res3["parts_sha256"] == res["parts_sha256"] and not list(out.glob("*.tmp"))
        st_ok = status(out, len(parts), total, quiet)
        assert st_ok["done"] and st_ok["good"] == len(parts) and not st_ok["bad"]
        j2 = json.loads((out / "z_0002.json").read_text())
        (out / "z_0002.json").write_text(json.dumps(dict(j2, self_sha256="0" * 64)))   # only the hash field broken
        st_bad = status(out, len(parts), total, quiet)
        assert not st_bad["done"] and st_bad["bad"] == [2] and st_bad["good"] == len(parts) - 1
        res4 = relabel(out, parts, keep, st, infer, canary, total, log=quiet)
        assert res4["parts_sha256"] == res["parts_sha256"] and status(out, len(parts), total, quiet)["done"]
        rj = json.loads((out / "run.json").read_text())
        (out / "run.json").write_text(json.dumps(dict(rj, fp="0" * 16)))              # only the fp field broken
        assert status(out, len(parts), total, quiet)["done"]
        (out / "run.json").write_text(json.dumps(rj))
        # 3. other settings: refused
        try:
            relabel(out, parts, keep, dict(st, x=2), infer, canary, total, log=quiet)
            raise AssertionError("settings change passed")
        except SystemExit as e:
            assert "SETTINGS_CHANGED" in str(e)
        # 4. STOP: a STOP present at a start stops it before any part (and is used up); placed during a part, the run
        # stops after that part; nothing is left, so the next start goes on
        o2 = td / "o2"
        o2.mkdir()
        (o2 / "STOP").write_text("")
        logs = []
        calls.clear()
        assert relabel(o2, parts, keep, st, infer, canary, total, log=logs.append) is None and not calls
        assert any("STOPPED" in m for m in logs) and not (o2 / "STOP").exists() and list(o2.glob("STOP.used-*"))
        relabel(o2, parts, keep, st, infer, canary, total, max_parts=1, log=quiet)
        assert len(list(o2.glob("z_*.json"))) == 1
        logs.clear()

        def infer_stop(sfen, ply):
            (o2 / "STOP").write_text("") if len(sfen) > 5 else None
            return infer(sfen, ply)
        relabel(o2, parts, keep, st, infer_stop, canary, total, log=logs.append)
        assert any("STOPPED" in m for m in logs) and len(list(o2.glob("z_*.json"))) == 2 and not (o2 / "STOP").exists()
        lk = take_lock(o2, quiet)                    # a STOP placed after the lock (while the GPU loads) still stops
        (o2 / "STOP").write_text("")
        calls.clear()
        assert relabel(o2, parts, keep, st, infer, canary, total, log=quiet, lock=lk) is None and not calls
        lk.close()
        # 5. guards: a canary off, values wrong (sign flipped), not finite; none writes the part
        for name, bad in (("CANARY", lambda s, p: infer(s, p) + (0.1 if len(s) == 5 else 0)),
                          ("SUSPECT", lambda s, p: -infer(s, p) if len(s) > 5 else infer(s, p)),
                          ("SUSPECT", lambda s, p: np.full(len(s), np.nan, np.float32) if len(s) > 5 else infer(s, p))):
            o3 = td / f"o3_{len(list(td.glob('o3_*')))}"
            try:
                relabel(o3, parts, keep, st, bad, canary, total, log=quiet)
                raise AssertionError(f"{name} passed")
            except SystemExit as e:
                assert name in str(e), e
            assert not list(o3.glob("z_*.f32")) and not list(o3.glob("z_*.json"))
        # 6. a part changed after its record; a second start while one holds the lock; a wrong total
        o4 = td / "o4"
        p = parts[1][2]
        good = p.read_bytes()
        p.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        try:
            relabel(o4, parts, keep, st, infer, canary, total, log=quiet)
            raise AssertionError("tamper passed")
        except SystemExit as e:
            assert "not its record" in str(e)
        p.write_bytes(good)
        o5 = td / "o5"
        o5.mkdir()
        held = open(o5 / "lock", "a+")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            relabel(o5, parts, keep, st, infer, canary, total, log=quiet)
            raise AssertionError("lock passed")
        except SystemExit as e:
            assert "another start" in str(e)
        held.close()
        try:
            relabel(td / "o6", parts, keep, st, infer, canary, total + 1, log=quiet)
            raise AssertionError("total passed")
        except SystemExit as e:
            assert "rows in all" in str(e)
        # 7. the keep rule
        try:
            kept_rows(full[:900].tobytes(), (1, 10))
            raise AssertionError("keep passed")
        except SystemExit as e:
            assert "keep rule" in str(e)
    print(f"RELABEL_AOBA_SELFTEST_OK parts={len(parts)} rows={total}")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["run", "status", "gputest", "selftest"])
    ap_.add_argument("--out", default=str(OUT))
    ap_.add_argument("--max-parts", type=int)
    a = ap_.parse_args()
    if a.cmd == "run":
        run(Path(a.out), a.max_parts)
    elif a.cmd == "status":
        status(Path(a.out))
    elif a.cmd == "gputest":
        gputest()
    else:
        selftest()


if __name__ == "__main__":
    main()
