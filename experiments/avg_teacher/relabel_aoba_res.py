"""Task 331: AobaZero 2025 values on the other hash residues (1..7) of full_thin.bin, one residue at a time, resumable.

A copy for the public repository of the tool that was run: only comments, this text and two
messages differ, so the code sha256 it records is not that of the finished runs. The pre-record ("the plan", cited by
section) is not published. Task 328 (relabel_aoba.py, left unchanged
so its records and code sha256 stay valid) labelled the rows whose position hash is 0 mod 8. This tool labels residue r
(1..7) the same way: the same 640 DL-relabel parts (make_t311.run_info / parts_of checks), the same TensorRT fp16 engine
(the plan file must have Task 328's sha256, also checked against work/task328/relabel/run.json; never rebuilt here),
the same features, batch, canary and value guards, the same per-part files (z_GGGG.f32, z_GGGG.json with its own
self_sha256), the same STOP / resume / lock rules. Each residue has its own directory ROOT/res<r>/ with its own
run.json and done.json; a run of residue r refuses any other residue's directory (name, run.json, part records with a
valid self_sha256) and Task 328's directory (work/task328 and below; checked before anything is created).

Settings (review r1, code M1): `value` = everything that decides z (model / plan / TensorRT / env / source records /
parts list / hash and keep rule / batch / scale / clamp / input / guards, and value_code_sha256 = sha256 of
relabel_aoba.py + aoba_probe.py + make_t311.py, the inference, feature and hash code; Task 328's run.json gives the same
dict with its code_sha256). value_fp must equal Task 328's and every existing residue's, or drive refuses
(RELABEL_AOBA_SETTINGS_CHANGED). tool_code_sha256 (this file with the three) may change between or within residues: it
is logged (RELABEL_AOBA_CODE_CHANGED old->new) and recorded in run.json (code_changes), and is not in the settings fp.

The rows of residue r: position_hash(row) % 8 == r, in full_thin.bin's order; disjoint from residue 0 by the rule.
The row counts per part and residue come from one CPU pass (`count`, writes COUNTS, checks residue 0 against all 640 of
Task 328's part records); a run needs COUNTS and stops if a part's kept rows are not its count.

    source scripts/env.sh
    $VENV_PY -I experiments/avg_teacher/relabel_aoba_res.py selftest          # no GPU, made-up data, ~1 s
    nice -n 10 taskset -c 4-15 $VENV_PY -I experiments/avg_teacher/relabel_aoba_res.py count   # CPU, a few minutes
    $VENV_PY -I experiments/avg_teacher/relabel_aoba_res.py status [--last-residue 7]
    $VENV_PY -I experiments/avg_teacher/relabel_aoba_res.py inspect --residue 1    # no GPU: the post-run checklist
    scripts/detached.sh t331_relabel bash -c 'source scripts/env.sh && nice -n 10 taskset -c 4-15 "$VENV_PY" -I \
        experiments/avg_teacher/relabel_aoba_res.py drive --last-residue 1'
    ... relabel_aoba_res.py recheck --residue 1 --parts 3,17    # GPU: outlier parts again into work/task331/recheck/

drive: residues 1, 2, ... up to --last-residue (default 1), in order; a residue already done is skipped. Not started
when nvidia-smi lists a compute process (RELABEL_AOBA_GPU_BUSY), another drive holds ROOT/lock, or a residue would
start with < 3 GB free (RELABEL_AOBA_DISK_LOW). A STOP file in ROOT or in the residue's directory stops at the next
part boundary (renamed STOP.used-<time>); free space < 1 GB also stops at a part boundary. The same command resumes.
Exit codes: 0 all asked residues done (RELABEL_AOBA_ALL_DONE), 3 stopped by STOP (RELABEL_AOBA_STOPPED) or paused by
--max-parts, 4 stopped for disk space (RELABEL_AOBA_DISK_LOW); any guard or check failure exits with its message.
Marks per residue: RELABEL_AOBA_RES_START res=r, RELABEL_AOBA_PART res=r ..., RELABEL_AOBA_RES_DONE res=r rows=...
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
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
import relabel_aoba as rl  # noqa: E402

DATA = ap.DATA
T331 = DATA / "work/task331"
ROOT = T331 / "relabel"
COUNTS = T331 / "counts.json"
SCRATCH = T331 / "scratch"
T328_RUN = rl.OUT / "run.json"
FORBIDDEN = [rl.OUT.parent]          # work/task328 and everything below it
N_PARTS = 640
RESIDUES = range(1, mt.MOD)
RATE_GUESS = 6000            # rows/s for the ETA before a residue has parts (Task 328: 399,648,336 rows in 18.5 h)
DISK_START, DISK_STOP = 3e9, 1e9
VALUE_KEYS = ("model_sha256", "plan_sha256", "trt", "full_sha256", "full_rows", "keep", "runs", "parts",
              "parts_list_sha256", "mod", "batch", "scale", "clamp", "input", "canary", "guard", "env")
RUN_EXTRA = ("at", "fp", "code_changes", "tool_code_sha256", "caller_sha256")  # in run.json, not in the settings fp
# run.json files written before value_code_sha256 existed: their code_sha256 -> the value code they ran with.
# ef00e36f = Task 328's relabel_aoba.py + aoba_probe.py + make_t311.py (= relabel_aoba.code_sha() today);
# bfeb093f = this tool at its first commit with the same three files (the scratch timing run of 12/18), checked
# 12/18 by hashing that commit's file with the three unchanged files.
LEGACY_VALUE_CODE = {"ef00e36fcd9397cbd86853b2bf185c54e1777a16b01944a0e1bc0ea11f294275":
                     "ef00e36fcd9397cbd86853b2bf185c54e1777a16b01944a0e1bc0ea11f294275",
                     "bfeb093f0cc3f25830ae475ae86e02c6457e1e1bccaa68510d459ae3f19db0fc":
                     "ef00e36fcd9397cbd86853b2bf185c54e1777a16b01944a0e1bc0ea11f294275"}
# the wrapper's value-deciding source (kept_rows, compute_part, save_part) at this version; the selftest checks it, so a
# change of those functions fails the selftest until it is handled by the plan's §4 procedure
WRAPPER_VALUE_SHA = "f8a3b9adb461962f994c7e1f1cddd2874a8e5421cc09b8833bbfcc50b0d3850e"
# run.json files without wrapper_value_sha256: the first tool version (code sha bfeb093f, the scratch timing run of
# 12/18). Its kept_rows differs from today's only in part of the docstring (the executable AST is equal; review r3),
# and its relabel_res did inline exactly what compute_part and save_part do (the same calls in the same order; split
# out at review r2 without other changes); the residue-1 inspect compares the scratch parts' bytes with the real
# run's anyway. The target is the literal sha256 checked at review r2 (not the constant, which a later change moves).
LEGACY_WRAPPER_VALUE = {"bfeb093f0cc3f25830ae475ae86e02c6457e1e1bccaa68510d459ae3f19db0fc":
                        "f8a3b9adb461962f994c7e1f1cddd2874a8e5421cc09b8833bbfcc50b0d3850e"}
# accepted changes of WRAPPER_VALUE_SHA (old, new, reason, decided: the maintainer's recorded decision and the byte recheck)
ACCEPTED_WRAPPER_VALUE_CHANGES = []
# post-run value lines per part (review r1, stats MID), fixed before the run from residue 0's 640 part records:
# observed corr 0.95032-0.95126, flip 0.035207-0.036964, mean_abs_a 1546.51-1556.97, canary max 0
LINES = dict(corr_a_d=(0.948, 0.954), flip_absd200=(0.033, 0.039), mean_abs_a=(1540.0, 1563.0))
CROSS_PARTS = (0, 1)         # residue 1: the real run's parts compared with the scratch timing run (both required)


def code_sha():
    h = hashlib.sha256()
    for p in (Path(__file__), HERE / "relabel_aoba.py", HERE / "aoba_probe.py", HERE.parent / "teacher_dl/make_t311.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


def disk_free(path):
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def kept_rows(raw, keep, residue):
    """The rows of a part whose position hash is `residue` mod 8, each passing full.json's keep rule
    (relabel_aoba.kept_rows with the residue as a setting; selftest: the same rows for residue 0)."""
    rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
    sel = (mt.position_hash(rows) % np.uint64(mt.MOD)) == np.uint64(residue)
    k = rows[sel]
    t, d = (np.uint64(x) for x in keep)
    if not np.all(mt.third_hash(mt.second_hash(k)) % d < t):
        raise SystemExit("RELABEL_AOBA_FAIL a kept row fails full.json's keep rule")
    return np.ascontiguousarray(k)


def part_counts(raw):
    """Rows per residue (8 counts) of a part's bytes."""
    rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
    return np.bincount((mt.position_hash(rows) % np.uint64(mt.MOD)).astype(np.int64), minlength=mt.MOD).tolist()


def parts_list_sha(parts):
    """As relabel_aoba.settings' parts_list_sha256."""
    return hashlib.sha256(json.dumps([[r, k, rec["src_lo"], rec["sha256"]] for r, k, _, rec in parts]).encode()).hexdigest()


# ---------------------------------------------------------------- settings and records

def h16(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def core(st):
    return {k: v for k, v in st.items() if k not in RUN_EXTRA}


def settings_fp(st):
    """The fp the part records carry (residue 0 with Task 328's settings: the same fp as relabel_aoba)."""
    return h16(core(st))


def value_of(rj):
    """The value dict of a run.json (this tool's `value`, or built from an older run.json); None if unknown."""
    if "value" in rj:
        return rj["value"]
    code = LEGACY_VALUE_CODE.get(rj.get("code_sha256"))
    if code is None or any(k not in rj for k in VALUE_KEYS):
        return None
    return dict({k: rj[k] for k in VALUE_KEYS}, value_code_sha256=code)


def value_fp(rj):
    v = value_of(rj)
    return None if v is None else h16(v)


def tool_now(rj):
    ch = rj.get("code_changes") or []
    return ch[-1]["new"] if ch else rj.get("tool_code_sha256")


def read_json(p):
    try:
        x = json.loads(Path(p).read_text())
        return x if isinstance(x, dict) else None
    except (OSError, ValueError):
        return None


def valid_rec(out, g):
    """Part g's record if its self_sha256 holds (else None)."""
    rec = read_json(Path(out) / f"z_{g:04d}.json")
    return rec if rec is not None and rec.get("self_sha256") == rl.self_sha(rec) else None


def part_ok(out, g, fp, residue):
    """relabel_aoba.part_ok plus the residue field (None: records without it, i.e. Task 328's)."""
    if not rl.part_ok(Path(out), g, fp):
        return False
    return residue is None or (valid_rec(out, g) or {}).get("residue") == residue


def forbidden(path):
    p = Path(path).resolve()
    for f in FORBIDDEN:
        f = Path(f).resolve()
        if p == f or f in p.parents:
            return True
    return False


def check_dir(out, residue):
    """out must be <root>/res<residue>, not under Task 328's directory, and hold no other residue's records (records
    with a valid self_sha256 and another or no residue field; a record failing its own sha256 is redone)."""
    out = Path(out)
    if forbidden(out):
        raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {out} is under Task 328's directory; not started")
    if out.name != f"res{residue}":
        raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {out} is not a res{residue} directory; not started")
    rj = out / "run.json"
    if rj.exists():
        if read_json(rj) is None:        # review r3: the damage, not a WRONG_DIR "residue None"
            raise SystemExit(f"RELABEL_AOBA_RUN_JSON_DAMAGED res={residue} {rj} (unreadable); not started, report to "
                             "the maintainer")
        r0 = read_json(rj).get("residue")
        if r0 != residue:
            raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {rj} is residue {r0}'s, not {residue}; not started")
    for j in sorted(out.glob("z_*.json")):
        try:
            g = int(j.stem.split("_")[1])
        except ValueError:
            continue
        rec = valid_rec(out, g)
        if rec is not None and rec.get("residue") != residue:
            raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {j} is residue {rec.get('residue')}'s, not {residue}; not started")


def consume_stop(dirs):
    for d in dirs:
        if rl.consume_stop(Path(d)):
            return True
    return False


# ---------------------------------------------------------------- the core

def compute_part(path, rec, keep, residue, infer, canary, count, g):
    """Value-deciding (wrapper_value_sha256): the part's bytes checked, the rows of the residue in order, the canary,
    z = infer(rows), the values guard. Returns (kept rows, z float32 LE, canary numbers, value numbers)."""
    raw = path.read_bytes()
    if len(raw) != rec["rows"] * mt.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        raise SystemExit(f"RELABEL_AOBA_FAIL {path} is not its record (size or sha256)")
    kr = kept_rows(raw, keep, residue)
    del raw
    if count is not None and len(kr) != count:
        raise SystemExit(f"RELABEL_AOBA_FAIL part {g}: {len(kr)} rows of residue {residue}, counts say {count}")
    sfen, ply, d = rl.fields(kr)
    ok_c, num_c = rl.canary_check(infer(*canary[:2]), canary[2])
    if not ok_c:
        raise SystemExit(f"RELABEL_AOBA_CANARY_FAIL res={residue} part {g} {json.dumps(num_c)}")
    z = np.asarray(infer(sfen, ply), dtype="<f4")
    if len(z) != len(kr):
        raise SystemExit(f"RELABEL_AOBA_FAIL part {g}: {len(z)} values for {len(kr)} rows")
    ok_v, num_v = rl.guard(z, d)
    if not ok_v:
        raise SystemExit(f"RELABEL_AOBA_SUSPECT res={residue} part {g} {json.dumps(num_v)}")
    return kr, z, num_c, num_v


def save_part(out, g, run, k, rec, kr, z, fp, num_c, num_v, residue, t):
    """Value-deciding (wrapper_value_sha256): what is saved: z bytes (fsync, rename), then the part record."""
    zb = z.tobytes()
    rl.write_atomic(out / f"z_{g:04d}.f32", zb)
    secs = time.time() - t
    prec = dict(part=g, run=run, run_part=k, src_lo=rec["src_lo"], src_hi=rec["src_hi"], rows=int(len(kr)),
                src_part_sha256=rec["sha256"], kept_sha256=hashlib.sha256(kr.tobytes()).hexdigest(),
                z_sha256=hashlib.sha256(zb).hexdigest(), settings_fp=fp, canary=num_c, values=num_v,
                secs=round(secs, 1), rows_per_s=round(len(kr) / max(secs, 1e-9)), at=time.strftime("%F %T"),
                residue=residue)
    prec["self_sha256"] = rl.self_sha(prec)
    rl.write_atomic(out / f"z_{g:04d}.json", json.dumps(prec, indent=1).encode())
    return prec


WRAPPER_VALUE_FUNCS = ("kept_rows", "compute_part", "save_part")


def wrapper_value_sha():
    """sha256 of the source of this tool's value-deciding functions (review r2, code M1)."""
    import inspect as pyinspect
    mod = sys.modules[__name__]
    return hashlib.sha256("\n".join(pyinspect.getsource(getattr(mod, f)) for f in WRAPPER_VALUE_FUNCS)
                          .encode()).hexdigest()


CALLER_FUNCS = ("relabel_res",)


def caller_sha():
    """Informational (review r3, code MID 1): sha256 of the source of the function that calls compute_part and
    save_part. Not in the settings fp nor in the wrapper value sha (the running residues' records stay valid); written
    into new run.json files (caller_sha256) and into a mid-residue code_changes entry (caller_old / caller_new), so a
    tool change shows whether the caller of the value functions changed too (then diff it by hand, plan §4)."""
    import inspect as pyinspect
    mod = sys.modules[__name__]
    return hashlib.sha256("\n".join(pyinspect.getsource(getattr(mod, f)) for f in CALLER_FUNCS).encode()).hexdigest()


def wrapper_value_of(rj):
    w = rj.get("wrapper_value_sha256")
    return w if w is not None else LEGACY_WRAPPER_VALUE.get(rj.get("code_sha256"))


def same_wrapper(a, b, accepted=None):
    """a == b, or linked by entries of the accepted list (each a recorded maintainer decision with a byte recheck)."""
    if a is None or b is None:
        return False
    group = {a}
    pairs = [(x["old"], x["new"]) for x in (ACCEPTED_WRAPPER_VALUE_CHANGES if accepted is None else accepted)]
    grew = True
    while grew:
        grew = False
        for x, y in pairs:
            if (x in group) != (y in group):
                group |= {x, y}
                grew = True
    return b in group


def relabel_res(out, residue, parts, keep, st, infer, canary, total_rows, counts=None, max_parts=None, log=print,
                lock=None, stop_dirs=(), only=None):
    """relabel_aoba.relabel with the residue as a setting (st must hold residue=residue). counts: the rows of this
    residue per part (a part with other kept rows stops). only: compute just these parts (recheck), no done.json.
    Returns done.json's dict, 'partial' (only), 'disk' (free space below DISK_STOP), or None when stopped/paused."""
    out = Path(out)
    if st.get("residue") != residue:
        raise SystemExit(f"RELABEL_AOBA_FAIL settings residue {st.get('residue')} is not {residue}")
    check_dir(out, residue)              # before the lock (take_lock makes the directory)
    if lock is None:
        lock = rl.take_lock(out, log)
    check_dir(out, residue)
    stops = [out, *stop_dirs]
    fp = settings_fp(st)
    rj = out / "run.json"
    if rj.exists():
        first = read_json(rj)
        if first is None or first.get("fp") != settings_fp(first):
            raise SystemExit(f"RELABEL_AOBA_RUN_JSON_DAMAGED res={residue} {rj} (unreadable or its fp field is not its "
                             "settings' fp); not started, report to the maintainer")
        if core(first) != core(st):
            diff = sorted(k for k in set(core(first)) | set(core(st)) if first.get(k) != st.get(k))
            raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED res={residue} {diff}; not started")
        old, new = tool_now(first), st.get("tool_code_sha256")
        if new is not None and old != new:
            log(f"RELABEL_AOBA_CODE_CHANGED res={residue} {old}->{new} (the value fingerprint is the same)")
            ch = first.get("code_changes") or []
            c_old = ch[-1].get("caller_new") if ch else first.get("caller_sha256")
            first["code_changes"] = ch + [dict(old=old, new=new, at=time.strftime("%F %T"), caller_old=c_old,
                                               caller_new=st.get("caller_sha256"))]
            rl.write_atomic(rj, json.dumps(first, indent=1).encode())
        log(f"RELABEL_AOBA_RESUME res={residue} first start {first['at']} settings {fp}")
    else:
        rl.write_atomic(rj, json.dumps(dict(st, fp=fp, at=time.strftime("%F %T")), indent=1).encode())
        log(f"RELABEL_AOBA_FIRST res={residue} settings {fp}")
    for t in out.glob("*.tmp"):
        t.unlink()
    done = [g for g in range(len(parts)) if part_ok(out, g, fp, residue)]
    log(f"RELABEL_AOBA_PARTS res={residue} total={len(parts)} done={len(done)} {time.strftime('%F %T')}")
    t0, n_new = time.time(), 0
    for g, (run, k, path, rec) in enumerate(parts):
        if g in done or (only is not None and g not in only):
            continue
        if max_parts is not None and n_new >= max_parts:
            log(f"RELABEL_AOBA_PAUSED res={residue} after {n_new} parts (max_parts)")
            return None
        if consume_stop(stops):
            log(f"RELABEL_AOBA_STOPPED res={residue} at the STOP file, before part {g} {time.strftime('%F %T')}")
            return None
        free = disk_free(out)
        if free < DISK_STOP:
            log(f"RELABEL_AOBA_DISK_LOW res={residue} free={free} < {DISK_STOP:.0f}; stopped before part {g} "
                f"{time.strftime('%F %T')}")
            return "disk"
        t = time.time()
        kr, z, num_c, num_v = compute_part(path, rec, keep, residue, infer, canary,
                                           None if counts is None else counts[g], g)
        prec = save_part(out, g, run, k, rec, kr, z, fp, num_c, num_v, residue, t)
        n_new += 1
        done.append(g)
        log(f"RELABEL_AOBA_PART res={residue} {g} ({run} {k}) rows={len(kr)} {prec['rows_per_s']} rows/s "
            f"corr={num_v['corr_a_d']:.3f} flip={num_v['flip_absd200']:.3f} canary_max={num_c['max']} "
            f"done={len(done)}/{len(parts)} {time.time() - t0:.0f}s {prec['at']}")
        if consume_stop(stops):
            log(f"RELABEL_AOBA_STOPPED res={residue} at the STOP file, after part {g} {time.strftime('%F %T')}")
            return None
    if only is not None:
        return "partial"
    recs = [json.loads((out / f"z_{g:04d}.json").read_text()) for g in range(len(parts))]
    rows = sum(r["rows"] for r in recs)
    if rows != total_rows:
        raise SystemExit(f"RELABEL_AOBA_FAIL res={residue} {rows} rows in all, not {total_rows}")
    lst = [[r["part"], r["rows"], r["kept_sha256"], r["z_sha256"]] for r in recs]
    res = dict(rows=rows, parts=len(recs), settings_fp=fp,
               parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(), at=time.strftime("%F %T"),
               residue=residue)
    rl.write_atomic(out / "done.json", json.dumps(res, indent=1).encode())
    log(f"RELABEL_AOBA_RES_DONE res={residue} rows={rows} parts={len(recs)} parts_sha256={res['parts_sha256'][:16]} "
        f"{res['at']}")
    return res


_READ = object()


def res_done(out, residue, n_parts, total, done=_READ):
    """(done, problems): run.json (residue, stored fp = its settings' fp), every part good with this residue, done.json
    (residue, settings fp, rows = total, parts list sha256). residue None: Task 328's records (no residue fields).
    done: an already read done.json dict (or None) to check instead of reading the file (inspect, review r4)."""
    out, probs = Path(out), []
    first = read_json(out / "run.json")
    if first is None:
        return False, ["no readable run.json"]
    fp = settings_fp(first)
    if first.get("fp") != fp:
        probs.append(f"run.json fp field {first.get('fp')} is not its settings' {fp}")
    if residue is not None and first.get("residue") != residue:
        probs.append(f"run.json residue {first.get('residue')} is not {residue}")
    good = [g for g in range(n_parts) if part_ok(out, g, fp, residue)]
    if len(good) != n_parts:
        probs.append(f"{n_parts - len(good)} parts not good")
        return False, probs
    recs = [json.loads((out / f"z_{g:04d}.json").read_text()) for g in range(n_parts)]
    rows = sum(r["rows"] for r in recs)
    dj = read_json(out / "done.json") if done is _READ else (done if isinstance(done, dict) else None)
    lst = [[r["part"], r["rows"], r["kept_sha256"], r["z_sha256"]] for r in recs]
    if dj is None:
        probs.append("no readable done.json")
    else:
        if residue is not None and dj.get("residue") != residue:
            probs.append(f"done.json residue {dj.get('residue')} is not {residue}")
        if dj.get("settings_fp") != fp:
            probs.append("done.json settings_fp differs")
        if dj.get("parts") != n_parts:
            probs.append(f"done.json parts {dj.get('parts')} is not {n_parts}")
        if not dj.get("rows") == rows == total:
            probs.append(f"rows {dj.get('rows')} / {rows} / {total}")
        if dj.get("parts_sha256") != hashlib.sha256(json.dumps(lst).encode()).hexdigest():
            probs.append("done.json parts_sha256 differs")
    return not probs, probs


def drive_core(root, last, parts, keep, counts, st_of, infer, canary, t328_vfp, max_parts=None, log=print,
               lock=None):
    """Residues 1..last in order. counts: [part][residue] rows. st_of(r, total) -> settings. t328_vfp: Task 328's
    value fp. Returns 'done', 'stopped' or 'disk'."""
    root = Path(root)
    if forbidden(root):
        raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {root} is under Task 328's directory; not started")
    if not 1 <= last <= max(RESIDUES):
        raise SystemExit(f"RELABEL_AOBA_FAIL --last-residue {last} is not in 1..{max(RESIDUES)}")
    if lock is None:
        lock = rl.take_lock(root, log)
    vfp, wv = st_of(1, 0)["value_fp"], st_of(1, 0).get("wrapper_value_sha256")
    if t328_vfp != vfp:
        raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED value fp {vfp} is not Task 328's {t328_vfp}; not started")
    prev_tool = None
    for r in RESIDUES:                        # every residue already started, done or not, before any skip or start
        rj = read_json(root / f"res{r}" / "run.json")
        if rj is None:
            continue
        if value_fp(rj) != vfp:
            raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED res={r}'s value fp {value_fp(rj)} is not {vfp}; "
                             "not started")
        if not same_wrapper(wrapper_value_of(rj), wv):
            raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED res={r}'s wrapper value sha {wrapper_value_of(rj)} is not "
                             f"{wv} (nor an accepted change); not started")
        prev_tool = tool_now(rj)
    for r in range(1, last + 1):
        out = root / f"res{r}"
        total = sum(c[r] for c in counts)
        st = st_of(r, total)
        ok, _ = res_done(out, r, len(parts), total)
        if ok:
            log(f"RELABEL_AOBA_RES_SKIP res={r} already done ({total} rows)")
            continue
        if consume_stop([root]):
            log(f"RELABEL_AOBA_STOPPED res={r} at the STOP file, before the residue {time.strftime('%F %T')}")
            return "stopped"
        free = disk_free(root)
        if free < DISK_START:
            raise SystemExit(f"RELABEL_AOBA_DISK_LOW res={r} free={free} < {DISK_START:.0f}; not started")
        if not (out / "run.json").exists() and prev_tool is not None and prev_tool != st.get("tool_code_sha256"):
            log(f"RELABEL_AOBA_CODE_CHANGED res={r} {prev_tool}->{st.get('tool_code_sha256')} (from the last started "
                "residue; the value fingerprint is the same)")
        log(f"RELABEL_AOBA_RES_START res={r} rows={total} {time.strftime('%F %T')}")
        n0 = len(list(out.glob("z_*.json"))) if out.exists() else 0
        res = relabel_res(out, r, parts, keep, st, infer, canary, total, [c[r] for c in counts], max_parts=max_parts,
                          log=log, stop_dirs=[root])
        if res is None:
            return "stopped"
        if res == "disk":
            return "disk"
        prev_tool = st.get("tool_code_sha256")
        if max_parts is not None:
            max_parts -= max(0, len(list(out.glob("z_*.json"))) - n0)
    log(f"RELABEL_AOBA_ALL_DONE residues=1..{last} {time.strftime('%F %T')}")
    return "done"


# ---------------------------------------------------------------- post-run inspection and recheck

def lock_held(path):
    """True if another open file holds the flock of `path` (opened read only; nothing is created or written)."""
    if not Path(path).exists():
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def inspect_core(out, residue, counts_r, expect_vfp, parts=None, scratch=None, lines=LINES, log=print):
    """The plan's §7 checklist from the records (no GPU). residue None: Task 328's directory (no residue fields).
    Returns dict(verdict=PASS|OUTLIERS|FAIL, problems, outliers, numbers)."""
    out, probs, outl = Path(out), [], []
    lock_files = [out / "lock"] + ([out.parent / "lock"] if residue is not None else [])
    if any(lock_held(f) for f in lock_files):
        probs.append("a drive / recheck / quarantine holds the lock at the start of the inspection")
    dj_path = out / "done.json"
    done_raw = dj_path.read_bytes() if dj_path.exists() else None      # read once: checked and reported (review r4)
    try:
        done = json.loads(done_raw) if done_raw is not None else None
    except ValueError:
        done = None
    done = done if isinstance(done, dict) else None
    seen = {}
    first = read_json(out / "run.json")
    if first is None:
        probs.append("no readable run.json")
        fp = None
    else:
        fp = settings_fp(first)
        if first.get("fp") != fp:
            probs.append("run.json fp field is not its settings' fp")
        if residue is not None and first.get("residue") != residue:
            probs.append(f"run.json residue {first.get('residue')}")
        if value_fp(first) != expect_vfp:
            probs.append(f"value fp {value_fp(first)} is not {expect_vfp}")
    n = len(counts_r)
    nums = {k: [] for k in (*lines, "canary_max", "canary_mean")}
    rows = 0
    for g in range(n):
        rec = valid_rec(out, g)
        if rec is None:
            probs.append(f"part {g}: no record with a valid self_sha256")
            continue
        seen[g] = rec.get("self_sha256")
        bad = []
        if rec.get("settings_fp") != fp:
            bad.append("settings_fp")
        if rec.get("part") != g:
            bad.append("part")
        if residue is not None and rec.get("residue") != residue:
            bad.append("residue")
        if rec.get("rows") != counts_r[g]:
            bad.append(f"rows {rec.get('rows')} != counts {counts_r[g]}")
        if parts is not None and rec.get("src_part_sha256") != parts[g][3]["sha256"]:
            bad.append("src_part_sha256")
        f = out / f"z_{g:04d}.f32"
        if not f.exists() or f.stat().st_size != 4 * int(rec.get("rows", -1)):
            bad.append("z size")
        elif ap.sha256_file(f) != rec.get("z_sha256"):
            bad.append("z sha256")
        v, c = rec.get("values") or {}, rec.get("canary") or {}
        if v.get("finite") is not True:
            bad.append("values not finite")
        if bad:
            probs.append(f"part {g}: {', '.join(bad)}")
            continue
        rows += rec["rows"]
        for k, (lo, hi) in lines.items():
            x = v.get(k)
            nums[k].append(x)
            if x is None or not lo <= x <= hi:
                outl.append(dict(part=g, field=k, value=x, line=[lo, hi]))
        nums["canary_max"].append(c.get("max"))
        nums["canary_mean"].append(c.get("mean"))
        if c.get("max") != 0:
            outl.append(dict(part=g, field="canary_max", value=c.get("max"), line=[0, 0]))
    ok, dprobs = res_done(out, residue, n, sum(counts_r), done=done) if first is not None else (False, [])
    probs += [f"done: {p}" for p in dprobs]
    if first is not None and not ok and not dprobs:
        probs.append("done: not done")
    cross = None
    if scratch is not None:              # required (residue 1): both parts compared and equal, else FAIL
        cross = []
        sj = read_json(Path(scratch) / "run.json")
        if sj is None:
            probs.append(f"cross-start: no scratch run.json in {scratch}")
        elif sj.get("fp") != settings_fp(sj):
            probs.append("cross-start: the scratch run.json fp field is not its settings' fp")
        elif value_fp(sj) != expect_vfp or sj.get("residue") != residue:
            probs.append("cross-start: the scratch run's value fp or residue differs")
        elif first is not None and not same_wrapper(wrapper_value_of(sj), wrapper_value_of(first)):
            probs.append("cross-start: the scratch run's wrapper value sha differs")
        else:
            sfp = settings_fp(sj)
            for g in CROSS_PARTS:
                srec, rrec = valid_rec(scratch, g), valid_rec(out, g)
                if srec is None or srec.get("settings_fp") != sfp:
                    probs.append(f"cross-start: no valid scratch record of part {g}")
                    continue
                if rrec is None:
                    probs.append(f"cross-start: no valid real record of part {g}")
                    continue
                same = srec.get("z_sha256") == rrec.get("z_sha256") and srec.get("kept_sha256") == rrec.get("kept_sha256")
                cross.append([g, same])
                if not same:
                    probs.append(f"part {g}: z_sha256 differs from the scratch run's")
    # review r4: the records must not change during the inspection (a repair beside it), and no start holds the lock
    now_raw = dj_path.read_bytes() if dj_path.exists() else None
    if now_raw != done_raw:
        probs.append("done.json changed during the inspection (inspect again)")
    changed = [g for g, sh in seen.items() if (valid_rec(out, g) or {}).get("self_sha256") != sh]
    if changed:
        probs.append(f"part records changed during the inspection {changed[:20]} (inspect again)")
    if any(lock_held(f) for f in lock_files):
        probs.append("a drive / recheck / quarantine holds the lock at the end of the inspection")
    numbers = {k: [min(x), max(x)] if x and None not in x else None for k, x in nums.items()}
    verdict = "FAIL" if probs else ("OUTLIERS" if outl else "PASS")
    for o in outl:
        log(f"RELABEL_AOBA_INSPECT_OUTLIER res={residue} part={o['part']} {o['field']}={o['value']} line={o['line']}")
    for p in probs[:50]:
        log(f"RELABEL_AOBA_INSPECT_PROBLEM res={residue} {p}")
    log(f"RELABEL_AOBA_INSPECT res={residue} verdict={verdict} rows={rows} problems={len(probs)} outliers={len(outl)} "
        f"ranges={json.dumps(numbers)} cross={json.dumps(cross)}")
    done = done or {}
    # review r3: which done.json was inspected (make_t332 compares parts_sha256 / settings_fp with today's done.json);
    # at is this inspection's time, done_at the inspected done.json's
    return dict(verdict=verdict, problems=probs, outliers=outl, numbers=numbers, rows=rows, cross=cross,
                parts_sha256=done.get("parts_sha256"), settings_fp=done.get("settings_fp"), done_at=done.get("at"),
                lines=dict(lines, canary_max=(0, 0)), tool_code_sha256=code_sha(),
                wrapper_value_sha256=wrapper_value_sha(),
                run_wrapper_value_sha256=None if first is None else wrapper_value_of(first), at=time.strftime("%F %T"))


RECHECK_UNWRITTEN_RC = 8                 # recheck's result.json could not be written: never read as a result


def write_result(base, res, log=print):
    """Write <base>/result.json; if that fails, log RELABEL_AOBA_RECHECK_RESULT_UNWRITTEN and exit with
    RECHECK_UNWRITTEN_RC (review r4: a missing result is never read as a success)."""
    try:
        Path(base).mkdir(parents=True, exist_ok=True)
        rl.write_atomic(Path(base) / "result.json", json.dumps(res, indent=1).encode())
    except BaseException as e:           # noqa: B036
        log(f"RELABEL_AOBA_RECHECK_RESULT_UNWRITTEN {base} {type(e).__name__}: {e}")
        raise SystemExit(RECHECK_UNWRITTEN_RC)


def aborted_result(residue, ids, real, out, why):
    return dict(residue=residue, parts=sorted(set(ids)), verdict="ABORTED",
                words={str(g): "ABORTED" for g in sorted(set(ids))}, real_z_sha256={}, real_records={}, reason=why,
                real=str(real), out=str(out), at=time.strftime("%F %T"))


def recheck_guarded(base, residue, ids, real, run, log=print):
    """Run run() (the recheck's setup, engine and recheck_core); any exception before recheck_core has written its
    result leaves an ABORTED <base>/result.json (review r4: settings, lock, engine init), then is raised again."""
    try:
        return run()
    except BaseException as e:           # noqa: B036
        if isinstance(e, SystemExit) and e.code == RECHECK_UNWRITTEN_RC:
            raise
        if not (Path(base) / "result.json").exists():
            why = f"error before the recheck {type(e).__name__}: {e}"
            log(f"RELABEL_AOBA_RECHECK_ABORTED res={residue} reason={why}")
            write_result(base, aborted_result(residue, ids, real, Path(base) / f"res{residue}", why), log)
        raise


def recheck_core(out, real, residue, ids, parts, keep, st, infer, canary, counts_r, root, log=print, lock=None):
    """Parts `ids` again into `out` (<base>/<time>/res<residue>), compared byte for byte with the real directory.
    Holds ROOT's lock (never together with drive) and stops at ROOT's STOP file too (review r3). Verdict per part:
    SAME, DIFF (both records read and valid, the bytes differ), CANARY (the recomputed canary max is not 0: an
    inference fault, neither SAME nor DIFF), or ABORTED (not recomputed, not compared, or the real record unreadable /
    not valid: review r4). The whole: ABORTED if any listed part is ABORTED, or on any error (a stop, disk, OSError,
    the lock, KeyboardInterrupt, ...; reviews r3/r4), and then result.json still says ABORTED (if result.json cannot be
    written: exit RECHECK_UNWRITTEN_RC). result.json records per compared part the real record it was compared against:
    its z_sha256 (real_z_sha256) and its own self_sha256 and at (real_records); quarantine needs both.
    Returns (verdict, words)."""
    out = Path(out)
    ids = sorted(set(ids))
    words, real_z, real_ids, why, pending, notes = {}, {}, {}, None, None, []

    def note_error(e, where):
        nonlocal pending
        if not isinstance(e, (Exception, SystemExit)):
            pending = e                  # KeyboardInterrupt and the like: write the result, then raise it
        return f"{where} {type(e).__name__}: {e}"
    try:
        if forbidden(root):
            raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {root} is under Task 328's directory; not started")
        if lock is None:
            lock = rl.take_lock(root, log)
        how = relabel_res(out, residue, parts, keep, st, infer, canary, sum(counts_r), counts_r, log=log,
                          stop_dirs=[root], only=set(ids))
        why = None if how == "partial" else ("stopped" if how is None else str(how))
    except BaseException as e:           # noqa: B036  any error: an ABORTED result, never a silent half
        why = note_error(e, "error")
    try:
        fp = settings_fp(st)
        for g in ids:
            if pending is not None or not part_ok(out, g, fp, residue):
                continue
            a, b = valid_rec(out, g), valid_rec(real, g)
            if b is None:                # review r4: an unreadable real record is not a DIFF
                notes.append(f"real record of part {g} unreadable or not valid")
                continue
            if (a.get("canary") or {}).get("max") != 0:
                words[g] = "CANARY"
            else:
                same = (a["z_sha256"] == b.get("z_sha256") and a["kept_sha256"] == b.get("kept_sha256")
                        and (out / f"z_{g:04d}.f32").read_bytes() == (Path(real) / f"z_{g:04d}.f32").read_bytes())
                words[g] = "SAME" if same else "DIFF"
            real_z[g] = b.get("z_sha256")
            real_ids[g] = dict(self_sha256=b.get("self_sha256"), at=b.get("at"))
            v = a.get("values") or {}
            outside = [k for k, (lo, hi) in LINES.items() if not lo <= v.get(k, float("nan")) <= hi]
            log(f"RELABEL_AOBA_RECHECK_{words[g]} res={residue} part={g} canary_max={(a.get('canary') or {}).get('max')} "
                f"outside_lines={outside}")
    except BaseException as e:           # noqa: B036  a read failure / interrupt while comparing: the rest is ABORTED
        why = (why + "; " if why else "") + note_error(e, "compare error")
    missing = [g for g in ids if g not in words]
    for g in missing:
        words[g] = "ABORTED"
        real_z.pop(g, None)
        real_ids.pop(g, None)
    if notes:
        why = (why + "; " if why else "") + "; ".join(notes)
    if why is None and missing:
        why = f"parts not recomputed {missing}"
    if why is None:
        verdict = "CANARY" if "CANARY" in words.values() else ("DIFF" if "DIFF" in words.values() else "SAME")
    else:
        verdict = "ABORTED"
        log(f"RELABEL_AOBA_RECHECK_ABORTED res={residue} reason={why} not_compared={missing}")
    res = dict(residue=residue, parts=ids, verdict=verdict, words={str(g): w for g, w in sorted(words.items())},
               real_z_sha256={str(g): z for g, z in sorted(real_z.items())},
               real_records={str(g): x for g, x in sorted(real_ids.items())}, reason=why, real=str(real),
               out=str(out), at=time.strftime("%F %T"))
    write_result(out.parent, res, log)
    log(f"RELABEL_AOBA_RECHECK res={residue} verdict={verdict} parts={ids}")
    if pending is not None:
        try:
            raise pending
        finally:                         # no frame -> exception -> frame cycle keeping the lock open
            pending = None
    return verdict, {g: w for g, w in sorted(words.items())}


def diff_sample(diff_parts, n=N_PARTS):
    """The fixed recheck sample after a DIFF (plan §7): two parts before and after each DIFF part, and 16 parts evenly
    spaced over 0..n-1."""
    s = {round(i * (n - 1) / 15) for i in range(16)}
    for g in diff_parts:
        s |= {x for x in (g - 2, g - 1, g + 1, g + 2) if 0 <= x < n}
    return sorted(s - set(diff_parts))


def same_record(seen, rec):
    """seen (a recheck result's real_records entry) names this very record."""
    return bool(isinstance(seen, dict) and rec and seen.get("self_sha256") is not None
                and seen.get("self_sha256") == rec.get("self_sha256") and seen.get("at") == rec.get("at"))


def quarantine_core(real, residue, ids, recheck_base, qbase, root, log=print, lock=None):
    """Move (not delete) z_GGGG.f32/.json of `ids` from the real directory to qbase/res<r>/<time>/, only when a recheck
    result of this residue has DIFF for exactly these parts (and no other word than SAME besides) and the real records
    of these parts are still the ones it compared (real_z_sha256 equals each current record's z_sha256, the current
    record is the compared record itself (its self_sha256 and at; review r4: a part redone without a quarantine), and no
    quarantine of these parts at or after the result's time; review r3: an old DIFF does not quarantine a part redone
    since, even when the redone bytes equal the old ones)."""
    if lock is None:
        lock = rl.take_lock(root, log)
    ids = sorted(set(ids))
    ok = None
    moved = [read_json(w) or {} for w in sorted((Path(qbase) / f"res{residue}").glob("*/why.json"))]
    for rj in sorted(Path(recheck_base).glob("*/result.json")):
        r = read_json(rj) or {}
        diff = sorted(int(g) for g, w in (r.get("words") or {}).items() if w == "DIFF")
        rz, rr = r.get("real_z_sha256") or {}, r.get("real_records") or {}
        if (r.get("residue") == residue and r.get("verdict") == "DIFF" and diff == ids
                and Path(r.get("real", "")).resolve() == Path(real).resolve()
                and all(rz.get(str(g)) is not None and rz.get(str(g)) == (valid_rec(real, g) or {}).get("z_sha256")
                        and same_record(rr.get(str(g)), valid_rec(real, g)) for g in ids)
                and not any(set(m.get("parts") or []) & set(ids) and str(m.get("at", "~")) >= str(r.get("at"))
                            for m in moved)):
            ok = rj
    if ok is None:
        raise SystemExit(f"RELABEL_AOBA_QUARANTINE_REFUSED res={residue} parts={ids}: no recheck result with DIFF for "
                         "exactly these parts against today's real records (recheck again)")
    dest = Path(qbase) / f"res{residue}" / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    for g in ids:
        for ext in ("json", "f32"):
            src = Path(real) / f"z_{g:04d}.{ext}"
            if src.exists():
                os.replace(src, dest / src.name)
    rl.write_atomic(dest / "why.json", json.dumps(dict(residue=residue, parts=ids, recheck=str(ok),
                                                       at=time.strftime("%F %T"))).encode())
    log(f"RELABEL_AOBA_QUARANTINED res={residue} parts={ids} to {dest}")
    return dest


# ---------------------------------------------------------------- guards and the real run

def gpu_busy(query=None):
    if query is None:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise SystemExit(f"RELABEL_AOBA_GPU_UNKNOWN nvidia-smi rc={r.returncode}; not started")
        query = r.stdout
    busy = [x.strip() for x in query.splitlines() if x.strip()]
    if busy:
        raise SystemExit(f"RELABEL_AOBA_GPU_BUSY {len(busy)} compute process(es) on the GPU (nvidia-smi); not started")


def check_engine():
    """The model and the stage-0 engine of Task 328 (plan sha256 = the tool's constant = Task 328's run.json)."""
    if ap.sha256_file(ap.MODEL) != ap.MODEL_SHA:
        raise SystemExit("RELABEL_AOBA_FAIL the model's sha256 differs")
    if not rl.PLAN.exists():
        raise SystemExit(f"RELABEL_AOBA_FAIL the TensorRT engine {rl.PLAN} is missing (not rebuilt here)")
    t328 = json.loads(T328_RUN.read_text())
    plan = ap.sha256_file(rl.PLAN)
    if not plan == rl.PLAN_SHA == t328.get("plan_sha256"):
        raise SystemExit("RELABEL_AOBA_FAIL the TensorRT engine is not Task 328's (sha256)")
    return t328


def load_counts(parts):
    try:
        c = json.loads(COUNTS.read_text())
    except (OSError, ValueError):
        raise SystemExit(f"RELABEL_AOBA_FAIL no counts ({COUNTS}); run `count` first")
    pc = c.get("per_part")
    if c.get("parts_list_sha256") != parts_list_sha(parts) or not isinstance(pc, list) or len(pc) != len(parts):
        raise SystemExit("RELABEL_AOBA_FAIL counts.json is not of these parts")
    for (_, _, _, rec), x in zip(parts, pc):
        if sum(x) != rec["rows"]:
            raise SystemExit("RELABEL_AOBA_FAIL counts.json's part sums are not the parts' rows")
    return pc


def real_settings(full_rec, info, parts, t328):
    base = rl.settings(full_rec, info, parts)
    v = dict({k: base[k] for k in VALUE_KEYS}, value_code_sha256=rl.code_sha())
    common = dict(task="task331_relabel_aoba", counts_sha256=ap.sha256_file(COUNTS), t328_settings_fp=t328["fp"],
                  workers=rl.WORKERS, value=v, value_fp=h16(v), tool_code_sha256=code_sha(),
                  wrapper_value_sha256=wrapper_value_sha(), caller_sha256=caller_sha())
    return lambda r, total: dict(common, residue=r, rows_total=total)


def setup(root, log):
    """The Task 331 root lock (drive, recheck and quarantine never run together), then the GPU and record checks."""
    if forbidden(root):
        raise SystemExit(f"RELABEL_AOBA_WRONG_DIR {root} is under Task 328's directory; not started")
    lock = rl.take_lock(root, log)
    gpu_busy()
    t328 = check_engine()
    full_rec, info, parts = rl.sources()
    counts = load_counts(parts)
    return lock, t328, full_rec, info, parts, counts


def drive(root, last, max_parts=None):
    log = lambda m: print(m, flush=True)  # noqa: E731
    lock, t328, full_rec, info, parts, counts = setup(root, log)
    log(f"RELABEL_AOBA_DRIVE last={last} root={root} {time.strftime('%F %T')}")
    st_of = real_settings(full_rec, info, parts, t328)
    inf = rl.Infer()
    try:
        how = drive_core(root, last, parts, full_rec["keep"], counts, st_of, inf, rl.load_canary(), value_fp(t328),
                         max_parts, log, lock)
    finally:
        inf.close()
    if how != "done":
        sys.exit(4 if how == "disk" else 3)


def recheck(residue, ids):
    log = lambda m: print(m, flush=True)  # noqa: E731
    base = T331 / "recheck" / time.strftime("%Y%m%d-%H%M%S")
    real = ROOT / f"res{residue}"

    def run():
        lock, t328, full_rec, info, parts, counts = setup(ROOT, log)
        st = real_settings(full_rec, info, parts, t328)(residue, sum(c[residue] for c in counts))
        rj = read_json(real / "run.json") or {}
        if value_fp(rj) != st["value_fp"] or value_fp(t328) != st["value_fp"]:
            raise SystemExit("RELABEL_AOBA_SETTINGS_CHANGED the recheck's value fp is not the real run's / Task 328's")
        if not same_wrapper(wrapper_value_of(rj), st["wrapper_value_sha256"]):
            raise SystemExit("RELABEL_AOBA_SETTINGS_CHANGED the recheck's wrapper value sha is not the real run's")
        inf = rl.Infer()
        try:
            return recheck_core(base / f"res{residue}", real, residue, ids, parts, full_rec["keep"], st, inf,
                                rl.load_canary(), [c[residue] for c in counts], ROOT, log, lock)
        finally:
            inf.close()
    verdict, _ = recheck_guarded(base, residue, ids, real, run, log)
    sys.exit(dict(SAME=0, DIFF=5, CANARY=6, ABORTED=7)[verdict])


def quarantine(residue, ids):
    log = lambda m: print(m, flush=True)  # noqa: E731
    quarantine_core(ROOT / f"res{residue}", residue, ids, T331 / "recheck", T331 / "quarantine", ROOT, log)


def inspect(residue, dest=None):
    counts = json.loads(COUNTS.read_text())["per_part"]
    t328 = read_json(T328_RUN)
    _, _, parts = rl.sources()
    if residue == 0:
        res = inspect_core(rl.OUT, None, [c[0] for c in counts], value_fp(t328), parts)
    else:
        res = inspect_core(ROOT / f"res{residue}", residue, [c[residue] for c in counts], value_fp(t328), parts,
                           scratch=SCRATCH / "res1" if residue == 1 else None)
    rl.write_atomic(Path(dest) if dest else T331 / f"inspect_res{residue}.json", json.dumps(res, indent=1).encode())
    sys.exit({"PASS": 0, "OUTLIERS": 2}.get(res["verdict"], 1))


def count(workers=8):
    """CPU pass: rows per residue of each of the 640 parts -> COUNTS; residue 0 must equal Task 328's part records."""
    from multiprocessing import get_context
    full_rec, info, parts = rl.sources()
    t = time.time()
    with get_context("spawn").Pool(workers) as pool:
        pc = pool.map(_count_job, [str(p) for _, _, p, _ in parts], chunksize=1)
    for (_, _, _, rec), x in zip(parts, pc):
        if sum(x) != rec["rows"]:
            raise SystemExit("RELABEL_AOBA_COUNT_FAIL a part's counts are not its rows")
    for g, x in enumerate(pc):
        j = json.loads((rl.OUT / f"z_{g:04d}.json").read_text())
        if j["rows"] != x[0]:
            raise SystemExit(f"RELABEL_AOBA_COUNT_FAIL part {g}: residue 0 has {x[0]} rows, Task 328 recorded {j['rows']}")
    tot = [sum(x[r] for x in pc) for r in range(mt.MOD)]
    if tot[0] != rl.ROWS_T311 or sum(tot) != full_rec["rows"]:
        raise SystemExit(f"RELABEL_AOBA_COUNT_FAIL totals {tot}")
    res = dict(parts_list_sha256=parts_list_sha(parts), full_sha256=full_rec["sha256"], full_rows=full_rec["rows"],
               totals=tot, per_part=pc, secs=round(time.time() - t, 1), at=time.strftime("%F %T"),
               note="rows per position-hash residue (mod 8) of each DL-relabel part; residue 0 = Task 328's records")
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    rl.write_atomic(COUNTS, json.dumps(res).encode())
    print(f"RELABEL_AOBA_COUNT totals={tot} secs={res['secs']}", flush=True)


def _count_job(path):
    return part_counts(Path(path).read_bytes())


def status(root=ROOT, last=7, log=print, counts=None):
    """Residue 0 (Task 328's directory) and residues 1..7: parts good, rows, done with its problems; ETA to --last."""
    root = Path(root)
    if counts is None:
        try:
            counts = json.loads(COUNTS.read_text())["per_part"]
        except (OSError, ValueError, KeyError):
            counts = None
    n = len(counts) if counts else N_PARTS
    if root == ROOT:
        ok0, p0 = res_done(rl.OUT, None, N_PARTS, rl.ROWS_T311)
        log(f"RELABEL_AOBA_STATUS res=0 (Task 328) done={ok0} {p0 if p0 else ''}")
    left_rows, rate, out_all = 0, None, {}
    for r in RESIDUES:
        out = root / f"res{r}"
        total = sum(c[r] for c in counts) if counts else None
        first = read_json(out / "run.json")
        recs, bad = [], []
        if first is not None:
            fp = settings_fp(first)
            for g in range(n):
                if part_ok(out, g, fp, r):
                    recs.append(json.loads((out / f"z_{g:04d}.json").read_text()))
                elif (out / f"z_{g:04d}.json").exists() or (out / f"z_{g:04d}.f32").exists():
                    bad.append(g)
        rows = sum(x["rows"] for x in recs)
        done, probs = res_done(out, r, n, total) if first is not None and total else (False, [])
        if recs:
            last10 = sorted(recs, key=lambda x: x["at"])[-10:]
            rate = float(np.mean([x["rows_per_s"] for x in last10]))
        if r <= last and total:
            left_rows += total - rows
        out_all[r] = dict(good=len(recs), bad=bad, rows=rows, total=total, done=done, problems=probs)
        if first is not None or r <= last:
            extra = f" problems={probs}" if probs and recs else ""
            log(f"RELABEL_AOBA_STATUS res={r} good={len(recs)}/{n} bad={bad} rows={rows}/{total} done={done}{extra}")
    rr = rate or RATE_GUESS
    log(f"RELABEL_AOBA_STATUS to res={last}: {left_rows} rows left, ~{left_rows / rr / 3600:.1f} h at "
        f"{rr:.0f} rows/s ({'last 10 parts' if rate else 'guess'})")
    return out_all


# ---------------------------------------------------------------- self-test (no GPU)

def selftest():
    global disk_free
    real_free = disk_free
    free_now = [1e12]
    disk_free = lambda p: free_now[0]  # noqa: E731
    try:
        _selftest(free_now)
    finally:
        disk_free = real_free


def _selftest(free_now):
    rng = np.random.default_rng(331)
    keep = (7, 10)
    quiet = lambda m: None  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pre = rng.integers(0, 256, size=(16000, mt.REC), dtype=np.uint8)
        full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        d_all = rng.integers(-3000, 3000, n)
        full = mt.with_scores(full, d_all)
        parts, part = [], 1500
        for run_, a, b in (("r1", 0, 6000), ("r2", 6000, n)):
            rd = td / run_
            rd.mkdir()
            for k, lo in enumerate(range(a, b, part)):
                hi = min(lo + part, b)
                p = rd / f"part_{k:04d}.bin"
                p.write_bytes(full[lo:hi].tobytes())
                parts.append((run_, k, p, dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo,
                                               sha256=hashlib.sha256(full[lo:hi].tobytes()).hexdigest())))
        # 1. the residues split the rows: disjoint, all rows once, counts = kept rows; residue 0 = relabel_aoba's rows
        counts = [part_counts(p.read_bytes()) for _, _, p, _ in parts]
        resid = (mt.position_hash(full) % np.uint64(mt.MOD)).astype(np.int64)
        seen = np.zeros(n, np.int64)
        for r in range(mt.MOD):
            got = np.concatenate([kept_rows(p.read_bytes(), keep, r) for _, _, p, _ in parts])
            assert np.array_equal(got, full[resid == r]) and len(got) == sum(c[r] for c in counts) > 50
            seen += resid == r
            if r:
                s0 = {bytes(x) for x in full[resid == 0][:, :32]}
                assert not any(bytes(x) in s0 for x in got[:, :32])          # no position of residue r is in res 0
        assert np.all(seen == 1)
        assert np.array_equal(kept_rows(parts[0][2].read_bytes(), keep, 0), rl.kept_rows(parts[0][2].read_bytes(), keep))

        table = {full[i, :32].tobytes(): d_all[i] for i in range(n)}
        calls = []

        def infer(sfen, ply):
            calls.append(len(sfen))
            dd = np.array([table.get(bytes(s), 0) for s in sfen], dtype=np.float64)
            return (dd / 600.0 + 0.01 * (ply.astype(np.float64) % 7)).astype(np.float32)
        csf = full[:5, :32].copy()
        cpl = np.ascontiguousarray(full[:5, 36:38]).view("<u2").ravel().copy()
        canary = (csf, cpl, infer(csf, cpl))
        tot = [sum(c[r] for c in counts) for r in range(mt.MOD)]
        cr = lambda r: [c[r] for c in counts]  # noqa: E731

        # 2. residue 0 through this tool = relabel_aoba (same z bytes and part fields); relabel_aoba.status accepts it;
        # a Task 328 style run.json (code_sha256 ef00e36f) has the value fp of this tool's value dict
        st0 = dict(task="t", residue=0)
        a0, b0 = td / "a" / "res0", td / "b0"
        rl.relabel(b0, parts, keep, st0, infer, canary, tot[0], log=quiet)
        relabel_res(a0, 0, parts, keep, st0, infer, canary, tot[0], cr(0), log=quiet)
        for g in range(len(parts)):
            assert (a0 / f"z_{g:04d}.f32").read_bytes() == (b0 / f"z_{g:04d}.f32").read_bytes()
            ja, jb = (json.loads((x / f"z_{g:04d}.json").read_text()) for x in (a0, b0))
            for key in ("rows", "kept_sha256", "z_sha256", "settings_fp", "src_part_sha256", "values"):
                assert ja[key] == jb[key], key
        assert rl.status(a0, len(parts), tot[0], quiet)["done"] and rl.status(b0, len(parts), tot[0], quiet)["done"]
        assert res_done(b0, None, len(parts), tot[0])[0] and res_done(a0, 0, len(parts), tot[0])[0]
        vals = {k: f"v_{k}" for k in VALUE_KEYS}
        t328_like = dict(vals, code_sha256=next(iter(LEGACY_VALUE_CODE)))
        V = dict(vals, value_code_sha256=next(iter(LEGACY_VALUE_CODE)))
        assert value_fp(t328_like) == h16(V) and value_fp(dict(vals, code_sha256="0" * 64)) is None

        # 3. drive across residues: STOP in the root during residue 1, resume, last=2, rerun computes nothing, last=3
        root = td / "root"

        def st_maker(v, tool, wv="W"):
            return lambda r, total: dict(task="t331", residue=r, rows_total=total, value=v, value_fp=h16(v),
                                         tool_code_sha256=tool, wrapper_value_sha256=wv)
        st_of = st_maker(V, "A")
        T = h16(V)
        logs = []

        def infer_stop(sfen, ply):
            if len(sfen) > 5 and len(calls) > 6:
                (root / "STOP").write_text("")
            return infer(sfen, ply)
        assert drive_core(root, 2, parts, keep, counts, st_of, infer_stop, canary, T, log=logs.append) == "stopped"
        assert any("RELABEL_AOBA_STOPPED res=1" in m for m in logs) and not (root / "STOP").exists()
        n1 = len(list((root / "res1").glob("z_*.json")))
        assert 0 < n1 < len(parts) and not (root / "res2").exists()
        assert drive_core(root, 2, parts, keep, counts, st_of, infer, canary, T, max_parts=1, log=quiet) == "stopped"
        assert len(list((root / "res1").glob("z_*.json"))) == n1 + 1
        # M2: a record damaged in its residue field (self sha fails) is redone, not refused
        j = root / "res1" / "z_0000.json"
        rec = json.loads(j.read_text())
        del rec["residue"]
        j.write_text(json.dumps(rec))
        calls.clear()
        logs.clear()
        assert drive_core(root, 2, parts, keep, counts, st_of, infer, canary, T, log=logs.append) == "done"
        assert len(calls) == 2 * (len(parts) - n1 - 1 + 1) + 2 * len(parts)       # canary + part, only parts not done
        assert [m.split()[0] + " " + m.split()[1] for m in logs if "RES_DONE" in m] == [
            "RELABEL_AOBA_RES_DONE res=1", "RELABEL_AOBA_RES_DONE res=2"] and "ALL_DONE" in logs[-1]
        for r in (1, 2):
            dj = json.loads((root / f"res{r}/done.json").read_text())
            assert dj["rows"] == tot[r] and dj["residue"] == r
            z = np.concatenate([np.fromfile(root / f"res{r}/z_{g:04d}.f32", "<f4") for g in range(len(parts))])
            kept = full[resid == r]
            assert np.array_equal(z, infer(kept[:, :32], np.ascontiguousarray(kept[:, 36:38]).view("<u2").ravel()))
        calls.clear()
        assert drive_core(root, 2, parts, keep, counts, st_of, infer, canary, T, log=quiet) == "done" and not calls
        # M1: another value (code of the value path) after residue 1-2: refused before skipping; Task 328's fp differs:
        # refused; another tool sha with the same value: goes on, logged, recorded
        for so, tv, why in ((st_maker(dict(V, value_code_sha256="x"), "A"), h16(dict(V, value_code_sha256="x")),
                             "res=1's value fp"), (st_of, "f" * 16, "Task 328")):
            try:
                drive_core(root, 3, parts, keep, counts, so, infer, canary, tv, log=quiet)
                raise AssertionError("value change passed")
            except SystemExit as e:
                assert "SETTINGS_CHANGED" in str(e) and why in str(e), e
        # r2 M1: the wrapper's value code (kept_rows, compute_part, save_part) differs: refused unless accepted
        try:
            drive_core(root, 3, parts, keep, counts, st_maker(V, "A", "W2"), infer, canary, T, log=quiet)
            raise AssertionError("wrapper value change passed")
        except SystemExit as e:
            assert "SETTINGS_CHANGED" in str(e) and "wrapper value" in str(e), e
        assert not (root / "res3").exists() and not calls
        acc = [dict(old="W", new="W2"), dict(old="W3", new="W2")]
        assert same_wrapper("W", "W3", acc) and not same_wrapper("W", "W4", acc) and not same_wrapper("W", "W2", [])
        assert not same_wrapper(None, "W") and same_wrapper("W", "W")
        assert wrapper_value_sha() == WRAPPER_VALUE_SHA, "the value-deciding wrapper code changed: plan §4 procedure"
        assert wrapper_value_of(dict(code_sha256="bfeb093f0cc3f25830ae475ae86e02c6457e1e1bccaa68510d459ae3f19db0fc")) \
            == WRAPPER_VALUE_SHA and wrapper_value_of(dict(code_sha256="0" * 64)) is None
        (root / "res3").mkdir()
        (root / "res3" / "STOP").write_text("")                                   # a residue's own STOP also stops
        logs.clear()
        st_b = st_maker(V, "B")
        assert drive_core(root, 3, parts, keep, counts, st_b, infer, canary, T, log=logs.append) == "stopped"
        assert not calls and any("CODE_CHANGED res=3 A->B" in m for m in logs)
        assert drive_core(root, 3, parts, keep, counts, st_b, infer, canary, T, max_parts=1, log=quiet) == "stopped"
        logs.clear()
        assert drive_core(root, 3, parts, keep, counts, st_maker(V, "C"), infer, canary, T, log=logs.append) == "done"
        r3 = json.loads((root / "res3/run.json").read_text())
        assert r3["tool_code_sha256"] == "B" and [c["new"] for c in r3["code_changes"]] == ["C"]
        assert {"caller_old", "caller_new"} <= set(r3["code_changes"][-1])         # r3: informational caller sha
        assert LEGACY_WRAPPER_VALUE[next(iter(LEGACY_WRAPPER_VALUE))] == "f8a3b9adb461962f994c7e1f1cddd2874a8e5421cc0" \
            "9b8833bbfcc50b0d3850e" and "caller_sha256" in RUN_EXTRA and len(caller_sha()) == 64
        assert any("CODE_CHANGED res=3 B->C" in m for m in logs) and res_done(root / "res3", 3, len(parts), tot[3])[0]
        sa = status(root, 3, quiet, counts)
        assert all(sa[r]["done"] and sa[r]["rows"] == tot[r] for r in (1, 2, 3)) and not sa[4]["done"]

        # M3: damaged done.json residue / run.json fp field: not done, with the problem shown
        dj = root / "res2/done.json"
        good = dj.read_text()
        dj.write_text(json.dumps(dict(json.loads(good), residue=5)))
        ok, pr = res_done(root / "res2", 2, len(parts), tot[2])
        assert not ok and any("done.json residue" in p for p in pr) and not status(root, 3, quiet, counts)[2]["done"]
        dj.write_text(good)
        rj = root / "res2/run.json"
        good = rj.read_text()
        rj.write_text(json.dumps(dict(json.loads(good), fp="0" * 16)))
        ok, pr = res_done(root / "res2", 2, len(parts), tot[2])
        assert not ok and any("fp field" in p for p in pr)
        calls.clear()
        try:                                                                       # r2 M5: no resume on it
            relabel_res(root / "res2", 2, parts, keep, st_of(2, tot[2]), infer, canary, tot[2], log=quiet)
            raise AssertionError("damaged run.json passed")
        except SystemExit as e:
            assert "RUN_JSON_DAMAGED" in str(e) and not calls
        rj.write_text("{")                                                          # r3: unreadable -> not WRONG_DIR
        try:
            relabel_res(root / "res2", 2, parts, keep, st_of(2, tot[2]), infer, canary, tot[2], log=quiet)
            raise AssertionError("unreadable run.json passed")
        except SystemExit as e:
            assert "RUN_JSON_DAMAGED" in str(e) and "WRONG_DIR" not in str(e) and not calls
        rj.write_text(good)
        dj.write_text(json.dumps(dict(json.loads(dj.read_text()), parts=7)))     # r2 M4: done.json's parts
        ok, pr = res_done(root / "res2", 2, len(parts), tot[2])
        assert not ok and any("done.json parts" in p for p in pr)
        dj.write_text(json.dumps(dict(json.loads(dj.read_text()), parts=len(parts))))
        assert res_done(root / "res2", 2, len(parts), tot[2])[0]

        # 4. wrong directories: another residue's name, run.json, a valid record of another residue; Task 328's
        # directory before anything is made; settings
        for out, r, why in ((root / "res2", 1, "not a res1"), (td / "res1", 1, None)):
            try:
                relabel_res(out, r, parts, keep, st_of(r, tot[r]), infer, canary, tot[r], log=quiet)
                assert why is None
            except SystemExit as e:
                assert why and "WRONG_DIR" in str(e) and why in str(e), e
        w = td / "w" / "res4"
        w.mkdir(parents=True)
        (w / "run.json").write_text(json.dumps(dict(st_of(5, 1), fp="x", at="x")))
        w2 = td / "w2" / "res4"
        w2.mkdir(parents=True)
        r6 = dict(part=0, residue=6)
        r6["self_sha256"] = rl.self_sha(r6)
        (w2 / "z_0000.json").write_text(json.dumps(r6))
        for out in (w, w2):
            try:
                relabel_res(out, 4, parts, keep, st_of(4, tot[4]), infer, canary, tot[4], log=quiet)
                raise AssertionError("wrong directory passed")
            except SystemExit as e:
                assert "WRONG_DIR" in str(e), e
        FORBIDDEN.append(td / "t328")
        try:
            for f in (lambda: check_dir(td / "t328" / "relabel" / "res1", 1),
                      lambda: drive_core(td / "t328" / "x", 1, parts, keep, counts, st_of, infer, canary, T, log=quiet)):
                try:
                    f()
                    raise AssertionError("Task 328's directory passed")
                except SystemExit as e:
                    assert "Task 328" in str(e)
            assert not (td / "t328").exists()
        finally:
            FORBIDDEN.pop()
        try:
            relabel_res(root / "res1", 1, parts, keep, dict(st_of(1, tot[1]), x=2), infer, canary, tot[1], log=quiet)
            raise AssertionError("settings change passed")
        except SystemExit as e:
            assert "SETTINGS_CHANGED" in str(e)
        try:
            drive_core(root, 0, parts, keep, counts, st_of, infer, canary, T, log=quiet)
            raise AssertionError("last 0 passed")
        except SystemExit as e:
            assert "last-residue" in str(e)
        # 5. a part whose kept rows are not its count; the drive lock; the GPU guard; free space
        bad_counts = [list(c) for c in counts]
        bad_counts[0][5] += 1
        try:
            drive_core(td / "root5", 5, parts, keep, bad_counts, st_of, infer, canary, T, log=quiet)
            raise AssertionError("count passed")
        except SystemExit as e:
            assert "counts say" in str(e)
        held = rl.take_lock(root, quiet)
        try:
            drive_core(root, 3, parts, keep, counts, st_of, infer, canary, T, log=quiet)
            raise AssertionError("lock passed")
        except SystemExit as e:
            assert "another start" in str(e)
        held.close()
        gpu_busy("")
        try:
            gpu_busy("1234, python\n")
            raise AssertionError("busy GPU passed")
        except SystemExit as e:
            assert "GPU_BUSY" in str(e)
        free_now[0] = 2.9e9
        try:
            drive_core(root, 4, parts, keep, counts, st_of, infer, canary, T, log=quiet)
            raise AssertionError("low disk passed")
        except SystemExit as e:
            assert "DISK_LOW" in str(e) and not (root / "res4").exists()
        free_now[0] = 1e12

        def infer_fill(sfen, ply):
            if len(sfen) > 5:
                free_now[0] = 0.9e9
            return infer(sfen, ply)
        logs.clear()
        assert drive_core(root, 4, parts, keep, counts, st_of, infer_fill, canary, T, log=logs.append) == "disk"
        assert len(list((root / "res4").glob("z_*.json"))) == 1 and any("DISK_LOW res=4" in m for m in logs)
        free_now[0] = 1e12

        # 6. inspect: PASS; the scratch cross-check (same / different); outliers; a damaged z file; recheck
        lines = dict(corr_a_d=(0.99, 1.0), flip_absd200=(0.0, 0.01), mean_abs_a=(1000.0, 2000.0))
        sc = td / "scratch"
        assert drive_core(sc, 1, parts, keep, counts, st_maker(V, "Z"), infer, canary, T, max_parts=2,
                          log=quiet) == "stopped"
        ins = inspect_core(root / "res1", 1, cr(1), T, parts, scratch=sc / "res1", lines=lines, log=quiet)
        assert ins["verdict"] == "PASS" and ins["rows"] == tot[1] and ins["cross"] == [[0, True], [1, True]], ins
        assert ins["lines"] == dict(lines, canary_max=(0, 0)) and ins["tool_code_sha256"] == code_sha()
        d1 = json.loads((root / "res1/done.json").read_text())          # r3: which done.json was inspected
        assert (ins["parts_sha256"], ins["settings_fp"], ins["done_at"]) == (d1["parts_sha256"], d1["settings_fp"],
                                                                             d1["at"]) and ins["at"]
        sj = sc / "res1" / "run.json"                                   # r3: a damaged scratch fp field
        good = sj.read_text()
        sj.write_text(json.dumps(dict(json.loads(good), fp="0" * 16)))
        ins = inspect_core(root / "res1", 1, cr(1), T, parts, scratch=sc / "res1", lines=lines, log=quiet)
        assert ins["verdict"] == "FAIL" and any("scratch run.json fp" in p for p in ins["problems"])
        sj.write_text(good)
        # r2 M2: no scratch run, a missing scratch part record, another value fp: FAIL, not PASS
        sc2 = td / "scratch2"
        assert drive_core(sc2, 1, parts, keep, counts, st_maker(dict(V, value_code_sha256="y"), "Z"), infer, canary,
                          h16(dict(V, value_code_sha256="y")), max_parts=2, log=quiet) == "stopped"
        for scr, why in ((td / "nosuch" / "res1", "no scratch run.json"), (sc2 / "res1", "value fp")):
            ins = inspect_core(root / "res1", 1, cr(1), T, parts, scratch=scr, lines=lines, log=quiet)
            assert ins["verdict"] == "FAIL" and any(why in p for p in ins["problems"]), ins["problems"]
        os.replace(sc / "res1" / "z_0001.json", td / "keep.json")
        ins = inspect_core(root / "res1", 1, cr(1), T, parts, scratch=sc / "res1", lines=lines, log=quiet)
        assert ins["verdict"] == "FAIL" and any("scratch record of part 1" in p for p in ins["problems"])
        os.replace(td / "keep.json", sc / "res1" / "z_0001.json")
        j = sc / "res1" / "z_0001.json"
        rec = json.loads(j.read_text())
        rec["z_sha256"] = "0" * 64
        rec["self_sha256"] = rl.self_sha(rec)
        j.write_text(json.dumps(rec))
        ins = inspect_core(root / "res1", 1, cr(1), T, parts, scratch=sc / "res1", lines=lines, log=quiet)
        assert ins["verdict"] == "FAIL" and any("scratch" in p for p in ins["problems"])
        lines2 = dict(lines, corr_a_d=(0.99, 0.99997))
        lg = []
        ins = inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines2, log=lg.append)
        assert ins["verdict"] == "OUTLIERS" and ins["outliers"] and any("INSPECT_OUTLIER res=2" in m for m in lg)
        f = root / "res2" / "z_0003.f32"
        b = bytearray(f.read_bytes())
        b[0] ^= 1
        f.write_bytes(bytes(b))
        ins = inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines, log=quiet)
        assert ins["verdict"] == "FAIL" and any("part 3: z sha256" in p for p in ins["problems"])
        assert inspect_core(root / "res2", 2, [x + (i == 0) for i, x in enumerate(cr(2))], T, parts, lines=lines,
                            log=quiet)["verdict"] == "FAIL"
        assert inspect_core(b0, None, cr(0), h16(dict(task="t")), lines=lines, log=quiet)["verdict"] == "FAIL"  # no value
        f.write_bytes(bytes([b[0] ^ 1]) + bytes(b[1:]))
        rb = td / "recheck"
        st2 = st_of(2, tot[2])
        v, w = recheck_core(rb / "t1" / "res2", root / "res2", 2, [3, 5], parts, keep, st2, infer, canary, cr(2), root,
                            log=quiet)
        assert (v, w) == ("SAME", {3: "SAME", 5: "SAME"}) and not (rb / "t1" / "res2" / "done.json").exists()
        assert len(list((rb / "t1" / "res2").glob("z_*.json"))) == 2
        assert json.loads((rb / "t1" / "result.json").read_text())["verdict"] == "SAME"
        # r2 M3: the canary still off in the recomputation (within the stop line): CANARY, not SAME
        v, w = recheck_core(rb / "t2" / "res2", root / "res2", 2, [3], parts, keep, st2,
                            lambda s, p: infer(s, p) + (np.float32(1 / 600) if len(s) == 5 else 0), canary, cr(2),
                            root, log=quiet)
        assert (v, w) == ("CANARY", {3: "CANARY"})
        # r2 M8: interrupted (disk) -> ABORTED, no SAME/DIFF; r2 M7: refused while the root lock is held
        free_now[0] = 0.5e9
        v, w = recheck_core(rb / "t3" / "res2", root / "res2", 2, [3], parts, keep, st2, infer, canary, cr(2), root,
                            log=quiet)
        assert v == "ABORTED" and w == {3: "ABORTED"}
        free_now[0] = 1e12
        # r3: the root STOP stops a recheck too; any error (here an OSError) still writes an ABORTED result.json
        (root / "STOP").write_text("")
        assert recheck_core(rb / "t3s" / "res2", root / "res2", 2, [3], parts, keep, st2, infer, canary, cr(2), root,
                            log=quiet) == ("ABORTED", {3: "ABORTED"}) and not (root / "STOP").exists()

        def infer_oserror(s, p):
            raise OSError(28, "No space left on device")
        v, w = recheck_core(rb / "t3e" / "res2", root / "res2", 2, [3], parts, keep, st2, infer_oserror, canary,
                            cr(2), root, log=quiet)
        r3e = json.loads((rb / "t3e" / "result.json").read_text())
        assert v == "ABORTED" and r3e["verdict"] == "ABORTED" and "OSError" in r3e["reason"]
        held = rl.take_lock(root, quiet)
        assert recheck_core(rb / "t4" / "res2", root / "res2", 2, [3], parts, keep, st2, infer, canary, cr(2), root,
                            log=quiet) == ("ABORTED", {3: "ABORTED"})                # r4: refused, with a result
        assert "another start" in json.loads((rb / "t4" / "result.json").read_text())["reason"]
        # r4: inspect while a start holds the lock -> FAIL
        ins = inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines, log=quiet)
        assert ins["verdict"] == "FAIL" and any("holds the lock" in p for p in ins["problems"])
        held.close()
        # r4: an unreadable real record -> ABORTED (not DIFF)
        j3 = root / "res2" / "z_0003.json"
        good = j3.read_text()
        j3.write_text("{")
        v, w = recheck_core(rb / "t4u" / "res2", root / "res2", 2, [3, 5], parts, keep, st2, infer, canary, cr(2),
                            root, log=quiet)
        assert (v, w) == ("ABORTED", {3: "ABORTED", 5: "SAME"}), (v, w)
        assert "part 3 unreadable" in json.loads((rb / "t4u" / "result.json").read_text())["reason"]
        j3.write_text(good)
        # r4: KeyboardInterrupt while comparing -> the ABORTED result.json, then raised
        real_vr = valid_rec

        def vr_interrupt(out, g):
            if Path(out) == root / "res2":
                raise KeyboardInterrupt
            return real_vr(out, g)
        globals()["valid_rec"] = vr_interrupt
        try:
            recheck_core(rb / "t4k" / "res2", root / "res2", 2, [3], parts, keep, st2, infer, canary, cr(2), root,
                         log=quiet)
            raise AssertionError("interrupt swallowed")
        except KeyboardInterrupt:
            assert json.loads((rb / "t4k" / "result.json").read_text())["verdict"] == "ABORTED"
        finally:
            globals()["valid_rec"] = real_vr
        # r4: the result cannot be written -> its own mark and exit code; an error before the recheck -> ABORTED
        real_wa, lg = rl.write_atomic, []

        def wa_fail(p, b):
            if Path(p).name == "result.json":
                raise OSError(28, "No space left on device")
            return real_wa(p, b)
        rl.write_atomic = wa_fail
        try:
            recheck_core(rb / "t4w" / "res2", root / "res2", 2, [3], parts, keep, st2, infer, canary, cr(2), root,
                         log=lg.append)
            raise AssertionError("an unwritten result passed")
        except SystemExit as e:
            assert e.code == RECHECK_UNWRITTEN_RC and any("RESULT_UNWRITTEN" in m for m in lg)
        finally:
            rl.write_atomic = real_wa

        def engine_fails():
            raise RuntimeError("engine init")
        try:
            recheck_guarded(rb / "t4g", 2, [3], root / "res2", engine_fails, log=quiet)
            raise AssertionError("an error before the recheck passed")
        except RuntimeError:
            r4g = json.loads((rb / "t4g" / "result.json").read_text())
            assert r4g["verdict"] == "ABORTED" and "engine init" in r4g["reason"] and r4g["words"] == {"3": "ABORTED"}
        # DIFF -> quarantine (exactly the DIFF parts) -> the same drive recomputes -> recheck again SAME
        bad4 = {bytes(x) for x in kept_rows(parts[4][2].read_bytes(), keep, 2)[:, :32]}
        v, w = recheck_core(rb / "t5" / "res2", root / "res2", 2, [4, 6], parts, keep, st2,
                            lambda s, p: infer(s, p) + (np.float32(1e-3) if len(s) > 5 and bytes(s[0]) in bad4 else 0),
                            canary, cr(2), root, log=quiet)
        assert (v, w) == ("DIFF", {4: "DIFF", 6: "SAME"}), (v, w)
        assert json.loads((rb / "t5" / "result.json").read_text())["real_z_sha256"]["4"] == \
            valid_rec(root / "res2", 4)["z_sha256"]
        for ids in ([4, 6], [6]):
            try:
                quarantine_core(root / "res2", 2, ids, rb, td / "quarantine", root, log=quiet)
                raise AssertionError("quarantine of other parts passed")
            except SystemExit as e:
                assert "QUARANTINE_REFUSED" in str(e)
        r5 = rb / "t5" / "result.json"
        good = r5.read_text()
        r5.write_text(json.dumps(dict(json.loads(good), real_z_sha256={"4": "0" * 64})))   # r3: not today's record
        try:
            quarantine_core(root / "res2", 2, [4], rb, td / "quarantine", root, log=quiet)
            raise AssertionError("a DIFF against another real record quarantined")
        except SystemExit as e:
            assert "QUARANTINE_REFUSED" in str(e)
        r5.write_text(good)
        q = quarantine_core(root / "res2", 2, [4], rb, td / "quarantine", root, log=quiet)
        assert (q / "z_0004.f32").exists() and (q / "z_0004.json").exists() and not (root / "res2/z_0004.json").exists()
        assert not res_done(root / "res2", 2, len(parts), tot[2])[0]
        calls.clear()
        assert drive_core(root, 2, parts, keep, counts, st_of, infer, canary, T, log=quiet) == "done"
        assert len(calls) == 2 and res_done(root / "res2", 2, len(parts), tot[2])[0]
        assert recheck_core(rb / "t6" / "res2", root / "res2", 2, [4], parts, keep, st2, infer, canary, cr(2), root,
                            log=quiet)[0] == "SAME"
        # r4: a DIFF, then the part redone without a quarantine (a new record, same z): the old DIFF is refused
        bad6 = {bytes(x) for x in kept_rows(parts[6][2].read_bytes(), keep, 2)[:, :32]}
        assert recheck_core(rb / "t7" / "res2", root / "res2", 2, [6], parts, keep, st2,
                            lambda s, p: infer(s, p) + (np.float32(1e-3) if len(s) > 5 and bytes(s[0]) in bad6 else 0),
                            canary, cr(2), root, log=quiet)[0] == "DIFF"
        j6 = root / "res2" / "z_0006.json"
        good = j6.read_text()
        rec = dict(json.loads(good), at="2099-01-01 00:00:00")
        rec["self_sha256"] = rl.self_sha(rec)
        j6.write_text(json.dumps(rec))
        try:
            quarantine_core(root / "res2", 2, [6], rb, td / "quarantine", root, log=quiet)
            raise AssertionError("an old DIFF quarantined a part redone without a quarantine")
        except SystemExit as e:
            assert "QUARANTINE_REFUSED" in str(e) and j6.exists()
        j6.write_text(good)
        # r4: done.json swapped between the check and the report -> FAIL
        real_rd = res_done

        def rd_swap(out, *a, **k):
            r = real_rd(out, *a, **k)
            dj = Path(out) / "done.json"
            dj.write_text(json.dumps(dict(json.loads(dj.read_text()), at="2099-01-01 00:00:00")))
            return r
        dj2 = root / "res2" / "done.json"
        good = dj2.read_text()
        globals()["res_done"] = rd_swap
        try:
            ins = inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines, log=quiet)
        finally:
            globals()["res_done"] = real_rd
        assert ins["verdict"] == "FAIL" and any("done.json changed" in p for p in ins["problems"])
        assert ins["done_at"] == json.loads(good)["at"]
        dj2.write_text(good)
        took = []                                # r4: a start takes the lock during the inspection -> FAIL
        globals()["res_done"] = lambda out, *a, **k: (took.append(rl.take_lock(root, quiet)), real_rd(out, *a, **k))[1]
        try:
            ins = inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines, log=quiet)
        finally:
            globals()["res_done"] = real_rd
            took[0].close()
        assert ins["verdict"] == "FAIL" and any("lock at the end" in p for p in ins["problems"])
        assert inspect_core(root / "res2", 2, cr(2), T, parts, lines=lines, log=quiet)["verdict"] == "PASS"
        try:                                     # r3: the old DIFF of part 4 does not quarantine the redone part
            quarantine_core(root / "res2", 2, [4], rb, td / "quarantine", root, log=quiet)
            raise AssertionError("an old DIFF quarantined a redone part")
        except SystemExit as e:
            assert "QUARANTINE_REFUSED" in str(e) and (root / "res2/z_0004.json").exists()
        smp = diff_sample([100])
        assert {98, 99, 101, 102, 0, 639} <= set(smp) and 100 not in smp and len(smp) == 20
    print(f"RELABEL_AOBA_RES_SELFTEST_OK parts={len(parts)} rows={n} per_residue={tot}")


def main():
    a_ = argparse.ArgumentParser()
    a_.add_argument("cmd", choices=["drive", "status", "count", "inspect", "recheck", "quarantine", "sample",
                                    "selftest"])
    a_.add_argument("--root", default=str(ROOT))
    a_.add_argument("--last-residue", type=int, default=None, help="drive: default 1; status: default 7")
    a_.add_argument("--residue", type=int, help="inspect (0..7) / recheck (1..7)")
    a_.add_argument("--parts", help="recheck / quarantine / sample (the DIFF parts): part numbers, comma separated")
    a_.add_argument("--max-parts", type=int, help="drive: pause after this many new parts (timing checks)")
    a_.add_argument("--out", help="inspect: write the record here instead of work/task331/inspect_res<r>.json")
    a = a_.parse_args()
    if a.cmd == "drive":
        drive(Path(a.root), a.last_residue or 1, a.max_parts)
    elif a.cmd == "status":
        status(Path(a.root), a.last_residue or 7)
    elif a.cmd == "count":
        count()
    elif a.cmd == "inspect":
        inspect(a.residue, a.out)
    elif a.cmd == "recheck":
        recheck(a.residue, [int(x) for x in a.parts.split(",")])
    elif a.cmd == "quarantine":
        quarantine(a.residue, [int(x) for x in a.parts.split(",")])
    elif a.cmd == "sample":
        print(",".join(str(g) for g in diff_sample([int(x) for x in a.parts.split(",")])))
    else:
        selftest()


if __name__ == "__main__":
    main()
