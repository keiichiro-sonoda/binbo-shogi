#!/usr/bin/env python3
"""A copy for the public repository of the tool that was run (only comments and this text differ).

Task 332 (reports/task332_avg1536_scratch.md): the training files of the 8-hundred-million-row pair, the rows of
full_thin.bin whose position hash is 0 OR 1 mod 8 (Task 331's residues 0 and 1), in full_thin.bin's order (the two
residues interleaved as they lie in the file), with only the score differing:

    DK  DL Suisho 15b's value / 1.75 (make_t311.scaled: |s| < 30000 -> rint(s / 1.75), round half to even; mates kept)
    AV  make_t328.av_scores(d, a): rint(((d + a) / 2) / 1.75), |d| >= 30000 keeps d; a = clip(rint(600 z), +-30000)

z: residue 0 from Task 328's relabel (work/task328/relabel, make_t328.z_parts checks it), residue 1 from Task 331's
relabel (work/task331/relabel/res1, relabel_aoba_res.res_done checks it; its post-run `inspect` record
work/task331/inspect_res1.json must say exactly PASS with the residue's rows and be about today's residue 1 (its
parts_sha256 / settings_fp equal done.json's when it carries them, else not older than done.json; no quarantine of
residue 1 newer than it), the run's value (run.json's nested `value`, relabel_aoba_res.value_of) must have Task 328's
value fingerprint, and the maintainer's mark work/task332/RES1_INSPECTED must be there: residue 1's post-run check is
committed). Every part of both is checked again here against its record
(rows = counts.json's count of the part and residue, the kept rows' sha256, the source part's sha256, the z file's
sha256). The DL relabel's 640 parts are read in full_thin.bin's order (make_t311.run_info / parts_of), each against its
record. Every kept row must pass full.json's keep rule.

The 400-million-row pair of the same task is Task 328's work/task328/data/{dk,av}.bin, used as it is (not rebuilt).
Their relation to these files is checked while writing: the residue-0 rows of each output, in order, hash to Task 328's
dk.bin / av.bin sha256 (so they are those files' rows byte for byte, in the same order; the 8-hundred-million-row files
are NOT those files with rows appended: the residue-1 rows sit between them in full_thin.bin's order).

Written as .part in OUT_DIR (a link to the external disk, put by hand: the SSD has no room), fsync'd, read back
against what was written, then linked to dk.bin / av.bin; the record work/task332/data8.json last (rows, sha256, the
target win rate's mean and variance of each file and of its first 15,987,500 rows, the residue-0 and residue-1
sub-stream sha256, the sources, this code's sha256). An existing record stops it; without one, leftovers of a stopped
build are removed and the build starts again (one build at a time: a lock). Refuses to start when the output's file
system has less than the two files + 10 GiB free, or when OUT_DIR resolves to an unmounted /mnt/<x>.

    source scripts/env.sh
    nice -n 19 taskset -c 16-17 $VENV_PY -I experiments/avg_teacher/make_t332.py build       # once, CPU, ~2 h
    $VENV_PY -I experiments/avg_teacher/make_t332.py check      # the record against the files' sizes (no read)
    $VENV_PY -I experiments/avg_teacher/make_t332.py selftest   # made-up data, a few seconds
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "teacher_dl"))
import make_t311 as mt  # noqa: E402
import make_t328 as m8  # noqa: E402  (to_a, av_scores, z_parts; never modified)
import relabel_aoba_res as rr  # noqa: E402  (res_done, settings_fp, parts_list_sha; Task 331's, read only)

np.seterr(over="ignore")
DATA = mt.DATA
RESIDUES = (0, 1)
Z0 = DATA / "work/task328/relabel"                     # Task 328 (residue 0), read only
Z1 = DATA / "work/task331/relabel/res1"                # Task 331 (residue 1), read only
COUNTS = DATA / "work/task331/counts.json"
INSPECT1 = DATA / "work/task331/inspect_res1.json"     # Task 331's `inspect --residue 1` record
MARK1 = DATA / "work/task332/RES1_INSPECTED"           # the maintainer's mark: residue 1's post-run check is committed
QUAR1 = DATA / "work/task331/quarantine/res1"          # Task 331's quarantine of residue 1's parts (moved, not deleted)


def t328_vfp():
    """Task 328's value fingerprint (relabel_aoba_res.value_fp of its run.json), computed, not written down."""
    v = rr.value_fp(json.loads(rr.T328_RUN.read_text()))
    if v is None:
        stop(f"{rr.T328_RUN}: no value fingerprint")
    return v
OUT_DIR = DATA / "work/task332/data8"                  # a link to the external disk (put by hand)
RECORD = DATA / "work/task332/data8.json"
NAMES = {"DK": "dk.bin", "AV": "av.bin"}
TOTALS = {0: 399_648_336, 1: 399_666_616}              # counts.json totals[0], totals[1]
ROWS = sum(TOTALS.values())                            # 799,314,952
R0_SHA = {"DK": m8.DK_SHA_T311,                        # Task 311 / 328 dk.bin
          "AV": "68daceb3d7b52194030848d9871b715ce38a769bc29ea364d24f83764e0bc576"}   # Task 328 av.bin
FREE_MARGIN = 10 * 2 ** 30


def stop(msg):
    raise SystemExit(f"MAKE_T332: {msg}")


def own_code():
    return {n: mt.sha_file(p) for n, p in (("make_t332.py", Path(__file__)), ("make_t328.py", HERE / "make_t328.py"),
                                           ("make_t311.py", HERE.parent / "teacher_dl/make_t311.py"),
                                           ("relabel_aoba_res.py", HERE / "relabel_aoba_res.py"))}


# ---------------------------------------------------------------- the sources
def counts_of(counts_path, parts):
    """counts.json's per-part residue counts, checked to be of these parts (Task 331's parts list sha256)."""
    try:
        c = json.loads(Path(counts_path).read_text())
    except (OSError, ValueError):
        stop(f"no readable {counts_path}")
    pc = c.get("per_part")
    if c.get("parts_list_sha256") != rr.parts_list_sha(parts) or not isinstance(pc, list) or len(pc) != len(parts):
        stop("counts.json is not of these parts")
    for (_, _, _, rec), x in zip(parts, pc):
        if sum(x) != rec["rows"]:
            stop("counts.json's part sums are not the parts' rows")
    return pc


def tree_mtime(p):
    p = Path(p)
    return max([p.stat().st_mtime] + [q.stat().st_mtime for q in p.rglob("*")])


def res1_problems(z1, counts_pc, inspect_path, mark, total, want_vfp, quar=QUAR1):
    """Why residue 1 is not complete and inspected; [] if it is:
    - the maintainer's mark;
    - Task 331's inspect record: verdict exactly PASS (OUTLIERS, even with its parts rechecked SAME, is refused: report
      2.1), the residue's rows, no problems; and it is about today's residue 1: its parts_sha256 / settings_fp equal
      done.json's when it carries them, else its `at` is not older than done.json's; and no quarantine of residue 1
      newer than it (Task 331 moves parts there before recomputing them);
    - res_done (run.json, every part good with residue 1, done.json);
    - the run's value (relabel_aoba_res.value_of: run.json's `value`, as real_settings writes it): model / plan / scale /
      clamp of Task 328's, its fingerprint (value_fp) equal to Task 328's run.json's (want_vfp), residue 1."""
    bad = []
    if not Path(mark).exists():
        bad.append(f"{mark} missing (residue 1's post-run check not committed)")
    ins = rr.read_json(inspect_path)
    if not isinstance(ins, dict) or ins.get("verdict") != "PASS" or ins.get("rows") != total or ins.get("problems"):
        bad.append(f"{inspect_path}: not a PASS with {total} rows")
    done = rr.read_json(Path(z1) / "done.json") or {}
    if isinstance(ins, dict):
        keys = [k for k in ("parts_sha256", "settings_fp") if k in ins]
        if keys:
            if any(ins.get(k) != done.get(k) for k in keys):
                bad.append(f"{inspect_path}: its {'/'.join(keys)} are not today's done.json's (inspect again)")
        elif not isinstance(ins.get("at"), str) or not isinstance(done.get("at"), str) or ins["at"] < done["at"]:
            bad.append(f"{inspect_path}: older than residue 1's done.json (inspect again)")
        if Path(quar).exists():
            ats = [(rr.read_json(w) or {}).get("at") for w in Path(quar).rglob("why.json")]
            if tree_mtime(quar) > Path(inspect_path).stat().st_mtime or \
                    any(not isinstance(a, str) or not isinstance(ins.get("at"), str) or a >= ins["at"] for a in ats):
                bad.append(f"{quar}: a quarantine of residue 1 newer than {inspect_path} (inspect again)")
    ok, probs = rr.res_done(z1, 1, len(counts_pc), total)
    if not ok:
        bad.append(f"residue 1 not done: {probs[:3]}")
    run = rr.read_json(Path(z1) / "run.json") or {}
    v = rr.value_of(run) or {}
    if (v.get("model_sha256"), v.get("plan_sha256"), v.get("scale"), v.get("clamp"), run.get("residue")) != \
            (m8.AOBA_MODEL_SHA, m8.AOBA_PLAN_SHA, m8.SCALE, m8.CLAMP, 1):
        bad.append("residue 1's run.json: model / plan / scale / clamp / residue")
    if rr.value_fp(run) != want_vfp or not want_vfp:
        bad.append(f"residue 1's run.json: value fingerprint {rr.value_fp(run)} is not Task 328's {want_vfp}")
    return bad


def res1_records(z1, n_parts):
    run = json.loads((Path(z1) / "run.json").read_text())
    done = json.loads((Path(z1) / "done.json").read_text())
    recs = [json.loads((Path(z1) / f"z_{g:04d}.json").read_text()) for g in range(n_parts)]
    return run, done, recs


def z_of(zdir, zr, g, run, k, rec, kr, want_rows, residue):
    """Part g's z of one residue, checked against its record and the rows selected here."""
    if (zr.get("part"), zr.get("run"), zr.get("run_part"), zr.get("src_lo"), zr.get("rows")) != \
            (g, run, k, rec["src_lo"], len(kr)) or len(kr) != want_rows \
            or zr.get("src_part_sha256") != rec["sha256"] \
            or hashlib.sha256(kr.tobytes()).hexdigest() != zr.get("kept_sha256"):
        stop(f"part {g}: residue {residue}'s rows are not its relabel record's (range, count or sha256)")
    zb = (Path(zdir) / f"z_{g:04d}.f32").read_bytes()
    if hashlib.sha256(zb).hexdigest() != zr.get("z_sha256") or len(zb) != 4 * len(kr):
        stop(f"residue {residue}: z_{g:04d}.f32 is not its record")
    return m8.to_a(np.frombuffer(zb, "<f4"))


# ---------------------------------------------------------------- the build
def check_out(out_dir, need):
    p = Path(out_dir).resolve()
    if str(p).startswith("/mnt/") and not os.path.ismount("/" + "/".join(p.parts[1:3])):
        stop(f"{'/' + '/'.join(p.parts[1:3])} is not mounted; not writing to the boot disk")
    q = p
    while not q.exists():
        q = q.parent
    free = shutil.disk_usage(q).free
    if free < need + FREE_MARGIN:
        stop(f"{q}: free {free / 2 ** 30:.1f} GiB < {need / 2 ** 30:.1f} GiB + 10 GiB (the output must be on the "
             f"external disk: make {out_dir} a link there)")


def build_core(runs, full_rec, z0, z1, counts_pc, out_dir, record, totals=TOTALS, r0_sha=R0_SHA,
               code_sha=mt.CODE_SHA, model_sha=mt.MODEL_SHA, inspect_path=INSPECT1, mark=MARK1, log=print,
               first_range=mt.FIRST_RANGE, want_vfp=None, quar=QUAR1):
    out_dir, record = Path(out_dir), Path(record)
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    rows_total = sum(totals.values())
    bad = res1_problems(z1, counts_pc, inspect_path, mark, totals[1], want_vfp or t328_vfp(), quar)
    if bad:
        stop(f"residue 1 is not complete and inspected: {bad}")
    check_out(out_dir, 2 * rows_total * mt.REC)
    paths = {k: out_dir / n for k, n in NAMES.items()}
    parts_tmp = {k: p.with_suffix(".part") for k, p in paths.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stop(f"another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    for p in [*paths.values(), *parts_tmp.values()]:
        if p.exists():
            log(f"MAKE_T332_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    info = mt.run_info(runs, full_rec["sha256"], code_sha, model_sha)
    parts = mt.parts_of(runs, full_rec["rows"], {r: v["fp"] for r, v in info.items()})
    if len(parts) != len(counts_pc):
        stop("the parts are not counts.json's")
    zrun0, zdone0, zrecs0 = m8.z_parts(z0, len(parts))
    zrun1, zdone1, zrecs1 = res1_records(z1, len(parts))
    if zdone0.get("rows") != totals[0] or sum(c[0] for c in counts_pc) != totals[0] or \
            sum(c[1] for c in counts_pc) != totals[1] or zdone1.get("rows") != totals[1]:
        stop("the residues' totals are not the registered ones")
    keep_t, keep_d = (np.uint64(x) for x in full_rec["keep"])
    h_out = {k: hashlib.sha256() for k in NAMES}
    h_res = {(k, r): hashlib.sha256() for k in NAMES for r in RESIDUES}
    st = {k: mt.Stats() for k in NAMES}
    st_first = {k: mt.Stats() for k in NAMES}
    n_out, n_res, t0 = 0, {r: 0 for r in RESIDUES}, time.time()
    files = {k: open(p, "xb") for k, p in parts_tmp.items()}
    try:
        for g, (run, k, path, rec) in enumerate(parts):
            raw = path.read_bytes()
            if len(raw) != rec["rows"] * mt.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                stop(f"{path} is not its record (size or sha256)")
            rows = np.frombuffer(raw, np.uint8).reshape(-1, mt.REC)
            res = (mt.position_hash(rows) % np.uint64(mt.MOD)).astype(np.int64)
            sel = np.isin(res, RESIDUES)
            kept = np.ascontiguousarray(rows[sel])
            kres = res[sel]
            if not np.all(mt.third_hash(mt.second_hash(kept)) % keep_d < keep_t):
                stop(f"a kept row of part {g} fails full.json's keep rule")
            a = np.empty(len(kept), np.int64)
            for r, zdir, zr in ((0, z0, zrecs0[g]), (1, z1, zrecs1[g])):
                m = kres == r
                if zr.get("residue", 0) != r:
                    stop(f"part {g}: residue {r}'s record names residue {zr.get('residue')}")
                a[m] = z_of(zdir, zr, g, run, k, rec, np.ascontiguousarray(kept[m]), counts_pc[g][r], r)
                n_res[r] += int(m.sum())
            d = mt.scores(kept)
            out = {"DK": mt.with_scores(kept, mt.scaled(d)), "AV": mt.with_scores(kept, m8.av_scores(d, a))}
            for name, arr in out.items():
                b = arr.tobytes()
                files[name].write(b)
                h_out[name].update(b)
                for r in RESIDUES:
                    h_res[(name, r)].update(np.ascontiguousarray(arr[kres == r]).tobytes())
                st[name].add(mt.scores(arr))
                room = first_range - st_first[name].n
                if room > 0:
                    st_first[name].add(mt.scores(arr[:room]))
            n_out += len(kept)
            if g % 40 == 0:
                log(f"MAKE_T332_PROGRESS {g + 1}/{len(parts)} parts rows_out={n_out} {time.time() - t0:.0f}s")
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in files.values():
            f.close()
    if n_out != rows_total or n_res != dict(totals):
        stop(f"{n_out} rows ({n_res}), not {rows_total} ({totals})")
    shas = {k: h.hexdigest() for k, h in h_out.items()}
    rsha = {k: {str(r): h_res[(k, r)].hexdigest() for r in RESIDUES} for k in NAMES}
    for k in NAMES:
        if rsha[k]["0"] != r0_sha[k]:
            stop(f"{k}'s residue-0 rows hash {rsha[k]['0'][:12]}, not Task 328's {k.lower()}.bin {r0_sha[k][:12]}")
    for k, p in parts_tmp.items():
        if p.stat().st_size != n_out * mt.REC or mt.sha_file(p) != shas[k]:
            stop(f"{p} read back is not what was written")
    if shas["DK"] == shas["AV"]:
        stop("the two files are the same")
    for k, p in parts_tmp.items():
        os.link(p, paths[k])
        os.unlink(p)
    recd = dict(task="task332",
                rule=dict(residues=list(RESIDUES), mod=mt.MOD, keep=full_rec["keep"], k=mt.K, mate_cp=m8.MATE,
                          scale=m8.SCALE, clamp=m8.CLAMP, order="full_thin.bin's order (residues interleaved)",
                          note="DK: rint(d / k) (|d| >= mate_cp kept); AV: rint(((d + a) / 2) / k), |d| >= mate_cp "
                               "keeps d; a = clip(rint(600 z), +-clamp)"),
                files={k: dict(file=str(paths[k]), rows=n_out, sha256=shas[k],
                               **{x: v for x, v in st[k].out().items() if x != "rows"},
                               first_range_rows=st_first[k].n, first_range_var=st_first[k].out()["target_var"])
                       for k in NAMES},
                residue_rows={str(r): n_res[r] for r in RESIDUES}, residue_sha256=rsha,
                residue0_is_task328=True,
                source=dict(full_sha256=full_rec["sha256"], full_rows=full_rec["rows"], runs=info, parts=len(parts),
                            counts_sha256=mt.sha_file(COUNTS) if Path(COUNTS).exists() else None,
                            res0=dict(dir=str(z0), settings_fp=zrun0.get("fp"), parts_sha256=zdone0["parts_sha256"]),
                            res1=dict(dir=str(z1), settings_fp=zrun1.get("fp"), parts_sha256=zdone1["parts_sha256"],
                                      inspect_sha256=mt.sha_file(inspect_path))),
                code=own_code(), seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(recd, indent=1), encoding="utf-8")
    os.link(tmp, record)
    os.unlink(tmp)
    log(f"MAKE_T332_DONE rows={n_out} " + " ".join(f"{k.lower()}={v[:12]}" for k, v in shas.items()))
    return recd


def build():
    full_rec = json.loads((DATA / mt.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        stop("full.json is not Task 294's record of the thinned file")
    runs = [(r, DATA / d) for r, d in mt.RUNS]
    info = mt.run_info(runs, full_rec["sha256"])
    parts = mt.parts_of(runs, full_rec["rows"], {r: v["fp"] for r, v in info.items()})
    return build_core(runs, full_rec, Z0, Z1, counts_of(COUNTS, parts), OUT_DIR, RECORD,
                      log=lambda m: print(m, flush=True))


def check():
    """The record names the two files with their sizes and this code (no read of the data)."""
    rec = json.loads(RECORD.read_text())
    bad = [k for k in NAMES if rec["files"][k]["rows"] != ROWS or not Path(rec["files"][k]["file"]).is_file()
           or Path(rec["files"][k]["file"]).stat().st_size != ROWS * mt.REC]
    if rec.get("code") != own_code():
        bad.append("made by other code")
    if rec.get("residue_rows") != {str(r): n for r, n in TOTALS.items()} or \
            any(rec["residue_sha256"][k]["0"] != R0_SHA[k] for k in NAMES):
        bad.append("residues")
    print(f"MAKE_T332_CHECK {'ok' if not bad else bad}")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------- selftest (made-up data)
def r1_settings(residue, total):
    """Residue r's run.json settings as Task 331 writes them: relabel_aoba_res.real_settings itself, with only the
    relabel's sources (rl.settings) made up from Task 328's value (real_settings nests the value under `value`)."""
    v328 = rr.value_of(json.loads(rr.T328_RUN.read_text()))
    base = {k: v328[k] for k in rr.VALUE_KEYS}
    real = rr.rl.settings
    rr.rl.settings = lambda *a: dict(base)
    try:
        return rr.real_settings(None, None, None, dict(fp="t328fp"))(residue, total)
    finally:
        rr.rl.settings = real


def selftest():
    t_start = time.time()
    rng = np.random.default_rng(332)
    keep = (7, 10)
    quiet = lambda m: None  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pre = rng.integers(0, 256, size=(16000, mt.REC), dtype=np.uint8)
        full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        full = mt.with_scores(full, rng.integers(-3000, 3000, n))
        dl = rng.integers(-32000, 32001, n)
        dl[:3] = [32000, -32000, 29999]
        relab = mt.with_scores(full, dl)
        full_rec = dict(rows=n, sha256=hashlib.sha256(full.tobytes()).hexdigest(), keep=list(keep))
        runs, parts, part = [], [], 1100
        for run, lo0, hi0 in (("r1", 0, 5000), ("r2", 5000, n)):
            rd = td / run
            rd.mkdir()
            for k, lo in enumerate(range(lo0, hi0, part)):
                hi = min(lo + part, hi0)
                (rd / f"part_{k:04d}.bin").write_bytes(relab[lo:hi].tobytes())
                rec = dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo, settings_fp="f" + run,
                           sha256=hashlib.sha256(relab[lo:hi].tobytes()).hexdigest())
                (rd / f"part_{k:04d}.json").write_text(json.dumps(rec))
                parts.append((run, k, rd / f"part_{k:04d}.bin", rec))
            (rd / "run.json").write_text(json.dumps(dict(src_record_sha256=full_rec["sha256"], model_sha256="m",
                                                         code_sha256="c" + run, scale=600.0, fp="f" + run, at="t")))
            runs.append((run, rd))
        cs = {"r1": "cr1", "r2": "cr2"}
        res_all = (mt.position_hash(relab) % np.uint64(mt.MOD)).astype(np.int64)
        counts_pc = [np.bincount((mt.position_hash(np.frombuffer(p.read_bytes(), np.uint8).reshape(-1, mt.REC))
                                  % np.uint64(mt.MOD)).astype(np.int64), minlength=mt.MOD).tolist()
                     for _, _, p, _ in parts]
        zs = {}

        def zdir(r, name):
            """A made-up relabel of residue r: residue 0 in Task 328's format, residue 1 in Task 331's."""
            zd = td / name
            zd.mkdir()
            st = dict(model_sha256=m8.AOBA_MODEL_SHA, plan_sha256=m8.AOBA_PLAN_SHA, scale=600.0, clamp=30000)
            if r:
                st = r1_settings(r, sum(c[r] for c in counts_pc))     # Task 331's own shape (value nested)
                fp = rr.settings_fp(st)
            else:
                fp = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()[:16]
            (zd / "run.json").write_text(json.dumps(dict(st, fp=fp, at="2026-12-18 10:00:00")))
            lst, allz = [], []
            for g, (run, k, p, rec) in enumerate(parts):
                rows = np.frombuffer(p.read_bytes(), np.uint8).reshape(-1, mt.REC)
                kr = rows[(mt.position_hash(rows) % np.uint64(mt.MOD)) == np.uint64(r)]
                z = rng.normal(0, 3, len(kr)).astype("<f4")
                allz.append(z)
                (zd / f"z_{g:04d}.f32").write_bytes(z.tobytes())
                zr = dict(part=g, run=run, run_part=k, src_lo=rec["src_lo"], src_hi=rec["src_hi"], rows=int(len(kr)),
                          src_part_sha256=rec["sha256"], kept_sha256=hashlib.sha256(kr.tobytes()).hexdigest(),
                          z_sha256=hashlib.sha256(z.tobytes()).hexdigest(), settings_fp=fp)
                if r:
                    zr["residue"] = r
                zr["self_sha256"] = hashlib.sha256(json.dumps(zr, sort_keys=True).encode()).hexdigest()
                (zd / f"z_{g:04d}.json").write_text(json.dumps(zr))
                lst.append([g, zr["rows"], zr["kept_sha256"], zr["z_sha256"]])
            done = dict(settings_fp=fp, parts=len(parts), rows=sum(x[1] for x in lst),
                        parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(), at="2026-12-18 11:00:00")
            if r:
                done["residue"] = r
            (zd / "done.json").write_text(json.dumps(done))
            zs[r] = np.concatenate(allz)
            return zd
        z0, z1 = zdir(0, "z0"), zdir(1, "z1")
        vfp = t328_vfp()                       # Task 328's value fingerprint (computed from its real run.json)
        r1run = json.loads((z1 / "run.json").read_text())
        assert "value" in r1run and "model_sha256" not in r1run and rr.value_fp(r1run) == vfp, rr.value_fp(r1run)
        totals = {r: int(np.sum(res_all == r)) for r in RESIDUES}
        assert totals == {r: sum(c[r] for c in counts_pc) for r in RESIDUES} and min(totals.values()) > 100
        # the expected files, made another way: residue 0 and 1 rows of the whole file, a placed by residue
        sel = np.isin(res_all, RESIDUES)
        kept, kres = relab[sel], res_all[sel]
        a = np.empty(len(kept), np.int64)
        for r in RESIDUES:
            a[kres == r] = m8.to_a(zs[r])
        d = mt.scores(kept)
        want = {"DK": mt.with_scores(kept, mt.scaled(d)), "AV": mt.with_scores(kept, m8.av_scores(d, a))}
        # the 400-million-row files of Task 328 (residue 0 only), as make_t328 builds them
        k0 = relab[res_all == 0]
        d0, a0 = mt.scores(k0), m8.to_a(zs[0])
        r0 = {"DK": hashlib.sha256(mt.with_scores(k0, mt.scaled(d0)).tobytes()).hexdigest(),
              "AV": hashlib.sha256(mt.with_scores(k0, m8.av_scores(d0, a0)).tobytes()).hexdigest()}
        ins = td / "inspect_res1.json"
        ins_ok = dict(verdict="PASS", rows=totals[1], problems=[], at="2026-12-18 12:00:00")
        ins.write_text(json.dumps(ins_ok))
        mark = td / "RES1_INSPECTED"
        mark.write_text("x")
        args = dict(runs=runs, full_rec=full_rec, z0=z0, z1=z1, counts_pc=counts_pc, totals=totals, r0_sha=r0,
                    code_sha=cs, model_sha="m", inspect_path=ins, mark=mark, log=quiet, first_range=500,
                    want_vfp=vfp, quar=td / "quarantine" / "res1")
        rec = build_core(out_dir=td / "out", record=td / "data8.json", **args)
        got = {k: (td / "out" / NAMES[k]).read_bytes() for k in NAMES}
        assert got["DK"] == want["DK"].tobytes() and got["AV"] == want["AV"].tobytes()
        x = np.frombuffer(got["AV"], np.uint8).reshape(-1, mt.REC)
        y = np.frombuffer(got["DK"], np.uint8).reshape(-1, mt.REC)
        assert np.array_equal(x[:, :32], y[:, :32]) and np.array_equal(x[:, 34:], y[:, 34:]) and not np.array_equal(x, y)
        # the residue-0 rows of the output, in order, are Task 328's file byte for byte; not a prefix of the output
        assert hashlib.sha256(y[kres == 0].tobytes()).hexdigest() == r0["DK"] == rec["residue_sha256"]["DK"]["0"]
        assert rec["residue_sha256"]["AV"]["0"] == r0["AV"] and rec["residue_rows"] == {"0": totals[0], "1": totals[1]}
        assert hashlib.sha256(y[:totals[0]].tobytes()).hexdigest() != r0["DK"]
        assert rec["files"]["AV"]["first_range_rows"] == 500 and 0 < rec["files"]["AV"]["target_var"] < 0.25
        assert json.loads((td / "data8.json").read_text()) == rec and not list((td / "out").glob("*.part"))

        def fails(why, **kw):
            a_ = dict(args, out_dir=td / f"o_{why}", record=td / f"r_{why}.json")
            a_.update(kw)
            try:
                build_core(**a_)
            except SystemExit as e:
                assert "MAKE_T3" in str(e), e
                return str(e)
            raise AssertionError(f"build passed: {why}")
        assert "exists" in fails("again", record=td / "data8.json")
        assert "residue-0 rows hash" in fails("r0", r0_sha=dict(r0, AV="0" * 64))
        assert "totals" in fails("tot", totals={0: totals[0] + 1, 1: totals[1]})
        mark.unlink()
        assert "RES1_INSPECTED" in fails("mark")
        mark.write_text("x")
        ins.write_text(json.dumps(dict(ins_ok, verdict="OUTLIERS")))
        assert "not a PASS" in fails("inspect")
        ins.write_text(json.dumps(dict(ins_ok, verdict="PASS_RECHECKED")))   # no such word is accepted yet
        assert "not a PASS" in fails("inspect2")
        # the inspect record must be about today's residue 1
        ins.write_text(json.dumps(dict(ins_ok, at="2026-12-18 10:59:59")))     # older than done.json
        assert "older than residue 1's done.json" in fails("old")
        ins.write_text(json.dumps({k: v for k, v in ins_ok.items() if k != "at"}))
        assert "older than residue 1's done.json" in fails("noat")
        dj1 = json.loads((z1 / "done.json").read_text())
        ins.write_text(json.dumps(dict(ins_ok, at="2000-01-01 00:00:00", parts_sha256=dj1["parts_sha256"],
                                       settings_fp=dj1["settings_fp"])))     # carried fields decide, not the time
        assert res1_problems(z1, counts_pc, ins, mark, totals[1], vfp, td / "quarantine" / "res1") == []
        ins.write_text(json.dumps(dict(ins_ok, parts_sha256="0" * 64, settings_fp=dj1["settings_fp"])))
        assert "not today's done.json" in fails("pfp")
        ins.write_text(json.dumps(dict(ins_ok, settings_fp="0" * 16)))
        assert "not today's done.json" in fails("sfp")
        ins.write_text(json.dumps(ins_ok))
        qd = td / "quarantine" / "res1" / "20261218-130000"
        qd.mkdir(parents=True)
        (qd / "why.json").write_text(json.dumps(dict(residue=1, parts=[3], at="2026-12-18 13:00:00")))
        assert "quarantine of residue 1 newer" in fails("quar")
        (qd / "why.json").write_text(json.dumps(dict(residue=1, parts=[3], at="2026-12-18 09:00:00")))
        os.utime(qd / "why.json", (0, 0)), os.utime(qd, (0, 0)), os.utime(qd.parent, (0, 0))
        assert res1_problems(z1, counts_pc, ins, mark, totals[1], vfp, td / "quarantine" / "res1") == []  # older
        shutil.rmtree(td / "quarantine")
        # the value: nested under `value` as Task 331 writes it; a top-level-only record and another value refused
        rj1 = (z1 / "run.json").read_text()
        top = {k: v for k, v in json.loads(rj1).items() if k not in ("value", "value_fp")}
        top.update(model_sha256=m8.AOBA_MODEL_SHA, plan_sha256=m8.AOBA_PLAN_SHA, scale=600.0, clamp=30000)
        top["fp"] = rr.settings_fp(top)
        (z1 / "run.json").write_text(json.dumps(top))
        assert "model / plan / scale / clamp" in fails("toplevel")
        assert "value fingerprint" in fails("vfp", want_vfp="0" * 16)
        (z1 / "run.json").write_text(rj1)
        dn = (z1 / "done.json").read_text()
        (z1 / "done.json").unlink()                              # residue 1 not finished
        assert "residue 1 not done" in fails("notdone")
        (z1 / "done.json").write_text(dn)
        zf = z1 / "z_0003.f32"
        good = zf.read_bytes()
        zf.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))       # a changed z: res_done (part not good) stops it
        assert "residue 1 not done" in fails("ztamper")
        zf.write_bytes(good)
        c2 = json.loads(json.dumps(counts_pc))
        c2[2][1] += 1
        c2[3][1] -= 1
        assert "count or sha256" in fails("count", counts_pc=c2)
        z0f = z0 / "z_0001.f32"
        good0 = z0f.read_bytes()
        z0f.write_bytes(good0[:-1] + bytes([good0[-1] ^ 1]))
        assert "z_0001.f32 is not its record" in fails("z0tamper")
        z0f.write_bytes(good0)
        assert "not mounted" in fails("mount", out_dir=Path("/mnt/no-such-mount-332/x"))
        # leftovers of a stopped build are removed and the build is the same; a second build under the lock stops
        (td / "o_left").mkdir()
        for nme in ("dk.bin", "av.part"):
            (td / "o_left" / nme).write_bytes(b"left")
        got_l = build_core(out_dir=td / "o_left", record=td / "r_left.json", **args)
        assert got_l["files"]["AV"]["sha256"] == rec["files"]["AV"]["sha256"]
        (td / "o_lock").mkdir()
        held = open(td / "o_lock/build.lock", "a")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "another build" in fails("lock", out_dir=td / "o_lock")
        held.close()
        try:
            counts_of(td / "nowhere.json", parts)
            raise AssertionError("counts_of passed")
        except SystemExit as e:
            assert "no readable" in str(e)
    assert ROWS == 799_314_952 and R0_SHA["DK"].startswith("b00a39c3") and R0_SHA["AV"].startswith("68daceb3")
    print(f"MAKE_T332_SELFTEST ok rows={sum(totals.values())} ({time.time() - t_start:.1f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "check", "selftest"])
    a = p.parse_args()
    {"build": build, "check": check, "selftest": selftest}[a.cmd]()
